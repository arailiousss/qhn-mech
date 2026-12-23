//! Instrumented single-byte forward engine, causal intervention hooks, Byte Logit Lens,
//! exact Direct Logit Attribution (DLA), and 1D/2D dynamical telemetry (`g^2` dead-zone audit).

const std = @import("std");
const qhn = @import("qhn");
const ckpt = qhn.ckpt;
const quat = qhn.quat;
const cpu = qhn.cpu;

pub const N_TAU_BINS: usize = 8;

/// Surgical causal intervention applied during `stepByteHooked`.
pub const Intervention = struct {
    /// Global commutative ablation (`w = 0`, keeping damping `g` intact).
    ablate_omega: bool = false,
    /// Per-layer commutative ablation (`w = 0` on one layer only).
    ablate_omega_layer: ?usize = null,
    /// Zero a single layer's residual output `W_out * y`.
    ablate_layer: ?usize = null,
    /// Bitmask of layers to zero-ablate (`(mask >> l) & 1 != 0`, supports up to `L <= 64`).
    ablate_layer_mask: u64 = 0,
    /// Zero a single 2D head's contribution `y_h`.
    ablate_head: ?struct { layer: usize, head: usize } = null,
    /// Per-layer 4-bit head ablation mask (`(mask[l] >> h) & 1 != 0`).
    ablate_head_mask: ?[]const u8 = null,
    /// Zero and freeze a single 2D memory slot `H[slot, :]`.
    ablate_slot: ?struct { layer: usize, head: usize, slot: usize } = null,
    /// Zero a residual width slice `[start .. start + len)` (e.g. an ancestral 256-wide T1 subspace).
    ablate_subspace: ?struct { start: usize, len: usize } = null,
    /// Patch a layer's `dx = W_out * y` from a captured clean run (`src_dx` has shape `[T][L][D]`).
    patch_layer: ?struct { layer: usize, pos: ?usize, src_dx: []const f32, L: usize, D: usize } = null,
    /// Patch ALL layers' `dx` from a captured clean run (boundary verification check).
    patch_all_dx: ?struct { src_dx: []const f32, L: usize, D: usize } = null,
    /// Splice/replace residual stream `x` right after stage `stage` (`0` = embed, `l + 1` = post-layer `l`).
    replace_residual: ?struct { stage: usize, fn_ptr: *const fn (ctx: *const anyopaque, x: []f32) void, ctx: *const anyopaque } = null,
};

pub const CaptureSite = enum { residual, layer_out, state_1d };

/// Per-layer dynamical summary aggregated across a byte sequence.
pub const LayerDynStats = struct {
    is_1d: bool = true,
    n_samples: u64 = 0,
    sum_g_abs: f64 = 0.0,
    dead_g_count: u64 = 0, // |g| < 1e-3 (g^2 vanishing-gradient zone)
    sum_mu: f64 = 0.0,
    sum_gamma: f64 = 0.0,
    sum_theta_deg: f64 = 0.0,
    sum_tau: f64 = 0.0,
    tau_finite_count: u64 = 0,
    sum_comm_ratio: f64 = 0.0, // ||mu*h - h*mu|| / (||mu||*||h||)
    comm_count: u64 = 0,
    tau_hist: [N_TAU_BINS]u64 = @splat(0),
    // 2D-specific observables
    sum_alpha: f64 = 0.0,
    sum_a_ent: f64 = 0.0,
    sum_q_ent: f64 = 0.0,
    sum_a_left_mass: f64 = 0.0, // mass in slots [0 .. m_h/2)
    sum_q_left_mass: f64 = 0.0,
    n_head_steps: u64 = 0,
    final_h_rms: f64 = 0.0,
    final_slot_eff_rank: f64 = 0.0,

    pub fn meanG(self: LayerDynStats) f64 {
        return if (self.n_samples > 0) self.sum_g_abs / @as(f64, @floatFromInt(self.n_samples)) else 0.0;
    }
    pub fn deadGFrac(self: LayerDynStats) f64 {
        return if (self.n_samples > 0) @as(f64, @floatFromInt(self.dead_g_count)) / @as(f64, @floatFromInt(self.n_samples)) else 0.0;
    }
    pub fn meanMu(self: LayerDynStats) f64 {
        return if (self.n_samples > 0) self.sum_mu / @as(f64, @floatFromInt(self.n_samples)) else 0.0;
    }
    pub fn meanGamma(self: LayerDynStats) f64 {
        return if (self.n_samples > 0) self.sum_gamma / @as(f64, @floatFromInt(self.n_samples)) else 0.0;
    }
    pub fn meanThetaDeg(self: LayerDynStats) f64 {
        return if (self.n_samples > 0) self.sum_theta_deg / @as(f64, @floatFromInt(self.n_samples)) else 0.0;
    }
    pub fn meanTau(self: LayerDynStats) f64 {
        return if (self.tau_finite_count > 0) self.sum_tau / @as(f64, @floatFromInt(self.tau_finite_count)) else 0.0;
    }
    pub fn meanCommRatio(self: LayerDynStats) f64 {
        return if (self.comm_count > 0) self.sum_comm_ratio / @as(f64, @floatFromInt(self.comm_count)) else 0.0;
    }
    pub fn meanAlpha(self: LayerDynStats) f64 {
        return if (self.n_head_steps > 0) self.sum_alpha / @as(f64, @floatFromInt(self.n_head_steps)) else 0.0;
    }
    pub fn meanAEnt(self: LayerDynStats) f64 {
        return if (self.n_head_steps > 0) self.sum_a_ent / @as(f64, @floatFromInt(self.n_head_steps)) else 0.0;
    }
    pub fn meanQEnt(self: LayerDynStats) f64 {
        return if (self.n_head_steps > 0) self.sum_q_ent / @as(f64, @floatFromInt(self.n_head_steps)) else 0.0;
    }
};

/// Logit Lens + Direct Logit Attribution snapshot for a single layer at one byte position.
pub const LayerLens = struct {
    top_byte: u8 = 0,
    top_prob: f32 = 0.0,
    entropy_bits: f32 = 0.0,
    target_prob: f32 = 0.0,
    target_rank: u16 = 0,
    /// Exact Direct Logit Attribution `rstd_L * <E[target], dx_l>` (`l = 0` is embedding `x_0`).
    dla_target: f32 = 0.0,
    /// Exact DLA for the final model's predicted argmax byte.
    dla_pred: f32 = 0.0,
};

/// Captured per-step 2D head inputs needed for exact closed-form transport kernel computation.
pub const Head2dStep = struct {
    a: []f32, // [m_h]
    q: []f32, // [m_h]
    alpha: []f32, // [m_h]
    u: []f32, // [d_h]
    y_raw: []f32, // [d_h]
    gate: quat.CayleyGate,
};

/// Optional trace recorder passed into `stepByteHooked`.
pub const Recorder = struct {
    /// If non-null, writes `dx[t][l][D]` (length `T * L * D`).
    dx_buf: ?[]f32 = null,
    /// If non-null, writes `x_snap[l][D]` for the current step (`(L + 1) * D`, `0` = embed, `l+1` = post-layer `l`).
    x_snap: ?[]f32 = null,
    /// If non-null, writes per-layer `dx_cur[l][D]` for the current step (`L * D`).
    dx_cur: ?[]f32 = null,
    /// If non-null, accumulates per-layer dynamical telemetry (`L` entries).
    dyn: ?[]LayerDynStats = null,
    /// If non-null, records step `t`'s 2D head data for one target `(layer, head)` into `head_steps[t]`.
    target_2d_layer: ?usize = null,
    target_2d_head: usize = 0,
    head_steps: ?[]Head2dStep = null,
    /// Final `rstd` of `RMSNorm(x_L)` (written by `stepByteHooked`).
    final_rstd: f32 = 1.0,
};

fn tauBin(tau: f64) usize {
    if (tau < 1.0) return 0;
    if (tau < 2.0) return 1;
    if (tau < 4.0) return 2;
    if (tau < 8.0) return 3;
    if (tau < 16.0) return 4;
    if (tau < 64.0) return 5;
    if (tau < 256.0) return 6;
    return 7;
}

fn recordGate(st: *LayerDynStats, g: f32, gate: quat.CayleyGate, h_opt: ?quat.Quat) void {
    const mu_n: f64 = gate.mu.norm();
    const gm_n: f64 = gate.gamma.norm();
    st.n_samples += 1;
    st.sum_g_abs += @abs(@as(f64, g));
    if (@abs(g) < 1.0e-3) st.dead_g_count += 1;
    st.sum_mu += mu_n;
    st.sum_gamma += gm_n;
    if (mu_n > 1.0e-9) {
        const c = std.math.clamp(@as(f64, gate.mu.r) / mu_n, -1.0, 1.0);
        st.sum_theta_deg += (2.0 * std.math.acos(c)) * (180.0 / std.math.pi);
    }
    if (mu_n < 0.999999 and mu_n > 1.0e-9) {
        const tau = -1.0 / @log(mu_n);
        st.sum_tau += tau;
        st.tau_finite_count += 1;
        st.tau_hist[tauBin(tau)] += 1;
    } else if (mu_n >= 0.999999) {
        st.tau_hist[N_TAU_BINS - 1] += 1;
    }
    if (h_opt) |h| {
        const hn: f64 = h.norm();
        if (hn > 1.0e-7 and mu_n > 1.0e-7) {
            const mh = quat.Quat.mul(gate.mu, h);
            const hm = quat.Quat.mul(h, gate.mu);
            const diff = quat.Quat{ .r = mh.r - hm.r, .x = mh.x - hm.x, .y = mh.y - hm.y, .z = mh.z - hm.z };
            st.sum_comm_ratio += @as(f64, diff.norm()) / (mu_n * hn);
            st.comm_count += 1;
        }
    }
}

fn addressEntropy(v: []const f32) f64 {
    var ent: f64 = 0.0;
    for (v) |x| {
        const p = @as(f64, x) * @as(f64, x);
        if (p > 1.0e-12) ent -= p * @log(p) / @log(2.0);
    }
    return ent;
}

/// Exact participation-ratio effective rank `(tr(G))^2 / tr(G^2)` of `H [m_h x d_h]` via `G = H H^T`.
pub fn matrixEffRank(H: []const f32, m_h: usize, d_h: usize) f64 {
    var tr_g: f64 = 0.0;
    var tr_g2: f64 = 0.0;
    for (0..m_h) |i| {
        const ri = H[i * d_h ..][0..d_h];
        var d_ii: f64 = 0.0;
        for (ri) |v| d_ii += @as(f64, v) * @as(f64, v);
        tr_g += d_ii;
        tr_g2 += d_ii * d_ii;
        for (i + 1..m_h) |j| {
            const rj = H[j * d_h ..][0..d_h];
            var dot: f64 = 0.0;
            for (ri, rj) |a, b| dot += @as(f64, a) * @as(f64, b);
            tr_g2 += 2.0 * dot * dot;
        }
    }
    return if (tr_g2 > 1.0e-24) (tr_g * tr_g) / tr_g2 else 0.0;
}

/// Hooked single-byte forward step matching `qhn.cpu.CpuModel.stepByte` bit-for-bit when `iv` is default.
pub fn stepByteHooked(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    h_state: []f32,
    byte: u8,
    step_idx: usize,
    iv: Intervention,
    rec: ?*Recorder,
    logits_out: *[256]f32,
) void {
    const D = model.lay.D;
    const L = model.lay.L;
    const qd = D >> 2;
    const H = ckpt.H_2D;
    const m_h = model.lay.mHead();
    const d_h = model.lay.dHead();
    const hm = H * m_h;

    @memcpy(s.x, model.W[@as(usize, byte) * D ..][0..D]);
    if (iv.ablate_subspace) |sub| {
        const end = @min(D, sub.start + sub.len);
        if (sub.start < end) @memset(s.x[sub.start..end], 0.0);
    }
    if (iv.replace_residual) |rr| if (rr.stage == 0) rr.fn_ptr(rr.ctx, s.x);
    if (rec) |rc| if (rc.x_snap) |xs| @memcpy(xs[0..D], s.x);

    for (0..L) |l| {
        _ = quat.rmsNorm(s.x, s.x_n);
        const W_in = model.W[model.lay.offWIn(l)..];
        const W_out = model.W[model.lay.offWOut(l) .. model.lay.offWOut(l) + D * D];
        const bg = model.W[model.lay.offBG(l) .. model.lay.offBG(l) + D];
        const zero_w = iv.ablate_omega or (iv.ablate_omega_layer != null and iv.ablate_omega_layer.? == l);

        if (model.lay.is1d(l)) {
            const h_l = h_state[model.lay.offState(l)..][0..D];
            for (0..3 * D) |r| s.ug[r] = quat.dotSimd(W_in[r * D ..][0..D], s.x_n);
            for (0..qd) |k| {
                const g_val = s.ug[D + k] + bg[k];
                const wx = if (zero_w) @as(f32, 0.0) else s.ug[D + qd + k] + bg[qd + k];
                const wy = if (zero_w) @as(f32, 0.0) else s.ug[D + 2 * qd + k] + bg[2 * qd + k];
                const wz = if (zero_w) @as(f32, 0.0) else s.ug[D + 3 * qd + k] + bg[3 * qd + k];
                const gate = quat.cayley(g_val, wx, wy, wz);
                const h_prev = quat.Quat{ .r = h_l[4 * k], .x = h_l[4 * k + 1], .y = h_l[4 * k + 2], .z = h_l[4 * k + 3] };
                if (rec) |rc| if (rc.dyn) |dy| recordGate(&dy[l], g_val, gate, h_prev);
                const h_next = quat.step1d(
                    h_prev,
                    .{ .r = s.ug[4 * k], .x = s.ug[4 * k + 1], .y = s.ug[4 * k + 2], .z = s.ug[4 * k + 3] },
                    gate,
                );
                h_l[4 * k] = h_next.r;
                h_l[4 * k + 1] = h_next.x;
                h_l[4 * k + 2] = h_next.y;
                h_l[4 * k + 3] = h_next.z;
                const zq = quat.Quat{ .r = s.ug[2 * D + 4 * k], .x = s.ug[2 * D + 4 * k + 1], .y = s.ug[2 * D + 4 * k + 2], .z = s.ug[2 * D + 4 * k + 3] };
                const yg = quat.Quat.readoutGateFwd(zq, h_next);
                s.y[4 * k] = yg.r;
                s.y[4 * k + 1] = yg.x;
                s.y[4 * k + 2] = yg.y;
                s.y[4 * k + 3] = yg.z;
            }
        } else {
            const base_st = model.lay.offState(l);
            const rows_act = model.lay.activeWInRows(l);
            for (0..rows_act) |r| s.ug[r] = quat.dotSimd(W_in[r * D ..][0..D], s.x_n);
            for (0..H) |h| {
                const H_lh = h_state[base_st + h * m_h * d_h ..][0 .. m_h * d_h];
                _ = quat.l2Normalize(s.ug[2 * D + h * m_h ..][0..m_h], s.a[0..m_h]);
                _ = quat.l2Normalize(s.ug[2 * D + hm + h * m_h ..][0..m_h], s.q[0..m_h]);
                const gw_off = 2 * D + 2 * hm + 4 * h;
                const g_val = s.ug[gw_off] + bg[4 * h];
                const wx = if (zero_w) @as(f32, 0.0) else s.ug[gw_off + 1] + bg[4 * h + 1];
                const wy = if (zero_w) @as(f32, 0.0) else s.ug[gw_off + 2] + bg[4 * h + 2];
                const wz = if (zero_w) @as(f32, 0.0) else s.ug[gw_off + 3] + bg[4 * h + 3];
                const gate = quat.cayley(g_val, wx, wy, wz);
                const d_off = 2 * D + 2 * hm + 4 * H + h * m_h;
                for (0..m_h) |mi| s.al[mi] = quat.globalDecay(s.ug[d_off + mi] + bg[4 * H + h * m_h + mi]);

                if (iv.ablate_slot) |as| {
                    if (as.layer == l and as.head == h and as.slot < m_h) {
                        @memset(H_lh[as.slot * d_h ..][0..d_h], 0.0);
                        s.a[as.slot] = 0.0;
                        s.q[as.slot] = 0.0;
                    }
                }
                quat.step2d(H_lh, s.ug[h * d_h ..][0..d_h], s.a[0..m_h], s.q[0..m_h], gate, s.al[0..m_h], s.kv[0..d_h], s.dlt[0..d_h], s.y[h * d_h ..][0..d_h]);
                if (iv.ablate_head) |ah| {
                    if (ah.layer == l and ah.head == h) @memset(s.y[h * d_h ..][0..d_h], 0.0);
                }
                if (iv.ablate_head_mask) |hm_arr| {
                    if (l < hm_arr.len and ((hm_arr[l] >> @intCast(h)) & 1) != 0) @memset(s.y[h * d_h ..][0..d_h], 0.0);
                }
                if (rec) |rc| {
                    if (rc.dyn) |dy| {
                        recordGate(&dy[l], g_val, gate, null);
                        var a_mean: f64 = 0.0;
                        var a_left: f64 = 0.0;
                        var q_left: f64 = 0.0;
                        const half = m_h / 2;
                        for (0..m_h) |mi| {
                            a_mean += s.al[mi];
                            if (mi < half) {
                                a_left += @as(f64, s.a[mi]) * @as(f64, s.a[mi]);
                                q_left += @as(f64, s.q[mi]) * @as(f64, s.q[mi]);
                            }
                        }
                        dy[l].sum_alpha += a_mean / @as(f64, @floatFromInt(m_h));
                        dy[l].sum_a_ent += addressEntropy(s.a[0..m_h]);
                        dy[l].sum_q_ent += addressEntropy(s.q[0..m_h]);
                        dy[l].sum_a_left_mass += a_left;
                        dy[l].sum_q_left_mass += q_left;
                        dy[l].n_head_steps += 1;
                    }
                    if (rc.target_2d_layer) |tl| {
                        if (tl == l and rc.target_2d_head == h) {
                            if (rc.head_steps) |hs| {
                                @memcpy(hs[step_idx].a, s.a[0..m_h]);
                                @memcpy(hs[step_idx].q, s.q[0..m_h]);
                                @memcpy(hs[step_idx].alpha, s.al[0..m_h]);
                                @memcpy(hs[step_idx].u, s.ug[h * d_h ..][0..d_h]);
                                @memcpy(hs[step_idx].y_raw, s.y[h * d_h ..][0..d_h]);
                                hs[step_idx].gate = gate;
                            }
                        }
                    }
                }
            }
            for (0..qd) |k| {
                const zq = quat.Quat{ .r = s.ug[D + 4 * k], .x = s.ug[D + 4 * k + 1], .y = s.ug[D + 4 * k + 2], .z = s.ug[D + 4 * k + 3] };
                const yq = quat.Quat{ .r = s.y[4 * k], .x = s.y[4 * k + 1], .y = s.y[4 * k + 2], .z = s.y[4 * k + 3] };
                const yg = quat.Quat.readoutGateFwd(zq, yq);
                s.y[4 * k] = yg.r;
                s.y[4 * k + 1] = yg.x;
                s.y[4 * k + 2] = yg.y;
                s.y[4 * k + 3] = yg.z;
            }
        }

        // Compute layer residual contribution `dx_l = W_out * y` (with optional intervention/patch).
        const dx_dst: ?[]f32 = if (rec) |rc|
            if (rc.dx_cur) |dc| dc[l * D ..][0..D] else null
        else
            null;
        const dx_all_dst: ?[]f32 = if (rec) |rc|
            if (rc.dx_buf) |db| db[(step_idx * L + l) * D ..][0..D] else null
        else
            null;

        const use_patch_all = iv.patch_all_dx != null;
        const use_patch_one = if (iv.patch_layer) |pl|
            (pl.layer == l and (pl.pos == null or pl.pos.? == step_idx))
        else
            false;
        const zero_layer = (iv.ablate_layer != null and iv.ablate_layer.? == l) or
            (l < 64 and ((iv.ablate_layer_mask >> @intCast(l)) & 1) != 0);

        for (0..D) |r| {
            var dv: f32 = if (zero_layer)
                0.0
            else if (use_patch_all)
                iv.patch_all_dx.?.src_dx[(step_idx * iv.patch_all_dx.?.L + l) * iv.patch_all_dx.?.D + r]
            else if (use_patch_one)
                iv.patch_layer.?.src_dx[(step_idx * iv.patch_layer.?.L + l) * iv.patch_layer.?.D + r]
            else
                quat.dotSimd(W_out[r * D ..][0..D], s.y);
            if (iv.ablate_subspace) |sub| {
                if (r >= sub.start and r < sub.start + sub.len) dv = 0.0;
            }
            s.x[r] += dv;
            if (dx_dst) |dd| dd[r] = dv;
            if (dx_all_dst) |da| da[r] = dv;
        }
        if (iv.replace_residual) |rr| if (rr.stage == l + 1) rr.fn_ptr(rr.ctx, s.x);
        if (rec) |rc| if (rc.x_snap) |xs| @memcpy(xs[(l + 1) * D ..][0..D], s.x);
    }

    const rstd = quat.rmsNorm(s.x, s.x_n);
    if (rec) |rc| rc.final_rstd = rstd;
    for (0..256) |v| logits_out[v] = quat.dotSimd(model.W[v * D ..][0..D], s.x_n);
}

/// Finalize end-of-sequence `final_h_rms` and 2D `final_slot_eff_rank` in `dyn`.
pub fn finalizeDynamics(model: *const cpu.CpuModel, h_state: []const f32, dyn: []LayerDynStats) void {
    const H = ckpt.H_2D;
    const m_h = model.lay.mHead();
    const d_h = model.lay.dHead();
    for (0..model.lay.L) |l| {
        dyn[l].is_1d = model.lay.is1d(l);
        const st = h_state[model.lay.offState(l)..][0..model.lay.layerStateFloats(l)];
        var sq: f64 = 0.0;
        for (st) |v| sq += @as(f64, v) * @as(f64, v);
        dyn[l].final_h_rms = @sqrt(sq / @as(f64, @floatFromInt(st.len)));
        if (!model.lay.is1d(l)) {
            var er_sum: f64 = 0.0;
            for (0..H) |h| er_sum += matrixEffRank(st[h * m_h * d_h ..][0 .. m_h * d_h], m_h, d_h);
            dyn[l].final_slot_eff_rank = er_sum / @as(f64, @floatFromInt(H));
        }
    }
}

pub fn evalSequenceBpb(model: *const cpu.CpuModel, gpa: std.mem.Allocator, data: []const u8, iv: Intervention) !f64 {
    if (data.len < 2) return 0.0;
    var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);
    @memset(st, 0.0);
    var logits: [256]f32 = undefined;
    var loss_sum: f64 = 0.0;
    for (0..data.len - 1) |t| {
        stepByteHooked(model, &s, st, data[t], t, iv, null, &logits);
        loss_sum += crossEntropyBits(&logits, data[t + 1]);
    }
    return loss_sum / @as(f64, @floatFromInt(data.len - 1));
}

pub fn crossEntropyBits(logits: *const [256]f32, target: u8) f64 {
    var max_l: f32 = logits[0];
    for (logits[1..]) |v| if (v > max_l) {
        max_l = v;
    };
    var sum_e: f64 = 0.0;
    for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
    return -(@as(f64, logits[target] - max_l) - @log(sum_e)) / @log(2.0);
}

fn summarizeLogits(logits: *const [256]f32, target: u8) struct { top_b: u8, top_p: f32, ent: f32, tgt_p: f32, tgt_rank: u16 } {
    var max_l: f32 = logits[0];
    var top_b: u8 = 0;
    for (logits[1..], 1..) |v, i| if (v > max_l) {
        max_l = v;
        top_b = @intCast(i);
    };
    var probs: [256]f64 = undefined;
    var sum_e: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v - max_l));
        probs[i] = e;
        sum_e += e;
    }
    var ent: f64 = 0.0;
    for (&probs) |*p| {
        p.* /= sum_e;
        if (p.* > 1.0e-12) ent -= p.* * @log(p.*) / @log(2.0);
    }
    var rank: u16 = 0;
    const tl = logits[target];
    for (logits) |v| if (v > tl) {
        rank += 1;
    };
    return .{
        .top_b = top_b,
        .top_p = @floatCast(probs[top_b]),
        .ent = @floatCast(ent),
        .tgt_p = @floatCast(probs[target]),
        .tgt_rank = rank,
    };
}

pub const LensResult = struct {
    /// `[L + 1]` entries: index `0` = post-embedding `x_0`, index `l + 1` = post-layer `l`.
    layers: []LayerLens,
    final_logits: [256]f32,
    pred_byte: u8,
    target_byte: u8,
    dla_sum_target: f32,
    dla_sum_pred: f32,

    pub fn deinit(self: *LensResult, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
    }
};

/// Run Byte Logit Lens + exact Direct Logit Attribution at the final byte of `prompt` (predicting `target_byte`).
pub fn computeLogitLens(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    prompt: []const u8,
    target_byte: u8,
    iv: Intervention,
) !LensResult {
    std.debug.assert(prompt.len > 0);
    const D = model.lay.D;
    const L = model.lay.L;
    var s = try cpu.Scratch.init(gpa, D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);
    @memset(st, 0.0);

    const x_snap = try gpa.alloc(f32, (L + 1) * D);
    defer gpa.free(x_snap);
    const dx_cur = try gpa.alloc(f32, L * D);
    defer gpa.free(dx_cur);
    const tmp_n = try gpa.alloc(f32, D);
    defer gpa.free(tmp_n);

    var rec = Recorder{ .x_snap = x_snap, .dx_cur = dx_cur };
    var logits: [256]f32 = undefined;
    for (prompt, 0..) |b, t| {
        const use_rec: ?*Recorder = if (t + 1 == prompt.len) &rec else null;
        stepByteHooked(model, &s, st, b, t, iv, use_rec, &logits);
    }
    const final_sum = summarizeLogits(&logits, target_byte);
    const pred_b = final_sum.top_b;

    const layers = try gpa.alloc(LayerLens, L + 1);
    const e_tgt = model.W[@as(usize, target_byte) * D ..][0..D];
    const e_pred = model.W[@as(usize, pred_b) * D ..][0..D];

    var dla_sum_t: f32 = 0.0;
    var dla_sum_p: f32 = 0.0;
    var l_logits: [256]f32 = undefined;
    for (0..L + 1) |idx| {
        _ = quat.rmsNorm(x_snap[idx * D ..][0..D], tmp_n);
        for (0..256) |v| l_logits[v] = quat.dotSimd(model.W[v * D ..][0..D], tmp_n);
        const sm = summarizeLogits(&l_logits, target_byte);
        const vec = if (idx == 0) x_snap[0..D] else dx_cur[(idx - 1) * D ..][0..D];
        const dt = rec.final_rstd * quat.dotSimd(e_tgt, vec);
        const dp = rec.final_rstd * quat.dotSimd(e_pred, vec);
        dla_sum_t += dt;
        dla_sum_p += dp;
        layers[idx] = .{
            .top_byte = sm.top_b,
            .top_prob = sm.top_p,
            .entropy_bits = sm.ent,
            .target_prob = sm.tgt_p,
            .target_rank = sm.tgt_rank,
            .dla_target = dt,
            .dla_pred = dp,
        };
    }

    return .{
        .layers = layers,
        .final_logits = logits,
        .pred_byte = pred_b,
        .target_byte = target_byte,
        .dla_sum_target = dla_sum_t,
        .dla_sum_pred = dla_sum_p,
    };
}

/// Collect full per-layer dynamical stats (including `g^2` dead-zone & timescale histograms) over `data`.
pub fn collectDynamics(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    data: []const u8,
    iv: Intervention,
) ![]LayerDynStats {
    var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);
    @memset(st, 0.0);
    const dyn = try gpa.alloc(LayerDynStats, model.lay.L);
    @memset(dyn, LayerDynStats{});
    var rec = Recorder{ .dyn = dyn };
    var logits: [256]f32 = undefined;
    for (data, 0..) |b, t| {
        stepByteHooked(model, &s, st, b, t, iv, &rec, &logits);
    }
    finalizeDynamics(model, st, dyn);
    return dyn;
}

/// Capture `[data.len * D]` activation matrix from `layer` at `site` (`.residual` captures post-layer `x_{l+1}`).
pub fn collectActivations(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    data: []const u8,
    layer: usize,
    site: CaptureSite,
    iv: Intervention,
) ![]f32 {
    if (layer >= model.lay.L) return error.InvalidLayer;
    if (site == .state_1d and !model.lay.is1d(layer)) return error.NotA1dLayer;
    const D = model.lay.D;
    const L = model.lay.L;
    var s = try cpu.Scratch.init(gpa, D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);
    @memset(st, 0.0);

    const x_snap = try gpa.alloc(f32, (L + 1) * D);
    defer gpa.free(x_snap);
    const dx_cur = try gpa.alloc(f32, L * D);
    defer gpa.free(dx_cur);
    const out = try gpa.alloc(f32, data.len * D);
    errdefer gpa.free(out);

    var rec = Recorder{ .x_snap = x_snap, .dx_cur = dx_cur };
    var logits: [256]f32 = undefined;
    for (data, 0..) |b, t| {
        stepByteHooked(model, &s, st, b, t, iv, &rec, &logits);
        const src: []const f32 = switch (site) {
            .residual => x_snap[(layer + 1) * D ..][0..D],
            .layer_out => dx_cur[layer * D ..][0..D],
            .state_1d => st[model.lay.offState(layer)..][0..D],
        };
        @memcpy(out[t * D ..][0..D], src);
    }
    return out;
}
