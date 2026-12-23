//! Static weight spectrum analyzer (`spectral`) & `4:1` dyadic expansion ancestry audit (`lineage`).

const std = @import("std");
const qhn = @import("qhn");
const ckpt = qhn.ckpt;
const quat = qhn.quat;
const cpu = qhn.cpu;
const optim = qhn.optim;
const trace = @import("trace.zig");

pub const LayerSpectrum = struct {
    layer: usize,
    is_1d: bool,
    depth_lr_mult: f32,
    w_in_fro: f64,
    w_out_fro: f64,
    w_out_srank: f64,
    w_out_srank_ratio: f64,
    /// For 1D: static `b_g` mean `|g|`, dead fraction, mean half-life. For 2D: mean head `|g|` and mean slot `alpha(b_d)`.
    bias_mean_g: f64,
    bias_dead_g_frac: f64,
    bias_mean_tau_or_alpha: f64,
    /// Off-diagonal quadrant Frobenius fraction `||W_out,off||_F / ||W_out||_F` (`2x2` dyadic split).
    w_out_offdiag_frac: f64,
    /// For 2D layers: head-internal slot cross-talk fraction in `W_a / W_q` (`[0..m_h/2)` vs `[m_h/2..m_h)`).
    head_slot_offdiag_frac: f64,
};

pub const SpectralReport = struct {
    lay: ckpt.Layout,
    opt_step: u64,
    embed_fro: f64,
    embed_srank: f64,
    mean_wout_srank_ratio: f64,
    layers: []LayerSpectrum,

    pub fn deinit(self: *SpectralReport, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
    }
};

fn froNorm(buf: []const f32) f64 {
    var s: f64 = 0.0;
    for (buf) |v| s += @as(f64, v) * @as(f64, v);
    return @sqrt(s);
}

fn offdiagFrac2x2(mat: []const f32, rows: usize, cols: usize) f64 {
    const hr = rows / 2;
    const hc = cols / 2;
    if (hr == 0 or hc == 0) return 0.0;
    var tot: f64 = 0.0;
    var off: f64 = 0.0;
    for (0..rows) |r| {
        const r_hi = (r >= hr);
        const row = mat[r * cols ..][0..cols];
        for (0..cols) |c| {
            const v2 = @as(f64, row[c]) * @as(f64, row[c]);
            tot += v2;
            if (r_hi != (c >= hc)) off += v2;
        }
    }
    return if (tot > 1.0e-24) @sqrt(off / tot) else 0.0;
}

fn headSlotOffdiagFrac(win: []const f32, lay: ckpt.Layout) f64 {
    const D = lay.D;
    const H = ckpt.H_2D;
    const m_h = lay.mHead();
    const hm = H * m_h;
    const half_m = m_h / 2;
    const half_d = D / 2;
    if (half_m == 0 or half_d == 0) return 0.0;
    var tot: f64 = 0.0;
    var off: f64 = 0.0;
    // Check write address `a` (`2D .. 2D+hm`) and read query `q` (`2D+hm .. 2D+2hm`) across all 4 heads.
    for (0..2) |kind| {
        const base_r = 2 * D + kind * hm;
        for (0..H) |h| {
            for (0..m_h) |mi| {
                const row = win[(base_r + h * m_h + mi) * D ..][0..D];
                const m_hi = (mi >= half_m);
                for (0..D) |c| {
                    const v2 = @as(f64, row[c]) * @as(f64, row[c]);
                    tot += v2;
                    if (m_hi != (c >= half_d)) off += v2;
                }
            }
        }
    }
    return if (tot > 1.0e-24) @sqrt(off / tot) else 0.0;
}

pub fn analyzeSpectrum(model: *const cpu.CpuModel, gpa: std.mem.Allocator) !SpectralReport {
    const lay = model.lay;
    const D = lay.D;
    const L = lay.L;
    const qd = D >> 2;
    const H = ckpt.H_2D;
    const m_h = lay.mHead();

    const lr_mults = try gpa.alloc(f32, L);
    defer gpa.free(lr_mults);
    _ = optim.computeDepthLrDecay(L, lr_mults);

    const layers = try gpa.alloc(LayerSpectrum, L);
    var sr_sum: f64 = 0.0;
    for (0..L) |l| {
        const is1d = lay.is1d(l);
        const win = model.W[lay.offWIn(l) .. lay.offWIn(l) + lay.activeWInRows(l) * D];
        const wout = model.W[lay.offWOut(l) .. lay.offWOut(l) + D * D];
        const bg = model.W[lay.offBG(l) .. lay.offBG(l) + D];
        const sr = optim.stableRank(wout, D, D);
        const sr_ratio = sr / @as(f64, @floatFromInt(D));
        sr_sum += sr_ratio;

        var g_sum: f64 = 0.0;
        var dead_g: usize = 0;
        var tau_or_al: f64 = 0.0;
        var n_g: usize = 0;
        if (is1d) {
            n_g = qd;
            var n_fin: usize = 0;
            for (0..qd) |k| {
                const g = bg[k];
                g_sum += @abs(@as(f64, g));
                if (@abs(g) < 1.0e-3) dead_g += 1;
                const gate = quat.cayley(g, bg[qd + k], bg[2 * qd + k], bg[3 * qd + k]);
                const mn: f64 = gate.mu.norm();
                if (mn > 1.0e-9 and mn < 0.999999) {
                    tau_or_al += -1.0 / @log(mn);
                    n_fin += 1;
                }
            }
            if (n_fin > 0) tau_or_al /= @as(f64, @floatFromInt(n_fin));
        } else {
            n_g = H;
            for (0..H) |h| {
                const g = bg[4 * h];
                g_sum += @abs(@as(f64, g));
                if (@abs(g) < 1.0e-3) dead_g += 1;
                for (0..m_h) |mi| tau_or_al += quat.globalDecay(bg[4 * H + h * m_h + mi]);
            }
            tau_or_al /= @as(f64, @floatFromInt(H * m_h));
        }

        // For 2D W_out, columns are ordered by head `(h * d_h + j)` where `j < d_h/2` is `a` and `j >= d_h/2` is `b`.
        const off_wout = if (is1d) offdiagFrac2x2(wout, D, D) else blk: {
            const half_d = D / 2;
            const d_h = lay.dHead();
            const half_dh = d_h / 2;
            var tot: f64 = 0.0;
            var off: f64 = 0.0;
            for (0..D) |r| {
                const r_hi = (r >= half_d);
                const row = wout[r * D ..][0..D];
                for (0..H) |h| {
                    for (0..d_h) |j| {
                        const v = row[h * d_h + j];
                        const v2 = @as(f64, v) * @as(f64, v);
                        tot += v2;
                        if (r_hi != (j >= half_dh)) off += v2;
                    }
                }
            }
            break :blk if (tot > 1.0e-24) @sqrt(off / tot) else 0.0;
        };

        layers[l] = .{
            .layer = l,
            .is_1d = is1d,
            .depth_lr_mult = lr_mults[l],
            .w_in_fro = froNorm(win),
            .w_out_fro = froNorm(wout),
            .w_out_srank = sr,
            .w_out_srank_ratio = sr_ratio,
            .bias_mean_g = g_sum / @as(f64, @floatFromInt(n_g)),
            .bias_dead_g_frac = @as(f64, @floatFromInt(dead_g)) / @as(f64, @floatFromInt(n_g)),
            .bias_mean_tau_or_alpha = tau_or_al,
            .w_out_offdiag_frac = off_wout,
            .head_slot_offdiag_frac = if (is1d) 0.0 else headSlotOffdiagFrac(win, lay),
        };
    }

    const E = model.W[0 .. 256 * D];
    return .{
        .lay = lay,
        .opt_step = model.opt_step,
        .embed_fro = froNorm(E),
        .embed_srank = optim.stableRank(E, 256, D),
        .mean_wout_srank_ratio = sr_sum / @as(f64, @floatFromInt(L)),
        .layers = layers,
    };
}

pub const LineageLayer = struct {
    layer: usize,
    is_1d: bool,
    is_upper: bool,
    depth_lr_mult: f32,
    w_out_offdiag_frac: f64,
    head_slot_offdiag_frac: f64,
    /// Relative L2 drift of the `a`-half diagonal block vs `parent` (`0` at exact birth).
    diag_a_rel_drift: f64,
    /// Relative L2 drift of the `b`-half diagonal block vs `parent` (`0` at exact birth).
    diag_b_rel_drift: f64,
};

pub const LineageReport = struct {
    parent_lay: ckpt.Layout,
    child_lay: ckpt.Layout,
    lower_mean_offdiag: f64,
    upper_mean_offdiag: f64,
    lower_mean_drift: f64,
    upper_mean_drift: f64,
    /// Functional preservation check on sample text (if provided).
    parent_bpb: f64,
    child_bpb: f64,
    layers: []LineageLayer,

    pub fn deinit(self: *LineageReport, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
    }
};

fn relWOutDrift(parent: *const cpu.CpuModel, child: *const cpu.CpuModel, pl: usize, cl: usize, is_b: bool, scale: f32) f64 {
    const ds = parent.lay.D;
    const db = child.lay.D;
    const p_w = parent.W[parent.lay.offWOut(pl) .. parent.lay.offWOut(pl) + ds * ds];
    const c_w = child.W[child.lay.offWOut(cl) .. child.lay.offWOut(cl) + db * db];
    const r_off: usize = if (is_b) ds else 0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    if (parent.lay.is1d(pl)) {
        const c_off: usize = if (is_b) ds else 0;
        for (0..ds) |r| {
            for (0..ds) |c| {
                const ref: f64 = p_w[r * ds + c] * scale;
                const cur: f64 = c_w[(r_off + r) * db + (c_off + c)];
                diff_sq += (cur - ref) * (cur - ref);
                ref_sq += ref * ref;
            }
        }
    } else {
        const H = ckpt.H_2D;
        const d_hs = parent.lay.dHead();
        const d_hb = child.lay.dHead();
        const j_off: usize = if (is_b) d_hs else 0;
        for (0..ds) |r| {
            for (0..H) |h| {
                for (0..d_hs) |j| {
                    const ref: f64 = p_w[r * ds + h * d_hs + j] * scale;
                    const cur: f64 = c_w[(r_off + r) * db + h * d_hb + j_off + j];
                    diff_sq += (cur - ref) * (cur - ref);
                    ref_sq += ref * ref;
                }
            }
        }
    }
    return if (ref_sq > 1.0e-24) @sqrt(diff_sq / ref_sq) else 0.0;
}

/// Compare parent tier-k model vs 4:1 expanded child tier-(k+1) model (`lo`/`hi` drift, cross-talk, and BPB delta).
pub fn analyzeLineage(
    parent: *const cpu.CpuModel,
    child: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    sample: []const u8,
) !LineageReport {
    if (child.lay.D != 2 * parent.lay.D or child.lay.L != 2 * parent.lay.L or child.lay.M != 2 * parent.lay.M) {
        return error.NotADyadicPair;
    }
    var spec = try analyzeSpectrum(child, gpa);
    defer spec.deinit(gpa);

    const ls = parent.lay.L;
    const inv_sqrt2: f32 = 0.7071067811865475;
    const layers = try gpa.alloc(LineageLayer, child.lay.L);
    var lo_off: f64 = 0.0;
    var hi_off: f64 = 0.0;
    var lo_dr: f64 = 0.0;
    var hi_dr: f64 = 0.0;

    for (0..child.lay.L) |cl| {
        const is_upper = (cl >= ls);
        const pl = if (is_upper) cl - ls else cl;
        const sc: f32 = if (is_upper) inv_sqrt2 else 1.0;
        const da = relWOutDrift(parent, child, pl, cl, false, sc);
        const db = relWOutDrift(parent, child, pl, cl, true, sc);
        layers[cl] = .{
            .layer = cl,
            .is_1d = child.lay.is1d(cl),
            .is_upper = is_upper,
            .depth_lr_mult = spec.layers[cl].depth_lr_mult,
            .w_out_offdiag_frac = spec.layers[cl].w_out_offdiag_frac,
            .head_slot_offdiag_frac = spec.layers[cl].head_slot_offdiag_frac,
            .diag_a_rel_drift = da,
            .diag_b_rel_drift = db,
        };
        if (is_upper) {
            hi_off += spec.layers[cl].w_out_offdiag_frac;
            hi_dr += 0.5 * (da + db);
        } else {
            lo_off += spec.layers[cl].w_out_offdiag_frac;
            lo_dr += 0.5 * (da + db);
        }
    }

    const p_bpb = if (sample.len >= 2) try trace.evalSequenceBpb(parent, gpa, sample, .{}) else 0.0;
    const c_bpb = if (sample.len >= 2) try trace.evalSequenceBpb(child, gpa, sample, .{}) else 0.0;
    const lsf: f64 = @floatFromInt(ls);
    return .{
        .parent_lay = parent.lay,
        .child_lay = child.lay,
        .lower_mean_offdiag = lo_off / lsf,
        .upper_mean_offdiag = hi_off / lsf,
        .lower_mean_drift = lo_dr / lsf,
        .upper_mean_drift = hi_dr / lsf,
        .parent_bpb = p_bpb,
        .child_bpb = c_bpb,
        .layers = layers,
    };
}
