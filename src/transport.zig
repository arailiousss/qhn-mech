//! Exact closed-form 2D Householder Transport Kernel `A_{t,s}^{(h)} in H` (QHN's exact "Attention Map").
//!
//! Because `step2d` is quaternion-linear in `H_t` given `(a_r, q_r, alpha_r, gate_r)`,
//! the exact contribution of source byte `s <= t` to query byte `t` in 2D head `h` satisfies:
//!   `y_raw[t, k] == sum_{s=0..t} A_{t,s}^{(h)} *_H u[s, k]`  for every quaternion column `k`.

const std = @import("std");
const qhn = @import("qhn");
const ckpt = qhn.ckpt;
const quat = qhn.quat;
const cpu = qhn.cpu;
const trace = @import("trace.zig");

pub const TransportResult = struct {
    T: usize,
    layer: usize,
    head: usize,
    m_h: usize,
    /// Exact quaternion transport kernel `A[t * T + s]` (`0` for `s > t`).
    A_quat: []quat.Quat,
    /// Transport magnitudes `|A[t * T + s]|`.
    A_mag: []f32,
    /// Final per-slot state norm `||H_T[m, :]||_2` (`[m_h]`).
    slot_norms: []f32,
    /// Participation-ratio effective rank of final `H_T`.
    eff_rank: f64,
    /// Exact algebraic identity check: `max |y_raw - sum_s A_{t,s} * u_s|`.
    max_recon_err: f32,
    /// Fraction of transport mass at distance `t - s >= 4` (non-local retrieval share).
    nonlocal_mass_frac: f64,
    /// Peak off-diagonal (`s < t`) normalized retrieval strength across the prompt.
    peak_offdiag_ratio: f64,
    peak_t: usize,
    peak_s: usize,

    pub fn deinit(self: *TransportResult, gpa: std.mem.Allocator) void {
        gpa.free(self.A_quat);
        gpa.free(self.A_mag);
        gpa.free(self.slot_norms);
    }
};

fn qScale(q: quat.Quat, s: f32) quat.Quat {
    return .{ .r = q.r * s, .x = q.x * s, .y = q.y * s, .z = q.z * s };
}

fn qAdd(a: quat.Quat, b: quat.Quat) quat.Quat {
    return .{ .r = a.r + b.r, .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
}

fn qSub(a: quat.Quat, b: quat.Quat) quat.Quat {
    return .{ .r = a.r - b.r, .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
}

/// Compute exact closed-form 2D Householder transport kernel for `(layer, head)` over `prompt`.
pub fn computeTransport2d(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    prompt: []const u8,
    layer: usize,
    head: usize,
    iv: trace.Intervention,
) !TransportResult {
    if (layer >= model.lay.L or model.lay.is1d(layer)) return error.NotA2dLayer;
    if (head >= ckpt.H_2D) return error.InvalidHead;
    if (prompt.len == 0) return error.EmptyPrompt;

    const T = prompt.len;
    const m_h = model.lay.mHead();
    const d_h = model.lay.dHead();
    const qd_h = d_h >> 2;

    // Allocate step buffers to capture exact 2D head inputs & outputs during forward pass.
    const steps = try gpa.alloc(trace.Head2dStep, T);
    defer gpa.free(steps);
    const a_pool = try gpa.alloc(f32, T * m_h);
    defer gpa.free(a_pool);
    const q_pool = try gpa.alloc(f32, T * m_h);
    defer gpa.free(q_pool);
    const al_pool = try gpa.alloc(f32, T * m_h);
    defer gpa.free(al_pool);
    const u_pool = try gpa.alloc(f32, T * d_h);
    defer gpa.free(u_pool);
    const y_pool = try gpa.alloc(f32, T * d_h);
    defer gpa.free(y_pool);
    for (0..T) |t| {
        steps[t] = .{
            .a = a_pool[t * m_h ..][0..m_h],
            .q = q_pool[t * m_h ..][0..m_h],
            .alpha = al_pool[t * m_h ..][0..m_h],
            .u = u_pool[t * d_h ..][0..d_h],
            .y_raw = y_pool[t * d_h ..][0..d_h],
            .gate = undefined,
        };
    }

    var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);
    @memset(st, 0.0);

    var rec = trace.Recorder{
        .target_2d_layer = layer,
        .target_2d_head = head,
        .head_steps = steps,
    };
    var logits: [256]f32 = undefined;
    for (prompt, 0..) |b, t| {
        trace.stepByteHooked(model, &s, st, b, t, iv, &rec, &logits);
    }

    // Exact transport propagation: `S[m * T + src]` holds quaternion multiplier from `u[src]` into slot `m`.
    const S = try gpa.alloc(quat.Quat, m_h * T);
    defer gpa.free(S);
    @memset(S, .{ .r = 0, .x = 0, .y = 0, .z = 0 });
    const kv = try gpa.alloc(quat.Quat, T);
    defer gpa.free(kv);

    const A_quat = try gpa.alloc(quat.Quat, T * T);
    errdefer gpa.free(A_quat);
    @memset(A_quat, .{ .r = 0, .x = 0, .y = 0, .z = 0 });
    const A_mag = try gpa.alloc(f32, T * T);
    errdefer gpa.free(A_mag);
    @memset(A_mag, 0.0);

    var max_err: f32 = 0.0;
    var total_mass: f64 = 0.0;
    var nonlocal_mass: f64 = 0.0;
    var peak_off: f64 = 0.0;
    var peak_t: usize = 0;
    var peak_s: usize = 0;

    for (0..T) |t| {
        const hs = steps[t];
        for (0..t) |src| {
            var acc = quat.Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
            for (0..m_h) |mi| {
                acc = qAdd(acc, qScale(S[mi * T + src], hs.a[mi] * hs.alpha[mi]));
            }
            kv[src] = acc;
        }
        for (0..t) |src| {
            const bkv = quat.Quat.mul(hs.gate.beta, kv[src]);
            for (0..m_h) |mi| {
                S[mi * T + src] = qSub(qScale(S[mi * T + src], hs.alpha[mi]), qScale(bkv, hs.a[mi]));
            }
        }
        for (0..m_h) |mi| {
            S[mi * T + t] = qScale(hs.gate.gamma, hs.a[mi]);
        }

        var row_sum: f64 = 0.0;
        for (0..t + 1) |src| {
            var a_ts = quat.Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
            for (0..m_h) |mi| {
                a_ts = qAdd(a_ts, qScale(S[mi * T + src], hs.q[mi]));
            }
            const mag = a_ts.norm();
            A_quat[t * T + src] = a_ts;
            A_mag[t * T + src] = mag;
            row_sum += mag;
            total_mass += mag;
            if (t >= src + 4) nonlocal_mass += mag;
        }
        if (row_sum > 1.0e-9 and t > 0) {
            for (0..t) |src| {
                const ratio = @as(f64, A_mag[t * T + src]) / row_sum;
                if (ratio > peak_off) {
                    peak_off = ratio;
                    peak_t = t;
                    peak_s = src;
                }
            }
        }

        // Verify exact algebraic reconstruction: `sum_{src<=t} A_{t,src} * u[src, k] == y_raw[t, k]`.
        for (0..qd_h) |k| {
            var recon = quat.Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
            for (0..t + 1) |src| {
                const u_src = steps[src].u;
                const uq = quat.Quat{ .r = u_src[4 * k], .x = u_src[4 * k + 1], .y = u_src[4 * k + 2], .z = u_src[4 * k + 3] };
                recon = qAdd(recon, quat.Quat.mul(A_quat[t * T + src], uq));
            }
            const yr = hs.y_raw;
            max_err = @max(max_err, @abs(recon.r - yr[4 * k]));
            max_err = @max(max_err, @abs(recon.x - yr[4 * k + 1]));
            max_err = @max(max_err, @abs(recon.y - yr[4 * k + 2]));
            max_err = @max(max_err, @abs(recon.z - yr[4 * k + 3]));
        }
    }

    const H_final = st[model.lay.offState(layer) + head * m_h * d_h ..][0 .. m_h * d_h];
    const slot_norms = try gpa.alloc(f32, m_h);
    for (0..m_h) |mi| {
        var sq: f64 = 0.0;
        for (H_final[mi * d_h ..][0..d_h]) |v| sq += @as(f64, v) * @as(f64, v);
        slot_norms[mi] = @floatCast(@sqrt(sq));
    }

    return .{
        .T = T,
        .layer = layer,
        .head = head,
        .m_h = m_h,
        .A_quat = A_quat,
        .A_mag = A_mag,
        .slot_norms = slot_norms,
        .eff_rank = trace.matrixEffRank(H_final, m_h, d_h),
        .max_recon_err = max_err,
        .nonlocal_mass_frac = if (total_mass > 1.0e-12) nonlocal_mass / total_mass else 0.0,
        .peak_offdiag_ratio = peak_off,
        .peak_t = peak_t,
        .peak_s = peak_s,
    };
}
