//! Deterministic multi-seed mechanistic stress suites (zero external data required):
//!   1. `MQAR-Capacity`: sweeps associative load `N / m_h` to measure retrieval capacity & interference.
//!   2. `MQAR-Update`: mutable key-value overwrite ("Alice changes jobs") testing Householder erasure vs stale intrusion.
//!   3. `Dyck-4`: nested bracket closure paired with `w = 0` commutative ablation.
//!   4. `Induction`: long-range copy (`AB ... A -> B`) paired with `w = 0` ablation.
//!   5. `S5-Eval`: multi-generator symmetric group composition paired with `w = 0` ablation.
//!   6. `Saturation-64K`: zero-reset 64 KiB stream tracking `||h||_rms`, `||H||_rms`, `g^2` dead fraction, and 2D slot rank.

const std = @import("std");
const qhn = @import("qhn");
const cpu = qhn.cpu;
const trace = @import("trace.zig");

pub const CapacityPoint = struct {
    n_pairs: usize,
    load_ratio: f64, // N / m_h
    acc: f64,
    acc_w0: f64,
    mean_margin: f64, // logit[true_val] - mean(logit[other_vals])
};

pub const UpdateResult = struct {
    n_episodes: usize,
    acc_latest: f64,
    acc_latest_w0: f64,
    stale_intrusion_rate: f64, // argmax over value vocab picks overwritten stale v1
    mean_update_margin: f64, // logit[v_new] - logit[v_old]
    mean_update_margin_w0: f64,
};

pub const PairedTaskResult = struct {
    n_queries: usize,
    acc: f64,
    acc_w0: f64,
    bpb: f64,
    bpb_w0: f64,
};

pub const SaturationResult = struct {
    stream_bytes: usize,
    all_finite: bool,
    max_bpb: f64,
    mean_1d_rms: f64,
    mean_2d_rms: f64,
    mean_dead_g_frac: f64,
    mean_2d_eff_rank: f64,
};

pub const SuiteReport = struct {
    capacity: [5]CapacityPoint,
    update: UpdateResult,
    dyck4: PairedTaskResult,
    induction: PairedTaskResult,
    s5_multi: PairedTaskResult,
    saturation: SaturationResult,
};

const KEYS = "ABCDEFGHIJKLMNOPQRSTUVWX";
const VALS = "0123456789abcdefghij";

fn evalCandidates(logits: *const [256]f32, cands: []const u8, true_b: u8) struct { hit: bool, best_b: u8, margin: f64 } {
    var best_b: u8 = cands[0];
    var best_l: f32 = logits[best_b];
    var other_sum: f64 = 0.0;
    var other_n: usize = 0;
    for (cands) |cb| {
        const lv = logits[cb];
        if (lv > best_l) {
            best_l = lv;
            best_b = cb;
        }
        if (cb != true_b) {
            other_sum += lv;
            other_n += 1;
        }
    }
    const mean_other = if (other_n > 0) other_sum / @as(f64, @floatFromInt(other_n)) else 0.0;
    return .{ .hit = (best_b == true_b), .best_b = best_b, .margin = @as(f64, logits[true_b]) - mean_other };
}

fn runMqarCapacityPoint(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    n_pairs: usize,
    n_episodes: usize,
    seed: u64,
) CapacityPoint {
    const m_h = model.lay.mHead();
    const np = @min(n_pairs, KEYS.len);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var buf: [512]u8 = undefined;
    var hits: usize = 0;
    var hits_w0: usize = 0;
    var total_q: usize = 0;
    var margin_sum: f64 = 0.0;
    var logits: [256]f32 = undefined;

    for (0..n_episodes) |_| {
        var vals: [KEYS.len]u8 = undefined;
        var pos: usize = 0;
        for (0..np) |i| {
            vals[i] = VALS[rng.intRangeLessThan(usize, 0, VALS.len)];
            buf[pos] = KEYS[i];
            buf[pos + 1] = '=';
            buf[pos + 2] = vals[i];
            buf[pos + 3] = ';';
            pos += 4;
        }
        // Distractor filler (`32` bytes).
        for (0..32) |_| {
            buf[pos] = '.';
            pos += 1;
        }
        const q_idx = rng.intRangeLessThan(usize, 0, np);
        buf[pos] = KEYS[q_idx];
        buf[pos + 1] = '=';
        pos += 2;

        // Run normal & `w = 0` ablated.
        for (0..2) |pass| {
            @memset(st, 0.0);
            const iv: trace.Intervention = if (pass == 1) .{ .ablate_omega = true } else .{};
            for (0..pos) |t| trace.stepByteHooked(model, s, st, buf[t], t, iv, null, &logits);
            const ev = evalCandidates(&logits, VALS[0..], vals[q_idx]);
            if (pass == 0) {
                if (ev.hit) hits += 1;
                margin_sum += ev.margin;
            } else if (ev.hit) {
                hits_w0 += 1;
            }
        }
        total_q += 1;
    }
    const tf: f64 = @floatFromInt(@max(@as(usize, 1), total_q));
    return .{
        .n_pairs = np,
        .load_ratio = @as(f64, @floatFromInt(np)) / @as(f64, @floatFromInt(m_h)),
        .acc = @as(f64, @floatFromInt(hits)) / tf,
        .acc_w0 = @as(f64, @floatFromInt(hits_w0)) / tf,
        .mean_margin = margin_sum / tf,
    };
}

fn runMqarUpdate(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    n_episodes: usize,
    seed: u64,
) UpdateResult {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var buf: [256]u8 = undefined;
    var logits: [256]f32 = undefined;
    var hits: usize = 0;
    var hits_w0: usize = 0;
    var stale_hits: usize = 0;
    var margin_sum: f64 = 0.0;
    var margin_w0_sum: f64 = 0.0;

    const k_pairs: usize = 6;
    for (0..n_episodes) |_| {
        var v_old: [k_pairs]u8 = undefined;
        var v_new: [k_pairs]u8 = undefined;
        var pos: usize = 0;
        for (0..k_pairs) |i| {
            v_old[i] = VALS[rng.intRangeLessThan(usize, 0, VALS.len)];
            var vn = VALS[rng.intRangeLessThan(usize, 0, VALS.len)];
            if (vn == v_old[i]) vn = VALS[(i + 1) % VALS.len];
            v_new[i] = vn;
            buf[pos] = KEYS[i];
            buf[pos + 1] = ':';
            buf[pos + 2] = v_old[i];
            buf[pos + 3] = ' ';
            pos += 4;
        }
        // Overwrite target key `tgt` after intermediate filler.
        for (0..16) |_| {
            buf[pos] = '-';
            pos += 1;
        }
        const tgt = rng.intRangeLessThan(usize, 0, k_pairs);
        buf[pos] = KEYS[tgt];
        buf[pos + 1] = ':';
        buf[pos + 2] = v_new[tgt];
        buf[pos + 3] = ' ';
        pos += 4;
        for (0..24) |_| {
            buf[pos] = '-';
            pos += 1;
        }
        buf[pos] = KEYS[tgt];
        buf[pos + 1] = ':';
        pos += 2;

        for (0..2) |pass| {
            @memset(st, 0.0);
            const iv: trace.Intervention = if (pass == 1) .{ .ablate_omega = true } else .{};
            for (0..pos) |t| trace.stepByteHooked(model, s, st, buf[t], t, iv, null, &logits);
            const ev = evalCandidates(&logits, VALS[0..], v_new[tgt]);
            const m = @as(f64, logits[v_new[tgt]]) - @as(f64, logits[v_old[tgt]]);
            if (pass == 0) {
                if (ev.hit) hits += 1;
                if (ev.best_b == v_old[tgt]) stale_hits += 1;
                margin_sum += m;
            } else {
                if (ev.hit) hits_w0 += 1;
                margin_w0_sum += m;
            }
        }
    }
    const nf: f64 = @floatFromInt(@max(@as(usize, 1), n_episodes));
    return .{
        .n_episodes = n_episodes,
        .acc_latest = @as(f64, @floatFromInt(hits)) / nf,
        .acc_latest_w0 = @as(f64, @floatFromInt(hits_w0)) / nf,
        .stale_intrusion_rate = @as(f64, @floatFromInt(stale_hits)) / nf,
        .mean_update_margin = margin_sum / nf,
        .mean_update_margin_w0 = margin_w0_sum / nf,
    };
}

fn runDyck4(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    n_episodes: usize,
    seed: u64,
) PairedTaskResult {
    const opens = "([{<";
    const closes = ")]}>";
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var stack: [16]u8 = undefined;
    var seq: [64]u8 = undefined;
    var logits: [256]f32 = undefined;
    var n_q: usize = 0;
    var hit: usize = 0;
    var hit_w0: usize = 0;
    var bpb: f64 = 0.0;
    var bpb_w0: f64 = 0.0;

    for (0..n_episodes) |_| {
        const depth = rng.intRangeAtMost(usize, 2, 8);
        var len: usize = 0;
        var sp: usize = 0;
        for (0..depth) |_| {
            const k = rng.intRangeLessThan(usize, 0, 4);
            seq[len] = opens[k];
            len += 1;
            stack[sp] = closes[k];
            sp += 1;
            if (rng.boolean()) {
                seq[len] = 'x';
                len += 1;
            }
        }
        // Close all open brackets in LIFO order and score each closing delimiter.
        const close_start = len;
        while (sp > 0) {
            sp -= 1;
            seq[len] = stack[sp];
            len += 1;
        }
        for (0..2) |pass| {
            @memset(st, 0.0);
            const iv: trace.Intervention = if (pass == 1) .{ .ablate_omega = true } else .{};
            for (0..len - 1) |t| {
                trace.stepByteHooked(model, s, st, seq[t], t, iv, null, &logits);
                if (t + 1 >= close_start) {
                    const tgt = seq[t + 1];
                    const ev = evalCandidates(&logits, closes[0..], tgt);
                    const ce = trace.crossEntropyBits(&logits, tgt);
                    if (pass == 0) {
                        if (ev.hit) hit += 1;
                        bpb += ce;
                        n_q += 1;
                    } else {
                        if (ev.hit) hit_w0 += 1;
                        bpb_w0 += ce;
                    }
                }
            }
        }
    }
    const qf: f64 = @floatFromInt(@max(@as(usize, 1), n_q));
    return .{
        .n_queries = n_q,
        .acc = @as(f64, @floatFromInt(hit)) / qf,
        .acc_w0 = @as(f64, @floatFromInt(hit_w0)) / qf,
        .bpb = bpb / qf,
        .bpb_w0 = bpb_w0 / qf,
    };
}

fn runInduction(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    n_episodes: usize,
    seed: u64,
) PairedTaskResult {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const alpha = "abcdefghijklmnopqrstuvwxyz";
    var seq: [96]u8 = undefined;
    var logits: [256]f32 = undefined;
    var n_q: usize = 0;
    var hit: usize = 0;
    var hit_w0: usize = 0;
    var bpb: f64 = 0.0;
    var bpb_w0: f64 = 0.0;

    for (0..n_episodes) |_| {
        // Generate a random 16-byte motif and repeat it after a 16-byte spacer; score copied suffix.
        for (0..16) |i| seq[i] = alpha[rng.intRangeLessThan(usize, 0, alpha.len)];
        for (16..32) |i| seq[i] = ' ';
        for (0..16) |i| seq[32 + i] = seq[i];
        const len: usize = 48;

        for (0..2) |pass| {
            @memset(st, 0.0);
            const iv: trace.Intervention = if (pass == 1) .{ .ablate_omega = true } else .{};
            for (0..len - 1) |t| {
                trace.stepByteHooked(model, s, st, seq[t], t, iv, null, &logits);
                if (t >= 34) {
                    const tgt = seq[t + 1];
                    const ev = evalCandidates(&logits, alpha[0..], tgt);
                    const ce = trace.crossEntropyBits(&logits, tgt);
                    if (pass == 0) {
                        if (ev.hit) hit += 1;
                        bpb += ce;
                        n_q += 1;
                    } else {
                        if (ev.hit) hit_w0 += 1;
                        bpb_w0 += ce;
                    }
                }
            }
        }
    }
    const qf: f64 = @floatFromInt(@max(@as(usize, 1), n_q));
    return .{
        .n_queries = n_q,
        .acc = @as(f64, @floatFromInt(hit)) / qf,
        .acc_w0 = @as(f64, @floatFromInt(hit_w0)) / qf,
        .bpb = bpb / qf,
        .bpb_w0 = bpb_w0 / qf,
    };
}

fn lehmerRank5(p: [5]u8) u8 {
    const fact = [5]u8{ 24, 6, 2, 1, 1 };
    var rank: u8 = 0;
    for (0..5) |i| {
        var smaller: u8 = 0;
        for (i + 1..5) |j| if (p[j] < p[i]) {
            smaller += 1;
        };
        rank += smaller * fact[i];
    }
    return rank;
}

/// Multi-generator S_5 composition evaluation (all 4 adjacent transpositions + 5-cycle) paired with `w = 0`.
fn runS5Multi(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    n_episodes: usize,
    seed: u64,
) PairedTaskResult {
    // 5 generators: 0..3 = adjacent swaps (0,1),(1,2),(2,3),(3,4); 4 = 5-cycle (0,1,2,3,4).
    const gens = [5][5]u8{
        .{ 1, 0, 2, 3, 4 },
        .{ 0, 2, 1, 3, 4 },
        .{ 0, 1, 3, 2, 4 },
        .{ 0, 1, 2, 4, 3 },
        .{ 1, 2, 3, 4, 0 },
    };
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var cands: [120]u8 = undefined;
    for (0..120) |i| cands[i] = @intCast(i);

    var seq: [32]u8 = undefined;
    var logits: [256]f32 = undefined;
    var n_q: usize = 0;
    var hit: usize = 0;
    var hit_w0: usize = 0;
    var bpb: f64 = 0.0;
    var bpb_w0: f64 = 0.0;

    for (0..n_episodes) |_| {
        var perm = [5]u8{ 0, 1, 2, 3, 4 };
        for (0..32) |t| {
            const g = rng.intRangeLessThan(usize, 0, 5);
            seq[t] = @intCast(128 + g);
            var next: [5]u8 = undefined;
            for (0..5) |i| next[i] = perm[gens[g][i]];
            perm = next;
        }
        const target_rank = lehmerRank5(perm);
        for (0..2) |pass| {
            @memset(st, 0.0);
            const iv: trace.Intervention = if (pass == 1) .{ .ablate_omega = true } else .{};
            for (0..32) |t| trace.stepByteHooked(model, s, st, seq[t], t, iv, null, &logits);
            const ev = evalCandidates(&logits, &cands, target_rank);
            const ce = trace.crossEntropyBits(&logits, target_rank);
            if (pass == 0) {
                if (ev.hit) hit += 1;
                bpb += ce;
                n_q += 1;
            } else {
                if (ev.hit) hit_w0 += 1;
                bpb_w0 += ce;
            }
        }
    }
    const qf: f64 = @floatFromInt(@max(@as(usize, 1), n_q));
    return .{
        .n_queries = n_q,
        .acc = @as(f64, @floatFromInt(hit)) / qf,
        .acc_w0 = @as(f64, @floatFromInt(hit_w0)) / qf,
        .bpb = bpb / qf,
        .bpb_w0 = bpb_w0 / qf,
    };
}

fn runSaturation(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    s: *cpu.Scratch,
    st: []f32,
    stream_bytes: usize,
    seed: u64,
) !SaturationResult {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const dyn = try gpa.alloc(trace.LayerDynStats, model.lay.L);
    defer gpa.free(dyn);
    @memset(dyn, trace.LayerDynStats{});
    @memset(st, 0.0);

    var rec = trace.Recorder{ .dyn = dyn };
    var logits: [256]f32 = undefined;
    var max_bpb: f64 = 0.0;
    var all_finite = true;
    var prev_b: u8 = rng.int(u8);
    for (0..stream_bytes) |t| {
        const next_b: u8 = rng.int(u8);
        trace.stepByteHooked(model, s, st, prev_b, t, .{}, &rec, &logits);
        const ce = trace.crossEntropyBits(&logits, next_b);
        if (!std.math.isFinite(ce)) all_finite = false else if (ce > max_bpb) max_bpb = ce;
        prev_b = next_b;
    }
    for (st) |v| if (!std.math.isFinite(v)) {
        all_finite = false;
    };
    trace.finalizeDynamics(model, st, dyn);

    var r1: f64 = 0.0;
    var n1: usize = 0;
    var r2: f64 = 0.0;
    var n2: usize = 0;
    var er2: f64 = 0.0;
    var dg: f64 = 0.0;
    for (dyn) |d| {
        dg += d.deadGFrac();
        if (d.is_1d) {
            r1 += d.final_h_rms;
            n1 += 1;
        } else {
            r2 += d.final_h_rms;
            er2 += d.final_slot_eff_rank;
            n2 += 1;
        }
    }
    return .{
        .stream_bytes = stream_bytes,
        .all_finite = all_finite,
        .max_bpb = max_bpb,
        .mean_1d_rms = if (n1 > 0) r1 / @as(f64, @floatFromInt(n1)) else 0.0,
        .mean_2d_rms = if (n2 > 0) r2 / @as(f64, @floatFromInt(n2)) else 0.0,
        .mean_dead_g_frac = dg / @as(f64, @floatFromInt(dyn.len)),
        .mean_2d_eff_rank = if (n2 > 0) er2 / @as(f64, @floatFromInt(n2)) else 0.0,
    };
}

/// Run the full deterministic mechanistic suite (`episodes` controls per-task episode count, `sat_bytes` controls stream test).
pub fn runAllSuites(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    episodes: usize,
    sat_bytes: usize,
    seed: u64,
) !SuiteReport {
    var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);

    const m_h = model.lay.mHead();
    const mults = [5]f64{ 0.25, 0.5, 0.75, 1.0, 1.5 };
    var cap: [5]CapacityPoint = undefined;
    for (mults, 0..) |m, i| {
        const np: usize = @max(@as(usize, 2), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(m_h)) * m))));
        cap[i] = runMqarCapacityPoint(model, &s, st, np, episodes, seed +% @as(u64, i) * 101);
    }

    return .{
        .capacity = cap,
        .update = runMqarUpdate(model, &s, st, episodes, seed +% 503),
        .dyck4 = runDyck4(model, &s, st, episodes, seed +% 709),
        .induction = runInduction(model, &s, st, episodes, seed +% 911),
        .s5_multi = runS5Multi(model, &s, st, episodes, seed +% 1103),
        .saturation = try runSaturation(model, gpa, &s, st, sat_bytes, seed +% 1307),
    };
}
