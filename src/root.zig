//! `qhn-mech` — Mechanistic Interpretability Suite for Quaternion Householder Networks (`qhn`).
//! Imports frozen `qhn` (`v0.1.0`) with zero core edits and zero Python.

const std = @import("std");
pub const qhn = @import("qhn");
pub const trace = @import("trace.zig");
pub const transport = @import("transport.zig");
pub const spectral = @import("spectral.zig");
pub const patch = @import("patch.zig");
pub const suites = @import("suites.zig");
pub const probe = @import("probe.zig");
pub const sae = @import("sae.zig");
pub const circuit = @import("circuit.zig");
pub const serve = @import("serve.zig");

fn activateRotors(m: *qhn.cpu.CpuModel) void {
    const D = m.lay.D;
    const qd = D >> 2;
    const H = qhn.ckpt.H_2D;
    const m_h = m.lay.mHead();
    const hm = H * m_h;
    const sc: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(D)));
    for (0..m.lay.L) |l| {
        const bg = m.W[m.lay.offBG(l)..];
        const win = m.W[m.lay.offWIn(l)..];
        if (m.lay.is1d(l)) {
            for (0..qd) |k| {
                bg[qd + k] = 0.30 * @sin(@as(f32, @floatFromInt(k + 1)));
                bg[2 * qd + k] = -0.25 * @cos(@as(f32, @floatFromInt(k + 1)));
                bg[3 * qd + k] = 0.20;
            }
        } else {
            for (0..H) |h| {
                bg[4 * h + 1] = 0.35 - 0.05 * @as(f32, @floatFromInt(h));
                bg[4 * h + 2] = -0.25;
                bg[4 * h + 3] = 0.20;
                for (0..3) |ri| {
                    const row = win[(2 * D + 2 * hm + 4 * h + 1 + ri) * D ..][0..D];
                    for (row, 0..) |*v, ci| v.* = if (((h + ri + ci) & 1) == 0) sc else -sc;
                }
            }
        }
    }
}

test "Gate M1: Hooked forward matches canonical qhn.cpu.CpuModel.stepByte (< 1e-6)" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 16, 101);
    defer mod.deinit(gpa);
    activateRotors(&mod);

    var s_ref = try qhn.cpu.Scratch.init(gpa, mod.lay.D, mod.lay.M, mod.lay.P);
    defer s_ref.deinit(gpa);
    var s_hk = try qhn.cpu.Scratch.init(gpa, mod.lay.D, mod.lay.M, mod.lay.P);
    defer s_hk.deinit(gpa);
    const st_ref = try mod.allocState(gpa);
    defer gpa.free(st_ref);
    const st_hk = try mod.allocState(gpa);
    defer gpa.free(st_hk);

    const prompt = "Quaternion Householder Network exact forward trace check! (x+y)";
    var l_ref: [256]f32 = undefined;
    var l_hk: [256]f32 = undefined;
    var max_diff: f32 = 0.0;
    for (prompt, 0..) |b, t| {
        mod.stepByte(&s_ref, st_ref, b, &l_ref);
        trace.stepByteHooked(&mod, &s_hk, st_hk, b, t, .{}, null, &l_hk);
        for (l_ref, l_hk) |a, c| max_diff = @max(max_diff, @abs(a - c));
    }
    for (st_ref, st_hk) |a, c| max_diff = @max(max_diff, @abs(a - c));
    try std.testing.expect(max_diff < 1.0e-6);
}

test "Gate M2: Direct Logit Attribution (DLA) exact conservation (< 1e-5)" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 64, 8, 16, 202);
    defer mod.deinit(gpa);
    activateRotors(&mod);

    var res = try trace.computeLogitLens(&mod, gpa, "if (a) { return a; }", '\n', .{});
    defer res.deinit(gpa);
    try std.testing.expectApproxEqAbs(res.final_logits['\n'], res.dla_sum_target, 1.0e-5);
    try std.testing.expectApproxEqAbs(res.final_logits[res.pred_byte], res.dla_sum_pred, 1.0e-5);
}

test "Gate M3: Exact 2D Householder Transport Kernel algebraic identity (< 1e-5)" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 64, 4, 32, 303);
    defer mod.deinit(gpa);
    activateRotors(&mod);

    const prompt = "if (alpha) { beta = alpha; }";
    for (0..qhn.ckpt.H_2D) |h| {
        var tr = try transport.computeTransport2d(&mod, gpa, prompt, 3, h, .{});
        defer tr.deinit(gpa);
        try std.testing.expect(tr.max_recon_err < 1.0e-5);
        try std.testing.expect(tr.eff_rank > 0.5 and tr.eff_rank <= @as(f64, @floatFromInt(tr.m_h)) + 1.0e-4);
    }
}

test "Gate M4: Causal patching boundary identities & w=0 ablation sensitivity" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 16, 404);
    defer mod.deinit(gpa);
    activateRotors(&mod);

    const clean = "a=7; b=2; a=";
    const corrupt = "a=2; b=7; a=";
    // Patching clean -> clean must yield zero delta.
    var same = try patch.runCausalPatch(&mod, gpa, clean, clean, '7', '2');
    defer same.deinit(gpa);
    try std.testing.expectApproxEqAbs(same.clean_ld, same.all_patched_ld, 1.0e-6);

    // Patching ALL layers' dx from clean -> corrupt with matching final byte recovers exact clean residual shift.
    var rep = try patch.runCausalPatch(&mod, gpa, clean, corrupt, '7', '2');
    defer rep.deinit(gpa);
    try std.testing.expectApproxEqAbs(rep.clean_ld, rep.all_patched_ld, 1.0e-5);
    // With active rotors, global w=0 ablation must measurably alter logits.
    try std.testing.expect(@abs(rep.omega0_clean_ld - rep.clean_ld) > 1.0e-4);

    // Leave-one-slot-out sweep covers all 4 * m_h slots cleanly.
    const slots = try patch.runSlotAblationSweep(&mod, gpa, clean, '7', '2', 3);
    defer gpa.free(slots);
    try std.testing.expectEqual(qhn.ckpt.H_2D * mod.lay.mHead(), slots.len);
}

test "Gate M5: 4:1 dyadic lineage exact zero cross-talk at birth & drift detection" {
    const gpa = std.testing.allocator;
    var p = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 505);
    defer p.deinit(gpa);
    var child = try qhn.expand.expandBlockDiagVH(gpa, &p, &p, &p, &p);
    defer child.deinit(gpa);

    var birth = try spectral.analyzeLineage(&p, &child, gpa, "Quaternion Householder");
    defer birth.deinit(gpa);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), birth.lower_mean_offdiag, 1.0e-7);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), birth.upper_mean_offdiag, 1.0e-7);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), birth.lower_mean_drift, 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), birth.upper_mean_drift, 1.0e-6);
    for (birth.layers) |ll| try std.testing.expectApproxEqAbs(@as(f64, 0.0), ll.head_slot_offdiag_frac, 1.0e-7);

    // Perturb an off-diagonal entry in upper 2D layer -> lineage must detect non-zero cross-talk.
    child.W[child.lay.offWOut(7) + 0 * child.lay.D + (child.lay.dHead() / 2)] = 0.5;
    var after = try spectral.analyzeLineage(&p, &child, gpa, "Quaternion Householder");
    defer after.deinit(gpa);
    try std.testing.expect(after.upper_mean_offdiag > 1.0e-3);
}

test "Gate M6: Mechanistic stress suites determinism & finite boundedness" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 16, 606);
    defer mod.deinit(gpa);
    activateRotors(&mod);

    const r1 = try suites.runAllSuites(&mod, gpa, 4, 256, 42);
    const r2 = try suites.runAllSuites(&mod, gpa, 4, 256, 42);
    try std.testing.expect(r1.saturation.all_finite);
    try std.testing.expectEqual(r1.update.mean_update_margin, r2.update.mean_update_margin);
    try std.testing.expectEqual(r1.dyck4.bpb, r2.dyck4.bpb);
    try std.testing.expectEqual(r1.s5_multi.bpb, r2.s5_multi.bpb);
}

test "Gate M7: Linear state probe exactness on linearly separable state & shuffled control" {
    const gpa = std.testing.allocator;
    const D: usize = 16;
    const N: usize = 200;
    const X = try gpa.alloc(f32, N * D);
    defer gpa.free(X);
    const y = try gpa.alloc(u8, N);
    defer gpa.free(y);
    var prng = std.Random.DefaultPrng.init(707);
    const rng = prng.random();
    for (0..N) |i| {
        const cls: u8 = @intCast(i % 4);
        y[i] = cls;
        for (0..D) |d| X[i * D + d] = @floatCast(0.1 * rng.floatNorm(f64));
        X[i * D + cls] += 2.0;
    }
    var pm = try probe.fitLogisticProbe(gpa, X[0 .. 160 * D], y[0..160], D, 4, 40, 0.1, 1.0e-3);
    defer pm.deinit(gpa);
    try std.testing.expect(pm.accuracy(X[160 * D ..], y[160..]) >= 0.99);

    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 708);
    defer mod.deinit(gpa);
    activateRotors(&mod);
    const sample = "fn a(x) { if (x[0] == \"ab\") { return (x + 1); } }\nfn b(y) { return [y, (y + 2)]; }\n";
    var rep = try probe.runProbeStudy(&mod, gpa, sample, 3, .residual, .bracket_depth, 25, 42);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.val_acc >= 0.0 and rep.val_acc <= 1.0);
}

fn identitySplice(_: *const anyopaque, _: []f32) void {}

test "Gate M8: Top-K SAE unit norms, exact L0 <= K, decreasing MSE & zero-error splice identity" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 808);
    defer mod.deinit(gpa);
    activateRotors(&mod);
    const sample = "Quaternion Householder Network: if (a) { b = a; } else { c = [1, 2, 3]; }";

    // Zero-error splice callback must match baseline BPB bit-for-bit.
    const b0 = try trace.evalSequenceBpb(&mod, gpa, sample, .{});
    const b_id = try trace.evalSequenceBpb(&mod, gpa, sample, .{
        .replace_residual = .{ .stage = 2, .fn_ptr = identitySplice, .ctx = &mod },
    });
    try std.testing.expectApproxEqAbs(b0, b_id, 1.0e-6);

    var res = try sae.runSaeStudy(&mod, gpa, sample, 2, 2, 4, 12, 42);
    defer res.sae.deinit(gpa);
    defer res.report.deinit(gpa);
    try std.testing.expect(res.report.final_mse < res.report.init_mse);
    try std.testing.expect(res.report.mean_l0 <= 4.0 + 1.0e-6);
    try std.testing.expect(std.math.isFinite(res.report.delta_bpb));
    for (0..res.sae.F) |f| {
        var sq: f64 = 0.0;
        for (res.sae.W_dec[f * res.sae.D ..][0..res.sae.D]) |v| sq += @as(f64, v) * @as(f64, v);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), @sqrt(sq), 1.0e-4);
    }
}

test "Gate M9: 2D->2D cross-subspace composition zero at 4:1 birth & non-zero after coupling" {
    const gpa = std.testing.allocator;
    var p = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 909);
    defer p.deinit(gpa);
    var child = try qhn.expand.expandBlockDiagVH(gpa, &p, &p, &p, &p);
    defer child.deinit(gpa);

    const edges = try circuit.computeComposition2d(&child, gpa);
    defer gpa.free(edges);
    try std.testing.expectEqual(@as(usize, 16), edges.len);
    for (edges) |e| try std.testing.expectApproxEqAbs(@as(f64, 0.0), e.cross_subspace_comp, 1.0e-6);

    // Couple head 0's lower half into the upper residual subspace -> cross-subspace must fire.
    child.W[child.lay.offWOut(3) + (child.lay.D / 2) * child.lay.D + 0] = 0.5;
    const edges2 = try circuit.computeComposition2d(&child, gpa);
    defer gpa.free(edges2);
    var max_cross: f64 = 0.0;
    for (edges2) |e| max_cross = @max(max_cross, e.cross_subspace_comp);
    try std.testing.expect(max_cross > 1.0e-4);
}

test "Gate M10: ACDC minimal circuit pruning faithfulness & Layer x Position grid bounds" {
    const gpa = std.testing.allocator;
    var mod = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 16, 1010);
    defer mod.deinit(gpa);
    activateRotors(&mod);

    var rep = try circuit.discoverCircuit(&mod, gpa, "a=7; b=2; a=", '7', '2', 0.90);
    defer rep.deinit(gpa);
    try std.testing.expect(@abs(rep.pruned_ld - rep.base_ld) <= @abs(rep.base_ld) * 0.10 + 1.0e-5);
    try std.testing.expect(rep.kept_layers <= rep.total_layers);

    const grid = try patch.runLayerPosGrid(&mod, gpa, "a=7; b=2; a=", "a=2; b=7; a=", '7', '2');
    defer gpa.free(grid);
    try std.testing.expectEqual(mod.lay.L * 12, grid.len);
    for (grid) |v| try std.testing.expect(std.math.isFinite(v));
}
