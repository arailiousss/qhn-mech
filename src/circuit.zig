//! Automated multi-hop circuit discovery (`qhn-mech circuit`):
//!   1. `2D -> 2D` Q/K/V head-to-head composition scores through `W_out[l1] -> W_in[l2]`,
//!      plus dyadic cross-subspace coupling (`0.000000` at exact `4:1` birth).
//!   2. Greedy ACDC-style minimal subgraph pruner isolating the smallest layer + 2D-head circuit
//!      preserving `>= keep_thresh` (e.g. 90%) of clean logit difference.

const std = @import("std");
const qhn = @import("qhn");
const ckpt = qhn.ckpt;
const cpu = qhn.cpu;
const trace = @import("trace.zig");

pub const HeadCompEdge = struct {
    src_layer: usize,
    src_head: usize,
    dst_layer: usize,
    dst_head: usize,
    /// Normalized Frobenius composition `||W_dst * W_out[src]||_F / (||W_dst||_F * ||W_out[src]||_F)`.
    v_comp: f64, // into dst value write `W_u`
    k_comp: f64, // into dst write address `W_a`
    q_comp: f64, // into dst read query `W_q`
    /// Cross-subspace (`a <-> b`) dyadic composition fraction (`0.0` at exact 4:1 birth).
    cross_subspace_comp: f64,
};

pub const CircuitReport = struct {
    edges: []HeadCompEdge,
    max_cross_subspace: f64,
    base_ld: f32,
    pruned_ld: f32,
    kept_layers: usize,
    total_layers: usize,
    ablate_layer_mask: u64,
    ablate_head_mask: []u8,

    pub fn deinit(self: *CircuitReport, gpa: std.mem.Allocator) void {
        gpa.free(self.edges);
        gpa.free(self.ablate_head_mask);
    }
};

fn subBlockComp(
    w_dst: []const f32, // [R_dst * D]
    r_dst: usize,
    w_out: []const f32, // [D * D]
    src_col0: usize,
    d_h: usize,
    D: usize,
) struct { norm_comp: f64, cross_comp: f64 } {
    var dst_sq: f64 = 0.0;
    for (w_dst[0 .. r_dst * D]) |v| dst_sq += @as(f64, v) * @as(f64, v);
    var src_sq: f64 = 0.0;
    for (0..D) |k| {
        const row = w_out[k * D + src_col0 ..][0..d_h];
        for (row) |v| src_sq += @as(f64, v) * @as(f64, v);
    }
    const denom = @sqrt(dst_sq * src_sq);
    if (denom <= 1.0e-24) return .{ .norm_comp = 0.0, .cross_comp = 0.0 };

    const half_r = r_dst / 2;
    const half_c = d_h / 2;
    var prod_sq: f64 = 0.0;
    var cross_sq: f64 = 0.0;
    for (0..r_dst) |r| {
        const dr = w_dst[r * D ..][0..D];
        const r_hi = (r >= half_r);
        for (0..d_h) |j| {
            var acc: f64 = 0.0;
            for (0..D) |k| acc += @as(f64, dr[k]) * @as(f64, w_out[k * D + src_col0 + j]);
            prod_sq += acc * acc;
            if (r_hi != (j >= half_c)) cross_sq += acc * acc;
        }
    }
    return .{ .norm_comp = @sqrt(prod_sq) / denom, .cross_comp = @sqrt(cross_sq) / denom };
}

/// Compute all pairwise `2D -> 2D` head composition scores (`l1 < l2`, `h1, h2 in 0..3`).
pub fn computeComposition2d(model: *const cpu.CpuModel, gpa: std.mem.Allocator) ![]HeadCompEdge {
    const lay = model.lay;
    const D = lay.D;
    const H = ckpt.H_2D;
    const d_h = lay.dHead();
    const m_h = lay.mHead();
    const hm = H * m_h;

    var list: std.ArrayList(HeadCompEdge) = .empty;
    errdefer list.deinit(gpa);
    for (0..lay.L) |l1| {
        if (lay.is1d(l1)) continue;
        const w_out1 = model.W[lay.offWOut(l1) .. lay.offWOut(l1) + D * D];
        for (l1 + 1..lay.L) |l2| {
            if (lay.is1d(l2)) continue;
            const w_in2 = model.W[lay.offWIn(l2)..];
            for (0..H) |h1| {
                const col0 = h1 * d_h;
                for (0..H) |h2| {
                    const vc = subBlockComp(w_in2[h2 * d_h * D ..], d_h, w_out1, col0, d_h, D);
                    const kc = subBlockComp(w_in2[(2 * D + h2 * m_h) * D ..], m_h, w_out1, col0, d_h, D);
                    const qc = subBlockComp(w_in2[(2 * D + hm + h2 * m_h) * D ..], m_h, w_out1, col0, d_h, D);
                    try list.append(gpa, .{
                        .src_layer = l1,
                        .src_head = h1,
                        .dst_layer = l2,
                        .dst_head = h2,
                        .v_comp = vc.norm_comp,
                        .k_comp = kc.norm_comp,
                        .q_comp = qc.norm_comp,
                        .cross_subspace_comp = @max(vc.cross_comp, @max(kc.cross_comp, qc.cross_comp)),
                    });
                }
            }
        }
    }
    return list.toOwnedSlice(gpa);
}

fn evalLogitDiff(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    prompt: []const u8,
    target_b: u8,
    foil_b: u8,
    iv: trace.Intervention,
) f32 {
    @memset(st, 0.0);
    var logits: [256]f32 = undefined;
    for (prompt, 0..) |b, t| trace.stepByteHooked(model, s, st, b, t, iv, null, &logits);
    return logits[target_b] - logits[foil_b];
}

/// Discover multi-hop 2D composition edges & greedily prune layers + 2D heads while retaining `>= keep_thresh` of `base_ld`.
pub fn discoverCircuit(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    prompt: []const u8,
    target_b: u8,
    foil_b: u8,
    keep_thresh: f32,
) !CircuitReport {
    const L = model.lay.L;
    const edges = try computeComposition2d(model, gpa);
    errdefer gpa.free(edges);
    var max_cross: f64 = 0.0;
    for (edges) |e| max_cross = @max(max_cross, e.cross_subspace_comp);

    var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);

    const head_mask = try gpa.alloc(u8, L);
    errdefer gpa.free(head_mask);
    @memset(head_mask, 0);

    const base_ld = evalLogitDiff(model, &s, st, prompt, target_b, foil_b, .{});
    var layer_mask: u64 = 0;
    var cur_ld = base_ld;
    const max_drop = @abs(base_ld) * (1.0 - keep_thresh);

    // Phase 1: greedily prune whole layers whose removal keeps `|cur_ld - base_ld| <= max_drop`.
    while (true) {
        var best_l: ?usize = null;
        var best_err: f32 = max_drop + 1.0;
        var best_ld: f32 = cur_ld;
        for (0..@min(L, 64)) |l| {
            if (((layer_mask >> @intCast(l)) & 1) != 0) continue;
            const cand_mask = layer_mask | (@as(u64, 1) << @intCast(l));
            const ld = evalLogitDiff(model, &s, st, prompt, target_b, foil_b, .{
                .ablate_layer_mask = cand_mask,
                .ablate_head_mask = head_mask,
            });
            const err = @abs(ld - base_ld);
            if (err <= max_drop and err < best_err) {
                best_err = err;
                best_l = l;
                best_ld = ld;
            }
        }
        if (best_l) |bl| {
            layer_mask |= (@as(u64, 1) << @intCast(bl));
            cur_ld = best_ld;
        } else break;
    }

    // Phase 2: on surviving 2D layers, greedily prune individual redundant heads.
    for (0..L) |l| {
        if (model.lay.is1d(l) or (l < 64 and ((layer_mask >> @intCast(l)) & 1) != 0)) continue;
        for (0..ckpt.H_2D) |h| {
            const bit: u8 = @as(u8, 1) << @intCast(h);
            head_mask[l] |= bit;
            const ld = evalLogitDiff(model, &s, st, prompt, target_b, foil_b, .{
                .ablate_layer_mask = layer_mask,
                .ablate_head_mask = head_mask,
            });
            if (@abs(ld - base_ld) <= max_drop) {
                cur_ld = ld;
            } else {
                head_mask[l] &= ~bit;
            }
        }
    }

    var kept: usize = 0;
    for (0..@min(L, 64)) |l| if (((layer_mask >> @intCast(l)) & 1) == 0) {
        kept += 1;
    };
    return .{
        .edges = edges,
        .max_cross_subspace = max_cross,
        .base_ld = base_ld,
        .pruned_ld = cur_ld,
        .kept_layers = kept,
        .total_layers = L,
        .ablate_layer_mask = layer_mask,
        .ablate_head_mask = head_mask,
    };
}
