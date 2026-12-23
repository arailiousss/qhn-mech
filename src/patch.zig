//! Causal activation patching, 2D leave-one-slot-out ablation, and surgical `w = 0` commutative ablation.

const std = @import("std");
const qhn = @import("qhn");
const ckpt = qhn.ckpt;
const cpu = qhn.cpu;
const trace = @import("trace.zig");

pub const PatchReport = struct {
    clean_ld: f32,
    corrupt_ld: f32,
    all_patched_ld: f32,
    omega0_clean_ld: f32,
    /// Per-layer clean->corrupt recovery fraction `(ld - corrupt_ld) / (clean_ld - corrupt_ld)`.
    layer_recovery: []f32,
    /// Per-layer `w = 0` commutative ablation delta on clean prompt (`ld_w0 - clean_ld`).
    layer_omega0_delta: []f32,
    /// Per-layer zero-ablation delta on clean prompt (`ld_zero - clean_ld`).
    layer_zero_delta: []f32,

    pub fn deinit(self: *PatchReport, gpa: std.mem.Allocator) void {
        gpa.free(self.layer_recovery);
        gpa.free(self.layer_omega0_delta);
        gpa.free(self.layer_zero_delta);
    }
};

pub const SlotAblation = struct {
    layer: usize,
    head: usize,
    slot: usize,
    delta_ld: f32,
};

fn runPromptLogits(
    model: *const cpu.CpuModel,
    s: *cpu.Scratch,
    st: []f32,
    prompt: []const u8,
    iv: trace.Intervention,
    rec: ?*trace.Recorder,
) [256]f32 {
    @memset(st, 0.0);
    var logits: [256]f32 = undefined;
    for (prompt, 0..) |b, t| {
        trace.stepByteHooked(model, s, st, b, t, iv, rec, &logits);
    }
    return logits;
}

/// Run clean->corrupt activation patching across all layers + global & per-layer `w = 0` ablation.
pub fn runCausalPatch(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    clean: []const u8,
    corrupt: []const u8,
    clean_b: u8,
    corrupt_b: u8,
) !PatchReport {
    if (clean.len == 0 or clean.len != corrupt.len) return error.PromptLengthMismatch;
    const T = clean.len;
    const L = model.lay.L;
    const D = model.lay.D;

    var s = try cpu.Scratch.init(gpa, D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);

    const dx_clean = try gpa.alloc(f32, T * L * D);
    defer gpa.free(dx_clean);
    var rec = trace.Recorder{ .dx_buf = dx_clean };

    const log_clean = runPromptLogits(model, &s, st, clean, .{}, &rec);
    const log_corrupt = runPromptLogits(model, &s, st, corrupt, .{}, null);
    const log_all = runPromptLogits(model, &s, st, corrupt, .{
        .patch_all_dx = .{ .src_dx = dx_clean, .L = L, .D = D },
    }, null);
    const log_w0 = runPromptLogits(model, &s, st, clean, .{ .ablate_omega = true }, null);

    const clean_ld = log_clean[clean_b] - log_clean[corrupt_b];
    const corrupt_ld = log_corrupt[clean_b] - log_corrupt[corrupt_b];
    const all_ld = log_all[clean_b] - log_all[corrupt_b];
    const w0_ld = log_w0[clean_b] - log_w0[corrupt_b];
    const gap = clean_ld - corrupt_ld;

    const layer_rec = try gpa.alloc(f32, L);
    errdefer gpa.free(layer_rec);
    const layer_w0 = try gpa.alloc(f32, L);
    errdefer gpa.free(layer_w0);
    const layer_zero = try gpa.alloc(f32, L);
    errdefer gpa.free(layer_zero);

    for (0..L) |l| {
        const lp = runPromptLogits(model, &s, st, corrupt, .{
            .patch_layer = .{ .layer = l, .pos = null, .src_dx = dx_clean, .L = L, .D = D },
        }, null);
        const ld_p = lp[clean_b] - lp[corrupt_b];
        layer_rec[l] = if (@abs(gap) > 1.0e-7) (ld_p - corrupt_ld) / gap else 0.0;

        const lw = runPromptLogits(model, &s, st, clean, .{ .ablate_omega_layer = l }, null);
        layer_w0[l] = (lw[clean_b] - lw[corrupt_b]) - clean_ld;

        const lz = runPromptLogits(model, &s, st, clean, .{ .ablate_layer = l }, null);
        layer_zero[l] = (lz[clean_b] - lz[corrupt_b]) - clean_ld;
    }

    return .{
        .clean_ld = clean_ld,
        .corrupt_ld = corrupt_ld,
        .all_patched_ld = all_ld,
        .omega0_clean_ld = w0_ld,
        .layer_recovery = layer_rec,
        .layer_omega0_delta = layer_w0,
        .layer_zero_delta = layer_zero,
    };
}

/// Exhaustive leave-one-slot-out causal ablation on one 2D layer (`4 * m_h` slots).
pub fn runSlotAblationSweep(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    prompt: []const u8,
    target_b: u8,
    foil_b: u8,
    layer: usize,
) ![]SlotAblation {
    if (layer >= model.lay.L or model.lay.is1d(layer)) return error.NotA2dLayer;
    const H = ckpt.H_2D;
    const m_h = model.lay.mHead();
    var s = try cpu.Scratch.init(gpa, model.lay.D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);

    const base_log = runPromptLogits(model, &s, st, prompt, .{}, null);
    const base_ld = base_log[target_b] - base_log[foil_b];

    const out = try gpa.alloc(SlotAblation, H * m_h);
    var idx: usize = 0;
    for (0..H) |h| {
        for (0..m_h) |mi| {
            const ab_log = runPromptLogits(model, &s, st, prompt, .{
                .ablate_slot = .{ .layer = layer, .head = h, .slot = mi },
            }, null);
            out[idx] = .{
                .layer = layer,
                .head = h,
                .slot = mi,
                .delta_ld = (ab_log[target_b] - ab_log[foil_b]) - base_ld,
            };
            idx += 1;
        }
    }
    return out;
}

/// Full `Layer x Position` (`L * T`) clean->corrupt activation patching recovery grid.
pub fn runLayerPosGrid(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    clean: []const u8,
    corrupt: []const u8,
    clean_b: u8,
    corrupt_b: u8,
) ![]f32 {
    if (clean.len == 0 or clean.len != corrupt.len) return error.PromptLengthMismatch;
    const T = clean.len;
    const L = model.lay.L;
    const D = model.lay.D;
    var s = try cpu.Scratch.init(gpa, D, model.lay.M, model.lay.P);
    defer s.deinit(gpa);
    const st = try gpa.alloc(f32, model.lay.stateFloats());
    defer gpa.free(st);
    const dx_clean = try gpa.alloc(f32, T * L * D);
    defer gpa.free(dx_clean);
    var rec = trace.Recorder{ .dx_buf = dx_clean };

    const log_clean = runPromptLogits(model, &s, st, clean, .{}, &rec);
    const log_corrupt = runPromptLogits(model, &s, st, corrupt, .{}, null);
    const gap = (log_clean[clean_b] - log_clean[corrupt_b]) - (log_corrupt[clean_b] - log_corrupt[corrupt_b]);
    const corrupt_ld = log_corrupt[clean_b] - log_corrupt[corrupt_b];

    const grid = try gpa.alloc(f32, L * T);
    for (0..L) |l| {
        for (0..T) |pos| {
            const lp = runPromptLogits(model, &s, st, corrupt, .{
                .patch_layer = .{ .layer = l, .pos = pos, .src_dx = dx_clean, .L = L, .D = D },
            }, null);
            const ld = lp[clean_b] - lp[corrupt_b];
            grid[l * T + pos] = if (@abs(gap) > 1.0e-7) (ld - corrupt_ld) / gap else 0.0;
        }
    }
    return grid;
}
