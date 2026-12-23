//! Pure-Zig Top-K Sparse Autoencoder (`qhn-mech sae`) with exact unit-norm decoder columns,
//! `auxK` dead-latent revival, causal residual-splice faithfulness (`delta_bpb`), and direct logit effect.

const std = @import("std");
const qhn = @import("qhn");
const cpu = qhn.cpu;
const quat = qhn.quat;
const trace = @import("trace.zig");

pub const TopKSae = struct {
    D: usize,
    F: usize,
    K: usize,
    layer: usize,
    b_dec: []f32, // [D]
    b_enc: []f32, // [F]
    W_enc: []f32, // [F * D]
    W_dec: []f32, // [F * D] (each row `f` has unit L2 norm)

    pub fn init(gpa: std.mem.Allocator, D: usize, F: usize, K: usize, layer: usize, seed: u64) !TopKSae {
        std.debug.assert(K > 0 and K <= F);
        const b_dec = try gpa.alloc(f32, D);
        errdefer gpa.free(b_dec);
        const b_enc = try gpa.alloc(f32, F);
        errdefer gpa.free(b_enc);
        const W_enc = try gpa.alloc(f32, F * D);
        errdefer gpa.free(W_enc);
        const W_dec = try gpa.alloc(f32, F * D);
        errdefer gpa.free(W_dec);
        @memset(b_dec, 0.0);
        @memset(b_enc, 0.0);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (W_dec) |*v| v.* = @floatCast(rng.floatNorm(f64));
        var self = TopKSae{ .D = D, .F = F, .K = K, .layer = layer, .b_dec = b_dec, .b_enc = b_enc, .W_enc = W_enc, .W_dec = W_dec };
        self.normalizeDecoder();
        @memcpy(self.W_enc, self.W_dec);
        return self;
    }

    pub fn deinit(self: *TopKSae, gpa: std.mem.Allocator) void {
        gpa.free(self.b_dec);
        gpa.free(self.b_enc);
        gpa.free(self.W_enc);
        gpa.free(self.W_dec);
    }

    pub fn normalizeDecoder(self: *TopKSae) void {
        for (0..self.F) |f| {
            const row = self.W_dec[f * self.D ..][0..self.D];
            var sq: f64 = 0.0;
            for (row) |v| sq += @as(f64, v) * @as(f64, v);
            const inv: f32 = @floatCast(1.0 / (@sqrt(sq) + 1.0e-12));
            for (row) |*v| v.* *= inv;
        }
    }

    /// Encode `x [D]` into sparse Top-K active indices & positive activations; returns active count `<= K`.
    pub fn encodeTopK(self: *const TopKSae, x: []const f32, x_cent: []f32, top_idx: []usize, top_val: []f32) usize {
        for (0..self.D) |d| x_cent[d] = x[d] - self.b_dec[d];
        var n_act: usize = 0;
        for (0..self.F) |f| {
            const pre = self.b_enc[f] + quat.dotSimd(self.W_enc[f * self.D ..][0..self.D], x_cent);
            if (pre <= 0.0) continue;
            if (n_act < self.K) {
                top_idx[n_act] = f;
                top_val[n_act] = pre;
                n_act += 1;
            } else {
                var min_i: usize = 0;
                for (1..self.K) |j| if (top_val[j] < top_val[min_i]) {
                    min_i = j;
                };
                if (pre > top_val[min_i]) {
                    top_idx[min_i] = f;
                    top_val[min_i] = pre;
                }
            }
        }
        return n_act;
    }

    pub fn decode(self: *const TopKSae, top_idx: []const usize, top_val: []const f32, x_hat: []f32) void {
        @memcpy(x_hat, self.b_dec);
        for (top_idx, top_val) |f, val| {
            const row = self.W_dec[f * self.D ..][0..self.D];
            for (0..self.D) |d| x_hat[d] += val * row[d];
        }
    }

    /// Splice callback compatible with `trace.Intervention.replace_residual`.
    pub fn spliceCallback(ctx: *const anyopaque, x: []f32) void {
        const self: *const TopKSae = @ptrCast(@alignCast(ctx));
        var x_cent: [4096]f32 = undefined;
        var idx: [128]usize = undefined;
        var val: [128]f32 = undefined;
        const k_use = @min(self.K, idx.len);
        const n = self.encodeTopK(x, x_cent[0..self.D], idx[0..k_use], val[0..k_use]);
        self.decode(idx[0..n], val[0..n], x);
    }
};

pub const FeatureCard = struct {
    feature: usize,
    fire_count: usize,
    max_act: f32,
    peak_pos: usize,
    top_promoted: u8,
    top_promoted_logit: f32,
    top_suppressed: u8,
    top_suppressed_logit: f32,
};

pub const SaeReport = struct {
    D: usize,
    F: usize,
    K: usize,
    layer: usize,
    init_mse: f64,
    final_mse: f64,
    r2: f64,
    mean_l0: f64,
    dead_frac: f64,
    base_bpb: f64,
    spliced_bpb: f64,
    delta_bpb: f64,
    top_features: []FeatureCard,

    pub fn deinit(self: *SaeReport, gpa: std.mem.Allocator) void {
        gpa.free(self.top_features);
    }
};

/// Train a Top-K SAE on `[N * D]` activations with unit-norm decoder constraint & `auxK` dead revival.
pub fn trainTopKSae(
    sae: *TopKSae,
    gpa: std.mem.Allocator,
    X: []const f32,
    N: usize,
    epochs: usize,
    lr: f32,
) !struct { init_mse: f64, final_mse: f64, r2: f64, mean_l0: f64, dead_frac: f64 } {
    const D = sae.D;
    const F = sae.F;
    const K = sae.K;

    // Center `b_dec` on empirical mean and compute total variance for R^2.
    @memset(sae.b_dec, 0.0);
    for (0..N) |i| for (0..D) |d| {
        sae.b_dec[d] += X[i * D + d];
    };
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(@max(@as(usize, 1), N)));
    for (sae.b_dec) |*v| v.* *= inv_n;
    var tot_var: f64 = 0.0;
    for (0..N) |i| for (0..D) |d| {
        const diff: f64 = X[i * D + d] - sae.b_dec[d];
        tot_var += diff * diff;
    };
    tot_var /= @as(f64, @floatFromInt(@max(@as(usize, 1), N * D)));

    const x_cent = try gpa.alloc(f32, D);
    defer gpa.free(x_cent);
    const x_hat = try gpa.alloc(f32, D);
    defer gpa.free(x_hat);
    const err_v = try gpa.alloc(f32, D);
    defer gpa.free(err_v);
    const top_idx = try gpa.alloc(usize, K);
    defer gpa.free(top_idx);
    const top_val = try gpa.alloc(f32, K);
    defer gpa.free(top_val);
    const dead_age = try gpa.alloc(u32, F);
    defer gpa.free(dead_age);
    @memset(dead_age, 0);

    var init_mse: f64 = 0.0;
    var final_mse: f64 = 0.0;
    var last_l0: f64 = 0.0;

    for (0..epochs) |ep| {
        var mse_acc: f64 = 0.0;
        var l0_acc: usize = 0;
        const step_lr = lr / @as(f32, @floatFromInt(1 + ep / 8));
        for (0..N) |i| {
            const xi = X[i * D ..][0..D];
            const n_act = sae.encodeTopK(xi, x_cent, top_idx, top_val);
            l0_acc += n_act;
            sae.decode(top_idx[0..n_act], top_val[0..n_act], x_hat);
            var sq: f64 = 0.0;
            for (0..D) |d| {
                const e = x_hat[d] - xi[d];
                err_v[d] = e;
                sq += @as(f64, e) * @as(f64, e);
            }
            mse_acc += sq / @as(f64, @floatFromInt(D));

            // Exact SGD gradients on sparse active latents (`b_dec`, `W_dec[f]`, `W_enc[f]`, `b_enc[f]`).
            const sc = (2.0 * step_lr) / @as(f32, @floatFromInt(D));
            for (0..D) |d| sae.b_dec[d] -= sc * err_v[d];
            for (0..n_act) |j| {
                const f = top_idx[j];
                const a = top_val[j];
                dead_age[f] = 0;
                const d_row = sae.W_dec[f * D ..][0..D];
                const e_row = sae.W_enc[f * D ..][0..D];
                const g_act = quat.dotSimd(err_v, d_row);
                for (0..D) |d| {
                    d_row[d] -= sc * err_v[d] * a;
                    e_row[d] -= sc * g_act * x_cent[d];
                }
                sae.b_enc[f] -= sc * g_act;
            }
            // Lightweight `auxK` revival: nudge the most-aligned dead feature toward residual `-err_v`.
            var best_dead: ?usize = null;
            var best_dot: f32 = 0.0;
            for (0..F) |f| {
                dead_age[f] +|= 1;
                if (dead_age[f] > 64) {
                    const dot = -quat.dotSimd(err_v, sae.W_dec[f * D ..][0..D]);
                    if (dot > best_dot) {
                        best_dot = dot;
                        best_dead = f;
                    }
                }
            }
            if (best_dead) |df| {
                const e_row = sae.W_enc[df * D ..][0..D];
                for (0..D) |d| e_row[d] += (0.25 * sc) * best_dot * x_cent[d];
                sae.b_enc[df] += (0.25 * sc) * best_dot;
            }
        }
        sae.normalizeDecoder();
        const ep_mse = mse_acc / @as(f64, @floatFromInt(@max(@as(usize, 1), N)));
        if (ep == 0) init_mse = ep_mse;
        final_mse = ep_mse;
        last_l0 = @as(f64, @floatFromInt(l0_acc)) / @as(f64, @floatFromInt(@max(@as(usize, 1), N)));
    }

    var n_dead: usize = 0;
    for (dead_age) |age| if (age >= N) {
        n_dead += 1;
    };
    return .{
        .init_mse = init_mse,
        .final_mse = final_mse,
        .r2 = if (tot_var > 1.0e-18) 1.0 - (final_mse / tot_var) else 0.0,
        .mean_l0 = last_l0,
        .dead_frac = @as(f64, @floatFromInt(n_dead)) / @as(f64, @floatFromInt(F)),
    };
}

/// Train Top-K SAE on layer `layer` residual stream, evaluate causal splice `delta_bpb`, and extract top feature cards.
pub fn runSaeStudy(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    data: []const u8,
    layer: usize,
    expansion: usize,
    top_k: usize,
    epochs: usize,
    seed: u64,
) !struct { sae: TopKSae, report: SaeReport } {
    const D = model.lay.D;
    const F = D * expansion;
    const X = try trace.collectActivations(model, gpa, data, layer, .residual, .{});
    defer gpa.free(X);

    var sae = try TopKSae.init(gpa, D, F, top_k, layer, seed);
    errdefer sae.deinit(gpa);
    const stats = try trainTopKSae(&sae, gpa, X, data.len, epochs, 0.25);

    const base_bpb = try trace.evalSequenceBpb(model, gpa, data, .{});
    const spl_bpb = try trace.evalSequenceBpb(model, gpa, data, .{
        .replace_residual = .{ .stage = layer + 1, .fn_ptr = TopKSae.spliceCallback, .ctx = &sae },
    });

    // Gather per-feature fire counts & peak positions.
    const FeatStat = struct { count: usize = 0, max_act: f32 = 0.0, peak_pos: usize = 0, picked: bool = false };
    const fstats = try gpa.alloc(FeatStat, F);
    defer gpa.free(fstats);
    @memset(fstats, .{});

    const x_cent = try gpa.alloc(f32, D);
    defer gpa.free(x_cent);
    const top_idx = try gpa.alloc(usize, top_k);
    defer gpa.free(top_idx);
    const top_val = try gpa.alloc(f32, top_k);
    defer gpa.free(top_val);
    for (0..data.len) |t| {
        const n = sae.encodeTopK(X[t * D ..][0..D], x_cent, top_idx, top_val);
        for (0..n) |j| {
            const fs = &fstats[top_idx[j]];
            fs.count += 1;
            if (top_val[j] > fs.max_act) {
                fs.max_act = top_val[j];
                fs.peak_pos = t;
            }
        }
    }

    // Extract top-8 most active features with exact direct logit effect `E * W_dec[f]`.
    const n_cards: usize = @min(@as(usize, 8), F);
    const cards = try gpa.alloc(FeatureCard, n_cards);
    for (0..n_cards) |ci| {
        var best_f: usize = 0;
        var best_c: usize = 0;
        for (fstats, 0..) |fs, f| {
            if (!fs.picked and fs.count >= best_c) {
                best_c = fs.count;
                best_f = f;
            }
        }
        fstats[best_f].picked = true;
        const w_f = sae.W_dec[best_f * D ..][0..D];
        var hi_b: u8 = 0;
        var hi_v: f32 = -1.0e30;
        var lo_b: u8 = 0;
        var lo_v: f32 = 1.0e30;
        for (0..256) |b| {
            const lv = quat.dotSimd(model.W[b * D ..][0..D], w_f);
            if (lv > hi_v) {
                hi_v = lv;
                hi_b = @intCast(b);
            }
            if (lv < lo_v) {
                lo_v = lv;
                lo_b = @intCast(b);
            }
        }
        cards[ci] = .{
            .feature = best_f,
            .fire_count = fstats[best_f].count,
            .max_act = fstats[best_f].max_act,
            .peak_pos = fstats[best_f].peak_pos,
            .top_promoted = hi_b,
            .top_promoted_logit = hi_v,
            .top_suppressed = lo_b,
            .top_suppressed_logit = lo_v,
        };
    }

    return .{
        .sae = sae,
        .report = .{
            .D = D,
            .F = F,
            .K = top_k,
            .layer = layer,
            .init_mse = stats.init_mse,
            .final_mse = stats.final_mse,
            .r2 = stats.r2,
            .mean_l0 = stats.mean_l0,
            .dead_frac = stats.dead_frac,
            .base_bpb = base_bpb,
            .spliced_bpb = spl_bpb,
            .delta_bpb = spl_bpb - base_bpb,
            .top_features = cards,
        },
    };
}
