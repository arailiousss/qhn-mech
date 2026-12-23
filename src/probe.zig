//! Linear & quaternion state probes (`qhn-mech probe`):
//!   - 6 zero-label automatic syntactic/state targets (`bracket-depth`, `delimiter-top`, `in-string`, `indent-level`, `utf8-phase`, `byte-class`).
//!   - L2-regularized multinomial logistic probe with 80/20 split, shuffled-label control selectivity,
//!     paired `w = 0` commutative ablation drop, and ancestral `T1` subspace energy breakdown.

const std = @import("std");
const qhn = @import("qhn");
const cpu = qhn.cpu;
const quat = qhn.quat;
const trace = @import("trace.zig");

pub const TargetKind = enum {
    bracket_depth,
    delimiter_top,
    in_string,
    indent_level,
    utf8_phase,
    byte_class,

    pub fn parse(s: []const u8) !TargetKind {
        if (std.mem.eql(u8, s, "bracket-depth")) return .bracket_depth;
        if (std.mem.eql(u8, s, "delimiter-top")) return .delimiter_top;
        if (std.mem.eql(u8, s, "in-string")) return .in_string;
        if (std.mem.eql(u8, s, "indent-level")) return .indent_level;
        if (std.mem.eql(u8, s, "utf8-phase")) return .utf8_phase;
        if (std.mem.eql(u8, s, "byte-class")) return .byte_class;
        return error.UnknownProbeTarget;
    }

    pub fn numClasses(self: TargetKind) usize {
        return switch (self) {
            .bracket_depth => 8, // 0..6, 7+
            .delimiter_top => 5, // none, (, [, {, <
            .in_string => 2,
            .indent_level => 6, // 0..4, 5+ (in 2-space steps)
            .utf8_phase => 3, // ascii, lead, cont
            .byte_class => 5, // letter, digit, space, newline, punct
        };
    }
};

pub const ProbeModel = struct {
    D: usize,
    C: usize,
    W: []f32, // [C * D]
    b: []f32, // [C]

    pub fn deinit(self: *ProbeModel, gpa: std.mem.Allocator) void {
        gpa.free(self.W);
        gpa.free(self.b);
    }

    pub fn predict(self: *const ProbeModel, x: []const f32) u8 {
        var best_c: usize = 0;
        var best_v: f32 = -1.0e30;
        for (0..self.C) |c| {
            const v = self.b[c] + quat.dotSimd(self.W[c * self.D ..][0..self.D], x);
            if (v > best_v) {
                best_v = v;
                best_c = c;
            }
        }
        return @intCast(best_c);
    }

    pub fn accuracy(self: *const ProbeModel, X: []const f32, y: []const u8) f64 {
        if (y.len == 0) return 0.0;
        var ok: usize = 0;
        for (0..y.len) |i| {
            if (self.predict(X[i * self.D ..][0..self.D]) == y[i]) ok += 1;
        }
        return @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(y.len));
    }
};

pub const ProbeReport = struct {
    target: TargetKind,
    layer: usize,
    site: trace.CaptureSite,
    n_train: usize,
    n_val: usize,
    n_classes: usize,
    train_acc: f64,
    val_acc: f64,
    ctrl_val_acc: f64, // shuffled-label selectivity control
    selectivity: f64, // val_acc - ctrl_val_acc
    omega0_val_acc: f64, // same probe evaluated on w=0 ablated activations
    subspace_energy: []f64, // energy fraction per ancestral T1 (<=256-wide) subspace

    pub fn deinit(self: *ProbeReport, gpa: std.mem.Allocator) void {
        gpa.free(self.subspace_energy);
    }
};

/// Generate automatic deterministic byte-level ground-truth labels for `data`.
pub fn generateLabels(gpa: std.mem.Allocator, data: []const u8, kind: TargetKind) ![]u8 {
    const y = try gpa.alloc(u8, data.len);
    var stack: [64]u8 = undefined;
    var sp: usize = 0;
    var in_q: u8 = 0;
    var esc = false;
    var at_line_start = true;
    var spaces: usize = 0;

    for (data, 0..) |b, i| {
        if (in_q != 0) {
            if (esc) {
                esc = false;
            } else if (b == '\\') {
                esc = true;
            } else if (b == in_q) {
                in_q = 0;
            }
        } else {
            if (b == '"' or b == '\'') {
                in_q = b;
            } else if (b == '(' or b == '[' or b == '{' or b == '<') {
                if (sp < stack.len) {
                    stack[sp] = b;
                    sp += 1;
                }
            } else if (b == ')' or b == ']' or b == '}' or b == '>') {
                if (sp > 0) sp -= 1;
            }
        }
        if (b == '\n') {
            at_line_start = true;
            spaces = 0;
        } else if (at_line_start) {
            if (b == ' ') {
                spaces += 1;
            } else if (b == '\t') {
                spaces += 4;
            } else {
                at_line_start = false;
            }
        }

        y[i] = switch (kind) {
            .bracket_depth => @intCast(@min(sp, 7)),
            .delimiter_top => if (sp == 0) 0 else switch (stack[sp - 1]) {
                '(' => 1,
                '[' => 2,
                '{' => 3,
                else => 4,
            },
            .in_string => if (in_q != 0) 1 else 0,
            .indent_level => @intCast(@min(spaces / 2, 5)),
            .utf8_phase => if (b < 0x80) 0 else if ((b & 0xc0) == 0x80) 2 else 1,
            .byte_class => if ((b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or b == '_')
                0
            else if (b >= '0' and b <= '9')
                1
            else if (b == ' ' or b == '\t')
                2
            else if (b == '\n' or b == '\r')
                3
            else
                4,
        };
    }
    return y;
}

fn adamUpdate(p: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, wd: f32, bc1: f32, bc2: f32) void {
    for (0..p.len) |k| {
        const gk = g[k] + wd * p[k];
        m[k] = 0.9 * m[k] + 0.1 * gk;
        v[k] = 0.999 * v[k] + 0.001 * gk * gk;
        p[k] -= lr * (m[k] / bc1) / (@sqrt(v[k] / bc2) + 1.0e-8);
    }
}

/// Fit an L2-regularized multinomial logistic probe via deterministic mini-batch Adam.
pub fn fitLogisticProbe(
    gpa: std.mem.Allocator,
    X: []const f32,
    y: []const u8,
    D: usize,
    C: usize,
    epochs: usize,
    lr: f32,
    l2_wd: f32,
) !ProbeModel {
    const N = y.len;
    const W = try gpa.alloc(f32, C * D);
    errdefer gpa.free(W);
    const b = try gpa.alloc(f32, C);
    errdefer gpa.free(b);
    @memset(W, 0.0);
    @memset(b, 0.0);

    const buf = try gpa.alloc(f32, 3 * (C * D + C));
    defer gpa.free(buf);
    @memset(buf, 0.0);
    const cd = C * D;
    const gW = buf[0..cd];
    const mW = buf[cd .. 2 * cd];
    const vW = buf[2 * cd .. 3 * cd];
    const gb = buf[3 * cd ..][0..C];
    const mb = buf[3 * cd + C ..][0..C];
    const vb = buf[3 * cd + 2 * C ..][0..C];

    var probs: [16]f32 = undefined;
    var step: u32 = 0;
    const bs: usize = @min(@max(@as(usize, 16), N / 8), 128);
    for (0..epochs) |_| {
        var off: usize = 0;
        while (off < N) {
            const end = @min(N, off + bs);
            const inv_b: f32 = 1.0 / @as(f32, @floatFromInt(end - off));
            @memset(gW, 0.0);
            @memset(gb, 0.0);
            for (off..end) |i| {
                const xi = X[i * D ..][0..D];
                var mx: f32 = -1.0e30;
                for (0..C) |c| {
                    const lv = b[c] + quat.dotSimd(W[c * D ..][0..D], xi);
                    probs[c] = lv;
                    if (lv > mx) mx = lv;
                }
                var sum_e: f32 = 0.0;
                for (0..C) |c| {
                    probs[c] = @exp(probs[c] - mx);
                    sum_e += probs[c];
                }
                for (0..C) |c| {
                    const err = (probs[c] / sum_e - @as(f32, if (c == y[i]) 1.0 else 0.0)) * inv_b;
                    gb[c] += err;
                    for (0..D) |d| gW[c * D + d] += err * xi[d];
                }
            }
            step += 1;
            const sf: f32 = @floatFromInt(step);
            const bc1 = 1.0 - std.math.pow(f32, 0.9, sf);
            const bc2 = 1.0 - std.math.pow(f32, 0.999, sf);
            adamUpdate(W, gW, mW, vW, lr, l2_wd, bc1, bc2);
            adamUpdate(b, gb, mb, vb, lr, 0.0, bc1, bc2);
            off = end;
        }
    }
    return .{ .D = D, .C = C, .W = W, .b = b };
}

/// Run end-to-end probe study (80/20 split, shuffled control, paired `w=0` drop, ancestral subspace breakdown).
pub fn runProbeStudy(
    model: *const cpu.CpuModel,
    gpa: std.mem.Allocator,
    data: []const u8,
    layer: usize,
    site: trace.CaptureSite,
    target: TargetKind,
    epochs: usize,
    seed: u64,
) !ProbeReport {
    if (data.len < 20) return error.TooFewSamples;
    const D = model.lay.D;
    const C = target.numClasses();
    const y = try generateLabels(gpa, data, target);
    defer gpa.free(y);
    const X = try trace.collectActivations(model, gpa, data, layer, site, .{});
    defer gpa.free(X);
    const X_w0 = try trace.collectActivations(model, gpa, data, layer, site, .{ .ablate_omega = true });
    defer gpa.free(X_w0);

    const n_train = (data.len * 4) / 5;
    const n_val = data.len - n_train;
    var pm = try fitLogisticProbe(gpa, X[0 .. n_train * D], y[0..n_train], D, C, epochs, 0.05, 1.0e-3);
    defer pm.deinit(gpa);

    // Shuffled-label control for selectivity.
    const y_shuf = try gpa.dupe(u8, y);
    defer gpa.free(y_shuf);
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().shuffle(u8, y_shuf);
    var ctrl = try fitLogisticProbe(gpa, X[0 .. n_train * D], y_shuf[0..n_train], D, C, epochs, 0.05, 1.0e-3);
    defer ctrl.deinit(gpa);

    const train_acc = pm.accuracy(X[0 .. n_train * D], y[0..n_train]);
    const val_acc = pm.accuracy(X[n_train * D ..], y[n_train..]);
    const ctrl_acc = ctrl.accuracy(X[n_train * D ..], y_shuf[n_train..]);
    const w0_acc = pm.accuracy(X_w0[n_train * D ..], y[n_train..]);

    const sub_w: usize = @min(@as(usize, 256), D);
    const n_sub: usize = D / sub_w;
    const sub_e = try gpa.alloc(f64, n_sub);
    @memset(sub_e, 0.0);
    var tot_e: f64 = 0.0;
    for (0..C) |c| {
        const row = pm.W[c * D ..][0..D];
        for (0..D) |d| {
            const v2 = @as(f64, row[d]) * @as(f64, row[d]);
            sub_e[d / sub_w] += v2;
            tot_e += v2;
        }
    }
    if (tot_e > 1.0e-24) for (sub_e) |*v| {
        v.* /= tot_e;
    };

    return .{
        .target = target,
        .layer = layer,
        .site = site,
        .n_train = n_train,
        .n_val = n_val,
        .n_classes = C,
        .train_acc = train_acc,
        .val_acc = val_acc,
        .ctrl_val_acc = ctrl_acc,
        .selectivity = val_acc - ctrl_acc,
        .omega0_val_acc = w0_acc,
        .subspace_energy = sub_e,
    };
}
