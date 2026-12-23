//! `qhn-mech` CLI — Mechanistic Interpretability Suite for Quaternion Householder Networks.

const std = @import("std");
const qhn = @import("qhn");
const mech = @import("qhn_mech");

fn printUsage() void {
    std.debug.print(
        \\Usage: qhn-mech <command> [args]
        \\  spectral  <ckpt.safetensors>
        \\  lens      <ckpt.safetensors> --prompt <str> [--target <byte>] [--ablate-omega]
        \\  dynamics  <ckpt.safetensors> [--prompt <str> | --input <file>] [--ablate-omega]
        \\  transport <ckpt.safetensors> --prompt <str> [--layer <2d_l>] [--head <0..3>] [--ablate-omega]
        \\  patch     <ckpt.safetensors> --clean <str> --corrupt <str> --clean-byte <c> --corrupt-byte <c> [--slot-layer <2d_l>]
        \\  lineage   <parent.safetensors> <child.safetensors> [--prompt <str>]
        \\  suites    <ckpt.safetensors> [--episodes <N>] [--sat-bytes <N>] [--seed <U>]
        \\  serve     <ckpt.safetensors> [--port <8792>]
        \\
    , .{});
}

fn fmtByte(b: u8, buf: *[6]u8) []const u8 {
    if (b >= 32 and b < 127) {
        buf[0] = '\'';
        buf[1] = b;
        buf[2] = '\'';
        return buf[0..3];
    }
    return std.fmt.bufPrint(buf, "0x{x:0>2}", .{b}) catch "??";
}

fn parseByteArg(s: []const u8) !u8 {
    if (s.len == 1) return s[0];
    return std.fmt.parseInt(u8, s, 0);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) {
        printUsage();
        return;
    }
    const cmd = args[1];

    if (std.mem.eql(u8, cmd, "spectral")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var rep = try mech.spectral.analyzeSpectrum(&mod, gpa);
        defer rep.deinit(gpa);
        std.debug.print("=== SPECTRAL ({d}xL{d}xM{d}, step={d}) | E_fro={d:.3} E_srank={d:.2} mean_srank/D={d:.4} ===\n", .{
            rep.lay.D, rep.lay.L, rep.lay.M, rep.opt_step, rep.embed_fro, rep.embed_srank, rep.mean_wout_srank_ratio,
        });
        std.debug.print("Layer Type  LR_mult   W_in_F  W_out_F  srank/D   bias|g|  dead_g%  tau/alpha  offdiag  head_slot_off\n", .{});
        for (rep.layers) |l| {
            std.debug.print("L{d:<3}  {s:<4}  {d:6.3}   {d:7.2}  {d:7.2}   {d:6.3}   {d:7.4}   {d:5.1}%   {d:8.3}   {d:6.3}     {d:6.3}\n", .{
                l.layer,
                if (l.is_1d) "1D" else "2D",
                l.depth_lr_mult,
                l.w_in_fro,
                l.w_out_fro,
                l.w_out_srank_ratio,
                l.bias_mean_g,
                l.bias_dead_g_frac * 100.0,
                l.bias_mean_tau_or_alpha,
                l.w_out_offdiag_frac,
                l.head_slot_offdiag_frac,
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "lens")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var prompt: []const u8 = "if (a) { b = a; }";
        var target: u8 = '\n';
        var w0 = false;
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--prompt") and i + 1 < args.len) {
                i += 1;
                prompt = args[i];
            } else if (std.mem.eql(u8, args[i], "--target") and i + 1 < args.len) {
                i += 1;
                target = try parseByteArg(args[i]);
            } else if (std.mem.eql(u8, args[i], "--ablate-omega")) {
                w0 = true;
            }
        }
        var res = try mech.trace.computeLogitLens(&mod, gpa, prompt, target, .{ .ablate_omega = w0 });
        defer res.deinit(gpa);
        var b1: [6]u8 = undefined;
        var b2: [6]u8 = undefined;
        std.debug.print("=== BYTE LOGIT LENS & EXACT DLA (pred={s}, target={s}, w0={}) ===\n", .{
            fmtByte(res.pred_byte, &b1), fmtByte(res.target_byte, &b2), w0,
        });
        std.debug.print("Conservation check: sum(DLA_tgt)={d:.6} vs final_logit[tgt]={d:.6} (err={e:.2})\n", .{
            res.dla_sum_target, res.final_logits[target], @abs(res.dla_sum_target - res.final_logits[target]),
        });
        std.debug.print("Stage   Top   TopP%   Ent(b)  TgtRank  DLA(tgt)  DLA(pred)\n", .{});
        for (res.layers, 0..) |ll, idx| {
            var tb: [6]u8 = undefined;
            if (idx == 0) {
                std.debug.print("Embed   {s:<5} {d:5.1}%  {d:6.3}  #{d:<6}  {d:8.4}  {d:8.4}\n", .{
                    fmtByte(ll.top_byte, &tb), ll.top_prob * 100.0, ll.entropy_bits, ll.target_rank, ll.dla_target, ll.dla_pred,
                });
            } else {
                std.debug.print("L{d:<6} {s:<5} {d:5.1}%  {d:6.3}  #{d:<6}  {d:8.4}  {d:8.4}\n", .{
                    idx - 1, fmtByte(ll.top_byte, &tb), ll.top_prob * 100.0, ll.entropy_bits, ll.target_rank, ll.dla_target, ll.dla_pred,
                });
            }
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "dynamics")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var prompt: []const u8 = "Quaternion Householder Network: non-Abelian Cayley oscillators & 2D associative memory.";
        var file_path: ?[]const u8 = null;
        var w0 = false;
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--prompt") and i + 1 < args.len) {
                i += 1;
                prompt = args[i];
            } else if (std.mem.eql(u8, args[i], "--input") and i + 1 < args.len) {
                i += 1;
                file_path = args[i];
            } else if (std.mem.eql(u8, args[i], "--ablate-omega")) {
                w0 = true;
            }
        }
        const file_buf = if (file_path) |fp| try std.Io.Dir.cwd().readFileAlloc(io, fp, gpa, .limited(256 * 1024)) else null;
        defer if (file_buf) |fb| gpa.free(fb);
        const data = file_buf orelse prompt;

        const dyn = try mech.trace.collectDynamics(&mod, gpa, data, .{ .ablate_omega = w0 });
        defer gpa.free(dyn);
        std.debug.print("=== DYNAMICS & g^2 DEAD-ZONE AUDIT ({d} bytes, w0={}) ===\n", .{ data.len, w0 });
        std.debug.print("Layer Type  mean|g|  dead_g%  mean|mu|  theta(deg)  tau(B)  comm   ||h||_rms  2D_rank  a_ent/q_ent\n", .{});
        for (dyn, 0..) |d, l| {
            std.debug.print("L{d:<3}  {s:<4}  {d:7.4}   {d:5.1}%   {d:7.4}    {d:7.2}   {d:6.1}  {d:5.3}   {d:7.4}    {d:6.2}   {d:4.2}/{d:4.2}\n", .{
                l,
                if (d.is_1d) "1D" else "2D",
                d.meanG(),
                d.deadGFrac() * 100.0,
                d.meanMu(),
                d.meanThetaDeg(),
                d.meanTau(),
                d.meanCommRatio(),
                d.final_h_rms,
                d.final_slot_eff_rank,
                d.meanAEnt(),
                d.meanQEnt(),
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "transport")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var prompt: []const u8 = "if (a) { b = a; }";
        var layer: usize = 3;
        var head: usize = 0;
        var w0 = false;
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--prompt") and i + 1 < args.len) {
                i += 1;
                prompt = args[i];
            } else if (std.mem.eql(u8, args[i], "--layer") and i + 1 < args.len) {
                i += 1;
                layer = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--head") and i + 1 < args.len) {
                i += 1;
                head = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--ablate-omega")) {
                w0 = true;
            }
        }
        var tr = try mech.transport.computeTransport2d(&mod, gpa, prompt, layer, head, .{ .ablate_omega = w0 });
        defer tr.deinit(gpa);
        std.debug.print("=== EXACT 2D HOUSEHOLDER TRANSPORT KERNEL (L{d} H{d}, T={d}, w0={}) ===\n", .{ tr.layer, tr.head, tr.T, w0 });
        std.debug.print("Exact identity max|y_raw - sum A*u| = {e:.2} | eff_rank = {d:.2}/{d} | nonlocal(>=4B) = {d:.1}% | peak offdiag = t={d}<-s={d} ({d:.1}%)\n", .{
            tr.max_recon_err, tr.eff_rank, tr.m_h, tr.nonlocal_mass_frac * 100.0, tr.peak_t, tr.peak_s, tr.peak_offdiag_ratio * 100.0,
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "patch")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var clean: []const u8 = "a=7; b=2; a=";
        var corrupt: []const u8 = "a=2; b=7; a=";
        var cb: u8 = '7';
        var xb: u8 = '2';
        var slot_layer: ?usize = null;
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--clean") and i + 1 < args.len) {
                i += 1;
                clean = args[i];
            } else if (std.mem.eql(u8, args[i], "--corrupt") and i + 1 < args.len) {
                i += 1;
                corrupt = args[i];
            } else if (std.mem.eql(u8, args[i], "--clean-byte") and i + 1 < args.len) {
                i += 1;
                cb = try parseByteArg(args[i]);
            } else if (std.mem.eql(u8, args[i], "--corrupt-byte") and i + 1 < args.len) {
                i += 1;
                xb = try parseByteArg(args[i]);
            } else if (std.mem.eql(u8, args[i], "--slot-layer") and i + 1 < args.len) {
                i += 1;
                slot_layer = try std.fmt.parseInt(usize, args[i], 10);
            }
        }
        var rep = try mech.patch.runCausalPatch(&mod, gpa, clean, corrupt, cb, xb);
        defer rep.deinit(gpa);
        std.debug.print("=== CAUSAL PATCHING & w=0 ABLATION ===\n", .{});
        std.debug.print("clean_ld={d:.4} | corrupt_ld={d:.4} | all_patched_ld={d:.4} | global_w0_ld={d:.4} (delta={d:.4})\n", .{
            rep.clean_ld, rep.corrupt_ld, rep.all_patched_ld, rep.omega0_clean_ld, rep.omega0_clean_ld - rep.clean_ld,
        });
        std.debug.print("Layer Type  PatchRec%   w=0_dLD   Zero_dLD\n", .{});
        for (0..mod.lay.L) |l| {
            std.debug.print("L{d:<3}  {s:<4}  {d:7.1}%  {d:8.4}  {d:8.4}\n", .{
                l, if (mod.lay.is1d(l)) "1D" else "2D", rep.layer_recovery[l] * 100.0, rep.layer_omega0_delta[l], rep.layer_zero_delta[l],
            });
        }
        if (slot_layer) |sl| {
            const slots = try mech.patch.runSlotAblationSweep(&mod, gpa, clean, cb, xb, sl);
            defer gpa.free(slots);
            std.debug.print("--- Leave-One-Slot-Out Ablation on 2D Layer L{d} (top impact) ---\n", .{sl});
            for (slots) |s_ab| {
                if (@abs(s_ab.delta_ld) >= 1.0e-3) {
                    std.debug.print("  H{d} slot {d:<2}: dLD={d:.4}\n", .{ s_ab.head, s_ab.slot, s_ab.delta_ld });
                }
            }
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "lineage")) {
        if (args.len < 4) {
            printUsage();
            return;
        }
        var parent = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer parent.deinit(gpa);
        var child = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[3], true);
        defer child.deinit(gpa);
        var prompt: []const u8 = "Quaternion Householder Network 4:1 dyadic expansion lineage check.";
        if (args.len >= 6 and std.mem.eql(u8, args[4], "--prompt")) prompt = args[5];
        var rep = try mech.spectral.analyzeLineage(&parent, &child, gpa, prompt);
        defer rep.deinit(gpa);
        std.debug.print("=== 4:1 DYADIC LINEAGE ({d}xL{d}xM{d} -> {d}xL{d}xM{d}) ===\n", .{
            rep.parent_lay.D, rep.parent_lay.L, rep.parent_lay.M, rep.child_lay.D, rep.child_lay.L, rep.child_lay.M,
        });
        std.debug.print("Lower strata: offdiag={d:.4} drift={d:.4} | Upper strata: offdiag={d:.4} drift={d:.4} | BPB: parent={d:.4} child={d:.4}\n", .{
            rep.lower_mean_offdiag, rep.lower_mean_drift, rep.upper_mean_offdiag, rep.upper_mean_drift, rep.parent_bpb, rep.child_bpb,
        });
        std.debug.print("Layer Stratum Type  LR_mult  W_out_off  HeadSlot_off  Drift_a  Drift_b\n", .{});
        for (rep.layers) |ll| {
            std.debug.print("L{d:<3}  {s:<6}  {s:<4}  {d:6.3}    {d:7.4}      {d:7.4}   {d:7.4}  {d:7.4}\n", .{
                ll.layer,
                if (ll.is_upper) "UPPER" else "LOWER",
                if (ll.is_1d) "1D" else "2D",
                ll.depth_lr_mult,
                ll.w_out_offdiag_frac,
                ll.head_slot_offdiag_frac,
                ll.diag_a_rel_drift,
                ll.diag_b_rel_drift,
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "suites")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var episodes: usize = 32;
        var sat_bytes: usize = 4096;
        var seed: u64 = 42;
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--episodes") and i + 1 < args.len) {
                i += 1;
                episodes = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--sat-bytes") and i + 1 < args.len) {
                i += 1;
                sat_bytes = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
                i += 1;
                seed = try std.fmt.parseInt(u64, args[i], 10);
            }
        }
        const rep = try mech.suites.runAllSuites(&mod, gpa, episodes, sat_bytes, seed);
        std.debug.print("=== MECHANISTIC STRESS SUITES ({d}xL{d}xM{d}, episodes={d}, seed={d}) ===\n", .{
            mod.lay.D, mod.lay.L, mod.lay.M, episodes, seed,
        });
        std.debug.print("1. MQAR-Capacity (N / m_h sweep):\n", .{});
        for (rep.capacity) |cp| {
            std.debug.print("   N={d:<2} ({d:4.2}x m_h): acc={d:5.1}% (w=0: {d:5.1}%) margin={d:.3}\n", .{
                cp.n_pairs, cp.load_ratio, cp.acc * 100.0, cp.acc_w0 * 100.0, cp.mean_margin,
            });
        }
        std.debug.print("2. MQAR-Update (mutable overwrite): acc_latest={d:5.1}% (w=0: {d:5.1}%) stale_intrusion={d:5.1}% margin(new-old)={d:.3} (w=0: {d:.3})\n", .{
            rep.update.acc_latest * 100.0, rep.update.acc_latest_w0 * 100.0, rep.update.stale_intrusion_rate * 100.0, rep.update.mean_update_margin, rep.update.mean_update_margin_w0,
        });
        std.debug.print("3. Dyck-4 brackets:  acc={d:5.1}% (w=0: {d:5.1}%) bpb={d:.3} (w=0: {d:.3})\n", .{
            rep.dyck4.acc * 100.0, rep.dyck4.acc_w0 * 100.0, rep.dyck4.bpb, rep.dyck4.bpb_w0,
        });
        std.debug.print("4. Induction copy:   acc={d:5.1}% (w=0: {d:5.1}%) bpb={d:.3} (w=0: {d:.3})\n", .{
            rep.induction.acc * 100.0, rep.induction.acc_w0 * 100.0, rep.induction.bpb, rep.induction.bpb_w0,
        });
        std.debug.print("5. S5 multi-gen:     acc={d:5.1}% (w=0: {d:5.1}%) bpb={d:.3} (w=0: {d:.3})\n", .{
            rep.s5_multi.acc * 100.0, rep.s5_multi.acc_w0 * 100.0, rep.s5_multi.bpb, rep.s5_multi.bpb_w0,
        });
        std.debug.print("6. Saturation ({d} B): finite={} max_bpb={d:.3} 1D_rms={d:.4} 2D_rms={d:.4} dead_g={d:.1}% 2D_eff_rank={d:.2}/{d}\n", .{
            rep.saturation.stream_bytes, rep.saturation.all_finite, rep.saturation.max_bpb, rep.saturation.mean_1d_rms, rep.saturation.mean_2d_rms, rep.saturation.mean_dead_g_frac * 100.0, rep.saturation.mean_2d_eff_rank, mod.lay.mHead(),
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "serve")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        var port: u16 = 8792;
        if (args.len >= 5 and std.mem.eql(u8, args[3], "--port")) port = try std.fmt.parseInt(u16, args[4], 10);
        try mech.serve.runServer(&mod, gpa, io, port);
        return;
    }

    printUsage();
}
