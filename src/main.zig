//! `qhn-mech` CLI — Mechanistic Interpretability Suite for Quaternion Householder Networks.

const std = @import("std");
const qhn = @import("qhn");
const mech = @import("qhn_mech");

fn printUsage() void {
    std.debug.print(
        \\Usage: qhn-mech <command> [args]
        \\  spectral  <ckpt.safetensors>
        \\  lens      <ckpt.safetensors> [--prompt <str>] [--target <byte>] [--ablate-omega]
        \\  dynamics  <ckpt.safetensors> [--prompt <str> | --input <file>] [--ablate-omega]
        \\  transport <ckpt.safetensors> [--prompt <str>] [--layer <2d_l>] [--head <0..3>] [--ablate-omega]
        \\  patch     <ckpt.safetensors> [--clean <str>] [--corrupt <str>] [--clean-byte <c>] [--corrupt-byte <c>] [--slot-layer <2d_l>] [--grid]
        \\  lineage   <parent.safetensors> <child.safetensors> [--prompt <str>]
        \\  suites    <ckpt.safetensors> [--episodes <N>] [--sat-bytes <N>] [--seed <U>]
        \\  probe     <ckpt.safetensors> [--target bracket-depth|delimiter-top|in-string|indent-level|utf8-phase|byte-class] [--layer <L>] [--site residual|layer_out|state_1d] [--input <file> | --prompt <str>] [--epochs <N>]
        \\  sae       <ckpt.safetensors> [--layer <L>] [--expansion <4>] [--k <8>] [--epochs <16>] [--input <file> | --prompt <str>]
        \\  circuit   <ckpt.safetensors> [--prompt <str>] [--target <c>] [--foil <c>] [--keep <0.90>]
        \\  serve     <ckpt.safetensors> [--port <8792>]
        \\
    , .{});
}

fn argStr(args: []const []const u8, flag: []const u8, default: []const u8) []const u8 {
    for (0..args.len) |i| if (std.mem.eql(u8, args[i], flag) and i + 1 < args.len) return args[i + 1];
    return default;
}

fn argOpt(args: []const []const u8, flag: []const u8) ?[]const u8 {
    for (0..args.len) |i| if (std.mem.eql(u8, args[i], flag) and i + 1 < args.len) return args[i + 1];
    return null;
}

fn argFlag(args: []const []const u8, flag: []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, flag)) return true;
    return false;
}

fn argInt(comptime T: type, args: []const []const u8, flag: []const u8, default: T) !T {
    return if (argOpt(args, flag)) |s| try std.fmt.parseInt(T, s, 0) else default;
}

fn parseByteArg(s: []const u8) !u8 {
    return if (s.len == 1) s[0] else try std.fmt.parseInt(u8, s, 0);
}

fn argByte(args: []const []const u8, flag: []const u8, default: u8) !u8 {
    return if (argOpt(args, flag)) |s| try parseByteArg(s) else default;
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

fn readDataOpt(gpa: std.mem.Allocator, io: std.Io, args: []const []const u8, fallback: []const u8) !struct { buf: ?[]u8, slice: []const u8 } {
    if (argOpt(args, "--input")) |fp| {
        const b = try std.Io.Dir.cwd().readFileAlloc(io, fp, gpa, .limited(256 * 1024));
        return .{ .buf = b, .slice = b };
    }
    return .{ .buf = null, .slice = argStr(args, "--prompt", fallback) };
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
                l.layer, if (l.is_1d) "1D" else "2D", l.depth_lr_mult, l.w_in_fro, l.w_out_fro, l.w_out_srank_ratio, l.bias_mean_g, l.bias_dead_g_frac * 100.0, l.bias_mean_tau_or_alpha, l.w_out_offdiag_frac, l.head_slot_offdiag_frac,
            });
        }
    } else if (std.mem.eql(u8, cmd, "lens")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const prompt = argStr(args, "--prompt", "if (a) { b = a; }");
        const target = try argByte(args, "--target", '\n');
        const w0 = argFlag(args, "--ablate-omega");
        var res = try mech.trace.computeLogitLens(&mod, gpa, prompt, target, .{ .ablate_omega = w0 });
        defer res.deinit(gpa);
        var b1: [6]u8 = undefined;
        var b2: [6]u8 = undefined;
        std.debug.print("=== BYTE LOGIT LENS & EXACT DLA (pred={s}, target={s}, w0={}) ===\n", .{ fmtByte(res.pred_byte, &b1), fmtByte(res.target_byte, &b2), w0 });
        std.debug.print("Conservation: sum(DLA_tgt)={d:.6} vs final_logit[tgt]={d:.6} (err={e:.2})\nStage   Top   TopP%   Ent(b)  TgtRank  DLA(tgt)  DLA(pred)\n", .{
            res.dla_sum_target, res.final_logits[target], @abs(res.dla_sum_target - res.final_logits[target]),
        });
        for (res.layers, 0..) |ll, idx| {
            var tb: [6]u8 = undefined;
            if (idx == 0) {
                std.debug.print("Embed   {s:<5} {d:5.1}%  {d:6.3}  #{d:<6}  {d:8.4}  {d:8.4}\n", .{ fmtByte(ll.top_byte, &tb), ll.top_prob * 100.0, ll.entropy_bits, ll.target_rank, ll.dla_target, ll.dla_pred });
            } else {
                std.debug.print("L{d:<6} {s:<5} {d:5.1}%  {d:6.3}  #{d:<6}  {d:8.4}  {d:8.4}\n", .{ idx - 1, fmtByte(ll.top_byte, &tb), ll.top_prob * 100.0, ll.entropy_bits, ll.target_rank, ll.dla_target, ll.dla_pred });
            }
        }
    } else if (std.mem.eql(u8, cmd, "dynamics")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const src = try readDataOpt(gpa, io, args, "Quaternion Householder Network: non-Abelian Cayley oscillators & 2D associative memory.");
        defer if (src.buf) |b| gpa.free(b);
        const w0 = argFlag(args, "--ablate-omega");
        const dyn = try mech.trace.collectDynamics(&mod, gpa, src.slice, .{ .ablate_omega = w0 });
        defer gpa.free(dyn);
        std.debug.print("=== DYNAMICS & g^2 DEAD-ZONE AUDIT ({d} bytes, w0={}) ===\nLayer Type  mean|g|  dead_g%  mean|mu|  theta(deg)  tau(B)  comm   ||h||_rms  2D_rank  a_ent/q_ent\n", .{ src.slice.len, w0 });
        for (dyn, 0..) |d, l| {
            std.debug.print("L{d:<3}  {s:<4}  {d:7.4}   {d:5.1}%   {d:7.4}    {d:7.2}   {d:6.1}  {d:5.3}   {d:7.4}    {d:6.2}   {d:4.2}/{d:4.2}\n", .{
                l, if (d.is_1d) "1D" else "2D", d.meanG(), d.deadGFrac() * 100.0, d.meanMu(), d.meanThetaDeg(), d.meanTau(), d.meanCommRatio(), d.final_h_rms, d.final_slot_eff_rank, d.meanAEnt(), d.meanQEnt(),
            });
        }
    } else if (std.mem.eql(u8, cmd, "transport")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const prompt = argStr(args, "--prompt", "if (a) { b = a; }");
        const layer = try argInt(usize, args, "--layer", 3);
        const head = try argInt(usize, args, "--head", 0);
        const w0 = argFlag(args, "--ablate-omega");
        var tr = try mech.transport.computeTransport2d(&mod, gpa, prompt, layer, head, .{ .ablate_omega = w0 });
        defer tr.deinit(gpa);
        std.debug.print("=== EXACT 2D HOUSEHOLDER TRANSPORT KERNEL (L{d} H{d}, T={d}, w0={}) ===\n", .{ tr.layer, tr.head, tr.T, w0 });
        std.debug.print("Exact identity max|y_raw - sum A*u| = {e:.2} | eff_rank = {d:.2}/{d} | nonlocal(>=4B) = {d:.1}% | peak offdiag = t={d}<-s={d} ({d:.1}%)\n", .{
            tr.max_recon_err, tr.eff_rank, tr.m_h, tr.nonlocal_mass_frac * 100.0, tr.peak_t, tr.peak_s, tr.peak_offdiag_ratio * 100.0,
        });
    } else if (std.mem.eql(u8, cmd, "patch")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const clean = argStr(args, "--clean", "a=7; b=2; a=");
        const corrupt = argStr(args, "--corrupt", "a=2; b=7; a=");
        const cb = try argByte(args, "--clean-byte", '7');
        const xb = try argByte(args, "--corrupt-byte", '2');
        var rep = try mech.patch.runCausalPatch(&mod, gpa, clean, corrupt, cb, xb);
        defer rep.deinit(gpa);
        std.debug.print("=== CAUSAL PATCHING & w=0 ABLATION ===\nclean_ld={d:.4} | corrupt_ld={d:.4} | all_patched_ld={d:.4} | global_w0_ld={d:.4} (delta={d:.4})\nLayer Type  PatchRec%   w=0_dLD   Zero_dLD\n", .{
            rep.clean_ld, rep.corrupt_ld, rep.all_patched_ld, rep.omega0_clean_ld, rep.omega0_clean_ld - rep.clean_ld,
        });
        for (0..mod.lay.L) |l| {
            std.debug.print("L{d:<3}  {s:<4}  {d:7.1}%  {d:8.4}  {d:8.4}\n", .{
                l, if (mod.lay.is1d(l)) "1D" else "2D", rep.layer_recovery[l] * 100.0, rep.layer_omega0_delta[l], rep.layer_zero_delta[l],
            });
        }
        if (argOpt(args, "--slot-layer")) |sls| {
            const sl = try std.fmt.parseInt(usize, sls, 10);
            const slots = try mech.patch.runSlotAblationSweep(&mod, gpa, clean, cb, xb, sl);
            defer gpa.free(slots);
            std.debug.print("--- Leave-One-Slot-Out Ablation on 2D Layer L{d} ---\n", .{sl});
            for (slots) |sa| if (@abs(sa.delta_ld) >= 1.0e-3) std.debug.print("  H{d} slot {d:<2}: dLD={d:.4}\n", .{ sa.head, sa.slot, sa.delta_ld });
        }
        if (argFlag(args, "--grid")) {
            const grid = try mech.patch.runLayerPosGrid(&mod, gpa, clean, corrupt, cb, xb);
            defer gpa.free(grid);
            std.debug.print("--- Layer x Position Patch Recovery (%) ---\n", .{});
            for (0..mod.lay.L) |l| {
                std.debug.print("L{d:<2}:", .{l});
                for (0..clean.len) |pos| std.debug.print(" {d:5.0}%", .{grid[l * clean.len + pos] * 100.0});
                std.debug.print("\n", .{});
            }
        }
    } else if (std.mem.eql(u8, cmd, "lineage") and args.len >= 4) {
        var parent = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer parent.deinit(gpa);
        var child = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[3], true);
        defer child.deinit(gpa);
        const prompt = argStr(args, "--prompt", "Quaternion Householder Network 4:1 dyadic expansion lineage check.");
        var rep = try mech.spectral.analyzeLineage(&parent, &child, gpa, prompt);
        defer rep.deinit(gpa);
        std.debug.print("=== 4:1 DYADIC LINEAGE ({d}xL{d}xM{d} -> {d}xL{d}xM{d}) ===\nLower: offdiag={d:.4} drift={d:.4} | Upper: offdiag={d:.4} drift={d:.4} | BPB: parent={d:.4} child={d:.4}\nLayer Stratum Type  LR_mult  W_out_off  HeadSlot_off  Drift_a  Drift_b\n", .{
            rep.parent_lay.D, rep.parent_lay.L, rep.parent_lay.M, rep.child_lay.D, rep.child_lay.L, rep.child_lay.M, rep.lower_mean_offdiag, rep.lower_mean_drift, rep.upper_mean_offdiag, rep.upper_mean_drift, rep.parent_bpb, rep.child_bpb,
        });
        for (rep.layers) |ll| {
            std.debug.print("L{d:<3}  {s:<6}  {s:<4}  {d:6.3}    {d:7.4}      {d:7.4}   {d:7.4}  {d:7.4}\n", .{
                ll.layer, if (ll.is_upper) "UPPER" else "LOWER", if (ll.is_1d) "1D" else "2D", ll.depth_lr_mult, ll.w_out_offdiag_frac, ll.head_slot_offdiag_frac, ll.diag_a_rel_drift, ll.diag_b_rel_drift,
            });
        }
    } else if (std.mem.eql(u8, cmd, "suites")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const episodes = try argInt(usize, args, "--episodes", 32);
        const sat_bytes = try argInt(usize, args, "--sat-bytes", 4096);
        const seed = try argInt(u64, args, "--seed", 42);
        const rep = try mech.suites.runAllSuites(&mod, gpa, episodes, sat_bytes, seed);
        std.debug.print("=== MECHANISTIC STRESS SUITES ({d}xL{d}xM{d}, episodes={d}, seed={d}) ===\n1. MQAR-Capacity (N / m_h sweep):\n", .{ mod.lay.D, mod.lay.L, mod.lay.M, episodes, seed });
        for (rep.capacity) |cp| std.debug.print("   N={d:<2} ({d:4.2}x m_h): acc={d:5.1}% (w=0: {d:5.1}%) margin={d:.3}\n", .{ cp.n_pairs, cp.load_ratio, cp.acc * 100.0, cp.acc_w0 * 100.0, cp.mean_margin });
        std.debug.print("2. MQAR-Update:      acc_latest={d:5.1}% (w=0: {d:5.1}%) stale={d:5.1}% margin={d:.3} (w=0: {d:.3})\n", .{ rep.update.acc_latest * 100.0, rep.update.acc_latest_w0 * 100.0, rep.update.stale_intrusion_rate * 100.0, rep.update.mean_update_margin, rep.update.mean_update_margin_w0 });
        std.debug.print("3. Dyck-4 brackets:  acc={d:5.1}% (w=0: {d:5.1}%) bpb={d:.3} (w=0: {d:.3})\n", .{ rep.dyck4.acc * 100.0, rep.dyck4.acc_w0 * 100.0, rep.dyck4.bpb, rep.dyck4.bpb_w0 });
        std.debug.print("4. Induction copy:   acc={d:5.1}% (w=0: {d:5.1}%) bpb={d:.3} (w=0: {d:.3})\n", .{ rep.induction.acc * 100.0, rep.induction.acc_w0 * 100.0, rep.induction.bpb, rep.induction.bpb_w0 });
        std.debug.print("5. S5 multi-gen:     acc={d:5.1}% (w=0: {d:5.1}%) bpb={d:.3} (w=0: {d:.3})\n", .{ rep.s5_multi.acc * 100.0, rep.s5_multi.acc_w0 * 100.0, rep.s5_multi.bpb, rep.s5_multi.bpb_w0 });
        std.debug.print("6. Saturation ({d} B): finite={} max_bpb={d:.3} 1D_rms={d:.4} 2D_rms={d:.4} dead_g={d:.1}% 2D_eff_rank={d:.2}/{d}\n", .{ rep.saturation.stream_bytes, rep.saturation.all_finite, rep.saturation.max_bpb, rep.saturation.mean_1d_rms, rep.saturation.mean_2d_rms, rep.saturation.mean_dead_g_frac * 100.0, rep.saturation.mean_2d_eff_rank, mod.lay.mHead() });
    } else if (std.mem.eql(u8, cmd, "probe")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const tgt = try mech.probe.TargetKind.parse(argStr(args, "--target", "bracket-depth"));
        const layer = try argInt(usize, args, "--layer", mod.lay.L - 1);
        const site_s = argStr(args, "--site", "residual");
        const site: mech.trace.CaptureSite = if (std.mem.eql(u8, site_s, "layer_out")) .layer_out else if (std.mem.eql(u8, site_s, "state_1d")) .state_1d else .residual;
        const epochs = try argInt(usize, args, "--epochs", 40);
        const src = try readDataOpt(gpa, io, args, "fn f(a) { if (a[0] == \"hi\") { return [1, (2 + 3)]; } }\nfn g(b) { while (b < 9) { b = b + 1; } }\n");
        defer if (src.buf) |b| gpa.free(b);
        var rep = try mech.probe.runProbeStudy(&mod, gpa, src.slice, layer, site, tgt, epochs, 42);
        defer rep.deinit(gpa);
        std.debug.print("=== STATE PROBE ({s}, L{d}, {s}, N={d}+{d}, C={d}) ===\n", .{ @tagName(rep.target), rep.layer, @tagName(rep.site), rep.n_train, rep.n_val, rep.n_classes });
        std.debug.print("train_acc={d:5.1}% | val_acc={d:5.1}% | ctrl_shuf={d:5.1}% | selectivity={d:5.1}% | w=0_val_acc={d:5.1}% (drop={d:5.1}%)\n", .{
            rep.train_acc * 100.0, rep.val_acc * 100.0, rep.ctrl_val_acc * 100.0, rep.selectivity * 100.0, rep.omega0_val_acc * 100.0, (rep.val_acc - rep.omega0_val_acc) * 100.0,
        });
        std.debug.print("Ancestral T1 subspace energy:", .{});
        for (rep.subspace_energy, 0..) |e, si| std.debug.print(" sub[{d}]={d:4.1}%", .{ si, e * 100.0 });
        std.debug.print("\n", .{});
    } else if (std.mem.eql(u8, cmd, "sae")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const layer = try argInt(usize, args, "--layer", mod.lay.L - 1);
        const exp = try argInt(usize, args, "--expansion", 4);
        const k = try argInt(usize, args, "--k", 8);
        const epochs = try argInt(usize, args, "--epochs", 16);
        const src = try readDataOpt(gpa, io, args, "Quaternion Householder Network: if (a) { b = a; } else { c = [1, 2, 3]; }\nfn step(x) { return x + 1; }\n");
        defer if (src.buf) |b| gpa.free(b);
        var res = try mech.sae.runSaeStudy(&mod, gpa, src.slice, layer, exp, k, epochs, 42);
        defer res.sae.deinit(gpa);
        defer res.report.deinit(gpa);
        const r = res.report;
        std.debug.print("=== TOP-K SAE (L{d}, D={d}, F={d}, K={d}) ===\nMSE: {d:.5} -> {d:.5} | R^2={d:.4} | L0={d:.2} | dead={d:4.1}% | splice BPB: {d:.4} -> {d:.4} (delta={d:.4})\n", .{
            r.layer, r.D, r.F, r.K, r.init_mse, r.final_mse, r.r2, r.mean_l0, r.dead_frac * 100.0, r.base_bpb, r.spliced_bpb, r.delta_bpb,
        });
        std.debug.print("Feat   Fires  MaxAct  PeakPos  Promotes       Suppresses\n", .{});
        for (r.top_features) |fc| {
            var b1: [6]u8 = undefined;
            var b2: [6]u8 = undefined;
            std.debug.print("#{d:<5} {d:<6} {d:6.2}  @{d:<7} {s:<5}({d:5.2})  {s:<5}({d:5.2})\n", .{
                fc.feature, fc.fire_count, fc.max_act, fc.peak_pos, fmtByte(fc.top_promoted, &b1), fc.top_promoted_logit, fmtByte(fc.top_suppressed, &b2), fc.top_suppressed_logit,
            });
        }
    } else if (std.mem.eql(u8, cmd, "circuit")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        const prompt = argStr(args, "--prompt", "a=7; b=2; a=");
        const tb = try argByte(args, "--target", '7');
        const fb = try argByte(args, "--foil", '2');
        const keep: f32 = if (argOpt(args, "--keep")) |ks| try std.fmt.parseFloat(f32, ks) else 0.90;
        var rep = try mech.circuit.discoverCircuit(&mod, gpa, prompt, tb, fb, keep);
        defer rep.deinit(gpa);
        std.debug.print("=== CIRCUIT DISCOVERY ({d}xL{d}xM{d}, keep>={d:.0}%) ===\n", .{ mod.lay.D, mod.lay.L, mod.lay.M, keep * 100.0 });
        std.debug.print("Minimal subgraph: {d}/{d} layers kept | base_ld={d:.4} -> pruned_ld={d:.4} | 2D->2D edges={d} (max_cross_subspace={d:.5})\n", .{
            rep.kept_layers, rep.total_layers, rep.base_ld, rep.pruned_ld, rep.edges.len, rep.max_cross_subspace,
        });
        for (0..mod.lay.L) |l| {
            const kept = (l >= 64) or (((rep.ablate_layer_mask >> @intCast(l)) & 1) == 0);
            if (kept) std.debug.print("  KEEP L{d:<2} ({s}) head_ablate_mask=0x{x:0>1}\n", .{ l, if (mod.lay.is1d(l)) "1D" else "2D", rep.ablate_head_mask[l] });
        }
        for (rep.edges) |e| {
            if (@max(e.v_comp, @max(e.k_comp, e.q_comp)) >= 0.05) {
                std.debug.print("  EDGE L{d}H{d} -> L{d}H{d}: V={d:.3} K={d:.3} Q={d:.3} cross={d:.4}\n", .{ e.src_layer, e.src_head, e.dst_layer, e.dst_head, e.v_comp, e.k_comp, e.q_comp, e.cross_subspace_comp });
            }
        }
    } else if (std.mem.eql(u8, cmd, "serve")) {
        var mod = try qhn.cpu.CpuModel.loadCkpt(gpa, io, args[2], true);
        defer mod.deinit(gpa);
        try mech.serve.runServer(&mod, gpa, io, try argInt(u16, args, "--port", 8792));
    } else {
        printUsage();
    }
}
