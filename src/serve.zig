//! Zero-dependency pure-Zig HTTP microscope (`qhn-mech serve <ckpt.safetensors> [--port 8792]`).

const std = @import("std");
const qhn = @import("qhn");
const cpu = qhn.cpu;
const trace = @import("trace.zig");
const transport = @import("transport.zig");
const spectral = @import("spectral.zig");
const patch = @import("patch.zig");

const UI_HTML = @embedFile("ui.html");

fn hexVal(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

fn urlDecode(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] == '+') {
            try out.append(gpa, ' ');
        } else if (raw[i] == '%' and i + 2 < raw.len) {
            if (hexVal(raw[i + 1])) |hi| {
                if (hexVal(raw[i + 2])) |lo| {
                    try out.append(gpa, (hi << 4) | lo);
                    i += 2;
                    continue;
                }
            }
            try out.append(gpa, raw[i]);
        } else {
            try out.append(gpa, raw[i]);
        }
    }
    return out.toOwnedSlice(gpa);
}

fn queryParam(qs: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, qs, '&');
    while (it.next()) |kv| {
        if (std.mem.indexOfScalar(u8, kv, '=')) |eq| {
            if (std.mem.eql(u8, kv[0..eq], key)) return kv[eq + 1 ..];
        }
    }
    return null;
}

fn sendResponse(w: *std.Io.Writer, ctype: []const u8, body: []const u8) void {
    w.print(
        "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ ctype, body.len },
    ) catch return;
    w.writeAll(body) catch return;
    w.flush() catch {};
}

pub fn runServer(model: *const cpu.CpuModel, gpa: std.mem.Allocator, io: std.Io, port: u16) !void {
    var spec = try spectral.analyzeSpectrum(model, gpa);
    defer spec.deinit(gpa);

    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", port);
    var srv = try addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    std.debug.print("[qhn-mech] live microscope serving on http://127.0.0.1:{d} ({d}xL{d}xM{d})\n", .{
        port, model.lay.D, model.lay.L, model.lay.M,
    });

    var rbuf: [4096]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    while (true) {
        var stream = srv.accept(io) catch continue;
        defer stream.close(io);
        var r = stream.reader(io, &rbuf);
        const req_bytes = r.interface.peekGreedy(1) catch continue;
        const line_end = std.mem.indexOfScalar(u8, req_bytes, '\r') orelse req_bytes.len;
        const first_line = req_bytes[0..line_end];
        var parts = std.mem.splitScalar(u8, first_line, ' ');
        _ = parts.next();
        const target_url = parts.next() orelse "/";

        var w = stream.writer(io, &wbuf);
        if (std.mem.eql(u8, target_url, "/")) {
            sendResponse(&w.interface, "text/html; charset=utf-8", UI_HTML);
        } else if (std.mem.startsWith(u8, target_url, "/api/info")) {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(gpa);
            try buf.print(gpa, "{{\"D\":{d},\"L\":{d},\"M\":{d},\"n_total\":{d},\"opt_step\":{d},\"mean_srank_ratio\":{d:.6}}}", .{
                model.lay.D, model.lay.L, model.lay.M, model.lay.n_total, model.opt_step, spec.mean_wout_srank_ratio,
            });
            sendResponse(&w.interface, "application/json", buf.items);
        } else if (std.mem.startsWith(u8, target_url, "/api/analyze")) {
            const qm = std.mem.indexOfScalar(u8, target_url, '?');
            const qs = if (qm) |idx| target_url[idx + 1 ..] else "";
            const raw_p = queryParam(qs, "prompt") orelse "if (a) { b = a; }";
            const prompt_full = urlDecode(gpa, raw_p) catch continue;
            defer gpa.free(prompt_full);
            const prompt = if (prompt_full.len == 0) "a" else prompt_full[0..@min(prompt_full.len, 64)];
            const tgt_b: u8 = if (queryParam(qs, "target")) |ts| std.fmt.parseInt(u8, ts, 10) catch ' ' else ' ';
            const layer_req: usize = if (queryParam(qs, "layer")) |ls| std.fmt.parseInt(usize, ls, 10) catch 3 else 3;
            const layer = if (layer_req < model.lay.L and !model.lay.is1d(layer_req)) layer_req else 3;
            const head: usize = @min(qhn.ckpt.H_2D - 1, if (queryParam(qs, "head")) |hs| std.fmt.parseInt(usize, hs, 10) catch 0 else 0);
            const w0 = if (queryParam(qs, "w0")) |ws| std.mem.eql(u8, ws, "1") else false;
            const iv = trace.Intervention{ .ablate_omega = w0 };

            var lens = trace.computeLogitLens(model, gpa, prompt, tgt_b, iv) catch continue;
            defer lens.deinit(gpa);
            const dyn = trace.collectDynamics(model, gpa, prompt, iv) catch continue;
            defer gpa.free(dyn);
            var tr = transport.computeTransport2d(model, gpa, prompt, layer, head, iv) catch continue;
            defer tr.deinit(gpa);

            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.print(gpa, "{{\"lens\":{{\"pred_byte\":{d},\"target_byte\":{d},\"dla_sum_target\":{d:.6},\"final_target_logit\":{d:.6},\"layers\":[", .{
                lens.pred_byte, lens.target_byte, lens.dla_sum_target, lens.final_logits[tgt_b],
            });
            for (lens.layers, 0..) |ll, i| {
                if (i > 0) try out.append(gpa, ',');
                try out.print(gpa, "{{\"top_byte\":{d},\"top_prob\":{d:.5},\"entropy_bits\":{d:.4},\"target_rank\":{d},\"dla_target\":{d:.5},\"dla_pred\":{d:.5}}}", .{
                    ll.top_byte, ll.top_prob, ll.entropy_bits, ll.target_rank, ll.dla_target, ll.dla_pred,
                });
            }
            try out.appendSlice(gpa, "]},\"dynamics\":[");
            for (dyn, 0..) |dy, i| {
                if (i > 0) try out.append(gpa, ',');
                try out.print(gpa, "{{\"is_1d\":{},\"mean_g\":{d:.5},\"dead_g_frac\":{d:.5},\"mean_mu\":{d:.5},\"mean_theta\":{d:.3},\"mean_tau\":{d:.3},\"comm_ratio\":{d:.5},\"final_rms\":{d:.5},\"eff_rank\":{d:.4}}}", .{
                    dy.is_1d, dy.meanG(), dy.deadGFrac(), dy.meanMu(), dy.meanThetaDeg(), dy.meanTau(), dy.meanCommRatio(), dy.final_h_rms, dy.final_slot_eff_rank,
                });
            }
            try out.print(gpa, "],\"transport\":{{\"T\":{d},\"layer\":{d},\"head\":{d},\"m_h\":{d},\"eff_rank\":{d:.4},\"max_recon_err\":{e:.3},\"nonlocal_mass_frac\":{d:.5},\"peak_offdiag_ratio\":{d:.5},\"peak_t\":{d},\"peak_s\":{d},\"A_mag\":[", .{
                tr.T, tr.layer, tr.head, tr.m_h, tr.eff_rank, tr.max_recon_err, tr.nonlocal_mass_frac, tr.peak_offdiag_ratio, tr.peak_t, tr.peak_s,
            });
            for (tr.A_mag, 0..) |v, i| {
                if (i > 0) try out.append(gpa, ',');
                try out.print(gpa, "{d:.5}", .{v});
            }
            try out.appendSlice(gpa, "],\"slot_norms\":[");
            for (tr.slot_norms, 0..) |v, i| {
                if (i > 0) try out.append(gpa, ',');
                try out.print(gpa, "{d:.5}", .{v});
            }
            try out.appendSlice(gpa, "]}}");
            sendResponse(&w.interface, "application/json", out.items);
        } else if (std.mem.startsWith(u8, target_url, "/api/patch")) {
            const qm = std.mem.indexOfScalar(u8, target_url, '?');
            const qs = if (qm) |idx| target_url[idx + 1 ..] else "";
            const c_full = urlDecode(gpa, queryParam(qs, "clean") orelse "a=7; b=2; a=") catch continue;
            defer gpa.free(c_full);
            const x_full = urlDecode(gpa, queryParam(qs, "corrupt") orelse "a=2; b=7; a=") catch continue;
            defer gpa.free(x_full);
            const n = @min(@min(c_full.len, x_full.len), 48);
            if (n == 0) continue;
            const cb: u8 = if (queryParam(qs, "cb")) |s| std.fmt.parseInt(u8, s, 10) catch '7' else '7';
            const xb: u8 = if (queryParam(qs, "xb")) |s| std.fmt.parseInt(u8, s, 10) catch '2' else '2';
            var pr = patch.runCausalPatch(model, gpa, c_full[0..n], x_full[0..n], cb, xb) catch continue;
            defer pr.deinit(gpa);
            const grid = patch.runLayerPosGrid(model, gpa, c_full[0..n], x_full[0..n], cb, xb) catch continue;
            defer gpa.free(grid);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.print(gpa, "{{\"L\":{d},\"T\":{d},\"clean_ld\":{d:.5},\"corrupt_ld\":{d:.5},\"w0_ld\":{d:.5},\"grid\":[", .{
                model.lay.L, n, pr.clean_ld, pr.corrupt_ld, pr.omega0_clean_ld,
            });
            for (grid, 0..) |v, i| {
                if (i > 0) try out.append(gpa, ',');
                try out.print(gpa, "{d:.4}", .{v});
            }
            try out.appendSlice(gpa, "]}");
            sendResponse(&w.interface, "application/json", out.items);
        } else {
            sendResponse(&w.interface, "text/plain", "Not Found");
        }
    }
}
