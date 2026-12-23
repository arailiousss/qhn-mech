const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const enable_cuda = b.option(bool, "cuda", "Enable optional CUDA bindings in qhn (default: false)") orelse false;

    const qhn_mod = b.dependency("qhn", .{
        .target = target,
        .optimize = optimize,
        .cuda = enable_cuda,
    }).module("qhn");

    const lib_mod = b.addModule("qhn_mech", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qhn", .module = qhn_mod }},
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qhn", .module = qhn_mod },
            .{ .name = "qhn_mech", .module = lib_mod },
        },
    });
    b.installArtifact(b.addExecutable(.{ .name = "qhn-mech", .root_module = exe_mod }));

    const tests = b.addTest(.{ .root_module = lib_mod });
    b.getInstallStep().dependOn(&tests.step);
    b.step("test", "Run qhn-mech mathematical verification & unit tests").dependOn(&b.addRunArtifact(tests).step);
}
