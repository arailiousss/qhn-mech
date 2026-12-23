# `qhn-mech` — Mechanistic Interpretability Suite for QHN

[![CI](https://github.com/arailiousss/qhn-mech/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-mech/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Pure-Zig, zero-Python, zero-libc mechanistic interpretability microscope for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network) (`T1` → `T4`).**  
Imports frozen `qhn` (`v0.1.0`) via `build.zig.zon` with zero edits to core `qhn`, enforced `zig fmt --check`, and a hard **`<= 3,500` Zig LoC** ceiling (currently **`3,483 / 3,500` LoC**).

---

## Why QHN Interpretability Is Exact

Rather than approximating attention or dissecting opaque MLPs, `qhn-mech` instruments QHN's explicit geometric operators directly:

- **Exact 2D Householder Transport Kernel (`transport`):** Computes the closed-form quaternion transport matrix $A_{t,s}^{(h)} \in \mathbb{H}$ from source byte $s \le t$ to query byte $t$ across `H = 4` associative memory heads — QHN's exact "attention map", verified algebraically to satisfy $\sum_{s \le t} A_{t,s}^{(h)} \cdot_{\mathbb{H}} u_s^{(h)} = y_{\text{raw},t}^{(h)}$ (`< 1e-5`).
- **Byte-Level Logit Lens & Exact Direct Logit Attribution (`lens`):** Projects every residual stream $x_0 \dots x_L$ through `RMSNorm → E^T` (`256` byte classes) and verifies exact additive conservation $\mathrm{DLA}_{\text{embed}} + \sum_{l=0}^{L-1} \mathrm{DLA}_l = \mathrm{logits}$ (`< 1e-5`).
- **Surgical Causal Patching & Commutative Ablation (`patch`):** Supports clean→corrupt layer patching, full **`Layer × Position` (`L × T`) patching grids (`--grid`)**, leave-one-slot-out `2D` memory ablation (`4 × m_h` slots), ancestral `256`-wide subspace ablation, and **global / per-layer $\mathbf{w} = \mathbf{0}$ commutative ablation** (isolating non-Abelian $\mathrm{SU}(2)$ state tracking while leaving Cayley damping $g$ intact).
- **1D/2D Dynamical Telemetry & $g^2$ Dead-Zone Audit (`dynamics`, `spectral`):** Measures per-layer `|g|`, dead-channel fraction (`|g| < 1e-3`, where $\partial(g^2)/\partial g = 2g$ vanishes), $|\mu|$, $|\gamma|$, $\mathrm{SU}(2)$ angular velocity $\theta$, effective half-life $\tau = -1/\ln|\mu|$ (`8`-bin timescale histogram), live commutator ratio $\|\mu h - h \mu\| / (\|\mu\|\|h\|)$, `2D` address/query entropy, and `H_t` participation-ratio effective rank.
- **`4:1` Dyadic Expansion Lineage (`lineage`):** Maps parent `T_k` checkpoints into expanded `T_{k+1}` children (`expandBlockDiagVH`), tracking per-stratum ($\varphi^{-\text{age}_l}$) off-diagonal cross-talk $\|W_{\text{off}}\|_F / \|W\|_F$, head-internal slot migration (`[0..m_h/2)` vs. `[m_h/2..m_h)`), diagonal parameter drift, and behavioral BPB delta.
- **Zero-Data Deterministic Mechanistic Stress Suites (`suites`):** Built-in multi-seed probes paired with $\mathbf{w} = \mathbf{0}$ controls:
  1. **`MQAR-Capacity`** (sweeps stored associations $N / m_h \in [0.25, 1.5]$ to measure retrieval capacity & interference)
  2. **`MQAR-Update`** (mutable key-value overwrite testing Householder erasure vs. stale intrusion)
  3. **`Dyck-4`** (nested bracket closure across depths `2–8`)
  4. **`Induction`** (long-range motif copy)
  5. **`S5-Multi`** (5-generator symmetric group $S_5$ composition)
  6. **`Saturation`** (zero-reset streaming boundedness, `g²` dead fraction, and `2D` slot rank)
- **Linear & Quaternion State Probes (`probe`):** Six zero-label automatic byte-level targets (`bracket-depth`, `delimiter-top`, `in-string`, `indent-level`, `utf8-phase`, `byte-class`) over `residual`, `layer_out`, or `state_1d`, with `80/20` validation, shuffled-label control selectivity, paired $\mathbf{w} = \mathbf{0}$ accuracy drop, and ancestral `T1` (`<= 256`-wide) subspace energy breakdown.
- **Pure-Zig Top-K Sparse Autoencoder (`sae`):** Trains a sparse Top-K ReLU dictionary with exact unit-norm decoder columns and `auxK` dead-latent revival, measures **causal residual-splice faithfulness** (`delta_bpb` via `Intervention.replace_residual`), and outputs top-activating feature cards with direct logit effect $E \cdot W_{\text{dec}}[f]$.
- **Automated Multi-Hop Circuit Discovery (`circuit`):** Computes all pairwise `2D → 2D` head-to-head `V/K/Q` composition scores and dyadic cross-subspace coupling (`0.000000` at exact `4:1` birth), then runs greedy ACDC-style layer + 2D-head pruning to isolate the smallest faithful subgraph preserving `>= --keep` of clean logit difference.
- **Live Browser Microscope (`serve`):** Zero-dependency pure-Zig HTTP server (`std.Io.net`) with an embedded vanilla HTML/Canvas inspector for real-time Logit Lens, `g²` dynamics, $\mathbf{w} = \mathbf{0}$ toggles, exact `2D` transport heatmaps, and interactive `L × T` causal patching grids (`/api/patch`).

---

## Quick Start

```bash
# Build & run all 10 algebraic verification gates (pure Zig, zero libc, zero CUDA required)
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast --summary all

# 1. Static weight spectra, stableRank, bias timescales & dyadic cross-talk
./zig-out/bin/qhn-mech spectral model.safetensors

# 2. Byte Logit Lens & exact Direct Logit Attribution (add --ablate-omega to disable SU(2) rotation)
./zig-out/bin/qhn-mech lens model.safetensors --prompt "if (a) { return a; }" --target 10

# 3. 1D/2D dynamics, commutator ratio & g^2 dead-zone audit
./zig-out/bin/qhn-mech dynamics model.safetensors --input sample.txt

# 4. Exact closed-form 2D Householder Transport Kernel A_{t,s}^{(h)}
./zig-out/bin/qhn-mech transport model.safetensors --prompt "if (a) { b = a; }" --layer 3 --head 0

# 5. Clean -> corrupt causal patching, w=0 ablation, slot sweep & L x T patching grid
./zig-out/bin/qhn-mech patch model.safetensors \
  --clean "a=7; b=2; a=" --corrupt "a=2; b=7; a=" --clean-byte 7 --corrupt-byte 2 --slot-layer 3 --grid

# 6. 4:1 dyadic expansion lineage (T_k -> T_{k+1})
./zig-out/bin/qhn-mech lineage t1.safetensors t2.safetensors

# 7. Built-in deterministic stress suites (MQAR-Capacity, MQAR-Update, Dyck-4, Induction, S5, Saturation)
./zig-out/bin/qhn-mech suites model.safetensors --episodes 64 --sat-bytes 65536 --seed 42

# 8. Linear & quaternion state probes (selectivity control, w=0 drop & ancestral T1 subspace energy)
./zig-out/bin/qhn-mech probe model.safetensors --target bracket-depth --layer 3 --site residual --input sample.txt

# 9. Pure-Zig Top-K Sparse Autoencoder (causal residual splice delta-BPB & direct logit effects)
./zig-out/bin/qhn-mech sae model.safetensors --layer 3 --expansion 4 --k 8 --epochs 16 --input sample.txt

# 10. Automated 2D -> 2D composition graph & ACDC minimal subgraph pruning
./zig-out/bin/qhn-mech circuit model.safetensors --prompt "a=7; b=2; a=" --target 7 --foil 2 --keep 0.90

# 11. Live browser microscope on http://127.0.0.1:8792 (with live L x T patching heatmap)
./zig-out/bin/qhn-mech serve model.safetensors --port 8792
```

---

## Mathematical Verification Gates (`zig build test`)

| Gate | Exact Algebraic Invariant Verified |
| :--- | :--- |
| **`M1`** | Hooked forward matches canonical `qhn.cpu.CpuModel.stepByte` (`< 1e-6` across logits & state) |
| **`M2`** | Direct Logit Attribution conservation: $\mathrm{DLA}_{\text{embed}} + \sum_l \mathrm{DLA}_l = \mathrm{logits}$ (`< 1e-5`) |
| **`M3`** | Exact `2D` Householder transport reconstruction: $\max |y_{\text{raw}} - \sum_{s \le t} A_{t,s}^{(h)} u_s| < 10^{-5}$ across all 4 heads |
| **`M4`** | Patching boundary identities (`clean→clean` delta `0.00e0`, all-layer `clean→corrupt` `100%` recovery, $\mathbf{w}=0$ sensitivity) |
| **`M5`** | `4:1` dyadic `lineage` detects exact `0.000000` birth cross-talk & non-zero cross-talk after off-diagonal perturbation |
| **`M6`** | Deterministic mechanistic stress suites (`MQAR-Capacity`, `MQAR-Update`, `Dyck-4`, `Induction`, `S5`, `Saturation`) |
| **`M7`** | Multinomial logistic probe (`>= 99%` on linearly separable data), shuffled-label selectivity control & paired $\mathbf{w}=0$ evaluation |
| **`M8`** | Top-K SAE unit decoder norms (`1.0 ± 1e-4`), exact $L_0 \le K$, decreasing MSE & bit-exact zero-error residual splice identity |
| **`M9`** | `2D → 2D` head composition yields exact `0.000000` cross-subspace coupling at `4:1` birth & detects off-diagonal coupling |
| **`M10`** | Greedy ACDC minimal circuit pruning meets `>= 90%` faithfulness bound & `Layer × Position` patching grid is finite and exact |

---

## Module Map (`3,483 / 3,500` `zig fmt` LoC)

| File | Responsibility |
| :--- | :--- |
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.1.0`), pure-Zig zero-libc build & test gates |
| `src/trace.zig` | Hooked forward engine, causal `Intervention` API (incl. bitmasks & residual splice), Logit Lens, DLA, dynamics |
| `src/transport.zig` | Exact closed-form `2D` Householder transport kernel $A_{t,s}^{(h)}$ & algebraic reconstruction verifier |
| `src/spectral.zig` | Weight singular spectra, `stableRank`, bias timescales, and `4:1` dyadic `lineage` analyzer |
| `src/patch.zig` | Clean→corrupt layer patching, `L × T` grid patching, leave-one-slot-out `2D` ablation, and $\mathbf{w} = \mathbf{0}$ sweeps |
| `src/suites.zig` | Built-in `MQAR-Capacity`, `MQAR-Update`, `Dyck-4`, `Induction`, `S5-Multi`, and `Saturation` suites |
| `src/probe.zig` | Zero-label automatic byte probes, shuffled selectivity control, paired $\mathbf{w}=0$ drop & ancestral subspace energy |
| `src/sae.zig` | Pure-Zig Top-K Sparse Autoencoder, `auxK` revival, causal residual-splice `delta_bpb`, and direct logit effects |
| `src/circuit.zig` | `2D → 2D` Q/K/V head composition graph, dyadic cross-subspace coupling, and greedy ACDC subgraph pruner |
| `src/serve.zig` / `src/ui.html` | Zero-dependency HTTP server (`std.Io.net`) + live browser microscope (Logit Lens, transport, `L × T` patch UI) |
| `src/main.zig` / `src/root.zig` | CLI entrypoint & `10` mathematical verification gates (`M1`–`M10`) |

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
