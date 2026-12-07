# CLAUDE.md — working on Glitcher

Context for an agent picking up this repo. It was built up over a long series of sessions
(2.0 → 2.4.0); this file carries what those sessions learned. Read it before changing anything.

## Who you're working with

Robin — VFX artist, 3D animator, filmmaker, lecturer (Game Design / Unity). Works on Windows 11
(RTX 4060 laptop, 16 threads, DaVinci Resolve Studio). Glitcher is his tool; other people use
it too (released builds on GitHub: https://github.com/RobinPeutlschmid/Glitcher).

How he wants answers:
- Explain the *why*, not just the what. He wants to learn; explain unfamiliar concepts.
- Flag uncertainty explicitly before a best guess. Verify version-specific facts (library
  APIs, GitHub/OpenEXR/PyInstaller behaviour) instead of asserting from memory.
- No filler, don't repeat the prompt back, minimal disclaimers. Depth over breadth.
- Defend a position with reasons; only concede when actually convinced.
- Reply in the language he writes in (he often uses Czech; this project's chat was English).
- Report measured numbers (time, peak memory, pixel differences), not impressions. If a claim
  turned out wrong, say so and correct it.

## Hard rules

- **Never commit or push.** Robin handles git. Edit files, run things, report what changed.
- The editor (UI) must stay cheap on CPU and RAM.
- Defaults: fps 25, canvas pad 0, spill 0.05. The wave warp is off by default.
- New options must default to the **old look** (bit-identical where possible, and test it).
  Old projects otherwise don't need to re-render identically across versions — but say what
  changed and by how much.
- It must work at 4K and for multiple users (Windows primarily, also macOS / Linux).
- Ask before big, ambiguous work (use multiple-choice questions with a recommended option);
  just do clear or cheap things.

## What's here

| Path | What |
|---|---|
| `glitch.py` | Planner, the Python reference renderer, the CLI (`build_parser`), EXR I/O, render pool, memory estimates. ~4k lines. |
| `glitch_gui.py` | Tk editor: settings → `preset_argv()` → the same CLI parser (`glitch.parse_settings`). Preview workers. |
| `glitch_native.py` | ctypes binding to the Rust engine (`GcParams`, `GcImage`, `engine_frame`, EXR conversions, `glitch()` with the same signature as `glitch.glitch`). |
| `glitch_numba.py` | Numba kernels for the Python renderer (`GLITCHER_NUMBA=0` turns them off). |
| `engine/` | Rust `glitch_core` (cdylib + C ABI in `src/lib.rs`). `sched.rs` events, `fx_frame.rs` frame effects, `fx_time.rs` echo/stutter/mosh, `motion.rs` block motion + caches, `lowres.rs`, `workfmt.rs` EXR working-format conversions, `pixfmt.rs` (F16C half floats), `detmath.rs` (hash RNG, libm-free maths). |
| `fusion/Glitcher.fuse` | Fusion node (LuaJIT FFI onto the engine). `GlitcherProbe.fuse` is a test node. `test_*_mock.lua` run them against a mocked Fusion. `NOTES.md` = Fusion quirks found the hard way. |
| `resolve/Glitcher.py` | DaVinci Resolve script plugin (runs the app/CLI). |
| `estimate_pose.py` | MediaPipe pose → yaw/pitch/roll CSV + landmarks. |
| `build_portable.py` | PyInstaller app build + zip (+ licence notices). |
| `tools/` | `compare_native.py` (Python vs engine look/statistics), `third_party_licenses.py`, `memcheck.py`, `gpu_bench.py`, `landmarks_csv.py`. |
| `ci/release_notes.py` | Tag check and release text from CHANGELOG. |
| `docs/TESTING.md` | What each version's tests prove (keep adding a section per version). |
| `CHANGELOG.md` | Newest entry must equal `glitch.__version__` (a test checks). |

## Architecture and invariants

- **Two renderers, one behaviour.** The Rust engine is a port of `glitch.py`. They use
  different RNGs (numpy vs `detmath::hash`), so the same seed gives *different events*; they
  must match in look and statistics, not pixels (`tools/compare_native.py`). Exception: per-block
  draws in the mosh use `glitch._hash_u`, which is the engine's hash (test
  `detmath::hash_matches_glitch_py`). Every effect change goes into **both**.
- **Deterministic and frame-exact.** Same seed → same pixels; rendering frames 40–60 alone equals
  those frames of a full render (time effects included). Don't introduce state carried between
  frames; time effects re-derive from earlier frames (look-back `MAX_BACK = 24`).
- Engine decisions use libm-free maths (`detmath`) so results match across platforms. Pure
  colour conversions may use `powf`, but `workfmt` uses its own `pow_pos`.
- Engine pixels: premultiplied float32 RGBA. Earlier frames can be passed as u8 straight
  (`GC_IMG_STRAIGHT`) or float16, read in place (`Src` enum in `image.rs`).
- EXR working format in glitch.py: straight alpha, sRGB-encoded, 0..255 float32. Raw file
  values are kept as half/float planes (`ExrRaw`) so untouched pixels are written back bit-exact.
  Conversions run in the engine library when present (`GLITCHER_EXR_IO=numpy` forces numpy).
- Motion cache: frames get ids from host keys (`frame_keys`, file path+mtime hash) or content
  fingerprints; `needed()` asks only for frames whose motion/features aren't cached.
- **Process pools must use spawn** (`glitch.pool_context()`), never fork: a fork of a process
  whose rayon or OpenEXR threads started hangs forever (found on Linux in 2.3.2).
- Memory estimate per native worker: 0.85 GB + 100 B/px (PNG) / 120 B/px (EXR); native workers
  = cpus // 4; decoded-frame cache budget `NATIVE_HISTORY_BYTES` = 600 MB. Re-measure peak RSS
  (whole process tree) after memory-relevant changes and update the constants with ~20 % headroom.

## Adding or changing an option — every place it touches

1. `glitch.py`: `Params` field, `glitch()` keyword + docstring, CLI flag in `build_parser()`,
   parser/validator (raise `PlanError`, never `sys.exit` — the editor calls it), the `kw` dict in
   the planner, the Python effect code.
2. Engine: `sched::Params` (+ `sane()` clamps), `GcParams` in `lib.rs` (+ `Default`/defaults
   const), the effect code. **Changing `GcParams`/`GcStats` layout = ABI bump**: `GC_ABI` in
   `lib.rs`, `ABI` + the ctypes struct in `glitch_native.py`, and in `fusion/Glitcher.fuse` the
   `GC_ABI` plus *renamed* cdef types (`GcParams12` → `GcParams13`, same for `GcStats`) because
   LuaJIT can't redefine a type in a running Fusion.
3. `glitch_native.params()` / `glitch()` keyword.
4. Editor: setting key + default in `preset_defaults()`, the control, `preset_argv()` (emit the
   flag only when it differs from the default), reset, `migrate_settings()` for renamed keys.
5. Fusion node: control (`slider`/`group` helpers), `P.<field>` assignment, defaults, and a phase
   in `fusion/test_glitcher_mock.lua` (ends with `print("mock run OK: ...")`).
6. Tests: a case in `tests/test_sensitivity.py::CASES` (a test fails if a CLI flag has none),
   behaviour tests for both renderers (pattern: `tests/test_mosh.py`, `tests/test_sizes.py`),
   Rust unit/integration tests.
7. Docs: README (features + CLI example), `fusion/README.md` (controls table + a section),
   CHANGELOG, `docs/TESTING.md`.
8. Version (new features → minor): `glitch.__version__`, `resolve/Glitcher.py`
   `PLUGIN_VERSION`, `engine/Cargo.toml`, the version strings in README's release section.

## Commands

```bash
# engine
cd engine && cargo build --release            # glitch.py finds engine/target/release/<lib>
cargo test --release
cargo clippy --release --all-targets          # keep it warning-free
# Fusion node against a mocked Fusion (lib: glitch_core.dll / libglitch_core.dylib / .so)
luajit ../fusion/test_glitcher_mock.lua ../fusion/Glitcher.fuse "$PWD/target/release/libglitch_core.so"
luajit ../fusion/test_probe_mock.lua ../fusion/GlitcherProbe.fuse "$PWD/target/release/libglitch_core.so"

# Python (needs tkinter; on Linux headless wrap in xvfb-run -a)
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests                     # ~3 min; tests default to GLITCHER_ENGINE=python
python -m pytest -q tests/test_mosh.py        # one file

# packaged app + smoke test
python build_portable.py [--no-pose]
python tests/smoke_frozen.py dist/Glitcher/Glitcher[.exe]

# look/statistics: Python vs engine
python tools/compare_native.py --scene 2d
```

Environment variables: `GLITCHER_ENGINE` (`python` / `native`), `GLITCHER_NUMBA=0`,
`GLITCHER_EXR_IO=numpy`, `GLITCHER_CORE` (path to the engine library), `GLITCHER_POSE_MODEL`,
`GLITCHER_REQUIRE_<FLAG>=1` (CI: a missing optional part fails instead of skipping).

Lint: there's no ruff config and CI doesn't lint. For new code run
`ruff check --select F,E9,B <files>` and don't add findings (use `zip(..., strict=True)`).

## Verification habits that paid off

- Before/after on real-size data: the 20-frame 4K EXR shot and 4K PNG shots, `-j 1`, wall time
  and peak RSS of the process tree; pixel-identity statistics against the previous version's
  source (keep a copy of the last release to compare).
- Look at the result: render variants, build a contact sheet, view it. Synthetic test figures
  with stripes exaggerate motion-search noise; use smooth shaded figures too.
- A long-running test hitting a timeout = suspect a deadlock, not slowness.
- Scripts that start the editor or pools need an `if __name__ == "__main__":` guard (spawn
  re-imports the main module); a missing guard is a script bug, not a product bug.
- Don't bump the version while the test suite is running (`test_version_matches_changelog`).

## Version history (short)

- **2.0** native engine everywhere, Fusion node. **2.1** low resolution + resolution drops,
  X/Y padding and box grow, wave off by default. **2.2** per-effect sizes. **2.2.1** deep audit
  fixes. **2.3.0** native memory: 8-bit / half-float history in place, frame keys.
  **2.3.1** EXR half-float history. **2.3.2** EXR I/O in the engine (5–6× faster, ⅓ less
  memory), F16C, OpenEXR threads, faster alpha scan and preview resize, spawn-only pools (fork
  hang fix), MIT licence + generated third-party notices, readline excluded from the app.
- **2.4.0** datamosh controls: `--mosh len,cover,smear,melt,blocks` (length/hold up to 24
  frames, whole-body chance, smear, block-wise melt instead of hard cut, codec look: rigid
  macroblock tiles + motion residue + colour drift in 4×4-macroblock patches). C ABI 12.

## Open threads

- Codec blocks were only judged on synthetic figures — check on real footage (start ~0.5).
- The strength ceiling is still 3 for every effect; raising it for mosh was discussed, not done.
- EXR writing (OpenEXR ZIP, ~136 ms/frame at 4K on 4 threads) is now the largest fixed EXR
  cost; writing EXR from Rust would be the next step.
- Licence: Robin added `LICENSE` (MIT) on GitHub. `build_portable.py` and the CI Fusion packaging
  copy it into downloads with `THIRD_PARTY_LICENSES.txt`. Clean CI builds should list fewer
  components than local Linux builds (which leaked matplotlib, coverage, …) — worth reading one.
- Discoverability: GitHub description/topics/social preview are Robin's to set; the README
  screenshot/GIF placeholder is still empty; a Glitcher page for his Hugo site
  (robinpeutlschmid.cz) was offered.
