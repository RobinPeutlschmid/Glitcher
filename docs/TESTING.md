# Testing Glitcher

How Glitcher is tested, what the deep dive of 1.6.0 found, and what is still not covered.
Run everything with:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests                      # Linux without a display: xvfb-run -a python -m pytest tests
```

About 200 tests, about two minutes on two cores. CI runs them on Windows, macOS and Linux, then builds the
portable app and checks the built app (`tests/smoke_frozen.py`).

## Why the tests missed the Resolve 1-frame bug

The plugin was tested against `tests/fake_resolve.py`, a stand-in for Resolve's scripting
API. I wrote the fake from what I *believed* Resolve does. When a belief was wrong (Resolve
numbers an image sequence's frames by its file numbers, not from 0), the plugin and the fake
were wrong in the same way, so the tests passed. A fake can only test code against its own
assumptions. More fake-based tests would not have helped.

The fix is to check the fake against the real thing:

1. **Check this Resolve** (button in the panel) runs `probe()`. On a throwaway timeline it asks
   Resolve every question the plugin depends on:
   - importing a sequence numbered from 101 and one numbered like a timecode (90000), as a
     pattern and as a file list;
   - placing each clip whole, with 0-based frames, with file-number frames, and trimmed;
   - what a new Fusion comp contains and which inputs Loader, Bitmap mask, Glow and Color
     Corrector have;
   - how an EXR render of 3 frames is named and counted.

   It saves the answers to `resolve_probe.json` and deletes everything it made.
2. Put that file in `tests/resolve_contract/`.
   `test_fake_matches_recorded_resolve` runs the same probe on the fake and fails on any
   difference: "the fake Resolve disagrees with 21.1-windows.json: …".
3. Fix the fake until it agrees. From then on, every plugin test runs against a fake that
   behaves like your Resolve, and a new Resolve version can be checked with one click.

I checked that the comparison really fails: a made-up recording in which Resolve makes the
1-frame clip makes the test fail and names the difference.

**Still open:** no real recording exists yet. Until one is added, the two contract tests
skip, and say so in the test output.

## What each test file covers

| File | Tests | What |
|---|---|---|
| `test_render.py` | 24 | determinism, partial == full renders, 1 worker == 3 workers, overwrite protection, plate, appear, body parts, motion, EXR, glitch pass |
| `test_combinations.py` | 14 | features in combination (below) |
| `test_sensitivity.py` | 54 cases | every option changes the output; neutral options don't (below) |
| `test_memory.py` | 2 | no growth over a long render once the caches are full |
| `test_pool.py` | 7 | worker pool: sized to memory; killed and out-of-memory workers are retried; a real crash is named |
| `test_pose_solver.py` | 13 cases | landmarks → yaw / pitch / roll / scale on a synthetic skeleton |
| `test_pose.py` | 6 | estimator CLI, `--check`, error messages |
| `test_audio.py` | 6 | WAV at every bit depth, float WAV via miniaudio, beat detection, passage, sensitivity |
| `test_gui.py` | 9 | editor: preview == CLI, undo/redo, presets, folding, full render, Resolve job mode |
| `test_resolve_plugin.py` | 22 | the round trip against the fake Resolve, the probe, the contract |
| `test_numba.py` | 13 | compiled kernels == numpy: every alpha pair, edge pixels, views, read-only input, whole renders (PNG / EXR / 3-D, workers), disk cache, the editor process stays numpy |
| `test_gpu_bench.py` | 7 | the benchmark's ports == glitch.py; its GPU branches run (on a numpy stand-in) |
| `smoke_frozen.py` | — | the *built* app: render == source code, EXR, editor, `--render-job`, `--install-resolve`, pose with the bundled model |

## Memory

`tools/memcheck.py` renders frame after frame in one process and records memory after each
frame:

```bash
python tools/memcheck.py FRAMES -n 144 -- --glitch-pass --format exr
```

### Per feature

Real 900×1300 clip, 144 frames:

| Settings | Peak MB | Growth per 10 frames at frame 144 |
|---|---|---|
| time effects off | 111 | 0.0 |
| defaults (time effects on) | 426 | 5.9 |
| strong time effects | 463 | 8.1 |
| + plate | 482 | 2.9 |
| + body parts | 410 | 1.3 |
| + 3D pose | 433 | 3.5 |
| + audio | 445 | 7.0 |
| + motion | 445 | 3.9 |
| + transitions | 450 | 9.0 |
| + glitch pass, EXR | 512 | 3.9 |
| EXR input | 573 | 3.4 |
| follow + pad 0.2 | 456 | 4.0 |
| everything at once | 641 | 11.1 |

### Is the growth a leak?

**No.** A 400-frame render levels off at 434 MB from frame 150 to frame 400. The growth seen
at frame 144 is the last two caches filling up: they hold a fixed number of motion fields (96)
and matching images (64). The time effects' frame caches are capped at 160 MB and 100 MB.

**Leak test:** `test_memory.py` renders 320 frames and measures Python's own allocation
counter (NumPy arrays included) between frame 160 and frame 320; growth must stay under 4 MB.
An injected leak of one frame-sized array per frame grew 30 MB and failed the test, so the
test does catch leaks.

### The editor

After scrubbing all 144 frames at 100%, the editor uses 97 MB and its preview workers 114 MB.
Forty edits add 1 MB; the undo stack holds a few kB per step. Preview workers render at
reduced size, so their caches stay small.

### The out-of-memory renders of 1.5.0

The cause was 650 MB of frame caches per worker multiplied by one worker per CPU thread.
Measured, those caches made rendering no faster at all: 1106 ms per frame with them,
1121 ms without. They were cut to 260 MB, and the worker count is now fitted to free memory.

## Combinations

There are 12 features with 2–3 settings each: plate, body parts, 3D pose, time effects,
transitions, motion, audio, glitch pass, EXR, follow, pad, timing. All combinations would be
10,368 renders. `test_combinations.py` instead builds 13 combinations (all-pairs) in which
every pair of settings of every two features occurs at least once. Bugs that live between two
features, like the 1-vs-4-worker transition bug, show up there.

Each combination must keep four promises:

1. **Determinism:** 1 worker and 3 workers give the same pixels.
2. **Partial renders:** `--range` gives the same frames as a full render.
3. **Alpha:** opaque over a plate; empty before `--appear`.
4. **Glitch pass:** black on every unchanged pixel.

**Result:** all 13 pass. No new combination bug was found. The transition bug of 1.5.1 had
already been fixed, and its own test guards it.

## Settings with no effect

`test_sensitivity.py` changes every render option alone, in a context where it applies:
`--spill` needs a plate, `--lock` needs a pose, `--hit-len` needs hits, and so on. The output
must change. Options that are *meant* to leave pixels alone (worker count, lossless EXR
compression) are checked the other way round: they must change nothing. A further test
fails if a new option is added without a case.

**Result:** every option does something.
- `--pose-unwrap` changed nothing with one pose key per frame. That's correct: 185° and −175°
  point the same way, so unwrapping only matters where angles are blended (`--pose-smooth`,
  or pose keys not on every frame). Its help text now says so.
- `--jobs` and `--exr-compression piz` / `none` change no pixels, as intended.

## Coverage and dead code

Line coverage of the whole suite:

| File | Covered | Notes |
|---|---|---|
| `glitch.py` | 89% | uncovered: mostly Windows/macOS-only branches; code that runs in worker processes isn't counted |
| `resolve/Glitcher.py` | 80% | uncovered: the panel's file dialog and starting the editor |
| `estimate_pose.py` | 61% (was 31%) | the solver is now tested (below); uncovered: model download, plotting |
| `glitch_gui.py` | 53% | the editor's drawing and event code; the end-to-end editor checks cover the workflows |

**Dead code found and removed** (vulture plus coverage): an unused pixel helper (`_fin`), two
pose attributes that were set but never read, an unused plugin function (`save_config`), and
a value recorded for nothing. `_bold` in the editor looks unused but keeps Tk from deleting a
font, so it stays, with a comment.

## The pose solver: a real bug found

The test footage has no person in it, so MediaPipe never found one, and the solver that turns
landmarks into yaw, pitch, roll and scale never ran in any test. `test_pose_solver.py` now
builds a skeleton, turns it by known angles, and gives the solver exactly what MediaPipe would
report. A slow 180° turn while walking 40% closer is recovered within tolerance for yaw,
pitch, roll and scale.

It also found a bug: **a person who never faces the camera got the wrong yaw.**
- One of the three yaw cues was calibrated on the clip's widest view of the shoulders,
  assuming the person faces the camera at some point.
- Held at 45° for the whole shot, the person read as 31°; held at 135°, as 149°.
- It is now calibrated from the body's own proportions in MediaPipe's metric skeleton:
  30 / 45 / 60 / 135 / 150° are recovered exactly.
- On a real clip that does face the camera, results move by 0.8° on average, 2.8° at most.

## Performance

Measured on the real 900×1300 clip, one worker. Where a frame's time goes with default
settings (330 ms in total):

| | ms |
|---|---|
| echo (ghost trails) | 83 |
| saving the PNG | 50 |
| fx_jpeg | 47 |
| datamosh | 39 |
| noise | 37 |
| loading history frames | 25 |
| everything else | ~50 |

### What was done

All of it is bit-identical: 6,000 random blending cases, 96 JPEG-effect renders, 60 real
frames, and the 1.2 regression set (2D, 3D, time effects, plate, parts, motion, EXR) are
unchanged.

- **Echo / datamosh compositing:** blends the covered region in one pass instead of picking
  pixels out and writing them back. The blend itself is 1.7× faster; renders are 8% faster with
  defaults (320 → 295 ms) and 10% with heavy time effects (940 → 856 ms).
- **fx_jpeg:** no full-frame 64-bit temporary array, and the spill area is computed only when
  needed (4%).
- **Workers:** the command line and the Resolve plugin use every CPU instead of at most 8,
  fitted to free memory. 1 → 2 workers measured 1.62× here. On a 16-thread PC, 8 → 16 workers
  is my estimate of the largest gain, but I couldn't measure it on a 2-core machine.

### Looked at, and left alone (with reasons)

- **PNG compression level:** levels 1–3 take the same 45 ms per frame and give the same file
  size, so there's nothing to win.
- **The frame caches:** bigger caches made no difference to speed (above). They are now smaller.
- **Noise:** draws a random value per pixel of the full frame so the grain doesn't change when
  the layout box moves. Drawing less would change the look.
- **Reusing the current frame as the next frame's history:** saves one load per frame (about
  3%). But the current frame can already be altered (plate, transition), and handing it on
  safely is exactly what the 1.5.1 bug got wrong. Not worth the risk.
- **Echo compositing beyond this:** what's left is several passes per layer over the image.
  Removing it would take restructuring the echo, which is riskier for a few percent.

**Where the time really goes:** the time effects (echo, stutter, datamosh) are on by default
and take about 60% of a frame (183 ms without them, 449 ms with). That's a creative choice
rather than an optimisation: switch them off, or lower their gains, for shots that don't need
them.

### 1.7.0: compiled kernels (Numba), and why not the GPU

`tools/gpu_bench.py` on an RTX 4060 laptop (Ryzen, 16 threads), with a real preset at
720×480:

| per call | numpy | Numba | GPU, data on the GPU | GPU with upload/download |
|---|---|---|---|---|
| `_under` (echo blend) | 5.12 ms | 0.35 | 0.05 | 0.51 |
| motion search | 5.97 | 1.84 | 16.3 | – |
| mosh replay (8 frames) | 79.5 | 21.4 | 8.7 | 13.5 |
| noise | 13.9 | 9.3 | 11.9 | 13.1 |

Every GPU and Numba version gave identical bytes. The GPU loses overall for three reasons.
Uploads ran at ~1.3 GB/s. Everything around these kernels stays on the CPU, so data goes
up and down for every call. And many small arrays (the motion search) cost more in kernel
launches than they save. Estimated frame time: numpy 113 ms, Numba 85 ms (1.34×), GPU
89–92 ms.

Shipped: `_under`, the noise grain and the mosh replay compiled with Numba. Measured on
synthetic 1080p in this 2-core VM: `_under` 156 → 14 ms, noise 77 → 32 ms (the random
numbers stay numpy: 28 ms), mosh 29 → 12 ms per frame. A whole frame went from 583 to 340 ms
in the profiler, and from 428 to 336 ms in `memcheck` (this VM's timings are noisy). Memory:
+78 MB RSS per worker, of which ~35 MB is the process's own (the rest is shared library
code).

Not compiled: the motion search (summation order, see `glitch_numba.py`) and the JPEG effect,
whose 57 ms is mostly indexing and masks rather than the DCT (2.5 ms).

### 2.0.0: the app on the native engine

The engine (`engine/`) has its own tests (`cargo test`: effects, 3D, roll exactness, parts,
plates, rendering in place, appear / vanish, the shot scan, the C interface) and the Fusion node
runs against a LuaJIT stand-in of Fusion's API. On the app side, `tests/test_app_native.py`
checks that `glitch_native.glitch()` accepts glitch.py's frame types and options, that the
command line renders a full-featured shot (3D, plate, hits, appear, landmarks, follow, glitch
pass) through it with 1 and 3 workers and gets the same frames twice, that forcing and missing
the engine behave, and that the editor's preview uses it. The rest of the suite renders with
the Python renderer (`GLITCHER_ENGINE=python` in `conftest.py`), because it checks that
renderer's exact pixels.

Checked by hand for 2.0.0: the engine's frames don't depend on its thread count
(`RAYON_NUM_THREADS` 1, 3 and 8 give identical files), and its 8-bit / float conversions give
exactly numpy's numbers.

Whole renders on 2 cores (synthetic figure, files included):

| Shot | Python renderer (Numba) | Native engine |
|---|---|---|
| 16 frames 3840x2160, intensity 0.9, time effects x2, 3D, one process | 31.4 s | 9.7 s |
| 24 frames 1920x1080, intensity 0.8, 3D, follow, one process | 9.5 s | 4.7 s |

At HD the engine itself takes ~45 ms a frame; PNG decoding (~14 ms a frame read) and encoding
take most of the rest. A mosh replays every frame since its event began, so the engine may ask
for up to 24 earlier frames; the native renderer's processes keep up to 600 MB of decoded
frames for that (playback workers 150 MB).

### 2.1.0: low resolution, per-axis box and canvas

`tests/test_lowres.py` runs on both renderers: the steady low resolution gives exact blocks
on the canvas grid, half-size blocks on a half-size frame, sharp parts where they are kept
clean, float / HDR frames, only the subject blocky on a plate; drops come and go (5..120 of 150
frames at intensity 0.9) and are off at 0; padding per axis gives the right canvas; growing the
box sideways spreads the glitch sideways; the wave is off by default (and the binding's default
equals glitch.py's); the CLI parses X[,Y]; the editor writes the right options and reads old
presets' single padding. The engine has its own unit tests for the blocks and the drop
schedule, and end-to-end ones (exact blocks in 2D and rolled 3D, sharp protected parts, opaque
on a plate, per-axis grow). The node's stand-in test checks the defaults, Box grow Y and Low res.

### 2.2.0: effect sizes

`tests/test_sizes.py` (both renderers): size 1 renders the same pixels as no size; blocks,
slices, wave, sort, smear, echo and stutter change over 1.3x the pixels at size 2 than at 0.5;
scanlines follow the sized period and thickness exactly; grain comes in 4 x 4 cells; JPEG at
size 2 changes whole 16 px blocks on the 16 px grid; the RGB offset grows; the CLI rejects
sizes for tint and mosh and out-of-range values; the editor writes `--scale` only for ticked
effects with a size other than 1. The engine tests the same (size 1 = default for every frame
effect, exact scanline rows, grain cells, 16 px JPEG blocks) and the node's stand-in test
checks the defaults and that bigger blocks change more.

### 2.2.1: the code audit

Tools: vulture (unused Python), ruff (bug rules), clippy with pedantic / nursery lints
(reviewed by category; the casts and float compares are deliberate), a scan for unused engine
functions and Fuse inputs. Then:

- **Datasets** (`/tmp`-generated, not in the repo): 1 x 1, 3 x 5, 257 x 131, 1600 x 40,
  40 x 1200, opaque RGB, all-empty, empty frames mid-shot with the subject leaving the frame,
  alpha at most 3/255, L, LA, palette, I;16, 16-bit RGBA, EXR with HDR values, numbering gaps
  (`--use-numbers`), a unicode path with spaces, a still, a 4K still, a sequence whose frame
  size changes. Each with 9 option sets (defaults, 3D + roll, every gain at 3, low res + drops,
  every size at 8, every size at 0.1, grow + pad, hits / appear / vanish / follow / motion,
  glitch pass + tint + tempo 4 + density 3) on both renderers: 342 runs, all fine but the
  intended "all frames must have the same size" error.
- **Fuzzing**: random `GcParams` (NaN, inf, huge, negative, odd bit masks, bad hit / appear
  strings, landmarks with NaN), sizes down to 0 x 5, formats f32 / f16 / u16 / u8, negative
  strides, history and plates of the wrong size, a matte or not; and random `glitch()` calls on
  both renderers.
- **The editor**, driven by random actions (any setting, invalid text in every typeable field,
  undo / redo, play, render and cancel, reset, theme, panel, presets, copy CLI) on six datasets,
  recording Tk callback exceptions; a scripted flow (render, play after render, cancel, render
  again, undo, preset round trip of the 2.1 / 2.2 settings).
- **Renderer agreement**: changed pixels per frame per effect over 8 seeds x 300 frames.

Profile at 4K on 2 cores (native, per frame incl. conversions): nothing on 114 ms (engine copy
and box scan 48 ms, straight <-> premultiplied 57 ms), defaults 235 ms, 3D + roll 478 ms, plate
403 ms. Memory: 3.3 GB per worker at 4K with heavy time effects (Python renderer: 1.0 GB),
because the engine converts every earlier frame it reads to a float canvas. Both fixed in 2.3.0
(below).

### 2.3.0: native memory

Checked that nothing changes: the engine test `straight_8bit_history_renders_exactly_like_its_float_conversion`
(through the C interface, 40 frames of every time effect) and `host_keys_need_fewer_frames_and_change_nothing`
(a shot rendered in order with keys and only the frames asked for, from its start and from
frame 37 as a render worker's chunk would, against no keys and every frame: same pixels, 240 ->
46 frames asked); on the app side `test_8bit_earlier_frames_render_like_float_ones` and
`test_frame_keys_ask_for_fewer_frames_same_pixels`; and the 30-frame 4K shot against 2.2.1's
render: 0 of 30 frames differ. Peak memory of that render with a 150 / 300 / 600 MB decoded-frame
cache: 0.94 / 0.99 / 1.23 GB, 45 / 40 / 34 s; the default stays 600 MB.

### 2.3.1: EXR in half float

`half_float_history_is_read_in_place_exactly` (engine: float16 earlier frames read in place =
the same frames widened to float32 first, bit for bit), `test_exr_earlier_frames_go_as_half_float`
(the conversion, echo / stutter within 1 / 255 of the float32 path, the EXR canvas size) and
`test_exr_partial_render_matches_full`. 4K EXR, 20 frames, heavy time effects: float32 history
3.01 GB / 186 s, half float 2.02 GB / 159 s; 0.007 % of the pixels differ by more than 0.5 / 255
(mosh motion picks). What is left of the 2 GB is mostly the current frame in float32 several
times over (the raw file values, the working copy, the engine's canvases, the EXR encode) and
the 600 MB decoded-frame cache.

### 2.3.2: EXR conversions in the engine library

Engine: `workfmt::tests` (the pass-through gives back the file's half values bit for bit, padding
included; the power is the correctly rounded one, against f64 `powf`, for all 417,446 values sampled
(at most one ulp off is allowed, for near-ties); inf / NaN / negatives), `slice_conversions_match_the_scalar_ones`
(F16C = the scalar half conversion for all 65,536 halves and every rounding boundary).
`tests/test_exr_io.py`: loading = NumPy's within 1e-6 relative for linear / display,
premultiplied / straight, half / float files with HDR, negatives, inf and soft alpha; saving
keeps untouched pixels as the file's bits (half and float, padded or not) on both paths; files
without alpha and data windows; the planner's alpha box = the old 8-bit test; the half-float
earlier frames = rounding the float canvas; `gc_unpremultiply_keep` = the NumPy gather it
replaced; half rounding = NumPy's astype. The editor's threaded `resize_work` gives identical
arrays to the old one (checked on the 4K shot, values above 255 and negative alpha included).
4K EXR, 20 frames, one process, 2 cores, against 2.3.1's source: strong time effects 92.6 s /
1.22 GB -> 14.8 s / 0.78 GB, heaviest 127 s / 2.20 GB -> 25 s / 1.54 GB; 99.995 % of the
pixels bit-identical, 0.00006 % differ by more than 0.5 / 255 (mosh motion picks).
`tests/test_licenses.py`: the engine's crates (rayon, png, crossbeam ...) are listed with their
licence files and Glitcher itself isn't; a stand-in PyInstaller file list that bundled NumPy and
Pillow gets exactly those (not packages installed but not bundled); a missing file list is an
error. `smoke_frozen.py` checks the built app carries the notices and every licence file they
name; on this Linux build: 37 components, no readline.
`test_numba.py::test_whole_render_identical[exr-float]` found the Linux fork hang (it timed out
at 600 s); with spawned workers it passes.

### 2.4.0: datamosh controls

Engine (`fx_time::tests`): with length, whole body and smear changed (melt and blocks off) the
mosh still equals the literal replay of glitch.py, pixel for pixel; whole body 0 never and 1
always takes the whole box, the default 0.25 in 25 % ± 8 % of events; the hold is 16, 20 and
24 frames at length 1, 1.25 and 4; length 2 keeps 2.0 ± 0.25 times as many events alive; late in
an event a melt of 0.6 leaves the output within 35 % of the live frame's difference; the codec
look changes the output and makes `needed` ask for frame 1. `detmath::hash_matches_glitch_py`.
`tests/test_mosh.py`, both renderers: the defaults (none given, `{}`, the defaults spelled out)
give identical pixels; length 3 + whole body + smear 2 change > 1.3 × as many pixels; blocks and
melt change the output; length stretches the same events (same keys and starts, 1.75-2.25 × the
screen time); option and `--mosh` validation; the editor passes only values that differ, nothing
with the effect off or from a pre-2.4 preset; the native binding's `mosh` field.
`test_sensitivity.py`: `--mosh` changes the output. Fusion mock: the Datamosh defaults, length
2.5 draws > 1.5 × the mosh events, codec blocks and melt change the output.
Looked at on a 720p moving figure (both renderers): codec blocks give tiles, residue ghosts
(the eyes doubled) and colour patches; the first version drew the colour drift per block, which
looked like confetti - it now comes in patches of 4 × 4 macroblocks.

## 2.5.0 — a datamosh that melts and trails

`test_mosh.py` (both renderers unless noted):
- **The defaults are still 2.4, bit for bit.** `repeat=1, under=1, trail=0, spread=0` leaves
  every pixel of a 2.4 render alone, over several seeds and frames. This holds by construction,
  not by luck: one pass through the replay loop, a `scale(o, 1.0)` that is an exact f32 identity,
  and a margin multiplied by 1.
- **Each new key changes the picture** (`repeat`, `trail`, `under`), counted in changed pixels.
- **`repeat` is not `smear`.** `repeat=3` and `smear=3` never produce an identical frame. Both
  drag further, but a repeat pass re-samples the field where the last one landed, so it
  compounds along curved motion and ladders the blocks; scaling a vector once cannot.
- **The trail accumulates instead of flickering.** A trailing mosh must change *less* between
  consecutive frames than a non-trailing one. This is the regression guard for the bug that the
  first version shipped with: the per-block hold draw was keyed to a counter inside one frame's
  replay, and because the look-back grows by one frame every frame, the same physical motion
  step got a different draw each time and every block re-rolled. On a real 720x480 shot that
  measured 1.58 × the source footage's own frame-to-frame change (it strobed); keyed to the
  step's absolute id it measures 0.5-1.0 × (it flows).
- **`spread` removes the long holes.** Worst gap over a 20 s clip, across six seeds, is strictly
  shorter with `spread=1` than with the Poisson default. Measured on the scheduler, not pixels.
- **The native binding's layout**: nine doubles in `GcParams.mosh`, ABI 13 declared by
  `glitch_native` and matching `glitch.MOSH_KEYS`.

`test_sensitivity.py`: `--mosh` carries the new keys. Fusion mock: the four new defaults, each
of Repeat / Live frame under smear / Trail changes the picture, and Spread changes the number
of events drawn over the clip.

**Speed.** 60 frames of a 720x480 keyed shot at `cover=1,len=4,repeat=6,trail=0.9,spread=1`,
`-j 1`: the engine 3.9 s (64 ms/frame), glitch.py 2 m 23 s (2.4 s/frame) — 37 ×. The engine
traces each pixel back through the steps instead of materialising a buffer per pass, and
precomputes the trail's hold map per block per pass rather than hashing it per pixel per pass
(which would be lag × repeat hashes for every pixel of the band, up to 144 at these settings).
glitch.py's trail path cannot use the Numba replay kernel, which warps in place and so cannot
see the old pixels; that is why the reference renderer is the slow one here.

Looked at on Robin's 391-frame keyed walk shot and on synthetic figures: the ladder reads on
the torso and arms, the melt builds over a burst instead of popping, and the bursts land across
the whole clip. What the clip itself cannot give, no setting adds — that shot has almost no
lateral motion, and `smear` 1→4 barely changes it (jitter 0.54→0.66 × source).

## What is still not covered

- **Real Resolve:** only through the contract once a recording exists (above). The panel's
  progress timer, its file dialog and starting the editor from Resolve run only in Resolve.
- **The editor on Windows/macOS:** CI runs the editor tests there, but things like DPI
  scaling and fonts are only checked by eye.
- **Pose estimation on real people:** MediaPipe itself is checked to load and run (`--check`),
  and the solver is tested on synthetic skeletons; accuracy on real footage is only checked by
  eye.
- **Memory on Windows:** the leak test runs on every OS in CI. The per-feature numbers above
  are Linux; Windows reports memory differently but should behave the same.
