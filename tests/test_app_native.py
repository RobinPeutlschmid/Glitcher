"""The app and the CLI rendering through the native engine (glitch_core): glitch_native.glitch()
is a drop-in for glitch.glitch(), the planner's frames go through it, the pool runs it."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import glitch
import synth

ROOT = Path(__file__).resolve().parent.parent

gn = pytest.importorskip("glitch_native")


@pytest.fixture(scope="module", autouse=True)
def need_engine():
    if not gn.available():
        from conftest import skip_or_fail
        skip_or_fail("NATIVE", f"native engine not built: {gn.unavailable_reason()}")


@pytest.fixture(scope="module")
def fig(tmp_path_factory):
    d = tmp_path_factory.mktemp("fig")
    paths, npz, _csv = synth.make_figure(d, 12, 160, 220)
    return [Image.open(p).convert("RGBA") for p in paths], glitch.Landmarks(npz)


def test_same_types_and_sizes(fig):
    frames, lm = fig
    o = gn.glitch(frames[6], t=6 / 25, frame=6, seed=3, intensity=0.8, pad=0.1,
                  history=[frames[6 - k] for k in range(1, 7)])
    assert isinstance(o, Image.Image) and o.size == (192, 264)     # padded like glitch.glitch
    ref = glitch.glitch(frames[6], t=6 / 25, frame=6, seed=3, intensity=0.8, pad=0.1)
    assert o.size == ref.size
    f = np.asarray(frames[6]).astype(np.float32) * 1.5               # HDR above 255 survives
    o2 = gn.glitch(f, frame=6, seed=3, intensity=0.0)
    assert o2.dtype == np.float32 and o2.shape == f.shape and o2[..., :3].max() > 255
    t = gn.glitch(frames[6], frame=6, seed=3, pad=0.2, trim=True)
    assert t.size[0] <= 160 + 2 and t.size[1] <= 220 + 2


def test_reveal_and_landmarks_planned(fig):
    frames, lm = fig
    hid = gn.glitch(frames[5], frame=5, seed=1, reveal=("hidden",))
    assert np.asarray(hid)[..., 3].max() == 0
    vis = np.asarray(gn.glitch(frames[5], frame=5, seed=1, intensity=0.0, reveal=("visible",)))
    assert vis[..., 3].max() == 255
    half = np.asarray(gn.glitch(frames[5], frame=5, seed=1, intensity=0.0, reveal=("in", 0.5, 0)))
    assert 0 < (half[..., 3] > 0).sum() < (vis[..., 3] > 0).sum()
    # protecting the head with the frame's landmarks keeps the head pixels as they were
    src = np.asarray(frames[5])
    out = np.asarray(gn.glitch(frames[5], frame=5, seed=2, intensity=1.0, landmarks=lm.at(5),
                               protect=("head",), gains={"split": 0, "tint": 0}))
    x, y = lm.at(5)[0][:2].astype(int)
    assert np.abs(out[y - 3:y + 3, x - 3:x + 3].astype(int) - src[y - 3:y + 3, x - 3:x + 3]).max() <= 2


def test_matte_and_plate(fig):
    frames, _ = fig
    plate = Image.new("RGBA", frames[0].size, (40, 90, 160, 255))
    o, m = gn.glitch(frames[8], frame=8, seed=4, intensity=1.0, plate=plate, matte=True,
                     history=[frames[8 - k] for k in range(1, 9)])
    assert o.size == frames[0].size and m.shape == (220, 160)
    assert np.asarray(o)[..., 3].min() == 255                       # over the plate: opaque
    assert 0 < m.max() <= 1


def _run(args, engine, tmp):
    env = dict(os.environ, GLITCHER_ENGINE=engine)
    r = subprocess.run([sys.executable, str(ROOT / "glitch.py"), *args], env=env, capture_output=True,
                       text=True, timeout=600, cwd=tmp)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stderr


@pytest.mark.parametrize("jobs", ["1", "3"])
def test_cli_renders_natively(tmp_path, jobs):
    paths, npz, _ = synth.make_figure(tmp_path / "in", 16, 160, 200)
    Image.new("RGBA", (160, 200), (40, 90, 160, 255)).save(tmp_path / "plate.png")
    err = _run([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "-s", "4", "-j", jobs, "--pitch", "15",
                "--plate", str(tmp_path / "plate.png"), "--hits", "8", "--appear", "2:0.2",
                "--landmarks", str(npz), "--protect", "head", "--glitch-pass", "--follow", "0.4"],
               "native", tmp_path)
    assert "render code: native" in err
    outs = sorted((tmp_path / "out").glob("*.png"))
    assert len(outs) == 16
    assert len(list((tmp_path / "out" / "glitch_pass").glob("*.png"))) == 16
    first = np.asarray(Image.open(outs[0]))
    assert first[..., 3].min() == 255 and (first[..., :3] == (40, 90, 160)).all()   # hidden: plate
    # the same command renders the same frames again (seeded, no state between runs)
    _run([str(tmp_path / "in"), "-o", str(tmp_path / "again"), "-s", "4", "-j", "2", "--pitch", "15",
          "--plate", str(tmp_path / "plate.png"), "--hits", "8", "--appear", "2:0.2",
          "--landmarks", str(npz), "--protect", "head", "--follow", "0.4"], "native", tmp_path)
    for a in outs:
        assert np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(tmp_path / "again" / a.name)))


def test_forced_python_and_missing_library(tmp_path):
    synth.make_figure(tmp_path / "in", 4, 64, 80)
    err = _run([str(tmp_path / "in"), "-o", str(tmp_path / "o1")], "python", tmp_path)
    assert "render code: native" not in err
    env = dict(os.environ, GLITCHER_ENGINE="native", GLITCHER_CORE=str(tmp_path / "none.so"))
    # with the library hidden: the auto mode falls back, native asks for it
    code = ("import glitch_native as g, sys; g.library_path = lambda: None; import glitch; "
            "print(glitch.native()); ")
    r = subprocess.run([sys.executable, "-c", code], env=dict(env, GLITCHER_ENGINE="auto"),
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == "None", r.stderr
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "GLITCHER_ENGINE=native" in r.stderr


def test_editor_previews_natively(tmp_path):
    pytest.importorskip("tkinter")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("no display")
    synth.make_figure(tmp_path / "in", 6, 96, 120)
    env = dict(os.environ, GLITCHER_ENGINE="native")
    r = subprocess.run([sys.executable, str(ROOT / "glitch_gui.py"), "--self-test", str(tmp_path / "in")],
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "renders with native (glitch_core" in r.stdout
    r = subprocess.run([sys.executable, str(ROOT / "glitch_gui.py"), "--engine-check"], env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.startswith("native"), r.stdout + r.stderr


def test_engine_version_is_the_apps():
    assert gn.engine().version == glitch.__version__, "bump engine/Cargo.toml's version too"


def test_conversions_match_numpy():
    """The engine's straight <-> premultiplied conversions give numpy's exact numbers."""
    lib = gn.engine().lib
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (37, 53, 4), dtype=np.uint8)
    c = gn._canvas(lib, Image.fromarray(a, "RGBA"), (60, 40), (3, 2))
    assert np.array_equal(c[2:39, 3:56], gn.to_premul(a)) and c[:2].max() == 0 and c[:, :3].max() == 0
    f = (rng.random((37, 53, 4)) * 400).astype(np.float32)
    fa = f / 255.0
    al = np.clip(fa[..., 3:4], 0, 1)
    assert np.array_equal(gn._canvas(lib, f, (53, 37), (0, 0)), np.concatenate([fa[..., :3] * al, al], -1))
    p = (rng.random((30, 40, 4)) * 1.3).astype(np.float32)
    p[..., 3] = np.clip(p[..., 3], 0, 1)
    p[5, 5, 3] = 0
    assert np.array_equal(gn._from_canvas(lib, p, (2, 3, 40, 30), False), gn.from_premul(p)[3:30, 2:40])
    assert np.array_equal(gn._from_canvas(lib, p, (0, 0, 40, 30), True), gn.from_premul(p, as_uint8=False))


def test_8bit_earlier_frames_render_like_float_ones(fig):
    """Earlier frames go to the engine as 8-bit straight alpha (read in place); the result is the
    same as converting them to premultiplied float first, with and without padding."""
    frames, _ = fig
    real = gn._earlier

    def floaty(lib, h, size, at):
        h = Image.fromarray(h, "RGBA") if isinstance(h, np.ndarray) and h.dtype == np.uint8 else h
        return gn._canvas(lib, h, size, at)
    try:
        for pad in (0.0, 0.15):
            for i in range(2, 12):
                kw = dict(frame=i, t=i / 25, seed=5, intensity=1.0, pad=pad, history=[frames[i - k] for k in range(1, i + 1)],
                          gains={"echo": 3, "stutter": 3, "mosh": 3}, yaw=20.0 if i % 2 else None)
                gn._earlier = real
                a = np.asarray(gn.glitch(frames[i], **kw))
                gn._earlier = floaty
                b = np.asarray(gn.glitch(frames[i], **kw))
                assert np.array_equal(a, b), (pad, i)
    finally:
        gn._earlier = real


def test_frame_keys_ask_for_fewer_frames_same_pixels(tmp_path, monkeypatch):
    """With frame keys (the app's SeqHistory) a mosh needs its held frame and the in-between
    frames only once; the pixels are the same as without keys."""
    paths, _, _ = synth.make_figure(tmp_path / "in", 70, 120, 150)
    monkeypatch.setattr(glitch.SeqHistory, "PREPARE", staticmethod(gn.engine_frame))
    off = {fx: 0.0 for fx in glitch.EFFECT_ORDER}
    asked = {True: 0, False: 0}
    real = gn.Engine.needed

    def spy(self, p, frame, w, h, mb):
        r = real(self, p, frame, w, h, mb)
        asked[bool(p.frame_keys)] += len(r)
        return r
    monkeypatch.setattr(gn.Engine, "needed", spy)
    moshed = 0
    for i in range(1, 70):
        img = Image.open(paths[i]).convert("RGBA")
        hist = glitch.SeqHistory([paths[i - k] for k in range(1, i + 1)], {})
        kw = dict(frame=i, t=i / 25, seed=2, intensity=1.0, bursts=0.0, gains={**off, "mosh": 3.0}, history=hist)
        a = np.asarray(gn.glitch(img, **kw, history_key=(str(paths[i]), None, None)))
        b = np.asarray(gn.glitch(img, **kw))
        assert np.array_equal(a, b), i
        moshed += not np.array_equal(b, np.asarray(img))
    assert moshed > 10
    assert asked[True] * 2 < asked[False], asked
    # a file that changes gets a new key (its motion isn't taken from the cache)
    k1 = gn._file_key(paths[3], None, {}, (120, 150, 0, 0))
    import os
    os.utime(paths[3], ns=(1, 1))
    assert gn._file_key(paths[3], None, {}, (120, 150, 0, 0)) != k1
    assert gn._file_key(tmp_path / "missing.png", None, {}, (1, 1, 0, 0)) == 0


def test_switching_renderers_in_one_process(tmp_path, monkeypatch):
    """SeqHistory keeps 8-bit arrays for the native engine; glitch.py's renderer in the same
    process (the frozen-app check does this) must still get frames it can use."""
    paths, _, _ = synth.make_figure(tmp_path / "in", 6, 64, 80)
    hist = glitch.SeqHistory(paths[:4][::-1], {})
    img = Image.open(paths[4]).convert("RGBA")
    kw = dict(frame=4, t=4 / 25, seed=1, intensity=1.0, gains={"echo": 3, "stutter": 3}, history=hist)
    monkeypatch.setattr(glitch, "_NATIVE", gn)
    glitch.render(img, **kw)
    monkeypatch.setattr(glitch, "_NATIVE", False)
    a = glitch.render(img, **kw)
    glitch.SeqHistory._cache.clear()
    glitch.SeqHistory._bytes = 0
    b = glitch.glitch(img, **kw)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_exr_earlier_frames_go_as_half_float(tmp_path, monkeypatch):
    """EXR frames: SeqHistory keeps them as premultiplied half float, which the engine reads in
    place. Echo / stutter come out within rounding of the float32 path (a mosh may pick another
    of two near-equal motions here and there); a partial render matches the full one."""
    paths, _, _ = synth.make_figure(tmp_path / "png", 10, 96, 120)
    exr = tmp_path / "exr"
    exr.mkdir()
    for p in paths:
        img, _ = glitch.load_frame(p, {})
        a = np.asarray(img).astype(np.float32)
        a[..., :3] *= 2.0                                      # HDR
        glitch.save_frame(a, exr / (p.stem + ".exr"), dict(glitch.IO_DEFAULTS, format="exr"))
    eps = sorted(exr.glob("*.exr"))
    f, _ = glitch.load_frame(eps[0], {})
    h = gn.engine_frame(f)
    assert h.dtype == np.float16 and h.shape == f.shape
    assert np.array_equal(h, gn._canvas(gn.engine().lib, f, (96, 120), (0, 0)).astype(np.float16))
    off = {fx: 0.0 for fx in glitch.EFFECT_ORDER}
    for fx in ("echo", "stutter"):
        worst = 0.0
        for i in range(2, 10):
            img, _ = glitch.load_frame(eps[i], {})
            outs = []
            for prep in (gn.engine_frame, None):
                monkeypatch.setattr(glitch.SeqHistory, "PREPARE", None if prep is None else staticmethod(prep))
                monkeypatch.setattr(glitch.SeqHistory, "_cache", None)
                monkeypatch.setattr(glitch.SeqHistory, "_bytes", 0)
                hist = glitch.SeqHistory([eps[i - k] for k in range(1, i + 1)], {})
                outs.append(gn.glitch(img, frame=i, t=i / 25, seed=3, intensity=1.0, bursts=0.0,
                                      gains={**off, fx: 3.0}, history=hist))
            worst = max(worst, float(np.abs(outs[0] - outs[1]).max()))
        assert worst < 1.0, f"{fx}: {worst} (of 255)"
    # the memory estimate sees EXR frames' real size (Pillow can't open them: it said 1 px)
    args = glitch.build_parser().parse_args([str(exr), "-o", str(tmp_path / "o")])
    work = glitch.plan_render(args)["work"]
    assert glitch.is_exr(work) and glitch.canvas_px(work) == 96 * 120


def test_exr_partial_render_matches_full(tmp_path):
    paths, _, _ = synth.make_figure(tmp_path / "png", 16, 80, 100)
    exr = tmp_path / "exr"
    exr.mkdir()
    for p in paths:
        img, _ = glitch.load_frame(p, {})
        glitch.save_frame(np.asarray(img).astype(np.float32), exr / (p.stem + ".exr"), dict(glitch.IO_DEFAULTS, format="exr"))
    common = [str(exr), "-s", "5", "-i", "1", "--bursts", "0", "--gain", "mosh=3,echo=3,stutter=3"]
    _run(common + ["-o", str(tmp_path / "full"), "-j", "1"], "native", tmp_path)
    _run(common + ["-o", str(tmp_path / "part"), "-j", "1", "--range", "9-15"], "native", tmp_path)
    for f in sorted((tmp_path / "part").glob("*.exr")):
        a, _ = glitch._exr_rgba(f)
        b, _ = glitch._exr_rgba(tmp_path / "full" / f.name)
        assert np.array_equal(a, b), f.name
