"""2.1: low resolution (steady and drops), the layout box grown per axis, canvas padding per
axis, the wave warp off by default - in glitch.py's renderer, the native engine and the editor's
settings."""
import numpy as np
import pytest
from PIL import Image

import glitch
import synth

OFF = {fx: 0.0 for fx in glitch.EFFECT_ORDER}          # no effects: only the low resolution acts


@pytest.fixture(scope="module")
def fig(tmp_path_factory):
    d = tmp_path_factory.mktemp("fig")
    paths, npz, _ = synth.make_figure(d, 12, 200, 260)
    return [Image.open(p).convert("RGBA") for p in paths], glitch.Landmarks(npz)


def renderers():
    out = [("python", glitch.glitch)]
    try:
        import glitch_native as gn
        if gn.available():
            out.append(("native", gn.glitch))
    except ImportError:
        pass
    return out


def blocky(a, b):
    """Every pixel equals the top-left pixel of its b x b block (grid from the canvas corner)."""
    ys, xs = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    return np.array_equal(a, a[ys // b * b, xs // b * b])


@pytest.mark.parametrize("name,fn", renderers())
def test_steady_low_resolution(fig, name, fn):
    frames, lm = fig
    src = frames[5]
    box_h = np.ptp(np.nonzero(np.asarray(src)[..., 3] > 8)[0]) + 1
    out = np.asarray(fn(src, frame=5, seed=1, intensity=0.0, gains=OFF, lowres=24))
    b = glitch._round(box_h / 24)
    assert b >= 4 and blocky(out, b)
    assert not np.array_equal(out, np.asarray(src))
    # half the size (a preview): half the block, the same look
    half = src.resize((100, 130), Image.LANCZOS)
    hb = glitch._round((np.ptp(np.nonzero(np.asarray(half)[..., 3] > 8)[0]) + 1) / 24)
    assert abs(hb - b / 2) <= 1 and blocky(np.asarray(fn(half, frame=5, seed=1, intensity=0.0, gains=OFF, lowres=24)), hb)
    # parts kept clean stay sharp
    out = np.asarray(fn(src, frame=5, seed=1, intensity=0.0, gains=OFF, lowres=24, landmarks=lm.at(5),
                        protect=("head",)))
    head = glitch.part_mask(np.asarray(lm.at(5), np.float32), glitch.parse_parts("head"), (260, 200), (0, 0), 1.0)
    keep = head >= 0.999
    assert keep.sum() > 50 and np.array_equal(out[keep], np.asarray(src)[keep])
    # float frames keep their type and HDR
    f = np.asarray(src).astype(np.float32) * 1.5
    of = fn(f, frame=5, seed=1, intensity=0.0, gains=OFF, lowres=24)
    assert of.dtype == np.float32 and of[..., :3].max() > 255
    # with a plate: blocks only on the subject, the plate stays as it was away from it
    plate = Image.new("RGBA", src.size, (30, 90, 160, 255))
    op = np.asarray(fn(src, frame=5, seed=1, intensity=0.0, gains=OFF, lowres=24, plate=plate, spill=0.0))
    assert op[..., 3].min() == 255 and (op[:4, :4, :3] == (30, 90, 160)).all()


@pytest.mark.parametrize("name,fn", renderers())
def test_drops_come_and_go(fig, name, fn):
    frames, _ = fig
    n = 0
    for i in range(150):
        kw = dict(frame=i, t=i / 25, seed=4, intensity=0.9, gains=OFF)
        a = np.asarray(fn(frames[i % 12], **kw, drops=1.5))
        b = np.asarray(fn(frames[i % 12], **kw))
        n += not np.array_equal(a, b)
    assert 5 < n < 120, f"{name}: {n} of 150 frames dropped"


@pytest.mark.parametrize("name,fn", renderers())
def test_padding_and_grow_per_axis(fig, name, fn):
    frames, _ = fig
    o = fn(frames[3], frame=3, seed=2, pad=(0.25, 0.05))
    assert o.size == (200 + 2 * 50, 260 + 2 * 13)
    assert fn(frames[3], frame=3, seed=2, pad=0.1).size == (240, 312)
    # growing the box sideways spreads the glitch sideways, not up and down
    # (a wide canvas, so the glitch has room; only the blocks effect)
    kw = dict(frame=7, t=7 / 25, seed=9, intensity=1.0, pad=(1.0, 0.0), gains={**OFF, "blocks": 3.0})
    src = np.asarray(fn(frames[7], **{**kw, "gains": OFF}))
    reach = {}
    for g in ((0.0, 0.0), (0.8, 0.0)):
        xs = []
        for s in range(8):
            a = np.asarray(fn(frames[7], **{**kw, "seed": s}, grow=g))
            d = np.nonzero(np.any(a != src, axis=2))
            xs.append(np.ptp(d[1]) if d[1].size else 0)
        reach[g] = np.mean(xs)
    assert reach[(0.8, 0.0)] > reach[(0.0, 0.0)] * 1.2, reach


def test_wave_is_off_by_default(fig):
    frames, _ = fig
    kw = dict(frame=8, t=8 / 25, seed=3, intensity=1.0, history=[frames[8 - k] for k in range(1, 9)])
    a = np.asarray(glitch.glitch(frames[8], **kw))
    b = np.asarray(glitch.glitch(frames[8], **kw, gains={"wave": 0.0}))
    assert np.array_equal(a, b)
    assert glitch.default_gain("wave") == 0.0 and glitch.default_gain("jpeg") == 1.0
    args = glitch.build_parser().parse_args(["x"])
    assert {**glitch.DEFAULT_GAINS, **glitch.parse_gains(args.gain)}["wave"] == 0.0
    assert glitch.parse_gains("wave=1")["wave"] == 1.0
    try:
        import glitch_native as gn
    except ImportError:
        return
    assert gn.DEFAULT_GAINS == glitch.DEFAULT_GAINS


def test_cli_options_parse():
    ap = glitch.build_parser()
    a = ap.parse_args(["x", "--pad", "0.2,0.05", "--grow", "0.3", "--lowres", "64", "--drops", "1"])
    assert a.pad == (0.2, 0.05) and a.grow == (0.3, 0.3) and a.lowres == 64 and a.drops == 1
    assert ap.parse_args(["x", "--pad", "0.1"]).pad == (0.1, 0.1)
    for bad in ("a", "0.1,0.2,0.3", "-1"):
        with pytest.raises(SystemExit):
            ap.parse_args(["x", "--pad", bad])


def test_editor_settings():
    gui = pytest.importorskip("glitch_gui")
    d = gui.preset_defaults()
    d["input"] = "frames"
    argv = gui.preset_argv(d, with_output=False)
    assert "--skip" in argv and "wave" in argv[argv.index("--skip") + 1].split(",")
    assert argv[argv.index("--pad") + 1] == "0,0" and argv[argv.index("--grow") + 1] == "0,0"
    d.update(on_wave=True, pad_x=0.2, pad_y=0.05, grow_x=0.3, grow_y=0.1, lowres=48, drops=0.5)
    argv = gui.preset_argv(d, with_output=False)
    assert "wave=1" in argv[argv.index("--gain") + 1]
    assert argv[argv.index("--pad") + 1] == "0.2,0.05" and argv[argv.index("--grow") + 1] == "0.3,0.1"
    assert argv[argv.index("--lowres") + 1] == "48" and argv[argv.index("--drops") + 1] == "0.5"
    a = glitch.build_parser().parse_args(argv)
    assert a.pad == (0.2, 0.05) and a.grow == (0.3, 0.1)
    # a preset from before 2.1: one padding for both axes
    m = gui.migrate_settings({"pad": 0.15, "seed": 3})
    assert m["pad_x"] == m["pad_y"] == 0.15 and "pad" not in m
