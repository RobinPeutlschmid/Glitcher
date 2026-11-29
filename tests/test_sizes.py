"""2.2: a size per effect (Ctx.scale / --scale / the editor's x box / the node's Effect sizes), in
glitch.py's renderer and the native engine."""
import numpy as np
import pytest
from PIL import Image

import glitch
import synth

OFF = {fx: 0.0 for fx in glitch.EFFECT_ORDER}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    d = tmp_path_factory.mktemp("fig")
    paths, _, _ = synth.make_figure(d, 12, 200, 260)
    return [Image.open(p).convert("RGBA") for p in paths]


def renderers():
    out = [("python", glitch.glitch)]
    try:
        import glitch_native as gn
        if gn.available():
            out.append(("native", gn.glitch))
    except ImportError:
        pass
    return out


def changed(fn, frames, fx, sc, seeds=4, **kw):
    n = 0
    for s in range(seeds):
        for i in range(2, 12, 3):
            hist = [frames[i - k] for k in range(1, i + 1)]
            base = dict(frame=i, t=i / 25, seed=s, intensity=0.9, history=hist, **kw)
            clean = np.asarray(fn(frames[i], **base, gains=OFF))
            out = np.asarray(fn(frames[i], **base, gains={**OFF, fx: 2.5}, scales={fx: sc}))
            n += int(np.any(out != clean, axis=2).sum())
    return n


@pytest.mark.parametrize("name,fn", renderers())
def test_size_one_is_the_default(frames, name, fn):
    hist = [frames[8 - k] for k in range(1, 9)]
    kw = dict(frame=8, t=8 / 25, seed=5, intensity=1.0, history=hist, gains={fx: 2.0 for fx in glitch.EFFECT_ORDER})
    a = np.asarray(fn(frames[8], **kw))
    b = np.asarray(fn(frames[8], **kw, scales={fx: 1.0 for fx in glitch.SIZED}))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name,fn", renderers())
@pytest.mark.parametrize("fx", ["blocks", "slices", "wave", "sort", "smear", "echo", "stutter"])
def test_bigger_draws_bigger(frames, name, fn, fx):
    small, big = changed(fn, frames, fx, 0.5), changed(fn, frames, fx, 2.0)
    assert big > small * 1.3, f"{name} {fx}: {small} px at 0.5, {big} px at 2"


@pytest.mark.parametrize("name,fn", renderers())
def test_scanlines_grain_jpeg_split(frames, name, fn):
    solid = Image.new("RGBA", (200, 260), (120, 160, 200, 255))
    kw = dict(frame=3, t=3 / 25, seed=2, intensity=0.9)
    # scanlines at 3x on a 260 px frame: every round(260 / 300 x 3) = 3rd row... 2 dark rows each
    o = np.asarray(fn(solid, **kw, gains={**OFF, "scanlines": 1.0}, scales={"scanlines": 3.0})).astype(int)
    period, thick = max(2, round(260 / 300 * 3)), min(3, max(2, round(260 / 300 * 3)) - 1)
    dark = o[:, 100, 1] < 160 * 0.9
    assert all(dark[y] == (y % period < thick) for y in range(260))
    # grain in 4 x 4 cells (grid from the corner)
    o = np.asarray(fn(solid, **kw, gains={**OFF, "noise": 2.0}, scales={"noise": 4.0})).astype(int)
    g = o[:256, :200, 1]
    cells = g.reshape(64, 4, 50, 4)
    inside = (cells == cells[:, :1, :, :1]).mean()
    assert inside > 0.97, inside
    # split: the offset grows with the size
    fig = frames[5]
    off = {}
    for sc in (1.0, 3.0):
        a = np.asarray(fn(fig, **kw, gains={**OFF, "split": 1.0}, scales={"split": sc}))
        off[sc] = int((a[..., 3] > 0).sum())
    assert off[3.0] > off[1.0], off
    # JPEG at size 2: whole 16 px blocks on the 16 px grid
    seen = False
    for i in range(40):
        a = np.asarray(fn(solid, frame=i, t=i / 25, seed=3, intensity=1.0, gains={**OFF, "jpeg": 3.0},
                          scales={"jpeg": 2.0})).astype(int)
        diff = np.any(a != np.asarray(solid).astype(int), axis=2)[:256, :192].reshape(16, 16, 12, 16)
        full = diff.all(axis=(1, 3))
        part = diff.any(axis=(1, 3)) & ~full
        if full.any():
            seen = True
            assert not part.any() or part.sum() <= full.sum(), "JPEG changes don't follow the 16 px grid"
    assert seen


def test_cli_and_editor():
    assert glitch.parse_scales("blocks=2, scanlines=3") == {"blocks": 2.0, "scanlines": 3.0}
    for bad in ("tint=2", "mosh=2", "blocks=0", "blocks=9", "nope=2", "blocks"):
        with pytest.raises(glitch.PlanError):
            glitch.parse_scales(bad)
    gui = pytest.importorskip("glitch_gui")
    d = gui.preset_defaults()
    d["input"] = "frames"
    assert "--scale" not in gui.preset_argv(d, with_output=False)
    assert "size_tint" not in d and d["size_blocks"] == 1.0
    d.update(size_blocks=2.5, size_noise=3, size_wave=4)          # wave is off: its size isn't passed
    a = gui.preset_argv(d, with_output=False)
    assert a[a.index("--scale") + 1] == "blocks=2.5,noise=3"
    args = glitch.build_parser().parse_args(a)
    assert glitch.parse_scales(args.scale) == {"blocks": 2.5, "noise": 3.0}
