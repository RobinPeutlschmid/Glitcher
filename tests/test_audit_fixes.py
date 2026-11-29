"""Regression tests for what the 2.2 code audit found (see docs/TESTING.md, "2.2.1")."""
import numpy as np
import pytest
from PIL import Image

import glitch
import synth


def renderers():
    out = [("python", glitch.glitch)]
    try:
        import glitch_native as gn
        if gn.available():
            out.append(("native", gn.glitch))
    except ImportError:
        pass
    return out


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    d = tmp_path_factory.mktemp("fig")
    paths, _, _ = synth.make_figure(d, 8, 160, 220)
    return [Image.open(p).convert("RGBA") for p in paths]


def test_bad_settings_raise_plan_error_not_system_exit():
    # the editor parses its settings in button callbacks: SystemExit there closed the editor
    with pytest.raises(glitch.PlanError, match="--grow"):
        glitch.parse_settings(["x", "--grow", "0,-1"])
    with pytest.raises(glitch.PlanError):
        glitch.parse_settings(["x", "--nope"])
    assert glitch.parse_settings(["x", "--pad", "0.1"]).pad == (0.1, 0.1)


def test_half_typed_fields_name_the_field():
    gui = pytest.importorskip("glitch_gui")
    d = gui.preset_defaults()
    d.update(input="x", seed=None)
    with pytest.raises(glitch.PlanError, match="Seed"):
        gui.preset_argv(d)
    d.update(seed=3, grow_y="abc")
    with pytest.raises(glitch.PlanError, match="Box grow Y"):
        gui.preset_argv(d)


def test_native_float_frames_keep_untouched_pixels_exact():
    gn = pytest.importorskip("glitch_native")
    if not gn.available():
        pytest.skip("native engine not built")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (48, 40, 4)).astype(np.float32)
    a[..., :3] *= 2.7                                        # HDR
    off = {fx: 0.0 for fx in glitch.EFFECT_ORDER}
    o = gn.glitch(a, frame=0, seed=1, intensity=0.0, gains=off)
    vis = a[..., 3] > 0
    assert np.array_equal(o[vis], a[vis])                    # EXR pass-through compares exactly
    o = gn.glitch(a, frame=0, seed=1, intensity=0.0, gains=off, pad=(0.25, 0.1))
    assert np.array_equal(o[4:52, 10:50][vis], a[vis])


@pytest.mark.parametrize("name,fn", renderers())
def test_low_res_ignores_box_grow(frames, name, fn):
    off = {fx: 0.0 for fx in glitch.EFFECT_ORDER}
    a = np.asarray(fn(frames[3], frame=3, seed=1, intensity=0.0, gains=off, lowres=20))
    b = np.asarray(fn(frames[3], frame=3, seed=1, intensity=0.0, gains=off, lowres=20, grow=(0.5, 1.0)))
    assert np.array_equal(a, b), "growing the layout box changed the low-res block size"


@pytest.mark.parametrize("name,fn", renderers())
def test_any_angle_turns_3d_on(frames, name, fn):
    kw = dict(frame=5, t=5 / 25, seed=4, intensity=1.0, gains={"blocks": 3.0, "slices": 3.0})
    flat = np.asarray(fn(frames[5], **kw))
    assert not np.array_equal(flat, np.asarray(fn(frames[5], **kw, pitch=0.0)))
    assert np.array_equal(np.asarray(fn(frames[5], **kw, pitch=0.0)), np.asarray(fn(frames[5], **kw, yaw=0.0)))


def test_native_frame_index_from_time_matches_glitch_py(frames):
    gn = pytest.importorskip("glitch_native")
    if not gn.available():
        pytest.skip("native engine not built")
    kw = dict(seed=2, intensity=1.0, gains={"blocks": 3.0})
    # t = 4.6 frames: glitch.py takes frame 4 (floor), so must the native renderer
    assert np.array_equal(np.asarray(gn.glitch(frames[4], t=4.6 / 25, **kw)),
                          np.asarray(gn.glitch(frames[4], frame=4, **kw)))


def test_native_worker_memory_estimate(monkeypatch):
    px = 3840 * 2160
    monkeypatch.setattr(glitch, "_NATIVE", False)
    py = glitch.worker_bytes(px)
    assert glitch.max_workers(16) == 16
    try:
        import glitch_native as gn
    except ImportError:
        return
    monkeypatch.setattr(glitch, "_NATIVE", gn)
    # measured 1.23 GB at 4K with heavy time effects (2.3; 3.3 GB in 2.2.1): the estimate covers
    # it with room to spare, and the worst case of 24 earlier 8-bit frames at once
    assert glitch.worker_bytes(px) > 1.23e9 * 1.2
    assert glitch.worker_bytes(px) > glitch.NATIVE_HISTORY_BYTES + 24 * 4 * px
    monkeypatch.setattr(glitch.os, "cpu_count", lambda: 16)
    assert glitch.max_workers(16) == 4 and glitch.max_workers(2) == 2
