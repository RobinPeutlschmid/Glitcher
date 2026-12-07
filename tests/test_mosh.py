"""2.4: the datamosh's own controls (glitch.MOSH_KEYS / --mosh / the editor's Datamosh section /
the node's Datamosh group), in glitch.py's renderer and the native engine: the defaults are the
old look, length gives more of it, the codec look and the melt change it."""
import numpy as np
import pytest
from PIL import Image

import glitch
import synth

ONLY_MOSH = {**{fx: 0.0 for fx in glitch.EFFECT_ORDER}, "mosh": 3.0}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    d = tmp_path_factory.mktemp("fig")
    paths, _, _ = synth.make_figure(d, 40, 200, 260)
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


def render(fn, frames, i, seed, **kw):
    hist = [frames[i - k] for k in range(1, i + 1)]
    return np.asarray(fn(frames[i], frame=i, t=i / 25, seed=seed, intensity=1.0, bursts=0.0,
                         history=hist, gains=ONLY_MOSH, **kw))


@pytest.mark.parametrize("name,fn", renderers())
def test_the_defaults_are_the_old_look(frames, name, fn):
    for seed in range(3):
        for i in (18, 26, 34):
            a = render(fn, frames, i, seed)
            assert np.array_equal(a, render(fn, frames, i, seed, mosh=dict(glitch.MOSH_DEFAULTS)))
            assert np.array_equal(a, render(fn, frames, i, seed, mosh={}))


@pytest.mark.parametrize("name,fn", renderers())
def test_more_mosh_and_the_codec_look(frames, name, fn):
    def changed(**kw):
        n = 0
        for seed in range(4):
            for i in range(14, 40, 4):
                hist = [frames[i - k] for k in range(1, i + 1)]
                clean = np.asarray(fn(frames[i], frame=i, t=i / 25, seed=seed, history=hist,
                                      gains={fx: 0.0 for fx in glitch.EFFECT_ORDER}))
                n += int(np.any(render(fn, frames, i, seed, **kw) != clean, axis=2).sum())
        return n
    plain = changed()
    more = changed(mosh={"len": 3.0, "cover": 1.0, "smear": 2.0})
    assert more > 1.3 * plain, (plain, more)
    out = {k: [render(fn, frames, i, seed, mosh={k: v}) for seed in range(4) for i in range(14, 40, 4)]
           for k, v in (("blocks", 1.0), ("melt", 0.8), ("len", 1.0))}
    assert any(not np.array_equal(a, b) for a, b in zip(out["blocks"], out["len"], strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(out["melt"], out["len"], strict=True))


def test_length_stretches_the_same_events():
    p1 = glitch.Params(seed=5, intensity=1.0, bursts=0.0, gains=(("mosh", 3.0),))
    p2 = glitch.Params(seed=5, intensity=1.0, bursts=0.0, gains=(("mosh", 3.0),),
                       mosh=glitch.mosh_options({"len": 2.0}))
    starts1, starts2, alive1, alive2 = {}, {}, 0, 0
    for fi in range(0, 25 * 30):
        e1 = glitch.Ctx(p1, fi / 25, fi, (0, 0, 10, 10), 0).events2d("mosh")
        e2 = glitch.Ctx(p2, fi / 25, fi, (0, 0, 10, 10), 0).events2d("mosh")
        starts1.update({e.key: e.t0 for e in e1})
        starts2.update({e.key: e.t0 for e in e2})
        alive1, alive2 = alive1 + len(e1), alive2 + len(e2)
    assert set(starts1) <= set(starts2) and all(starts2[k] == v for k, v in starts1.items())
    assert 1.75 < alive2 / alive1 < 2.25, alive2 / alive1


def test_options_and_cli():
    assert glitch.mosh_options(None) == (1.0, 0.25, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    assert glitch.mosh_options({"len": 9, "melt": -1}) == (4.0, 0.25, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    assert glitch.mosh_options({"repeat": 99, "trail": 2}) == (1.0, 0.25, 1.0, 0.0, 0.0, 8.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="nope"):
        glitch.mosh_options({"nope": 1})
    assert glitch.parse_mosh("len=2, blocks=0.5") == {"len": 2.0, "blocks": 0.5}
    for bad in ("len=9", "blocks=-0.1", "nope=1", "len", "smear=nan"):
        with pytest.raises(glitch.PlanError):
            glitch.parse_mosh(bad)
    args = glitch.build_parser().parse_args(["in", "--mosh", "len=1.5,melt=0.4"])
    assert glitch.parse_mosh(args.mosh) == {"len": 1.5, "melt": 0.4}


def test_the_editor_passes_only_what_differs():
    gui = pytest.importorskip("glitch_gui")
    d = gui.preset_defaults()
    d["input"] = "frames"
    assert "--mosh" not in gui.preset_argv(d, with_output=False)
    assert d["mosh_len"] == 1.0 and d["mosh_cover"] == 0.25
    d.update(mosh_len=2.5, mosh_blocks=0.7)
    a = gui.preset_argv(d, with_output=False)
    assert a[a.index("--mosh") + 1] == "len=2.5,blocks=0.7"
    d["on_mosh"] = False                                      # the effect off: nothing to pass
    assert "--mosh" not in gui.preset_argv(d, with_output=False)
    old = {k: v for k, v in gui.preset_defaults().items() if not k.startswith("mosh_")}
    old["input"] = "frames"                                   # a preset from before 2.4
    assert "--mosh" not in gui.preset_argv({**gui.preset_defaults(), **old}, with_output=False)


def test_native_binding_and_layout():
    gn = pytest.importorskip("glitch_native")
    if not gn.available():
        pytest.skip("native engine not built")
    p = gn.engine().params(mosh={"len": 2, "blocks": 0.5})
    assert tuple(p.mosh) == (2.0, 0.25, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0)
    assert tuple(gn.engine().params().mosh) == (1.0, 0.25, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    p = gn.engine().params(mosh={"repeat": 6, "under": 0, "trail": 0.8, "spread": 1})
    assert tuple(p.mosh) == (1.0, 0.25, 1.0, 0.0, 0.0, 6.0, 0.0, 0.8, 1.0)
    # the ABI the binding declares has to be the one the built engine was compiled with, or
    # every render would be rejected (gc_render returns an error rather than drawing junk)
    assert gn.ABI == 13 and len(p.mosh) == len(glitch.MOSH_KEYS)
    with pytest.raises(ValueError):
        gn.engine().params(mosh={"nope": 1})


# ---------------------------------------------------------------------------- 2.5: repeat / under / trail / spread
@pytest.mark.parametrize("name,fn", renderers())
def test_the_new_controls_default_to_the_old_look(frames, name, fn):
    """Every 2.5 key at its default must leave 2.4's pixels alone, in both renderers."""
    off = {"repeat": 1.0, "under": 1.0, "trail": 0.0, "spread": 0.0}
    for seed in range(3):
        for i in (18, 26, 34):
            a = render(fn, frames, i, seed)
            assert np.array_equal(a, render(fn, frames, i, seed, mosh=off))


@pytest.mark.parametrize("name,fn", renderers())
def test_each_new_control_changes_the_picture(frames, name, fn):
    for key, v in (("repeat", 6.0), ("trail", 0.8), ("under", 0.0)):
        n = 0
        for seed in range(4):
            for i in range(14, 40, 4):
                base = render(fn, frames, i, seed, mosh={"cover": 1.0})
                got = render(fn, frames, i, seed, mosh={"cover": 1.0, key: v})
                n += int(np.any(base != got, axis=2).sum())
        assert n > 0, f"{key}={v} changed nothing"


def test_repeat_is_not_the_same_as_smear():
    """Both drag further, but repeat re-samples the field where the last pass landed, so it
    compounds along curved motion and ladders the blocks; a pure scale cannot do that."""
    import synth
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    paths, _, _ = synth.make_figure(d, 40, 200, 260)
    fr = [Image.open(p).convert("RGBA") for p in paths]
    same = 0
    for seed in range(4):
        for i in (22, 30, 38):
            hist = [fr[i - k] for k in range(1, i + 1)]
            kw = dict(frame=i, t=i / 25, seed=seed, intensity=1.0, bursts=0.0, history=hist,
                      gains=ONLY_MOSH)
            a = np.asarray(glitch.glitch(fr[i], mosh={"cover": 1.0, "repeat": 3.0}, **kw))
            b = np.asarray(glitch.glitch(fr[i], mosh={"cover": 1.0, "smear": 3.0}, **kw))
            same += int(np.array_equal(a, b))
    assert same == 0, "repeat=3 and smear=3 produced identical frames"


def test_trail_holds_blocks_coherently_across_frames():
    """The trail's per-block draw is keyed to the motion step's absolute id, not to a counter
    inside one frame's replay. A per-frame counter would re-roll every block every frame (the
    look-back grows by one each frame), which flickers instead of accumulating - so a trailing
    mosh must change LESS between consecutive frames than a non-trailing one, not more."""
    import synth
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    paths, _, _ = synth.make_figure(d, 46, 200, 260)
    fr = [Image.open(p).convert("RGBA") for p in paths]

    def jitter(**mosh):
        tot, n = 0.0, 0
        for seed in (1, 4):
            seq = []
            for i in range(30, 42):
                hist = [fr[i - k] for k in range(1, i + 1)]
                seq.append(np.asarray(glitch.glitch(
                    fr[i], frame=i, t=i / 25, seed=seed, intensity=1.0, bursts=0.0,
                    history=hist, gains=ONLY_MOSH,
                    mosh={"cover": 1.0, "len": 3.0, **mosh})).astype(np.int32))
            for k in range(1, len(seq)):
                tot += float(np.abs(seq[k] - seq[k - 1]).mean())
                n += 1
        return tot / n

    plain = jitter(repeat=4.0)
    trailing = jitter(repeat=4.0, trail=0.85)
    assert trailing < plain, (plain, trailing)


def test_spread_lays_bursts_over_the_clip_without_clumping():
    """spread swaps the per-second Poisson count for one that walks the rate, so the long
    empty runs Poisson produces go away. Measured as the worst gap over a 20 s clip."""
    def worst_gap(spread, seed):
        p = glitch.Params(seed=seed, intensity=1.0, bursts=0.0, gains=(("mosh", 1.0),),
                          mosh=glitch.mosh_options({"len": 2.0, "spread": spread}))
        gap = best = 0
        for fi in range(25 * 20):
            evs = glitch.Ctx(p, fi / 25, fi, (10, 10, 190, 250), 0).events2d("mosh")
            gap = 0 if any(e.g >= 0.3 for e in evs) else gap + 1
            best = max(best, gap)
        return best
    off = [worst_gap(0.0, s) for s in range(6)]
    on = [worst_gap(1.0, s) for s in range(6)]
    assert max(on) < max(off), (off, on)
