"""EXR frames in and out (2.3.2): the working-format conversions in the engine library give
numpy's values (within the last bit of the sRGB curve), untouched pixels still come back as
the file's own bits, the planner's alpha scan finds the same box as the 8-bit test it replaced,
and the half-float / pass-through helpers equal what they replaced."""
import numpy as np
import pytest

import glitch

OpenEXR = pytest.importorskip("OpenEXR")
gn = pytest.importorskip("glitch_native")


@pytest.fixture(scope="module", autouse=True)
def need_io():
    if not gn.has_exr_io():
        from conftest import skip_or_fail
        skip_or_fail("NATIVE", "engine library without the EXR conversions")


@pytest.fixture
def io_mode(monkeypatch):
    """io_mode(True) = the engine's conversions, io_mode(False) = numpy."""
    def set_(native):
        monkeypatch.setattr(glitch, "_EXR_IO", None if native else False)
    yield set_
    monkeypatch.setattr(glitch, "_EXR_IO", None)


def _frame(h=37, w=53, seed=0):
    """Linear premultiplied RGBA: HDR, negatives, soft and zero alpha, a transparent border."""
    r = np.random.default_rng(seed)
    a = np.clip(r.uniform(-0.2, 1.3, (h, w)), 0, 1).astype(np.float32)
    a[:4] = 0
    a[:, -3:] = 0
    a[10, 10:20] = np.linspace(0, 0.05, 10)                    # around the scan's threshold
    rgb = r.uniform(-0.05, 6.0, (h, w, 3)).astype(np.float32) * a[..., None]
    rgb[5, w // 2] = [np.inf, 0.5, 0.25]
    return np.dstack([rgb, a]).astype(np.float32)


def _write(path, rgba, dtype=np.float16, alpha=True, header=None):
    ch = {c: np.ascontiguousarray(rgba[..., i].astype(dtype)) for i, c in enumerate("RGBA" if alpha else "RGB")}
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage, **(header or {})},
                 ch).write(str(path))
    return path


@pytest.mark.parametrize("space", ["linear", "display"])
@pytest.mark.parametrize("alpha", ["premultiplied", "straight"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_load_matches_numpy(tmp_path, io_mode, space, alpha, dtype):
    p = _write(tmp_path / "f.exr", _frame(), dtype)
    io = {"exr_space": space, "exr_alpha": alpha}
    io_mode(True)
    a, raw = glitch.load_frame(p, io)
    io_mode(False)
    b, _ = glitch.load_frame(p, io)
    assert a.dtype == np.float32 and a.shape == b.shape
    fin = np.isfinite(b)
    assert np.array_equal(np.isfinite(a), fin) and np.array_equal(a[~fin], b[~fin])
    # the curve's power: computed without libm in the engine, the platform's powf in numpy
    assert np.allclose(a[fin], b[fin], rtol=1e-6, atol=1e-4)
    assert isinstance(raw, glitch.ExrRaw) and raw.planes[0].dtype == dtype
    assert np.array_equal(np.asarray(raw), glitch._exr_rgba(p)[0])


@pytest.mark.parametrize("depth", ["half", "float"])
@pytest.mark.parametrize("pad", [(0, 0), (3, 5)])
def test_save_keeps_untouched_pixels_exactly(tmp_path, io_mode, depth, pad):
    src_file = _write(tmp_path / "s.exr", _frame(seed=1))
    io = dict(glitch.IO_DEFAULTS, exr_depth=depth)
    py, px = pad
    outs = {}
    for native in (True, False):
        io_mode(native)
        work, raw = glitch.load_frame(src_file, io)
        out = np.pad(np.where(work[..., 3:4] > 0, work, 0), ((py, py), (px, px), (0, 0)))
        out[15:20, 20:30, 0] += 40                               # the glitch touched these
        if py or px:
            out[0, 0] = 9                                        # and one padding pixel
        glitch.save_frame(out, tmp_path / f"o{native}.exr", io, raw=raw, src=work, pad=pad)
        outs[native] = np.asarray(glitch._exr_planes(tmp_path / f"o{native}.exr"))
    file_vals = np.asarray(glitch._exr_planes(src_file))
    touched = np.zeros(file_vals.shape[:2], bool)
    touched[15 - py:20 - py, 20 - px:30 - px] = True
    for native, o in outs.items():
        inner = o[py:o.shape[0] - py, px:o.shape[1] - px]
        assert np.array_equal(inner[~touched], file_vals[~touched], equal_nan=True), native
        assert not np.array_equal(inner[touched], file_vals[touched])
        if py or px:
            assert (o[0, 0] != 0).all() and (o[1, 1] == 0).all()
    a, b = outs[True], outs[False]
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.allclose(a[ok], b[ok], rtol=2e-3 if depth == "half" else 1e-6, atol=1e-6)


def test_missing_alpha_and_data_window(tmp_path, io_mode):
    rgba = _frame(20, 30, seed=2)
    p = _write(tmp_path / "rgb.exr", rgba, alpha=False)
    raw = glitch._exr_planes(p)
    assert raw.planes[3] is None and np.asarray(raw)[..., 3].min() == 1
    assert glitch._scan(p) == ((0, 0, 30, 20), (30, 20))
    for native in (True, False):
        io_mode(native)
        w, _ = glitch.load_frame(p, {})
        assert (w[..., 3] == 255).all()
    # a data window inside a larger display window: placed, transparent around it
    q = tmp_path / "dw.exr"
    _write(q, rgba, alpha=False, header={"displayWindow": ((0, 0), (39, 29)), "dataWindow": ((4, 6), (33, 25))})
    a = np.asarray(glitch._exr_planes(q))
    assert a.shape == (30, 40, 4)
    assert (a[6:26, 4:34, 3] == 1).all() and a[:6, :, 3].max() == 0 and a[:, :4, 3].max() == 0
    assert np.array_equal(a[6:26, 4:34, :3], rgba[..., :3].astype(np.float16).astype(np.float32), equal_nan=True)


def test_scan_finds_the_same_box_as_the_8bit_test(tmp_path):
    from PIL import Image
    for seed in range(4):
        rgba = _frame(60, 80, seed)
        rgba[..., 3] *= 0.04 * (seed + 1)                         # mostly near the threshold
        rgba[30, 70, 3] = 8.5 / 255
        for dtype in (np.float16, np.float32):
            p = _write(tmp_path / f"s{seed}.exr", rgba, dtype)
            raw = np.asarray(glitch._exr_planes(p))
            al = Image.fromarray((np.clip(raw[..., 3], 0, 1) * 255 + 0.5).astype(np.uint8), "L")
            want = al.point(lambda v: 255 if v > 8 else 0).getbbox()
            assert glitch._scan(p) == (want, (80, 60)), (seed, dtype)
    p = _write(tmp_path / "empty.exr", np.zeros((10, 12, 4), np.float32))
    assert glitch._scan(p) == (None, (12, 10))


def test_engine_frame_half_equals_rounding_the_float_canvas(tmp_path):
    w, _ = glitch.load_frame(_write(tmp_path / "f.exr", _frame()), {})
    lib = gn.engine().lib
    h = gn.engine_frame(w)
    assert h.dtype == np.float16
    ref = gn._canvas(lib, w, (w.shape[1], w.shape[0]), (0, 0)).astype(np.float16)
    assert np.array_equal(h.view(np.uint16), ref.view(np.uint16))


def test_unpremultiply_keep_equals_the_numpy_restore(tmp_path):
    """glitch_native.glitch's untouched-pixel restore for float frames, one pass in the engine
    library, against the numpy gather it replaced."""
    import ctypes as C
    w, _ = glitch.load_frame(_write(tmp_path / "f.exr", _frame(seed=3)), {})
    lib = gn.engine().lib
    H, W = w.shape[:2]
    px, py = 4, 2
    cur = gn._canvas(lib, w, (W + 2 * px, H + 2 * py), (px, py))
    out = cur.copy()
    out[10:14, 10:30] *= 0.5                                      # "rendered"
    box = (1, 1, W + 2 * px - 2, H + 2 * py - 1)
    x0, y0, x1, y1 = box
    got = np.empty((y1 - y0, x1 - x0, 4), np.float32)
    r = lib.gc_unpremultiply_keep(C.byref(gn._image(out)), C.byref(gn._image(cur)), x0, y0, x1 - x0, y1 - y0,
                                  got.ctypes.data, 4 * (x1 - x0), w.ctypes.data, W, H, 4 * W, px, py)
    assert r == 0
    want = gn._from_canvas(lib, out, box, True)
    ys, xs = np.nonzero(np.all(out[y0:y1, x0:x1] == cur[y0:y1, x0:x1], axis=2))
    iy, ix = ys + (y0 - py), xs + (x0 - px)
    inside = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    ys, xs, iy, ix = ys[inside], xs[inside], iy[inside], ix[inside]
    v = w[iy, ix].copy()
    v[v[:, 3] <= 0] = 0
    v[:, 3] = np.clip(v[:, 3], 0, 255)
    want[ys, xs] = v
    assert np.array_equal(got, want, equal_nan=True)


def test_half_slices_round_like_numpy():
    """The engine's half-float conversion (F16C where the CPU has it) against numpy's astype."""
    r = np.random.default_rng(5)
    x = np.concatenate([r.normal(0, 1, 5000), r.normal(0, 3e4, 5000), r.uniform(-1e-5, 1e-5, 5000),
                        [65504, 65519.99, 65520, -65520, 1e-8, 6.1e-5, 5.96e-8, 2.98e-8, 0.0, -0.0]]).astype(np.float32)
    h = x.reshape(-1, 1).repeat(4, 1)                             # as an RGBA "frame" of 1 px rows
    h = np.ascontiguousarray(h.reshape(-1, 5, 4))
    out = gn.work_to_exr_planes(h * 255.0, 0, np.float16)
    with np.errstate(over="ignore"):                              # beyond 65504: inf, both
        want = (h[..., 0] * np.float32(255.0) / np.float32(255.0)).astype(np.float16)
    assert np.array_equal(out[0].ravel().view(np.uint16), want.ravel().view(np.uint16))
