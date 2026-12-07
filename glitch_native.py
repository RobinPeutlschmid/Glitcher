"""Python access to the native engine (engine/, glitch_core) through ctypes.

    import glitch_native
    eng = glitch_native.Engine()                       # finds the built library
    out = eng.render(frames, i, seed=3, intensity=0.8, gains={"echo": 2})

`frames` is a list of RGBA images (PIL images or uint8 / float arrays, straight alpha, like
glitch.py takes); frame i is rendered with the frames before it as history. The engine works
in premultiplied float 0..1; this module converts both ways. The engine has all 13 effects,
3D mode (mode3d=1 with yaw / pitch / roll and / or pose_path), body parts (only / protect /
targets with landmarks_path, estimate_pose.py's _landmarks.csv), plates (plate=image), the
app's whole-shot layout box (layout="shot"), hits (hits="48, 112:0.6") and appear / vanish
(appear="0", vanish="120:1.5").

    out = eng.render(frames, i, mode3d=1, pose_path="shot_pose.csv", protect="head",
                     landmarks_path="shot_pose_landmarks.csv", plate=bg, spill=0.1)
"""
from __future__ import annotations

import ctypes as C
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EFFECTS = ["jpeg", "blocks", "slices", "wave", "sort", "smear", "split", "tint", "scanlines",
           "noise", "echo", "stutter", "mosh"]
MAX_BACK = 24
ABI = 13
PARTS = ("face", "head", "torso", "arms", "hands", "legs", "feet")


class GcParams(C.Structure):
    _fields_ = [("abi", C.c_uint32), ("seed", C.c_uint32), ("intensity", C.c_double), ("fps", C.c_double),
                ("tempo", C.c_double), ("density", C.c_double), ("bursts", C.c_double),
                ("boost", C.c_double), ("gains", C.c_double * 13), ("tint", C.c_double),
                ("quality", C.c_int32), ("bleed", C.c_int32),
                # 3D
                ("mode3d", C.c_int32), ("pose_flags", C.c_int32), ("yaw", C.c_double), ("pitch", C.c_double),
                ("roll", C.c_double), ("lock", C.c_double), ("cam_dist", C.c_double), ("depth", C.c_double),
                ("tilt", C.c_double), ("pose_smooth", C.c_double), ("track_offset", C.c_double),
                ("pose_path", C.c_char_p), ("landmarks_path", C.c_char_p),
                # body parts, plate
                ("only", C.c_uint32), ("protect", C.c_uint32), ("targets", C.c_uint32 * 13), ("overlay", C.c_uint32),
                ("feather", C.c_double), ("spill", C.c_double),
                # layout box and hits
                ("layout_mode", C.c_int32), ("_pad2", C.c_int32), ("layout", C.c_double * 4),
                ("box_grow", C.c_double), ("hits", C.c_char_p), ("hit_len", C.c_double),
                # appear / vanish
                ("appear", C.c_char_p), ("vanish", C.c_char_p), ("trans_len", C.c_double),
                # from the shot scan; a frame planned by the host
                ("follow", C.c_double), ("motion", C.c_double), ("reveal_set", C.c_int32),
                ("reveal_idx", C.c_int32), ("reveal_set_q", C.c_double), ("landmarks", C.POINTER(C.c_double)),
                # ABI 9: the layout box grown per axis (box_grow = sideways), low resolution
                ("box_grow_y", C.c_double), ("res_lines", C.c_double), ("res_drops", C.c_double),
                # ABI 10: per effect sizes
                ("scales", C.c_double * 13),
                # ABI 11: keys naming this frame and the 24 before it (motion cached by them)
                ("frame_keys", C.POINTER(C.c_uint64)),
                ("mosh", C.c_double * 9)]                  # ABI 13: len, cover, smear, melt, blocks,
#                                            repeat, under, trail, spread


class GcImage(C.Structure):
    _fields_ = [("ptr", C.c_void_p), ("width", C.c_int32), ("height", C.c_int32),
                ("stride", C.c_int64), ("format", C.c_int32), ("flags", C.c_int32)]


IMG_STRAIGHT = 1          # GcImage flag: 8-bit straight alpha (earlier frames only)


class GcStats(C.Structure):
    _fields_ = [("ms", C.c_double), ("echo", C.c_int32), ("stutter", C.c_int32), ("mosh", C.c_int32),
                ("has_box", C.c_int32), ("bbox", C.c_int32 * 4), ("frame_fx", C.c_int32 * 10),
                ("flags", C.c_int32), ("warn", C.c_int32), ("has_view", C.c_int32), ("_pad", C.c_int32),
                ("view", C.c_double * 4), ("hit", C.c_double), ("reveal", C.c_int32), ("_pad3", C.c_int32),
                ("reveal_q", C.c_double), ("motion", C.c_double), ("layout_from", C.c_int32),
                ("res_block", C.c_int32)]


LIB_NAME = {"win32": "glitch_core.dll", "darwin": "libglitch_core.dylib"}.get(sys.platform, "libglitch_core.so")


def library_path() -> Path | None:
    """GLITCHER_CORE, else the release build in engine/target, else next to this file (or, in
    the packaged app, in its bundle / next to the executable)."""
    cands = [os.environ.get("GLITCHER_CORE"), HERE / "engine" / "target" / "release" / LIB_NAME, HERE / LIB_NAME]
    if getattr(sys, "frozen", False):
        cands += [Path(getattr(sys, "_MEIPASS", HERE)) / LIB_NAME, Path(sys.executable).parent / LIB_NAME]
    for p in cands:
        if p and Path(p).is_file():
            return Path(p)
    return None


def load(path=None):
    path = Path(path) if path else library_path()
    if path is None:
        raise FileNotFoundError("glitch_core library not found: build it (cd engine; cargo build --release) "
                                "or set GLITCHER_CORE")
    lib = C.CDLL(str(path))
    lib.gc_version.restype = C.c_char_p
    lib.gc_engine_new.restype = C.c_void_p
    lib.gc_engine_free.argtypes = [C.c_void_p]
    lib.gc_needed.argtypes = [C.c_void_p, C.POINTER(GcParams), C.c_int64, C.c_int32, C.c_int32, C.c_int32,
                              C.POINTER(C.c_int32)]
    lib.gc_render.argtypes = [C.c_void_p, C.POINTER(GcParams), C.c_int64, C.POINTER(GcImage), C.POINTER(GcImage),
                              C.POINTER(GcImage), C.POINTER(GcImage), C.POINTER(GcImage), C.POINTER(GcStats)]
    lib.gc_sizes.argtypes = [C.POINTER(C.c_int32)]
    sz = (C.c_int32 * 3)()
    lib.gc_sizes(sz)
    mine = (C.sizeof(GcParams), C.sizeof(GcImage), C.sizeof(GcStats))
    if tuple(sz) != mine:
        raise RuntimeError(f"glitch_core {path.name}: struct sizes {tuple(sz)} differ from this module's {mine} "
                           "(library and glitch_native.py from different versions)")
    lib.gc_last_error.argtypes = [C.c_void_p]
    lib.gc_last_error.restype = C.c_char_p
    lib.gc_premultiply.argtypes = [C.c_void_p, C.c_int32, C.c_int32, C.c_int64, C.c_int32, C.POINTER(GcImage),
                                   C.c_int32, C.c_int32]
    lib.gc_unpremultiply.argtypes = [C.POINTER(GcImage), C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_void_p,
                                     C.c_int64, C.c_int32]
    if hasattr(lib, "gc_planes_to_work"):                     # 2.3.2: EXR working-format conversions
        P4 = C.POINTER(C.c_void_p)
        lib.gc_planes_to_work.argtypes = [P4, C.POINTER(C.c_int32), C.POINTER(C.c_int64), C.c_int32, C.c_int32,
                                          C.c_int32, C.c_void_p, C.c_int64]
        lib.gc_work_to_planes.argtypes = [C.c_void_p, C.c_int32, C.c_int32, C.c_int64, C.c_int32, C.c_void_p,
                                          C.c_int32, C.c_int32, C.c_int64, C.c_int32, C.c_int32, P4,
                                          C.POINTER(C.c_int32), C.POINTER(C.c_int64), P4, C.c_int32, C.c_int64]
        lib.gc_unpremultiply_keep.argtypes = [C.POINTER(GcImage), C.POINTER(GcImage), C.c_int32, C.c_int32,
                                              C.c_int32, C.c_int32, C.c_void_p, C.c_int64, C.c_void_p, C.c_int32,
                                              C.c_int32, C.c_int64, C.c_int32, C.c_int32]
    lib.gc_parse_parts.argtypes = [C.c_void_p, C.c_char_p]
    lib.gc_parse_targets.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32)]
    return lib


def part_bits(parts) -> int:
    """'head,hands' / ('head', 'hands') -> the engine's part bits (groups upper/lower/body too)."""
    items = parts.replace("+", ",").split(",") if isinstance(parts, str) else list(parts or ())
    groups = {"upper": ("head", "torso", "arms", "hands"), "lower": ("legs", "feet"), "body": PARTS}
    bits = 0
    for it in (x.strip().lower() for x in items):
        if not it or it == "all":
            continue
        for g in groups.get(it, (it,)):
            if g not in PARTS:
                raise ValueError(f"unknown body part {it!r}")
            bits |= 1 << PARTS.index(g)
    return bits


def to_premul(img) -> np.ndarray:
    """RGBA (PIL / uint8 0..255 / float 0..255, straight alpha) -> float32 premultiplied 0..1."""
    a = np.asarray(img.convert("RGBA") if hasattr(img, "convert") else img, dtype=np.float32) / 255.0
    out = np.empty_like(a)
    out[..., :3] = a[..., :3] * a[..., 3:4]
    out[..., 3] = a[..., 3]
    return np.ascontiguousarray(out)


def from_premul(p: np.ndarray, as_uint8: bool = True) -> np.ndarray:
    """float32 premultiplied 0..1 -> straight RGBA 0..255 (uint8, or float32 for HDR)."""
    a = p[..., 3:4]
    rgb = np.where(a > 0, p[..., :3] / np.maximum(a, 1e-8), 0.0)
    out = np.concatenate([rgb, a], axis=-1) * 255.0
    if as_uint8:
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return out.astype(np.float32)


def _image(arr: np.ndarray) -> GcImage:
    """A premultiplied float32 array, or (earlier frames only) an 8-bit straight-alpha or a
    premultiplied half-float one."""
    assert arr.dtype in (np.float32, np.uint8, np.float16) and arr.flags.c_contiguous and arr.ndim == 3 \
        and arr.shape[2] == 4
    h, w = arr.shape[:2]
    if arr.dtype == np.uint8:
        return GcImage(arr.ctypes.data, w, h, 4 * w, 3, IMG_STRAIGHT)
    if arr.dtype == np.float16:
        return GcImage(arr.ctypes.data, w, h, 4 * w, 1, 0)
    return GcImage(arr.ctypes.data, w, h, 4 * w, 0, 0)


class Engine:
    def __init__(self, path=None):
        self.lib = load(path)
        self.version = self.lib.gc_version().decode()
        self._e = self.lib.gc_engine_new()

    def __del__(self):
        if getattr(self, "_e", None):
            self.lib.gc_engine_free(self._e)
            self._e = None

    @staticmethod
    def params(seed=0, intensity=0.5, fps=25.0, tempo=1.0, density=1.0, bursts=0.5, boost=0.0, gains=None,
               tint=0.0, quality=0, bleed=-1, mode3d=0, yaw=0.0, pitch=0.0, roll=0.0, lock=1.0, cam_dist=0.0,
               depth=0.35, tilt=0.25, pose_path=None, pose_smooth=0.0, pose_unwrap=False, no_pose_pitch=False,
               no_pose_roll=False, track_offset=0.0, landmarks_path=None, only=(), protect=(), targets=None,
               feather=1.0, spill=0.05, overlay=False, layout=None, box_grow=0.0, hits="", hit_len=0.5,
               appear="", vanish="", trans_len=1.0, reveal=None, landmarks=None, lowres=0.0, drops=0.0,
               scales=None, frame_keys=None, mosh=None):
        """box_grow: a number (both axes) or (x, y). Gains not given are the defaults (1; the wave 0).
        mosh: {key: value} for any of glitch.MOSH_KEYS (the datamosh's own controls)."""
        g = [DEFAULT_GAINS.get(fx, 1.0) for fx in EFFECTS]
        for k, v in (gains or {}).items():
            g[EFFECTS.index(k)] = float(v)
        t = [0] * 13
        for k, v in (targets or {}).items():
            t[EFFECTS.index(k)] = part_bits(v)
        enc = lambda s: None if not s else str(s).encode("utf-8")       # noqa: E731
        flags = (1 if no_pose_pitch else 0) | (2 if no_pose_roll else 0) | (4 if pose_unwrap else 0)
        p = GcParams(ABI, int(seed) & 0xFFFFFFFF, intensity, fps, tempo, density, bursts, boost,
                     (C.c_double * 13)(*g), tint, int(quality or 0), -1 if bleed is None else int(bleed),
                     int(bool(mode3d)), flags, yaw, pitch, roll, lock, cam_dist or 0.0, depth, tilt, pose_smooth,
                     track_offset, enc(pose_path), enc(landmarks_path), part_bits(only), part_bits(protect),
                     (C.c_uint32 * 13)(*t), int(bool(overlay)), feather, spill,
                     0 if layout is None else 1, 0, (C.c_double * 4)(*(layout or (0, 0, 0, 0))), _xy(box_grow)[0],
                     enc(hits), hit_len, enc(appear), enc(vanish), trans_len)
        p.box_grow_y = _xy(box_grow)[1]
        p.res_lines, p.res_drops = max(0.0, float(lowres or 0.0)), max(0.0, float(drops or 0.0))
        sz = [1.0] * 13
        for k, v in (scales or {}).items():
            sz[EFFECTS.index(k)] = float(v)
        p.scales = (C.c_double * 13)(*sz)
        p.mosh = (C.c_double * 9)(*_mosh(mosh))
        if frame_keys is not None and any(frame_keys):
            keys = (C.c_uint64 * (MAX_BACK + 1))(*[int(k) & 0xFFFFFFFFFFFFFFFF for k in frame_keys])
            p._keys = keys                                # kept alive with the params
            p.frame_keys = keys
        if reveal is not None:                            # glitch.py's reveal tuple, as planned
            kind = str(reveal[0])
            p.reveal_set = {"hidden": 4, "in": 2, "out": 3}.get(kind, 1)
            if kind in ("in", "out"):
                p.reveal_set_q = float(reveal[1])
                p.reveal_idx = int(reveal[2]) if len(reveal) > 2 else 0
        if landmarks is not None:
            lm = np.ascontiguousarray(np.asarray(landmarks, np.float64).reshape(33, 3))
            p._lm = lm                                    # kept alive with the params
            p.landmarks = lm.ctypes.data_as(C.POINTER(C.c_double))
        return p

    def needed(self, p: GcParams, frame: int, w: int, h: int, max_back: int) -> list[int]:
        buf = (C.c_int32 * MAX_BACK)()
        n = self.lib.gc_needed(self._e, C.byref(p), frame, w, h, max_back, buf)
        if n < 0:
            raise RuntimeError(f"gc_needed failed ({n})")
        return list(buf[:n])

    def last_error(self) -> str:
        return (self.lib.gc_last_error(self._e) or b"").decode("utf-8", "replace")

    def render_premul(self, cur: np.ndarray, back: dict, frame: int, p: GcParams, plate=None, matte=False):
        """cur: premultiplied float32 (h, w, 4); back: {k: frame k back: premultiplied float32, or
        uint8 straight alpha (read in place, no float copy)}; plate: premultiplied float32
        background or None. matte=True: also the glitch matte (h, w)."""
        hist = (GcImage * MAX_BACK)()
        for k, arr in back.items():
            if 1 <= k <= MAX_BACK and arr is not None:
                hist[k - 1] = _image(arr)
        out = np.empty_like(cur)
        st = GcStats()
        ci, oi = _image(cur), _image(out)
        pi = C.byref(_image(plate)) if plate is not None else None
        m = np.zeros_like(cur) if matte else None
        mi = C.byref(_image(m)) if matte else None
        r = self.lib.gc_render(self._e, C.byref(p), frame, C.byref(ci), hist, pi, C.byref(oi), mi, C.byref(st))
        if r != 0:
            raise RuntimeError(f"gc_render failed ({r})")
        if st.warn:
            self.warning = self.last_error()
        if matte:
            return out, st, m[..., 0].copy()
        return out, st

    @staticmethod
    def shot_box(frames):
        """The union of the subject's boxes (alpha > 8) over frames - the layout box glitch.py's
        app uses by default; None if no frame has a subject."""
        box = None
        for f in frames:
            a = np.asarray(f)[..., 3]
            ys, xs = np.nonzero(a > 8)
            if ys.size == 0:
                ys, xs = np.nonzero(a > 0)
            if ys.size:
                b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        return None if box is None else tuple(float(v) for v in box)

    def render(self, frames, i: int, plate=None, **kw):
        """Frame i of a list of straight-alpha RGBA frames -> straight uint8 RGBA array. plate =
        background image (straight RGBA) or None. layout="shot": the whole list's box."""
        if kw.get("layout") == "shot":
            if getattr(self, "_shot_of", None) is not frames:
                self._shot_of, self._shot = frames, self.shot_box(frames)
            kw["layout"] = self._shot
        p = self.params(**kw)
        h, w = np.asarray(frames[i]).shape[:2]
        need = self.needed(p, i, w, h, min(i, MAX_BACK))
        cur = to_premul(frames[i])
        pl = to_premul(plate) if plate is not None else None
        out, _ = self.render_premul(cur, {k: to_premul(frames[i - k]) for k in need}, i, p, pl)
        return from_premul(out)


# --------------------------------------------------------------------------- glitch.py's API
_ENGINE: Engine | None = None
_FAILED: str | None = None


def engine() -> Engine:
    """This process's engine (one per process: its motion cache serves consecutive frames)."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


def available() -> bool:
    """Whether the native engine can be used here (and why not: unavailable_reason())."""
    global _FAILED
    if _ENGINE is not None:
        return True
    if _FAILED is not None:
        return False
    try:
        engine()
        return True
    except (OSError, RuntimeError, FileNotFoundError) as ex:
        _FAILED = f"{type(ex).__name__}: {ex}"
        return False


def unavailable_reason() -> str:
    return _FAILED or ""


# glitch.py's defaults: every effect at 1 but these (off unless asked for); kept equal by a test
DEFAULT_GAINS = {"wave": 0.0}


# --------------------------------------------------------------------------- EXR working format
# glitch.py reads an EXR as channel planes and works on straight, display-encoded RGBA 0..255
# (see glitch.exr_to_work). These are the same conversions on the engine's threads (one pass
# each way instead of ~10 numpy passes and np.power): glitch.py uses them whenever the library
# is here, whichever renderer draws the frames.
EXR_LINEAR, EXR_PREMUL = 1, 2


def has_exr_io() -> bool:
    """Whether this library has the EXR conversions (2.3.2 and later)."""
    return available() and hasattr(engine().lib, "gc_planes_to_work")


def _plane_args(planes):
    """(pointers, formats, strides) of four 2-D half / float planes (None = a missing alpha)."""
    ptrs, fmts, strides = (C.c_void_p * 4)(), (C.c_int32 * 4)(), (C.c_int64 * 4)()
    for c, pl in enumerate(planes):
        if pl is None:
            continue
        assert pl.ndim == 2 and pl.dtype in (np.float16, np.float32) and pl.strides[1] == pl.itemsize
        ptrs[c] = pl.ctypes.data
        fmts[c] = 1 if pl.dtype == np.float16 else 0
        strides[c] = pl.strides[0] // pl.itemsize
    return ptrs, fmts, strides


def exr_planes_to_work(planes, flags: int) -> np.ndarray:
    """Four planes (R, G, B, A; A may be None) -> the working image, float32 (H, W, 4)."""
    h, w = planes[0].shape
    out = np.empty((h, w, 4), np.float32)
    ptrs, fmts, strides = _plane_args(planes)
    if engine().lib.gc_planes_to_work(ptrs, fmts, strides, w, h, flags, out.ctypes.data, 4 * w) != 0:
        raise ValueError("bad EXR planes")
    return out


def work_to_exr_planes(work: np.ndarray, flags: int, dtype, src=None, raw=None, pad=(0, 0)) -> list:
    """The working image (H, W, 4) -> four planes of `dtype` (float16 / float32). With `src` (the
    working image the frame was rendered from) and `raw` (that file's planes) pixels the render
    left as they were get the file's own values; `pad` = (py, px), where src sits in work."""
    work = np.ascontiguousarray(work, np.float32)
    h, w = work.shape[:2]
    outs = [np.empty((h, w), dtype) for _ in range(4)]
    optr = (C.c_void_p * 4)(*[o.ctypes.data for o in outs])
    if src is not None:
        src = np.ascontiguousarray(src, np.float32)
        sh, sw = src.shape[:2]
        rp, rf, rs = _plane_args(raw)
        sargs = (src.ctypes.data, sw, sh, 4 * sw, int(pad[1]), int(pad[0]), rp, rf, rs)
    else:
        sargs = (None, 0, 0, 0, 0, 0, None, None, None)
    r = engine().lib.gc_work_to_planes(work.ctypes.data, w, h, 4 * w, flags, *sargs, optr,
                                       1 if np.dtype(dtype) == np.float16 else 0, w)
    if r != 0:
        raise ValueError("bad frame for the EXR conversion")
    return outs


MOSH_KEYS = ("len", "cover", "smear", "melt", "blocks",       # glitch.MOSH_KEYS
             "repeat", "under", "trail", "spread")
MOSH_DEFAULTS = (1.0, 0.25, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)


def _mosh(d) -> tuple:
    """The datamosh options {key: value} (any subset) -> GcParams.mosh's nine values."""
    d = dict(d or {})
    bad = set(d) - set(MOSH_KEYS)
    if bad:
        raise ValueError(f"unknown mosh option(s): {sorted(bad)}; valid: {', '.join(MOSH_KEYS)}")
    return tuple(float(d.get(k, v)) for k, v in zip(MOSH_KEYS, MOSH_DEFAULTS, strict=True))


def _xy(v) -> tuple[float, float]:
    """A number (both axes) or an (x, y) pair -> (x, y), as glitch.pad_xy."""
    if isinstance(v, (tuple, list, np.ndarray)):
        x = float(v[0]) if len(v) else 0.0
        return max(0.0, x), max(0.0, float(v[1]) if len(v) > 1 else x)
    x = max(0.0, float(v or 0.0))
    return x, x


def _straight(img, is_float: bool) -> np.ndarray:
    """glitch.py's frame (PIL image, or float32 0..255 array) as a contiguous straight RGBA array."""
    if is_float:
        return np.ascontiguousarray(np.asarray(img, np.float32))
    return np.ascontiguousarray(np.asarray(img if img.mode == "RGBA" else img.convert("RGBA")))


def _canvas(lib, img, size, at, dtype=np.float32) -> np.ndarray:
    """img premultiplied into a zero float32 (or float16) canvas of `size` (w, h) at `at` (x, y):
    the padding and the conversion in one pass, on the engine's threads."""
    is_float = isinstance(img, np.ndarray)
    a = _straight(img, is_float)
    h, w = a.shape[:2]
    full = (w, h) == tuple(size)
    out = (np.empty if full else np.zeros)((size[1], size[0], 4), dtype)   # padding stays zero
    r = lib.gc_premultiply(a.ctypes.data, w, h, 4 * w, 0 if is_float else 3, C.byref(_image(out)), at[0], at[1])
    if r != 0 and dtype == np.float16:                       # a library before 2.3.2: no half output
        return _canvas(lib, img, size, at).astype(np.float16)
    if r != 0:
        raise ValueError(f"frame of {w}x{h} doesn't fit the {size[0]}x{size[1]} canvas at {at}")
    return out


def engine_frame(img):
    """A decoded frame in the form the engine reads in place, for SeqHistory to keep: 8-bit
    (PIL) -> uint8 straight RGBA (4 bytes a pixel); float (EXR, straight 0..255) -> premultiplied
    half float 0..1 (8 bytes a pixel, half a float32 copy; HDR kept, ~1e-4 of the value off,
    far below what 8 or 10 bits can show). Converted through the engine's own premultiply, so
    it is the float path's value, rounded to half once."""
    if isinstance(img, np.ndarray):
        if img.dtype == np.float32 and img.ndim == 3 and img.shape[2] == 4:
            return _canvas(engine().lib, img, (img.shape[1], img.shape[0]), (0, 0), np.float16)
        return img
    return _straight(img, False)


def _earlier(lib, h, size, at) -> np.ndarray:
    """An earlier frame for the engine. 8-bit ones (PIL images, or the uint8 arrays SeqHistory
    keeps for the native engine) stay 8-bit straight alpha, and half-float ones (SeqHistory's
    EXR frames, premultiplied) stay half: the engine reads both in place, no float copy, no
    conversion. Other float frames become a premultiplied float canvas. Placed at `at` on a
    canvas of `size` when there is padding."""
    if isinstance(h, np.ndarray) and h.dtype == np.float16:
        if (h.shape[1], h.shape[0]) == tuple(size) and h.flags.c_contiguous:
            return h
        out = np.zeros((size[1], size[0], 4), np.float16)
        out[at[1]:at[1] + h.shape[0], at[0]:at[0] + h.shape[1]] = h
        return out
    if isinstance(h, np.ndarray) and h.dtype != np.uint8:
        return _canvas(lib, h, size, at)
    a = h if isinstance(h, np.ndarray) else _straight(h, False)
    if (a.shape[1], a.shape[0]) == tuple(size) and a.flags.c_contiguous:
        return a                                         # no padding: the array itself
    out = np.zeros((size[1], size[0], 4), np.uint8)
    out[at[1]:at[1] + a.shape[0], at[0]:at[0] + a.shape[1]] = a
    return out


def _from_canvas(lib, p: np.ndarray, box, as_float: bool) -> np.ndarray:
    """The (x0, y0, x1, y1) part of a premultiplied canvas as straight RGBA (uint8, or float32 0..255)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    out = np.empty((h, w, 4), np.float32 if as_float else np.uint8)
    r = lib.gc_unpremultiply(C.byref(_image(p)), x0, y0, w, h, out.ctypes.data, 4 * w, 0 if as_float else 3)
    if r != 0:
        raise ValueError("bad output box")
    return out


def _file_key(path, size, io, canvas) -> int:
    """A 64-bit name for a frame as the engine sees it: the file (path, modification time and
    size, so an edited file is a new frame), how it was read (io, preview size) and the canvas
    it sits on. 0 = can't tell (no such file): the engine then goes by the frame's content."""
    import hashlib
    import json
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return 0
    ident = (os.path.realpath(str(path)), st.st_mtime_ns, st.st_size, repr(size),
             json.dumps(io, sort_keys=True, default=str), tuple(canvas))
    v = int.from_bytes(hashlib.blake2b(repr(ident).encode(), digest_size=8).digest(), "little")
    return v or 1


def _frame_keys(history, history_key, canvas) -> list[int] | None:
    """Keys for this frame (0) and the earlier ones (1..24), from a SeqHistory-like history
    (its key(k) and io) and glitch()'s history_key; None when there is nothing to name them by."""
    keyf = getattr(history, "key", None)
    if keyf is None or history_key is None:
        return None
    io = getattr(history, "io", None)
    keys = [_file_key(history_key[0], history_key[1] if len(history_key) > 1 else None, io, canvas)]
    for k in range(1, MAX_BACK + 1):
        hk = keyf(k)
        keys.append(_file_key(hk[0], hk[1], io, canvas) if hk else 0)
    return keys


def _history_len(history) -> int:
    """How many earlier frames exist (the engine then asks only for those)."""
    if history is None:
        return 0
    n = len(getattr(history, "paths", None) or []) if hasattr(history, "paths") else None
    if n is None and isinstance(history, (list, tuple)):
        n = len(history)
    return MAX_BACK if n is None else min(MAX_BACK, n)


def _history_frame(history, k):
    if history is None:
        return None
    if callable(history):
        return history(k)
    return history[k - 1] if 1 <= k <= len(history) else None


def glitch(img, t: float = 0.0, *, seed=None, intensity: float = 0.5, fps: float = 25.0, tempo: float = 1.0,
           density: float = 1.0, bursts: float = 0.5, pad: float = 0.0, tint: float = 0.0, skip=(), bleed=None,
           quality=None, bbox=None, shift=(0.0, 0.0), frame=None, trim: bool = False, yaw=None, lock: float = 1.0,
           cam_dist: float = 3.0, depth: float = 0.35, pitch=None, roll=None, tilt: float = 0.25, gains=None,
           boost: float = 0.0, history=None, history_key=None, reveal=None, landmarks=None, only=(), protect=(),
           targets=None, feather: float = 1.0, plate=None, spill: float = 0.05, grow=0.0, lowres: float = 0.0,
           drops: float = 0.0, scales=None, mosh=None, matte: bool = False):
    """glitch.glitch() rendered by the native engine: same arguments, same frame types in and out
    (PIL image -> PIL image, float32 0..255 straight array -> float32 array), same layout box,
    3D angles, reveals, body parts and plate. The look is the engine's (its own random events,
    the time effects on the subject before a plate). matte=True also returns the glitch matte
    (float32 0..1, the output's size): (image, matte)."""
    from PIL import Image
    is_float = isinstance(img, np.ndarray)
    eng = engine()
    lib = eng.lib
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**31)
    if frame is None:
        frame = int(math.floor(t * fps + 1e-6))        # as glitch.glitch()
    g = {**DEFAULT_GAINS, **{fx: float(v) for fx, v in (gains or {}).items()}}
    for fx in skip:
        g[fx] = 0.0
    W, H = (img.shape[1], img.shape[0]) if is_float else img.size
    pl = None
    if plate is not None:
        pw, ph = (plate.shape[1], plate.shape[0]) if isinstance(plate, np.ndarray) else plate.size
        if (pw, ph) != (W, H):
            raise ValueError(f"plate is {pw}x{ph}, frame is {W}x{H}: sizes must match")
        pl = _canvas(lib, plate, (W, H), (0, 0))
    padx, pady = _xy(pad)
    py, px = (0, 0) if pl is not None else (int(H * pady), int(W * padx))
    Wp, Hp = W + 2 * px, H + 2 * py
    cur = _canvas(lib, img, (Wp, Hp), (px, py))
    lay = None
    if bbox is not None:
        lay = (bbox[0] + px + shift[0], bbox[1] + py + shift[1], bbox[2] + px + shift[0], bbox[3] + py + shift[1])
    lm = None
    if landmarks is not None:
        lm = np.array(landmarks, np.float64).reshape(33, 3)
        lm[:, 0] += px
        lm[:, 1] += py
    is3d = yaw is not None or pitch is not None or roll is not None
    p = eng.params(seed=seed, intensity=float(np.clip(intensity, 0, 1)), fps=fps, tempo=tempo, density=density,
                   bursts=bursts, boost=boost, gains=g, tint=tint, quality=int(quality or 0),
                   bleed=-1 if bleed is None else int(bleed), mode3d=int(is3d), yaw=float(yaw or 0.0),
                   pitch=float(pitch or 0.0), roll=float(roll or 0.0), lock=lock, cam_dist=cam_dist or 3.0,
                   depth=depth, tilt=tilt, only=only or (), protect=protect or (),
                   targets={fx: v for fx, v in (targets or {}).items()}, feather=feather, spill=spill,
                   layout=lay, box_grow=grow, lowres=lowres, drops=drops, scales=scales, mosh=mosh,
                   reveal=reveal if reveal is not None else ("visible",), landmarks=lm)
    if history is not None and getattr(history, "plates", None):
        # glitch.py's comp mode hands earlier frames already on their plates; the engine runs
        # the time effects on the subject alone and composites afterwards, so it wants them bare.
        import copy
        history = copy.copy(history)
        history.plates = None
    if history is not None:
        # frames named by their file: the engine caches the mosh's motion by these names, so it
        # asks for the frames in between only while it hasn't seen them (a render worker goes
        # through the shot in order)
        keys = _frame_keys(history, history_key, (Wp, Hp, px, py))
        if keys is not None and is_float:
            # EXR: this frame goes to the engine exactly (float32), the same file as an earlier
            # frame later as half float. Under one name the cache would then mix the two, and a
            # frame's motion would depend on what the cache held. This frame stays unnamed.
            keys[0] = 0
        if keys is not None:
            kk = (C.c_uint64 * (MAX_BACK + 1))(*keys)
            p._keys = kk
            p.frame_keys = kk
    back = {}
    for k in eng.needed(p, int(frame), Wp, Hp, _history_len(history)):
        h = _history_frame(history, k)
        if h is None:
            continue
        hw, hh = (h.shape[1], h.shape[0]) if isinstance(h, np.ndarray) else h.size
        if (hw, hh) == (W, H):
            back[k] = _earlier(lib, h, (Wp, Hp), (px, py))
    res = eng.render_premul(cur, back, int(frame), p, pl, matte=matte)
    out, m = res[0], (res[2] if matte else None)
    box = (0, 0, Wp, Hp)
    if trim:
        ys, xs = np.nonzero(out[..., 3] * 255.0 + 0.5 >= 1.0)   # alpha > 0 once 8-bit
        if ys.size:
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            m = None if m is None else m[box[1]:box[3], box[0]:box[2]]
    if is_float and hasattr(lib, "gc_unpremultiply_keep"):
        # float frames (EXR): where the engine left a pixel as it was, hand back the input's own
        # value; the straight -> premultiplied -> straight round trip is off by ~1e-5, and
        # glitch.py's EXR writer copies untouched pixels from the file only when they compare
        # equal (8-bit frames round back exactly anyway). One pass on the engine's threads.
        x0, y0, x1, y1 = box
        a = np.empty((y1 - y0, x1 - x0, 4), np.float32)
        src = _straight(img, True)
        if lib.gc_unpremultiply_keep(C.byref(_image(out)), C.byref(_image(cur)), x0, y0, x1 - x0, y1 - y0,
                                     a.ctypes.data, 4 * (x1 - x0), src.ctypes.data, W, H, 4 * W, px, py) != 0:
            raise ValueError("bad output box")
        return (a, m) if matte else a
    a = _from_canvas(lib, out, box, is_float)
    if is_float:
        # (a library before 2.3.2: the same in numpy)
        x0, y0, x1, y1 = box
        ys, xs = np.nonzero(np.all(out[y0:y1, x0:x1] == cur[y0:y1, x0:x1], axis=2))
        if ys.size:
            # only the untouched pixels, gathered (no full-size copies of a 4K float frame)
            iy, ix = ys + (y0 - py), xs + (x0 - px)              # in the input's coordinates
            inside = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)  # padding stays as rendered (0)
            ys, xs, iy, ix = ys[inside], xs[inside], iy[inside], ix[inside]
            v = np.asarray(img, np.float32)[iy, ix]
            v[v[:, 3] <= 0] = 0
            v[:, 3] = np.clip(v[:, 3], 0, 255)
            a[ys, xs] = v
    else:
        a = Image.fromarray(a, "RGBA")
    return (a, m) if matte else a
