//! glitch.py's EXR working format, converted on the engine's threads.
//!
//! glitch.py reads an EXR as separate channel planes (half or float, linear, premultiplied by
//! default) and works on straight-alpha, display-encoded (sRGB curve) RGBA on a 0..255 scale.
//! Doing that in numpy cost ~2 s a 4K frame (unpremultiply, `np.power` for the curve, stacking
//! the planes, the way back, the untouched-pixel pass-through, half-float casts) - twenty times
//! the render. Here it is one parallel pass each way.
//!
//! The arithmetic is glitch.py's `exr_to_work` / `work_to_exr` in f32, but for the power in the
//! sRGB curve: computed here without libm (see `pow_pos`), where numpy uses the platform's
//! `powf`. The two differ in the last bit of a few values, far below what half floats keep.

use crate::pixfmt::{f32_to_halves, halves_to_f32, PixFmt};
#[cfg(test)]
use crate::pixfmt::f32_to_f16;
use rayon::prelude::*;

/// Rows per parallel job at least: each job allocates its row buffers once (rayon calls the
/// `for_each_init` closure per job, and unbounded splitting made that nearly per row).
const ROWS: usize = 16;

/// File values are linear: sRGB-encode on the way in, decode on the way out.
pub const WF_LINEAR: i32 = 1;
/// File values are premultiplied: unpremultiply on the way in, premultiply on the way out.
pub const WF_PREMUL: i32 = 2;

/// One channel plane of a frame: half or float, `stride` elements per row; `One` for a missing
/// alpha channel (reads as 1).
#[derive(Clone, Copy)]
pub enum Plane {
    F32 { ptr: usize, stride: usize },
    F16 { ptr: usize, stride: usize },
    One,
}

impl Plane {
    /// # Safety
    /// `ptr` addresses rows of at least `w` elements of the format, `stride` elements apart.
    pub unsafe fn new(ptr: *const u8, fmt: PixFmt, stride: usize) -> Option<Plane> {
        if ptr.is_null() {
            return Some(Plane::One);
        }
        match fmt {
            PixFmt::F32 => Some(Plane::F32 { ptr: ptr as usize, stride }),
            PixFmt::F16 => Some(Plane::F16 { ptr: ptr as usize, stride }),
            _ => None,
        }
    }

    /// Row `y`, `w` values from column `x0`, into `buf` as f32 (half values are exact in f32).
    #[inline]
    fn row(&self, y: usize, x0: usize, buf: &mut [f32]) {
        match *self {
            Plane::F32 { ptr, stride } => {
                let s = unsafe { std::slice::from_raw_parts((ptr as *const f32).add(y * stride + x0), buf.len()) };
                buf.copy_from_slice(s);
            }
            Plane::F16 { ptr, stride } => {
                let s = unsafe { std::slice::from_raw_parts((ptr as *const u16).add(y * stride + x0), buf.len()) };
                halves_to_f32(s, buf);
            }
            Plane::One => buf.fill(1.0),
        }
    }
}

/// x^k for x > 0, from basic arithmetic in f64 (no libm, so the same bits on every platform,
/// like the rest of the engine): ln x from the exponent bits and the atanh series of the
/// mantissa, e^y from its Taylor series after taking out whole powers of 2. Error ~1e-13
/// relative before the final rounding to f32: the correctly rounded result but in the rarest
/// near-ties. Written without branches or int <-> float conversions so a run of values goes
/// through SIMD lanes (`powf` per value was most of a 4K frame's conversion time). For finite
/// x > 0 only.
#[inline(always)]
fn pow_pos(x: f32, k: f64) -> f64 {
    const LN2: f64 = std::f64::consts::LN_2;
    const TWO52: f64 = 4_503_599_627_370_496.0;
    let b = (x as f64).to_bits();
    // exponent and mantissa in [1, 2); the exponent as a float via the 2^52 trick
    let e = f64::from_bits(0x4330_0000_0000_0000 | ((b >> 52) & 0x7FF)) - (TWO52 + 1023.0);
    let m = f64::from_bits((b & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let hi = m > std::f64::consts::SQRT_2;
    let (m, e) = (if hi { m * 0.5 } else { m }, if hi { e + 1.0 } else { e }); // |t| <= 0.172
    // ln m = 2 atanh t = 2 (t + t^3/3 + ...), t = (m - 1) / (m + 1)
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let s = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0
        + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0 + t2 * (1.0 / 15.0)))))));
    let y = k * (2.0 * t * s + e * LN2);
    // e^y = 2^n e^r, |r| <= ln2 / 2; 2^n from n's bits (|y| < 230 for finite x: a normal f64)
    let n = (y * (1.0 / LN2) + 0.5).floor();
    let r = y - n * LN2;
    let p = 1.0 + r * (1.0 + r * (1.0 / 2.0 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0
        + r * (1.0 / 720.0 + r * (1.0 / 5040.0 + r * (1.0 / 40320.0 + r * (1.0 / 362880.0
        + r * (1.0 / 3628800.0 + r * (1.0 / 39916800.0 + r * (1.0 / 479001600.0))))))))))));
    p * f64::from_bits((n + (1023.0 + TWO52)).to_bits() << 52)
}

const ENC_KNEE: f32 = 0.003_130_8;
const DEC_KNEE: f32 = 0.040_45;

/// glitch.py's `srgb_encode`: the sRGB curve, continued above 1 (HDR survives), mirrored for
/// negatives. Inf stays inf, NaN NaN.
pub fn srgb_encode(x: f32) -> f32 {
    let mut v = [x];
    curve_row::<true>(&mut v);
    v[0]
}

pub fn srgb_decode(y: f32) -> f32 {
    let mut v = [y];
    curve_row::<false>(&mut v);
    v[0]
}

/// The curves over a row in place. Values on the straight part (the transparent and dark ones:
/// most of a cutout's frame) are done at once; the rest are gathered into one dense run for
/// `pow_pos`, which then fills whole SIMD lanes, and put back.
fn curve_row<const ENC: bool>(v: &mut [f32]) {
    let mut at: Vec<u32> = Vec::with_capacity(v.len());
    let mut base: Vec<f32> = Vec::with_capacity(v.len());
    for (i, x) in v.iter_mut().enumerate() {
        let ax = x.abs();
        let knee = if ENC { ENC_KNEE } else { DEC_KNEE };
        if ax <= knee || !ax.is_finite() {
            let y = if !ax.is_finite() { ax } else if ENC { 12.92 * ax } else { ax / 12.92 };
            *x = y.copysign(*x);
        } else {
            at.push(i as u32);
            base.push(if ENC { ax } else { (ax + 0.055) / 1.055 });
        }
    }
    pow_run(&mut base, if ENC { 1.0 / 2.4 } else { 2.4 });
    for (&i, &p) in at.iter().zip(&base) {
        let x = &mut v[i as usize];
        let y = if ENC { 1.055 * p - 0.055 } else { p };
        *x = y.copysign(*x);
    }
}

/// `pow_pos` over a dense run, compiled for AVX2 too (4 f64 lanes) when the CPU has it: the
/// same arithmetic (Rust never contracts to FMA on its own), so the same bits either way.
fn pow_run(v: &mut [f32], k: f64) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2 (checked)
        return unsafe { pow_run_avx2(v, k) };
    }
    pow_run_plain(v, k)
}

#[inline(always)]
fn pow_run_plain(v: &mut [f32], k: f64) {
    for x in v.iter_mut() {
        *x = pow_pos(*x, k) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pow_run_avx2(v: &mut [f32], k: f64) {
    pow_run_plain(v, k)
}

/// One row of file values (planes, converted in place) -> working RGBA, interleaved. The flags
/// are constants here so each combination compiles to its own branch-free loop.
fn row_to_work<const LIN: bool, const PRE: bool>(r: &mut [f32], g: &mut [f32], b: &mut [f32], a: &[f32],
                                                 out: &mut [f32]) {
    if PRE {
        for (((r, g), b), &a) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()).zip(a) {
            let al = a.clamp(0.0, 1.0);
            let k = al.max(1e-6);
            let ok = al > 1e-6;
            *r = if ok { *r / k } else { 0.0 };
            *g = if ok { *g / k } else { 0.0 };
            *b = if ok { *b / k } else { 0.0 };
        }
    }
    if LIN {
        curve_row::<true>(r);
        curve_row::<true>(g);
        curve_row::<true>(b);
    }
    for (x, o) in out.chunks_exact_mut(4).enumerate() {
        o[0] = r[x] * 255.0;
        o[1] = g[x] * 255.0;
        o[2] = b[x] * 255.0;
        o[3] = a[x].clamp(0.0, 1.0) * 255.0;
    }
}

/// One row of working RGBA -> file values in four planar rows.
fn row_to_file<const LIN: bool, const PRE: bool>(p: &[f32], out: &mut [&mut [f32]; 4]) {
    for (x, q) in p.chunks_exact(4).enumerate() {
        out[0][x] = q[0] / 255.0;
        out[1][x] = q[1] / 255.0;
        out[2][x] = q[2] / 255.0;
        out[3][x] = (q[3] / 255.0).clamp(0.0, 1.0);
    }
    let [r, g, b, a] = out;
    if LIN {
        curve_row::<false>(r);
        curve_row::<false>(g);
        curve_row::<false>(b);
    }
    if PRE {
        for (((r, g), b), &a) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()).zip(a.iter()) {
            *r *= a;
            *g *= a;
            *b *= a;
        }
    }
}

/// Planes (w x h, R G B A) -> the working image in `dst` (`dst_stride` elements per row).
///
/// # Safety
/// The planes address `h` rows of `w` values; `dst` addresses `h` rows of `4 * w` floats.
pub unsafe fn planes_to_work(planes: &[Plane; 4], w: usize, h: usize, flags: i32, dst: *mut f32, dst_stride: usize) {
    let db = dst as usize;
    let conv = match (flags & WF_LINEAR != 0, flags & WF_PREMUL != 0) {
        (true, true) => row_to_work::<true, true>,
        (true, false) => row_to_work::<true, false>,
        (false, true) => row_to_work::<false, true>,
        (false, false) => row_to_work::<false, false>,
    };
    (0..h).into_par_iter().with_min_len(ROWS).for_each_init(
        || vec![0f32; 4 * w],
        |buf, y| {
            let (r, rest) = buf.split_at_mut(w);
            let (g, rest) = rest.split_at_mut(w);
            let (b, a) = rest.split_at_mut(w);
            planes[0].row(y, 0, r);
            planes[1].row(y, 0, g);
            planes[2].row(y, 0, b);
            planes[3].row(y, 0, a);
            let out = unsafe { std::slice::from_raw_parts_mut((db as *mut f32).add(y * dst_stride), 4 * w) };
            conv(r, g, b, a, out);
        },
    );
}

/// What the way out needs to copy untouched pixels from the source file exactly: the working
/// image the frame was rendered from (`sw` x `sh`, placed at (`px`, `py`) in the output) and
/// the file's own planes (the same size).
#[derive(Clone, Copy)]
pub struct Keep {
    pub src: usize,
    pub sw: usize,
    pub sh: usize,
    pub stride: usize,
    pub px: usize,
    pub py: usize,
    pub raw: [Plane; 4],
}

/// An output plane: half or float, `stride` elements per row.
#[derive(Clone, Copy)]
pub struct OutPlane {
    pub ptr: usize,
    pub stride: usize,
}

#[inline]
fn same(q: &[f32], s: &[f32]) -> bool {
    q[0] == s[0] && q[1] == s[1] && q[2] == s[2] && q[3] == s[3]
}

/// The untouched-pixel pass-through for output row `y` (see work_to_planes).
fn keep_row(k: &Keep, y: usize, w: usize, p: &[f32], vals: &mut [&mut [f32]; 4], raw: &mut [f32]) {
    const ZERO: [f32; 4] = [0.0; 4];
    // padding: compared with zero, which the file there is
    let pad_cols = |range: std::ops::Range<usize>, vals: &mut [&mut [f32]; 4]| {
        for x in range {
            if same(&p[4 * x..4 * x + 4], &ZERO) {
                for v in vals.iter_mut() {
                    v[x] = 0.0;
                }
            }
        }
    };
    let sy = y as isize - k.py as isize;
    if sy < 0 || sy as usize >= k.sh {
        pad_cols(0..w, vals);
        return;
    }
    let sy = sy as usize;
    let (x0, x1) = (k.px.min(w), (k.px + k.sw).min(w));
    pad_cols(0..x0, vals);
    pad_cols(x1..w, vals);
    let n = x1 - x0;
    if n == 0 {
        return;
    }
    let s = unsafe { std::slice::from_raw_parts((k.src as *const f32).add(sy * k.stride), 4 * n) };
    let mut fetched = false;
    for i in 0..n {
        let sp = &s[4 * i..4 * i + 4];
        let x = x0 + i;
        let hit = if sp[3] > 0.0 { same(&p[4 * x..4 * x + 4], sp) } else { same(&p[4 * x..4 * x + 4], &ZERO) };
        if hit {
            if !fetched {
                // the file's row, read once a row needs it (rows the glitch covers mostly don't)
                for (c, chunk) in raw.chunks_exact_mut(w).enumerate() {
                    k.raw[c].row(sy, 0, &mut chunk[..n]);
                }
                fetched = true;
            }
            for (c, v) in vals.iter_mut().enumerate() {
                v[x] = raw[c * w + i];
            }
        }
    }
}

/// The working image (w x h) -> output planes R G B A in `fmt` (F16 rounds to nearest even,
/// like numpy's astype). With `keep`, a pixel equal to the source's working value (a source
/// pixel with alpha <= 0 counts as all zero, padding as zero) gets the file's own values
/// instead of the round trip through the conversions.
///
/// # Safety
/// `work` addresses `h` rows of `4 * w` floats, `work_stride` apart; `keep.src` `sh` rows of
/// `4 * sw`, its planes `sh` rows of `sw` values; each output plane `h` rows of `w` values.
#[allow(clippy::too_many_arguments)]
pub unsafe fn work_to_planes(work: *const f32, w: usize, h: usize, work_stride: usize, flags: i32,
                             keep: Option<Keep>, out: &[OutPlane; 4], fmt: PixFmt) {
    let wb = work as usize;
    let conv = match (flags & WF_LINEAR != 0, flags & WF_PREMUL != 0) {
        (true, true) => row_to_file::<true, true>,
        (true, false) => row_to_file::<true, false>,
        (false, true) => row_to_file::<false, true>,
        (false, false) => row_to_file::<false, false>,
    };
    (0..h).into_par_iter().with_min_len(ROWS).for_each_init(
        || vec![0f32; 8 * w],
        |buf, y| {
            let (vals, raw) = buf.split_at_mut(4 * w);
            let (r, rest) = vals.split_at_mut(w);
            let (g, rest) = rest.split_at_mut(w);
            let (b, a) = rest.split_at_mut(w);
            let mut v = [r, g, b, a];
            let p = unsafe { std::slice::from_raw_parts((wb as *const f32).add(y * work_stride), 4 * w) };
            conv(p, &mut v);
            if let Some(k) = &keep {
                keep_row(k, y, w, p, &mut v, raw);
            }
            for (o, row) in out.iter().zip(v.iter()) {
                match fmt {
                    PixFmt::F16 => {
                        let d = unsafe { std::slice::from_raw_parts_mut((o.ptr as *mut u16).add(y * o.stride), w) };
                        f32_to_halves(row, d);
                    }
                    _ => {
                        let d = unsafe { std::slice::from_raw_parts_mut((o.ptr as *mut f32).add(y * o.stride), w) };
                        d.copy_from_slice(row);
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow_is_correctly_rounded_but_for_near_ties() {
        // against f64 powf (far more precise than f32), rounded once to f32
        let (mut n, mut off) = (0u32, 0u32);
        let mut x = 1e-3f32;
        while x < 3e4 {
            for k in [1.0 / 2.4, 2.4] {
                let want = (x as f64).powf(k) as f32;
                let got = pow_pos(x, k) as f32;
                let ulps = (got.to_bits() as i64 - want.to_bits() as i64).abs();
                assert!(ulps <= 1, "{x}^{k}: {got} vs {want}");
                off += (ulps != 0) as u32;
                n += 1;
            }
            x = f32::from_bits(x.to_bits() + 997);
        }
        // 0 of the 417,446 here when written; near-ties may differ by one ulp
        assert!(off * 10_000 <= n, "{off} of {n} values off by an ulp");
        assert_eq!(pow_pos(1.0, 2.4), 1.0);
        assert!((pow_pos(f32::MAX, 2.4) as f32).is_infinite());
        for v in [f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(srgb_encode(v), v);
            assert_eq!(srgb_decode(v), v);
        }
        assert!(srgb_encode(f32::NAN).is_nan() && srgb_decode(f32::NAN).is_nan());
        assert_eq!(srgb_encode(-0.5), -srgb_encode(0.5));
    }

    #[test]
    fn curve_round_trips_and_mirrors() {
        for &x in &[0.0f32, 1e-4, 0.002, 0.0031308, 0.01, 0.18, 0.5, 1.0, 4.0, 100.0] {
            let y = srgb_encode(x);
            assert!((srgb_decode(y) - x).abs() <= 1e-5 * x.max(1.0), "{x}");
            assert_eq!(srgb_encode(-x), -y);
        }
        assert!((srgb_encode(1.0) - 1.0).abs() < 1e-6);
        assert!((srgb_encode(0.18) - 0.4613561).abs() < 1e-5);
    }

    #[test]
    fn untouched_pixels_come_back_as_the_files_values() {
        // a 3x2 frame with 1 px padding: the output is 5x4
        let (sw, sh, px, py) = (3usize, 2usize, 1usize, 1usize);
        let (w, h) = (sw + 2 * px, sh + 2 * py);
        let raw: Vec<Vec<u16>> = (0..4).map(|c| (0..sw * sh).map(|i| f32_to_f16(0.1 + 0.05 * (i + c) as f32)).collect()).collect();
        let planes = [0, 1, 2, 3].map(|c| unsafe { Plane::new(raw[c].as_ptr() as *const u8, PixFmt::F16, sw).unwrap() });
        let mut src = vec![0f32; 4 * sw * sh];
        unsafe { planes_to_work(&planes, sw, sh, WF_LINEAR | WF_PREMUL, src.as_mut_ptr(), 4 * sw) };
        // the render: the source placed in the padded canvas, one pixel changed
        let mut work = vec![0f32; 4 * w * h];
        for y in 0..sh {
            for x in 0..sw {
                let d = 4 * ((y + py) * w + x + px);
                work[d..d + 4].copy_from_slice(&src[4 * (y * sw + x)..4 * (y * sw + x) + 4]);
            }
        }
        let changed = 4 * ((py) * w + px + 1);
        work[changed] += 3.0;
        let mut outs = vec![vec![0u16; w * h]; 4];
        let op = [0, 1, 2, 3].map(|c| OutPlane { ptr: outs[c].as_mut_ptr() as usize, stride: w });
        let keep = Keep { src: src.as_ptr() as usize, sw, sh, stride: 4 * sw, px, py, raw: planes };
        unsafe { work_to_planes(work.as_ptr(), w, h, 4 * w, WF_LINEAR | WF_PREMUL, Some(keep), &op, PixFmt::F16) };
        for y in 0..sh {
            for x in 0..sw {
                let o = (y + py) * w + x + px;
                for c in 0..4 {
                    if y == 0 && x == 1 && c == 0 {
                        assert_ne!(outs[c][o], raw[c][y * sw + x]);
                    } else {
                        assert_eq!(outs[c][o], raw[c][y * sw + x], "pixel {x},{y} channel {c}");
                    }
                }
            }
        }
        assert!(outs.iter().all(|p| p[0] == 0 && p[w * h - 1] == 0));
    }
}
