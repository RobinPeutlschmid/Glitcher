//! Block motion between two frames, for the datamosh: a port of glitch.py's _feat and
//! _block_motion. Exhaustive search of 8x8 blocks, +-3 px, on a downscaled luminance + alpha
//! image, with a small bias toward no motion.

use crate::detmath::hash;
use crate::image::Src;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

pub const MB: usize = 8; // block size, in low-res pixels
pub const MR: i64 = 3; // search radius, in low-res pixels

/// Low-res matching image: luminance where visible plus some alpha, box-averaged by `s`.
pub struct Feat {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

pub fn feature(img: &Src, s: usize) -> Feat {
    let (w, h) = (img.w() / s, img.h() / s);
    let mut v = vec![0f32; w * h];
    let inv = 1.0 / (s * s) as f32;
    v.par_chunks_mut(w.max(1)).enumerate().for_each(|(fy, row)| {
        let mut acc = vec![[0f32; 4]; w];
        let mut buf = Vec::new();
        for yy in 0..s {
            let r = img.row(fy * s + yy, &mut buf);
            for (fx, a) in acc.iter_mut().enumerate() {
                for xx in 0..s {
                    let i = 4 * (fx * s + xx);
                    a[0] += r[i];
                    a[1] += r[i + 1];
                    a[2] += r[i + 2];
                    a[3] += r[i + 3];
                }
            }
        }
        for (o, a) in row.iter_mut().zip(acc.iter()) {
            let (r, g, b, al) = (a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv);
            let lum = (r * 0.299 + g * 0.587 + b * 0.114).min(al.max(0.0));   // premultiplied
            *o = 0.8 * lum + 0.2 * al;
        }
    });
    Feat { w, h, v }
}

/// Backward motion: for every block of `nxt`, the offset (dy, dx) in full-res px where its
/// content sat in `prev` (nxt(x) ~ prev(x + d)). `bs` = block size in full-res px.
pub struct Motion {
    pub bx: usize,
    pub by: usize,
    pub vy: Vec<i32>,
    pub vx: Vec<i32>,
    pub bs: usize,
}

pub fn block_motion(fp: &Feat, fnx: &Feat, s: usize) -> Motion {
    let (by, bx) = (fnx.h / MB, fnx.w / MB);
    let mut vy = vec![0i32; by * bx];
    let mut vx = vec![0i32; by * bx];
    let bias = 0.5 * (MB * MB) as f32 / 255.0;             // glitch.py's 0..255 bias, on 0..1 data
    // blocks whose search window is empty in both frames always pick (0, 0): search only the
    // block rows/columns around content
    let mut lo = (usize::MAX, usize::MAX);
    let mut hi = (0usize, 0usize);
    for y in 0..by * MB {
        for x in 0..bx * MB {
            if fp.v[y * fp.w + x] > 0.0 || fnx.v[y * fnx.w + x] > 0.0 {
                lo = (lo.0.min(y), lo.1.min(x));
                hi = (hi.0.max(y), hi.1.max(x));
            }
        }
    }
    if lo.0 == usize::MAX || by == 0 || bx == 0 {
        return Motion { bx, by, vy, vx, bs: MB * s };
    }
    let r = MR as usize;
    let b0 = lo.0.saturating_sub(r) / MB;
    let b1 = ((hi.0 + r) / MB + 1).min(by);
    let c0 = lo.1.saturating_sub(r) / MB;
    let c1 = ((hi.1 + r) / MB + 1).min(bx);
    let pw = fp.w as i64;
    let ph = fp.h as i64;
    let sample = |y: i64, x: i64| fp.v[(y.clamp(0, ph - 1) * pw + x.clamp(0, pw - 1)) as usize]; // edge pad
    let rows: Vec<Vec<(i32, i32)>> = (b0..b1)
        .into_par_iter()
        .map(|bi| {
            (c0..c1)
                .map(|bj| {
                    let (mut best, mut w) = (f32::INFINITY, (0i32, 0i32));
                    for dy in -MR..=MR {
                        for dx in -MR..=MR {
                            let mut sad = 0f32;
                            for u in 0..MB {
                                let y = (bi * MB + u) as i64;
                                for v in 0..MB {
                                    let x = (bj * MB + v) as i64;
                                    sad += (fnx.v[y as usize * fnx.w + x as usize] - sample(y + dy, x + dx)).abs();
                                }
                            }
                            sad += bias * (dy.abs() + dx.abs()) as f32;
                            if sad < best {
                                best = sad;
                                w = (dy as i32, dx as i32);
                            }
                        }
                    }
                    w
                })
                .collect()
        })
        .collect();
    for (i, row) in rows.iter().enumerate() {
        for (j, &(dy, dx)) in row.iter().enumerate() {
            let k = (b0 + i) * bx + c0 + j;
            vy[k] = dy * s as i32;
            vx[k] = dx * s as i32;
        }
    }
    Motion { bx, by, vy, vx, bs: MB * s }
}

/// A cheap fingerprint of a frame's content (a grid of 64 x 64 sampled pixels plus its size):
/// names a frame for the caches without trusting the host's memory addresses, which get reused.
pub fn fingerprint(img: &Src) -> u64 {
    let n = 64usize;
    let (iw, ih) = (img.w(), img.h());
    let mut key = Vec::with_capacity(n * n + 2);
    key.push(iw as u64);
    key.push(ih as u64);
    for i in 0..n {
        let y = (i * ih) / n;
        let mut acc = 0u64;
        for j in 0..n {
            let x = (j * iw) / n;
            let p = img.px(x as i64, y as i64);
            for v in p {
                acc = acc.rotate_left(7) ^ v.to_bits() as u64;
            }
        }
        key.push(acc);
    }
    hash(&key)
}

/// Small LRU caches of features and motion fields, shared by every frame an engine renders.
#[derive(Default)]
pub struct Caches {
    feats: Vec<((u64, usize), Arc<Feat>)>,
    motion: Vec<((u64, u64, usize), Arc<Motion>)>,
}

const FEATS_MAX: usize = 64;
const MOTION_MAX: usize = 96;

fn lru_get<K: PartialEq + Copy, V: Clone>(v: &mut Vec<(K, V)>, k: &K) -> Option<V> {
    let i = v.iter().position(|(kk, _)| kk == k)?;
    let e = v.remove(i);
    let out = e.1.clone();
    v.push(e);
    Some(out)
}

fn lru_put<K, V>(v: &mut Vec<(K, V)>, k: K, val: V, max: usize) {
    v.push((k, val));
    if v.len() > max {
        v.remove(0);
    }
}

fn locked(cache: &Mutex<Caches>) -> std::sync::MutexGuard<'_, Caches> {
    cache.lock().unwrap_or_else(|e| e.into_inner())
}

/// A frame's name in the caches: the host's key for it (ABI 11: the app knows which file, size
/// and canvas a frame is), else a fingerprint of its content (the Fusion node: its frames can
/// change under the same number). A host key means the frame itself is only needed if what is
/// cached about it isn't enough. 0 = no key.
pub fn frame_id(host_key: u64, img: Option<&Src>) -> Option<u64> {
    if host_key != 0 {
        return Some(hash(&[0x484F_5354, host_key]));          // apart from content fingerprints
    }
    img.map(fingerprint)
}

/// Whether the motion `prev` -> `nxt` (by id) can be had without the frames.
pub fn motion_known(cache: &Mutex<Caches>, kp: u64, kn: u64, s: usize) -> bool {
    let c = locked(cache);
    c.motion.iter().any(|(k, _)| *k == (kp, kn, s))
}

/// Whether the matching image of frame `k` (by id) is cached.
pub fn feature_known(cache: &Mutex<Caches>, k: u64, s: usize) -> bool {
    locked(cache).feats.iter().any(|(kk, _)| *kk == (k, s))
}

/// The matching image of a frame: cached, or computed from `img` (None if neither).
pub fn feature_cached(cache: &Mutex<Caches>, k: u64, img: Option<&Src>, s: usize) -> Option<Arc<Feat>> {
    if let Some(f) = lru_get(&mut locked(cache).feats, &(k, s)) {
        return Some(f);
    }
    let f = Arc::new(feature(img?, s));
    lru_put(&mut locked(cache).feats, (k, s), f.clone(), FEATS_MAX);
    Some(f)
}

/// Motion from `prev` (one frame older, id `kp`) to `nxt` (id `kn`): cached, or computed from
/// the cached / given matching images. None if a frame it needs is neither cached nor given.
pub fn motion_by_id(cache: &Mutex<Caches>, kp: u64, prev: Option<&Src>, kn: u64, nxt: Option<&Src>, s: usize)
                    -> Option<Arc<Motion>> {
    if let Some(m) = lru_get(&mut locked(cache).motion, &(kp, kn, s)) {
        return Some(m);
    }
    let (fp, fnx) = (feature_cached(cache, kp, prev, s)?, feature_cached(cache, kn, nxt, s)?);
    let m = Arc::new(block_motion(&fp, &fnx, s));
    lru_put(&mut locked(cache).motion, (kp, kn, s), m.clone(), MOTION_MAX);
    Some(m)
}

/// Motion from `prev` (one frame older) to `nxt`, cached by both frames' content.
pub fn motion_cached(cache: &Mutex<Caches>, prev: &Src, nxt: &Src, s: usize) -> Arc<Motion> {
    let (kp, kn) = (fingerprint(prev), fingerprint(nxt));
    motion_by_id(cache, kp, Some(prev), kn, Some(nxt), s).expect("both frames given")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Frame;

    fn square(w: usize, h: usize, x0: usize, y0: usize, size: usize) -> Frame {
        let mut f = Frame::new(w, h);
        for y in y0..y0 + size {
            for x in x0..x0 + size {
                let i = 4 * (y * w + x);
                // a gradient, so blocks inside the square have something to match
                let v = 0.2 + 0.6 * ((x - x0) as f32 / size as f32);
                f.data[i..i + 4].copy_from_slice(&[v, v * 0.5, 0.3, 1.0]);
            }
        }
        f
    }

    #[test]
    fn finds_a_known_shift() {
        // the square moves 2 low-res px right: content of nxt at x sat in prev at x - 2
        let s = 2;
        let mut prev = square(256, 128, 80, 40, 48);
        let mut nxt = square(256, 128, 80 + 2 * s, 40, 48);
        let m = block_motion(&feature(&Src::F32(prev.view()), s), &feature(&Src::F32(nxt.view()), s), s);
        let k = (40 / s / MB + 1) * m.bx + (90 / s / MB + 1);      // a block inside the square
        assert_eq!((m.vy[k], m.vx[k]), (0, -(2 * s as i32)));
        // empty areas stay (0, 0)
        assert_eq!((m.vy[0], m.vx[0]), (0, 0));
        assert_eq!(m.bs, MB * s);
    }

    #[test]
    fn fingerprint_tracks_content_not_address() {
        let mut a = square(200, 100, 20, 20, 30);
        let mut b = a.clone();
        assert_eq!(fingerprint(&Src::F32(a.view())), fingerprint(&Src::F32(b.view())));
        let (y, x) = ((13 * 100) / 64, (10 * 200) / 64);           // a pixel on the sampling grid
        b.data[4 * (y * 200 + x)] = 0.9;
        assert_ne!(fingerprint(&Src::F32(a.view())), fingerprint(&Src::F32(b.view())));
    }
}
