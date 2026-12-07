//! The time effects - echo, stutter, mosh - ported from glitch.py. They read earlier *source*
//! frames (never earlier output), so every frame can be rendered on its own, in any order.

use crate::detmath::{env, hash, iround, ss, unit};
use crate::image::{Rect, Src, View, over, scale};
use crate::motion::{Caches, MR, feature_known, frame_id, motion_by_id, motion_known};
use crate::sched::{Ctx, ECHO, Ev, MAX_BACK, MOSH, STUTTER};
use rayon::prelude::*;
use std::sync::Mutex;

/// Earlier source frames: `get(k)` = k frames back (0 = this frame, clean), None if missing.
/// `keys[k]` = the host's key for frame k (0 = none): see motion::frame_id.
pub struct Hist<'a> {
    pub cur: View,
    pub back: &'a [Option<Src>],       // index k-1 = k frames back
    pub keys: [u64; MAX_BACK + 1],
}

impl Hist<'_> {
    pub fn get(&self, k: usize) -> Option<Src> {
        if k == 0 {
            return Some(Src::F32(self.cur));
        }
        self.back.get(k - 1).copied().flatten()
    }
    /// Frame k's name in the motion caches; None if it has neither a key nor pixels here.
    pub fn id(&self, k: usize) -> Option<u64> {
        frame_id(self.keys.get(k).copied().unwrap_or(0), self.get(k).as_ref())
    }
    /// Largest k <= want (and <= MAX_BACK) with a frame, 0 if none.
    pub fn depth(&self, want: i64) -> usize {
        let want = want.clamp(0, MAX_BACK as i64) as usize;
        (1..=want).rev().find(|&k| self.get(k).is_some()).unwrap_or(0)
    }
}

/// (ya, yb, xa, xb) for a time effect: a horizontal band across the subject box (widened by
/// `wide` box widths each side), or with probability `full_p` the whole box.
#[allow(clippy::too_many_arguments)]
fn band(c: &Ctx, ev: &Ev, wide: f64, full_p: f64, lo: f64, hi: f64, w: usize, h: usize, sc: f64) -> (usize, usize, usize, usize) {
    // sc (the effect's size) scales the band's height and how far it reaches past the box
    let (lo, hi, wide) = (lo * sc, hi * sc, wide * sc);
    let (x0, y0, x1, y1) = c.bbox;
    let (bw, bh) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let p = &ev.p;
    let (ya, yb) = if p[2] < full_p {
        (y0 as f64 - 0.08 * bh, y1 as f64 + 0.08 * bh)
    } else {
        let hb = bh * (lo + (hi - lo) * p[1]);
        let ya = y0 as f64 + p[0] * (bh - hb).max(1.0);
        (ya, ya + hb)
    };
    let (xa, xb) = (x0 as f64 - wide * bw, x1 as f64 + wide * bw);
    let cl = |v: f64, m: usize| v.clamp(0.0, m as f64) as usize;
    (cl(ya, h), cl(yb, h), cl(xa, w), cl(xb, w))
}

fn box_wh(c: &Ctx) -> (f64, f64) {
    ((c.bbox.2 - c.bbox.0) as f64, (c.bbox.3 - c.bbox.1) as f64)
}

/// Write `f(x, y, old pixel)` into every pixel of a region of `out`, rows in parallel.
fn for_region(out: &View, ya: usize, yb: usize, xa: usize, xb: usize, f: impl Fn(i64, i64, [f32; 4]) -> [f32; 4] + Sync) {
    (ya..yb).into_par_iter().for_each(|y| {
        // SAFETY: one thread per row
        let row = unsafe { out.row_mut(y) };
        for x in xa..xb {
            let i = 4 * x;
            let o = [row[i], row[i + 1], row[i + 2], row[i + 3]];
            let n = f(x as i64, y as i64, o);
            row[i..i + 4].copy_from_slice(&n);
        }
    });
}

// ----------------------------------------------------------------------------------- echo
struct EchoPlan {
    lags: Vec<usize>,
    region: (usize, usize, usize, usize),
    off: Vec<(i64, i64)>,      // (dy, dx) per layer
    alpha: Vec<f32>,           // alpha factor per layer
    mode: usize,               // 0/1 natural, 2 cyan, 3 magenta
    over_front: bool,
}

fn echo_plan(c: &Ctx, ev: &Ev, avail: &dyn Fn(usize) -> bool, w: usize, h: usize) -> Option<EchoPlan> {
    let p = &ev.p;
    let st = env(ev.u) * ev.g;
    if st < 0.05 {
        return None;
    }
    let n = 2 + (p[3] * 3.0) as usize;                         // 2-4 echoes
    let step = 1 + (p[4] * 3.0) as usize;                      // 1-3 frames apart
    let mut lags: Vec<usize> = Vec::new();
    for i in 0..n {
        let k = step * (i + 1);
        if k <= MAX_BACK && avail(k) && !lags.contains(&k) {
            lags.push(k);
        }
    }
    if lags.is_empty() {
        return None;
    }
    let sc = c.scale(ECHO);
    let region = band(c, ev, 0.5, 0.3, 0.2, 0.8, w, h, sc);
    if region.1 - region.0 < 2 || region.3 - region.2 < 2 {
        return None;
    }
    let (bw, bh) = box_wh(c);
    let amp = (0.4 + 0.6 * c.p.intensity) * sc;          // the trails drift further when bigger
    let ddx = (p[5] - 0.5) * 0.08 * bw * amp;
    let ddy = (p[6] - 0.5) * 0.03 * bh * amp;
    let l = lags.len();
    Some(EchoPlan {
        off: (0..l).map(|i| (iround(ddy * (i + 1) as f64), iround(ddx * (i + 1) as f64))).collect(),
        alpha: (0..l).map(|i| (st * 0.85 * (1.0 - i as f64 / (l + 1) as f64)).min(1.0) as f32).collect(),
        lags,
        region,
        mode: (p[7] * 4.0) as usize,
        over_front: p[0] > 0.7,
    })
}

/// Ghost trails: fading copies of earlier frames behind (sometimes over) the body, drifting a
/// little so they read even when the subject stands still. Returns the events applied.
pub fn echo(c: &Ctx, hist: &Hist, out: &View, wrote: &mut Rect) -> usize {
    let (w, h) = (out.w, out.h);
    let mut n = 0;
    for ev in c.events(ECHO) {
        let Some(pl) = echo_plan(c, &ev, &|k| hist.depth(k as i64) == k, w, h) else { continue };
        let frames: Vec<Src> = pl.lags.iter().map(|&k| hist.get(k).unwrap()).collect();
        let (ya, yb, xa, xb) = pl.region;
        *wrote = wrote.union(Rect::new(ya, yb, xa, xb));
        for_region(out, ya, yb, xa, xb, |x, y, o| {
            let mut ghost = [0f32; 4];
            let mut nearest = [0f32; 4];
            for i in (0..frames.len()).rev() {                  // far echoes first, near ones on top
                let (dy, dx) = pl.off[i];
                let mut e = frames[i].px(x - dx, y - dy);
                match pl.mode {
                    2 => e[0] *= 0.15,
                    3 => e[1] *= 0.15,
                    _ => {}
                }
                let e = scale(e, pl.alpha[i]);
                ghost = over(e, ghost);
                if i == 0 {
                    nearest = e;
                }
            }
            let sl = over(o, ghost);                             // trails behind the current body
            if pl.over_front { over(scale(nearest, 0.4), sl) } else { sl }   // + the nearest, faintly over it
        });
        n += 1;
    }
    n
}

// -------------------------------------------------------------------------------- stutter
struct StutterPlan {
    lag: usize,
    region: (usize, usize, usize, usize),
    dx: i64,
}

fn stutter_plan(c: &Ctx, ev: &Ev, depth: &dyn Fn(i64) -> usize, w: usize, h: usize) -> Option<StutterPlan> {
    if ev.g < 0.3 {
        return None;
    }
    let p = &ev.p;
    let el = c.fi - c.start_frame(ev);
    let period = 2 + (p[4] * 7.0) as i64;
    let lag = if p[7] > 0.35 { el.rem_euclid(period) } else { el };   // re-latch every period, or hold
    let lag = depth(lag);
    if lag < 1 {
        return None;
    }
    let (x0, y0, _, _) = c.bbox;
    let (bw, bh) = box_wh(c);
    let sc = c.scale(STUTTER);
    let region = if p[5] < 0.1 {
        band(c, ev, 0.15, 1.1, 0.0, 0.0, w, h, 1.0)                // the whole subject freezes
    } else if p[5] < 0.4 {
        band(c, ev, 0.3, 0.0, 0.04, 0.3, w, h, sc)                 // a band across it
    } else {
        let (rw, rh) = (bw * (0.12 + 0.6 * p[1]) * sc, bh * (0.03 + 0.25 * p[3]) * sc);   // a block
        let xa = (x0 as f64 + p[0] * (bw - rw).max(1.0)).clamp(0.0, w as f64);
        let ya = (y0 as f64 + p[6] * (bh - rh).max(1.0)).clamp(0.0, h as f64);
        let xb = (xa.floor() + rw).clamp(0.0, w as f64);
        let yb = (ya.floor() + rh).clamp(0.0, h as f64);
        (ya as usize, yb as usize, xa as usize, xb as usize)
    };
    if region.1 <= region.0 || region.3 <= region.2 {
        return None;
    }
    let amp = 0.4 + 0.6 * c.p.intensity;
    let dx = if p[6] > 0.75 { iround((c.held(ev, 1, period) - 0.5) * 0.25 * bw * amp * sc) } else { 0 };
    Some(StutterPlan { lag, region, dx })
}

/// Frame hold: a block, a band or the whole box freezes on an older frame, optionally jumping
/// forward every few frames (dropped packets), sometimes displaced sideways.
pub fn stutter(c: &Ctx, hist: &Hist, out: &View, wrote: &mut Rect) -> usize {
    let mut n = 0;
    for ev in c.events(STUTTER) {
        let Some(pl) = stutter_plan(c, &ev, &|k| hist.depth(k), out.w, out.h) else { continue };
        let old = hist.get(pl.lag).unwrap();
        let (ya, yb, xa, xb) = pl.region;
        *wrote = wrote.union(Rect::new(ya, yb, xa, xb));
        for_region(out, ya, yb, xa, xb, |x, y, _| old.px(x - pl.dx, y));
        n += 1;
    }
    n
}

// ----------------------------------------------------------------------------------- mosh
struct MoshPlan {
    lag: usize,
    region: (usize, usize, usize, usize),
    gain: f64,
}

/// Low-res scale of the motion search.
pub fn mosh_scale(w: usize, h: usize) -> usize {
    ((w.max(h) as f64 / 384.0 + 0.5).floor() as usize).max(1)
}

/// The codec look's macroblock: 16 px at 1920, in proportion at other sizes (8 at least).
pub fn mosh_mb(w: usize, h: usize) -> usize {
    ((w.max(h) as f64 / 120.0 + 0.5).floor() as usize).max(8)
}

/// The longest hold, in frames: 16 x the length, up to the deepest look-back.
pub fn mosh_hold(c: &Ctx) -> i64 {
    ((16.0 * c.p.mosh.len + 0.5).floor() as i64).clamp(1, MAX_BACK as i64)
}

fn mosh_plan(c: &Ctx, ev: &Ev, depth: &dyn Fn(i64) -> usize, w: usize, h: usize) -> Option<MoshPlan> {
    if ev.g < 0.3 {
        return None;
    }
    let p = &ev.p;
    let lag = depth((c.fi - c.start_frame(ev)).min(mosh_hold(c)));
    if lag < 1 {
        return None;
    }
    let region = band(c, ev, 0.35, c.p.mosh.cover, 0.15, 0.7, w, h, 1.0);
    if region.1 - region.0 < 2 || region.3 - region.2 < 2 {
        return None;
    }
    let bloom = if p[6] > 0.6 { 1.0 + 1.5 * c.p.intensity * (p[6] - 0.6) / 0.4 } else { 1.0 };
    Some(MoshPlan { lag, region, gain: bloom * c.p.mosh.smear })
}

/// A uniform per (event, channel, macroblock): the codec look's and the melt's per-block draws.
#[inline]
fn block_u(ev: &Ev, ch: u64, bx: usize, by: usize) -> f64 {
    let k = &ev.key;
    unit(hash(&[k[0], k[1], k[2], k[3], ch, bx as u64, by as u64]))
}

/// Does macroblock (bx, by) sit out replay pass `r` of step `sid`? A hard per-block draw, not
/// a blend: a decoder either copies a macroblock to its new place or leaves it alone, and that
/// all-or-nothing choice is what keeps the edges crisp - averaging the two smooths them into
/// mush. The blocks left behind go on showing the subject where it used to be.
///
/// `sid` is the step's *absolute* identity (the source frame its motion ends on), never a
/// counter within this frame's replay: a mosh re-derives the whole smear every frame off a
/// growing look-back, so a per-frame counter would hand the same physical step a different
/// draw on every frame and the blocks would flicker instead of accumulating.
fn trail_hold(ev: &Ev, r: u64, sid: u64, bx: usize, by: usize, t: f64) -> bool {
    let k = &ev.key;
    unit(hash(&[k[0], k[1], k[2], k[3], 80 + r, sid, bx as u64, by as u64])) < t
}

/// Smooth noise over cells of 4 x 4 macroblocks (bilinear between per-cell uniforms), sampled
/// at macroblock (bx, by): the colour drift's patches.
fn cell_noise(ev: &Ev, ch: u64, bx: usize, by: usize) -> f64 {
    const CELL: usize = 4;
    let (cx, cy) = (bx / CELL, by / CELL);
    let (fx, fy) = ((bx % CELL) as f64 / CELL as f64, (by % CELL) as f64 / CELL as f64);
    let v = |x: usize, y: usize| block_u(ev, ch, x, y);
    let top = v(cx, cy) + (v(cx + 1, cy) - v(cx, cy)) * fx;
    let bot = v(cx, cy + 1) + (v(cx + 1, cy + 1) - v(cx, cy + 1)) * fx;
    top + (bot - top) * fy
}

/// Datamosh: inside a band the picture stops refreshing - the frame from when the event began
/// is dragged along by every later frame's block motion (P-frames without their I-frame), so
/// colour and silhouette smear with the movement. It sits over the live frame and ends with a
/// hard cut, like a new keyframe - or, with melt, refreshes back block by block.
///
/// The codec look (blocks > 0), per macroblock: some move as rigid tiles (traced from their
/// centre, so their edges stay sharp), the live frame's motion residue (what the last step's
/// motion doesn't explain: the moving edges) is printed over the smear, and colour drifts
/// further the longer the hold.
pub fn mosh(c: &Ctx, hist: &Hist, out: &View, cache: &Mutex<Caches>, wrote: &mut Rect) -> usize {
    let (w, h) = (out.w, out.h);
    let s = mosh_scale(w, h);
    let mo_opts = c.p.mosh;
    let mut n = 0;
    for ev in c.events(MOSH) {
        let Some(pl) = mosh_plan(c, &ev, &|k| hist.depth(k), w, h) else { continue };
        // the held frame itself, and the motion between every pair of frames since: from the
        // frames, or (frames with a host key) from what the caches already hold about them
        let Some(held) = hist.get(pl.lag) else { continue };
        let Some(ids) = (0..=pl.lag).map(|k| hist.id(k)).collect::<Option<Vec<u64>>>() else { continue };
        let (ya, yb, xa, xb) = pl.region;
        let m = ((pl.lag.min(8) as i64 * MR * s as i64) as f64 * pl.gain
                 * c.p.mosh.passes() as f64) as usize + 2;
        let (cy0, cy1, cx0, cx1) = (ya.saturating_sub(m) as i64, (yb + m).min(h) as i64,
                                    xa.saturating_sub(m) as i64, (xb + m).min(w) as i64);
        // motion of each step, newest first: field k = frame k+1 -> frame k
        let Some(fields) = (0..pl.lag)
            .map(|k| motion_by_id(cache, ids[k + 1], hist.get(k + 1).as_ref(), ids[k], hist.get(k).as_ref(), s))
            .collect::<Option<Vec<_>>>() else { continue };
        let gain = pl.gain;
        *wrote = wrote.union(Rect::new(ya, yb, xa, xb));
        // `repeat` passes per step, and the trail's hold map. Precomputing the map per block
        // per pass turns the trace's inner test into a lookup; hashing it per pixel instead
        // would cost lag x repeat hashes for every pixel of the band.
        let rep = mo_opts.passes();
        let tr = mo_opts.trail;
        let und = mo_opts.under as f32;
        let mbt = mosh_mb(w, h);
        let (tbx0, tby0) = (cx0 as usize / mbt, cy0 as usize / mbt);
        let tnbx = (cx1 as usize - 1) / mbt - tbx0 + 1;
        let tnby = (cy1 as usize - 1) / mbt - tby0 + 1;
        let tnb = tnbx * tnby;
        let holds: Vec<bool> = if tr > 0.0 {
            (0..pl.lag * rep * tnb).into_par_iter().map(|i| {
                let (pass, b) = (i / tnb, i % tnb);
                let (kk, ri) = (pass / rep, pass % rep);
                // the trace walks newest step first and, within a step, the passes backwards
                let r = (rep - 1 - ri) as u64;
                let sid = (c.fi - kk as i64).max(0) as u64;
                trail_hold(&ev, r, sid, tbx0 + b % tnbx, tby0 + b / tnbx, tr)
            }).collect()
        } else {
            Vec::new()
        };
        // glitch.py replays the held frame through every step: base[x] = base[x + d_k(x)] inside
        // the replay area, oldest step first - lag full passes over a large area. The same
        // result per pixel: follow the source position back through the steps, newest first,
        // stopping where it leaves the area (outside it the held frame was never updated), then
        // read the held frame once. No per-step copies; only the band's pixels are computed.
        let trace = |y: i64, x: i64| -> (i64, i64) {
            let (mut sy, mut sx) = (y, x);
            'steps: for (kk, mo) in fields.iter().enumerate() {
                for ri in 0..rep {
                    if sy < cy0 || sy >= cy1 || sx < cx0 || sx >= cx1 {
                        break 'steps;
                    }
                    if mo.by == 0 || mo.bx == 0 {
                        break;                      // this step moves nothing; on to the next
                    }
                    if tr > 0.0 {
                        // inside the area, so these indices are in range by construction
                        let by = sy as usize / mbt - tby0;
                        let bx = sx as usize / mbt - tbx0;
                        if holds[(kk * rep + ri) * tnb + by * tnbx + bx] {
                            continue;               // the block stays put: it leaves a trail
                        }
                    }
                    let iy = (sy as usize / mo.bs).min(mo.by - 1);
                    let ix = (sx as usize / mo.bs).min(mo.bx - 1);
                    let (vy, vx) = (mo.vy[iy * mo.bx + ix], mo.vx[iy * mo.bx + ix]);
                    sy = (sy + iround(vy as f64 * gain)).clamp(0, h as i64 - 1);
                    sx = (sx + iround(vx as f64 * gain)).clamp(0, w as i64 - 1);
                }
            }
            (sy, sx)
        };
        if mo_opts.blocks <= 0.0 && mo_opts.melt <= 0.0 {
            // the plain mosh (its look before 2.4, bit for bit)
            for_region(out, ya, yb, xa, xb, |x, y, o| {
                let (sy, sx) = trace(y, x);
                // over the live frame: smeared colour on top, gaps (motion-search misses on the
                // silhouette) show the current body instead of see-through holes. `under` fades
                // that safety net out; at 0 the held frame simply replaces the picture.
                over(held.px(sx, sy), scale(o, und))
            });
            n += 1;
            continue;
        }
        // per macroblock: rigid tile (its centre's trace as an offset), colour drift, melt weight
        let mb = mosh_mb(w, h);
        let (bx0, by0) = (xa / mb, ya / mb);
        let (nbx, nby) = ((xb - 1) / mb - bx0 + 1, (yb - 1) / mb - by0 + 1);
        let bl = mo_opts.blocks;
        let drift = (bl * 0.3 * (pl.lag as f64 / 8.0).min(1.0)) as f32;
        let melt_q = if mo_opts.melt > 0.0 && ev.u > 1.0 - mo_opts.melt {
            Some((ev.u - (1.0 - mo_opts.melt)) / mo_opts.melt)
        } else {
            None
        };
        const SOFT: f64 = 0.35;
        struct Blk {
            shift: Option<(i64, i64)>,
            dc: [f32; 3],
            live: f32,
        }
        let blocks: Vec<Blk> = (0..nby * nbx).into_par_iter().map(|i| {
            let (by, bx) = (by0 + i / nbx, bx0 + i % nbx);
            let shift = (bl > 0.0 && block_u(&ev, 71, bx, by) < bl).then(|| {
                let (cy, cx) = (((by * mb + mb / 2).min(h - 1)) as i64, ((bx * mb + mb / 2).min(w - 1)) as i64);
                let (sy, sx) = trace(cy, cx);
                (sy - cy, sx - cx)
            });
            let dc = if drift > 0.0 {
                // patches of colour gone wrong, block-quantised: smooth noise over cells of 4 x 4
                // macroblocks, so neighbouring blocks drift alike (not confetti)
                let gate = ss(cell_noise(&ev, 74, bx, by), 0.55, 0.8) as f32;
                let (a, b) = ((2.0 * cell_noise(&ev, 72, bx, by) - 1.0) as f32, (2.0 * cell_noise(&ev, 73, bx, by) - 1.0) as f32);
                let d = drift * gate;
                [d * a, -d * 0.5 * (a + b), d * b]
            } else {
                [0.0; 3]
            };
            let live = melt_q.map_or(0.0, |q| ss(q * (1.0 + SOFT) - block_u(&ev, 75, bx, by), 0.0, SOFT) as f32);
            Blk { shift, dc, live }
        }).collect();
        // the residue needs the frame before this one and the last step's motion (unscaled: what
        // a decoder would add back)
        let prev = if bl > 0.0 { hist.get(1) } else { None };
        let cur = Src::F32(hist.cur);
        let last = &fields[0];
        let res_k = bl as f32;
        for_region(out, ya, yb, xa, xb, |x, y, o| {
            let b = &blocks[(y as usize / mb - by0) * nbx + (x as usize / mb - bx0)];
            let (sy, sx) = match b.shift {
                Some((dy, dx)) => ((y + dy).clamp(0, h as i64 - 1), (x + dx).clamp(0, w as i64 - 1)),
                None => trace(y, x),
            };
            let sm = held.px(sx, sy);
            let mut v = over(sm, scale(o, und));
            if let Some(prev) = prev {
                if last.by > 0 && last.bx > 0 {
                    let iy = (y as usize / last.bs).min(last.by - 1);
                    let ix = (x as usize / last.bs).min(last.bx - 1);
                    let (vy, vx) = (last.vy[iy * last.bx + ix] as i64, last.vx[iy * last.bx + ix] as i64);
                    let (p, q) = (cur.px(x, y), prev.px((x + vx).clamp(0, w as i64 - 1), (y + vy).clamp(0, h as i64 - 1)));
                    let k = res_k * sm[3];
                    for ch in 0..4 {
                        v[ch] += k * (p[ch] - q[ch]);
                    }
                }
            }
            for (c, d) in v.iter_mut().zip(b.dc) {
                *c = (*c + d * sm[3]).max(0.0);
            }
            v[3] = v[3].clamp(0.0, 1.0);
            if b.live > 0.0 {
                for ch in 0..4 {
                    v[ch] += (o[ch] - v[ch]) * b.live;
                }
            }
            v
        });
        n += 1;
    }
    n
}

/// Which earlier frames this frame's time effects will read, if `max_back` frames exist
/// before it (k = 1..=max_back): the host fetches exactly these and nothing else. With host
/// keys (`keys[k]`, 0 = none) a mosh needs its held frame, but the frames in between only if
/// the motion through them isn't cached yet.
pub fn needed(c: &Ctx, w: usize, h: usize, max_back: usize, keys: &[u64; MAX_BACK + 1], cache: &Mutex<Caches>)
              -> Vec<usize> {
    let max_back = max_back.min(MAX_BACK);
    let avail = |k: usize| k >= 1 && k <= max_back;
    let depth = |want: i64| want.clamp(0, max_back as i64) as usize;
    let mut need = [false; MAX_BACK + 1];
    if c.gain(ECHO) > 0.0 {
        for ev in c.events(ECHO) {
            if let Some(pl) = echo_plan(c, &ev, &avail, w, h) {
                pl.lags.iter().for_each(|&k| need[k] = true);
            }
        }
    }
    if c.gain(STUTTER) > 0.0 {
        for ev in c.events(STUTTER) {
            if let Some(pl) = stutter_plan(c, &ev, &depth, w, h) {
                need[pl.lag] = true;
            }
        }
    }
    if c.gain(MOSH) > 0.0 {
        for ev in c.events(MOSH) {
            if let Some(pl) = mosh_plan(c, &ev, &depth, w, h) {
                need[pl.lag] = true;
                if c.p.mosh.blocks > 0.0 {
                    need[1] = true;                     // the codec look's residue reads it
                }
                let s = mosh_scale(w, h);
                for k in 0..pl.lag {
                    let (ip, inx) = (frame_id(keys[k + 1], None), frame_id(keys[k], None));
                    if let (Some(ip), Some(inx)) = (ip, inx) {
                        if motion_known(cache, ip, inx, s) {
                            continue;
                        }
                        if !feature_known(cache, ip, s) {
                            need[k + 1] = true;
                        }
                        if k >= 1 && !feature_known(cache, inx, s) {
                            need[k] = true;
                        }
                    } else {
                        need[k + 1] = true;
                        if k >= 1 {
                            need[k] = true;
                        }
                    }
                }
            }
        }
    }
    (1..=MAX_BACK).filter(|&k| need[k]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::motion_cached;
    use crate::image::Frame;
    use crate::sched::Params;

    /// glitch.py's replay, literally: copy the held frame, apply every step to the whole area.
    fn mosh_reference(c: &Ctx, hist: &Hist, out: &View, cache: &Mutex<Caches>) {
        let (w, h) = (out.w, out.h);
        let s = mosh_scale(w, h);
        for ev in c.events(MOSH) {
            let Some(pl) = mosh_plan(c, &ev, &|k| hist.depth(k), w, h) else { continue };
            if (0..=pl.lag).any(|k| hist.get(k).is_none()) {
                continue;
            }
            let (ya, yb, xa, xb) = pl.region;
            let m = ((pl.lag.min(8) as i64 * MR * s as i64) as f64 * pl.gain
                 * c.p.mosh.passes() as f64) as usize + 2;
            let (cy0, cy1, cx0, cx1) = (ya.saturating_sub(m), (yb + m).min(h), xa.saturating_sub(m), (xb + m).min(w));
            let mut base = Frame::from_src(&hist.get(pl.lag).unwrap());
            for k in (0..pl.lag).rev() {
                let mo = motion_cached(cache, &hist.get(k + 1).unwrap(), &hist.get(k).unwrap(), s);
                let old = base.clone();
                for y in cy0..cy1 {
                    for x in cx0..cx1 {
                        let iy = (y / mo.bs).min(mo.by - 1);
                        let ix = (x / mo.bs).min(mo.bx - 1);
                        let sy = (y as i64 + iround(mo.vy[iy * mo.bx + ix] as f64 * pl.gain)).clamp(0, h as i64 - 1) as usize;
                        let sx = (x as i64 + iround(mo.vx[iy * mo.bx + ix] as f64 * pl.gain)).clamp(0, w as i64 - 1) as usize;
                        let (d, s_) = (4 * (y * w + x), 4 * (sy * w + sx));
                        base.data[d..d + 4].copy_from_slice(&old.data[s_..s_ + 4]);
                    }
                }
            }
            let bv = base.view();
            for_region(out, ya, yb, xa, xb, |x, y, o| over(bv.px(x, y), o));
        }
    }

    /// A soft vertical bar moving right 4 px a frame, striped so the motion search locks on.
    fn moving_bar(w: usize, h: usize, n: usize) -> Vec<Frame> {
        (0..n)
            .map(|i| {
                let mut f = Frame::new(w, h);
                for y in 20..h - 20 {
                    for x in 0..w {
                        let cx = 70.0 + 4.0 * i as f32 + 6.0 * ((y as f32) * 0.05).sin();   // test data
                        let a = (1.0 - ((x as f32 - cx) / 40.0).powi(2)).clamp(0.0, 1.0);
                        let k = 4 * (y * w + x);
                        let v = ((x * 7 + y * 3) % 23) as f32 / 23.0;
                        f.data[k..k + 4].copy_from_slice(&[v * a, 0.4 * a, (1.0 - v) * a, a]);
                    }
                }
                f
            })
            .collect()
    }

    fn mosh_params(seed: u32, mosh: crate::sched::Mosh) -> Params {
        let mut p = Params { seed, intensity: 1.0, bursts: 0.0, mosh, ..Default::default() };
        p.gains = [0.0; 13];
        p.gains[MOSH] = 3.0;
        p.sane()
    }

    /// Render frame i's mosh alone; (output, live frame, events drawn).
    fn render_mosh(p: &Params, views: &[View], i: usize) -> (Frame, Frame, usize) {
        let c = Ctx::new(p.clone(), i as f64 / 25.0, i as i64, (30, 20, 226, 140));
        let back: Vec<Option<Src>> = (1..=MAX_BACK).map(|k| if k <= i { Some(Src::F32(views[i - k])) } else { None }).collect();
        let hist = Hist { cur: views[i], back: &back, keys: [0; MAX_BACK + 1] };
        let cache = Mutex::new(Caches::default());
        let mut a = Frame::from_view(&views[i]);
        let n = mosh(&c, &hist, &a.view(), &cache, &mut Rect::new(0, 0, 0, 0));
        (a, Frame::from_view(&views[i]), n)
    }

    #[test]
    fn mosh_options_on_the_plain_path_still_equal_the_literal_replay() {
        // longer holds, whole-body regions and a bigger smear change which pixels are dragged
        // how far, not the replay itself
        use crate::sched::Mosh;
        let (w, h) = (256usize, 160usize);
        let mut frames = moving_bar(w, h, 40);
        let views: Vec<View> = frames.iter_mut().map(|f| f.view()).collect();
        let opts = Mosh { len: 1.5, cover: 1.0, smear: 2.0, ..Mosh::default() };
        let mut tested = 0;
        for seed in 1..25u32 {
            let p = mosh_params(seed, opts);
            for i in 20..40usize {
                let c = Ctx::new(p.clone(), i as f64 / 25.0, i as i64, (30, 20, 226, 140));
                let back: Vec<Option<Src>> = (1..=MAX_BACK).map(|k| if k <= i { Some(Src::F32(views[i - k])) } else { None }).collect();
                let hist = Hist { cur: views[i], back: &back, keys: [0; MAX_BACK + 1] };
                let cache = Mutex::new(Caches::default());
                let (mut a, mut b) = (Frame::from_view(&views[i]), Frame::from_view(&views[i]));
                tested += mosh(&c, &hist, &a.view(), &cache, &mut Rect::new(0, 0, 0, 0));
                mosh_reference(&c, &hist, &b.view(), &cache);
                assert_eq!(a.data, b.data, "seed {seed} frame {i}");
            }
        }
        assert!(tested > 10);
    }

    #[test]
    fn coverage_sets_the_whole_body_chance_and_length_the_hold() {
        use crate::sched::Mosh;
        let (w, h) = (256usize, 160usize);
        let full = |cover: f64| {
            let (mut all, mut whole) = (0, 0);
            for seed in 0..60u32 {
                let p = mosh_params(seed, Mosh { cover, ..Mosh::default() });
                for i in (0..400i64).step_by(5) {
                    let c = Ctx::new(p.clone(), i as f64 / 25.0, i, (30, 20, 226, 140));
                    for ev in c.events(MOSH) {
                        if let Some(pl) = mosh_plan(&c, &ev, &|k| k.clamp(0, 24) as usize, w, h) {
                            all += 1;
                            whole += (pl.region.0 == 10 && pl.region.1 == 149) as usize;   // box +- 8 %
                        }
                    }
                }
            }
            (whole, all)
        };
        let (w0, a0) = full(0.0);
        let (w1, a1) = full(1.0);
        let (wd, ad) = full(0.25);
        assert!(a0 > 100 && w0 == 0 && w1 == a1, "{w0}/{a0} {w1}/{a1}");
        let share = wd as f64 / ad as f64;
        assert!((share - 0.25).abs() < 0.08, "default whole-body share {share}");
        // length: the hold cap and the events' lives
        let p = |len: f64| mosh_params(3, Mosh { len, ..Mosh::default() });
        assert_eq!(mosh_hold(&Ctx::new(p(1.0), 0.0, 0, (0, 0, 1, 1))), 16);
        assert_eq!(mosh_hold(&Ctx::new(p(1.25), 0.0, 0, (0, 0, 1, 1))), 20);
        assert_eq!(mosh_hold(&Ctx::new(p(4.0), 0.0, 0, (0, 0, 1, 1))), MAX_BACK as i64);
        let alive = |len: f64| (0..25 * 200).map(|f| Ctx::new(p(len), f as f64 / 25.0, f, (0, 0, 1, 1)).events(MOSH).len()).sum::<usize>();
        let r = alive(2.0) as f64 / alive(1.0) as f64;
        assert!((r - 2.0).abs() < 0.25, "twice the length -> {r}x the screen time");
    }

    #[test]
    fn melt_refreshes_back_to_the_live_frame_and_blocks_change_the_look() {
        use crate::sched::Mosh;
        let (w, h) = (256usize, 160usize);
        let mut frames = moving_bar(w, h, 40);
        let views: Vec<View> = frames.iter_mut().map(|f| f.view()).collect();
        let diff = |a: &Frame, b: &Frame| a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs() as f64).sum::<f64>();
        let (mut late_plain, mut late_melt, mut blocky, mut events) = (0.0, 0.0, 0.0, 0);
        for seed in 1..30u32 {
            for i in 18..40usize {
                let c = Ctx::new(mosh_params(seed, Mosh::default()), i as f64 / 25.0, i as i64, (30, 20, 226, 140));
                let late = c.events(MOSH).iter().any(|e| e.u > 0.85);
                let (a, live, n) = render_mosh(&mosh_params(seed, Mosh::default()), &views, i);
                let (m, _, _) = render_mosh(&mosh_params(seed, Mosh { melt: 0.6, ..Mosh::default() }), &views, i);
                let (b, _, _) = render_mosh(&mosh_params(seed, Mosh { blocks: 1.0, ..Mosh::default() }), &views, i);
                events += n;
                if late && n == 1 {
                    late_plain += diff(&a, &live);
                    late_melt += diff(&m, &live);
                }
                blocky += diff(&a, &b);
            }
        }
        assert!(events > 20);
        assert!(late_melt < 0.35 * late_plain, "late in the event the melt is mostly live: {late_melt} vs {late_plain}");
        assert!(blocky > 0.0);
    }

    #[test]
    fn the_codec_look_asks_for_the_previous_frame() {
        use crate::sched::Mosh;
        let cache = Mutex::new(Caches::default());
        let mut keys = [0u64; MAX_BACK + 1];
        for (k, v) in keys.iter_mut().enumerate() {
            *v = 1000 + k as u64;
        }
        let mut found = false;
        for seed in 0..40u32 {
            for i in 20..60i64 {
                let pb = mosh_params(seed, Mosh { blocks: 0.5, ..Mosh::default() });
                let c = Ctx::new(pb, i as f64 / 25.0, i, (30, 20, 226, 140));
                let need = needed(&c, 256, 160, 24, &keys, &cache);
                if c.events(MOSH).iter().any(|e| mosh_plan(&c, e, &|k| k.clamp(0, 24) as usize, 256, 160).is_some()) {
                    assert!(need.contains(&1), "seed {seed} frame {i}: {need:?}");
                    found = true;
                }
            }
        }
        assert!(found);
    }

    #[test]
    fn mosh_source_chaining_equals_the_literal_replay() {
        let (w, h) = (256usize, 160usize);
        let mut frames: Vec<Frame> = (0..30)
            .map(|i| {
                let mut f = Frame::new(w, h);
                for y in 20..140 {
                    for x in 0..w {
                        let cx = 70.0 + 4.0 * i as f32 + 6.0 * ((y as f32) * 0.05).sin();   // test data
                        let a = (1.0 - ((x as f32 - cx) / 40.0).powi(2)).clamp(0.0, 1.0);
                        let k = 4 * (y * w + x);
                        let v = ((x * 7 + y * 3) % 23) as f32 / 23.0;
                        f.data[k..k + 4].copy_from_slice(&[v * a, 0.4 * a, (1.0 - v) * a, a]);
                    }
                }
                f
            })
            .collect();
        let views: Vec<View> = frames.iter_mut().map(|f| f.view()).collect();
        let mut tested = 0;
        for seed in 1..40u32 {
            let mut p = Params { seed, intensity: 1.0, bursts: 0.0, ..Default::default() };
            p.gains = [0.0; 13];
            p.gains[MOSH] = 3.0;
            for i in 17..30usize {
                let c = Ctx::new(p.clone(), i as f64 / 25.0, i as i64, (30, 20, 226, 140));
                let back: Vec<Option<Src>> = (1..=MAX_BACK).map(|k| if k <= i { Some(Src::F32(views[i - k])) } else { None }).collect();
                let hist = Hist { cur: views[i], back: &back, keys: [0; MAX_BACK + 1] };
                let cache = Mutex::new(Caches::default());
                let (mut a, mut b) = (Frame::from_view(&views[i]), Frame::from_view(&views[i]));
                let na = mosh(&c, &hist, &a.view(), &cache, &mut Rect::new(0, 0, 0, 0));
                mosh_reference(&c, &hist, &b.view(), &cache);
                assert_eq!(a.data, b.data, "seed {seed} frame {i}");
                tested += na;
            }
        }
        assert!(tested > 10, "only {tested} mosh events exercised");
    }
}
