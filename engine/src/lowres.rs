//! Low resolution: the subject drawn as if it were only so many pixels tall, steadily
//! (`Params::res_lines`) and in short drops (`Params::drops`, events of their own). The picture
//! is averaged over square blocks and each block filled with its average, like a low-res frame
//! scaled up without smoothing. The grid starts at the canvas corner, as a display's would, so
//! it stays still while the subject moves through it.
//!
//! Sizes are in layout-box heights, not pixels: the same setting gives the same look in a
//! half-size preview and in the 4K render.

use crate::image::{Rect, View};
use crate::sched::{Ctx, DROPS};
use rayon::prelude::*;

/// The block size (pixels) for this frame: the steady resolution, or a drop alive now if it is
/// coarser. 1 = full resolution. `bh` = the layout box's height before Box grow: growing the box
/// spreads the glitch, it doesn't make the subject blockier.
pub fn block(c: &Ctx, bh: f64) -> usize {
    let bh = bh.max(1.0);
    let mut b = if c.p.res_lines > 0.0 { bh / c.p.res_lines } else { 1.0 };
    if c.p.drops > 0.0 {
        for ev in c.events(DROPS) {
            // a drop snaps between coarse levels (10..70 px tall) every 2 frames while it lasts;
            // a stronger drop (more activity, more drops) goes coarser
            let lines = (10.0 + 60.0 * c.held(&ev, 1, 2)) / ev.g.clamp(0.3, 1.7);
            b = b.max(bh / lines);
        }
    }
    if b.is_finite() { (b.round() as usize).max(1) } else { 1 }
}

/// Average `out` over b x b blocks (premultiplied, so edges fade like a scaled-down cutout) on
/// every block that touches `r`; -> the area written (`r` out to whole blocks, inside the canvas).
pub fn pixelate(out: &View, r: Rect, b: usize) -> Rect {
    if b < 2 || r.is_empty() {
        return Rect::new(0, 0, 0, 0);
    }
    let (w, h) = (out.w, out.h);
    let (bx0, bx1) = (r.x0 / b, r.x1.div_ceil(b));
    let (by0, by1) = (r.y0 / b, r.y1.div_ceil(b));
    (by0..by1).into_par_iter().for_each(|by| {
        let (y0, y1) = (by * b, ((by + 1) * b).min(h));
        let mut avg = vec![[0f32; 4]; bx1 - bx0];
        for (i, bx) in (bx0..bx1).enumerate() {
            let (x0, x1) = (bx * b, ((bx + 1) * b).min(w));
            let mut s = [0f64; 4];
            for y in y0..y1 {
                // SAFETY: each block row is one thread's
                let row = unsafe { out.row_mut(y) };
                for px in row[4 * x0..4 * x1].chunks_exact(4) {
                    for c in 0..4 {
                        s[c] += px[c] as f64;
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as f64;
            avg[i] = [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32, (s[3] / n) as f32];
        }
        for y in y0..y1 {
            let row = unsafe { out.row_mut(y) };
            for (i, bx) in (bx0..bx1).enumerate() {
                let (x0, x1) = (bx * b, ((bx + 1) * b).min(w));
                for px in row[4 * x0..4 * x1].chunks_exact_mut(4) {
                    px.copy_from_slice(&avg[i]);
                }
            }
        }
    });
    Rect::new(by0 * b, (by1 * b).min(h), bx0 * b, (bx1 * b).min(w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Frame;
    use crate::sched::Params;

    #[test]
    fn blocks_hold_their_average() {
        let mut f = Frame::new(10, 7);
        let v = f.view();
        for y in 0..7 {
            let row = unsafe { v.row_mut(y) };
            for x in 0..10 {
                let a = if x < 5 { 1.0 } else { 0.0 };
                row[4 * x..4 * x + 4].copy_from_slice(&[0.5 * a, (x as f32) * 0.1 * a, 0.0, a]);
            }
        }
        let wrote = pixelate(&v, Rect::new(1, 6, 1, 9), 4);
        assert_eq!(wrote, Rect::new(0, 7, 0, 10));          // whole blocks, clipped to the canvas
        // block (0..4, 0..4): all subject; block (4..8): half subject -> half alpha
        assert_eq!(v.px(0, 0), v.px(3, 3));
        assert!((v.px(0, 0)[3] - 1.0).abs() < 1e-6 && (v.px(0, 0)[1] - 0.15).abs() < 1e-6);
        assert!((v.px(6, 2)[3] - 0.25).abs() < 1e-6);       // 1 of 4 columns is subject
        // partial blocks at the canvas edge average only what exists (rows 4..7, columns 8..10)
        assert_eq!(v.px(9, 6)[3], 0.0);
    }

    #[test]
    fn block_size_is_relative_to_the_box() {
        let p = Params { res_lines: 50.0, ..Default::default() }.sane();
        let c = Ctx::new(p.clone(), 0.0, 0, (0, 0, 100, 400));
        assert_eq!(block(&c, 400.0), 8);
        assert_eq!(block(&c, 200.0), 4);                       // a half-size preview: half the pixels
        assert_eq!(block(&Ctx::new(Params::default(), 0.0, 0, (0, 0, 100, 400)), 400.0), 1);
    }

    #[test]
    fn drops_come_and_go() {
        let p = Params { seed: 5, intensity: 0.9, bursts: 0.0, drops: 1.0, ..Default::default() }.sane();
        let sizes: Vec<usize> = (0..250).map(|f| block(&Ctx::new(p.clone(), f as f64 / 25.0, f, (0, 0, 200, 600)), 600.0)).collect();
        let on = sizes.iter().filter(|&&b| b > 1).count();
        assert!(on > 10 && on < 200, "{on} of 250 frames dropped");
        assert!(sizes.iter().all(|&b| b == 1 || (6..=110).contains(&b)), "{sizes:?}");
        let off = Params { drops: 0.0, ..p };
        assert!((0..250).all(|f| block(&Ctx::new(off.clone(), f as f64 / 25.0, f, (0, 0, 200, 600)), 600.0) == 1));
    }
}
