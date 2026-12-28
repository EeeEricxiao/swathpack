//! Causal features and candidate predictors. All state updates use
//! reconstructed integer samples, never errors from a trained model.

use crate::lift::projection;

pub(crate) const WIDTH: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Context {
    pub x: [i8; WIDTH],
    pub med: u16,
    pub raw: u16,
    pub plane: u16,
    pub exponent: u8,
    pub band: u8,
}

pub(crate) fn expert(band: usize) -> usize {
    match band {
        2 => 0,
        1 | 3 => 1,
        4..=7 | 12 => 2,
        _ => 3,
    }
}

impl Context {
    /// Gated interpolation in eighths with two nonnegative Q4 mixing
    /// coefficients. Both mixes round separately, ties toward +infinity.
    #[inline]
    pub(crate) fn mean8(&self, delta: i32, spatial: i32, tangent: i32) -> i32 {
        let mix = |a: i32, b: u16, gate: i32| {
            let g = ((gate + 64) >> 7).clamp(0, 16);
            a + (((i32::from(b) * 8 - a) * g + 8) >> 4)
        };
        let mid = mix(i32::from(self.med) * 8, self.plane, tangent);
        let center = mix(mid, self.raw, spatial);
        let correction = ((i64::from(delta) << self.exponent) + 128) >> 8;
        (i64::from(center) + correction).clamp(0, 8 * 65535) as i32
    }
}

#[inline]
fn med(w: i32, n: i32, nw: i32) -> i32 {
    (w + n - nw).clamp(w.min(n), w.max(n))
}

#[inline]
fn clip(v: i32) -> u16 {
    v.clamp(0, 65535) as u16
}
#[inline]
fn sat(v: i32) -> i8 {
    v.clamp(-127, 127) as i8
}
#[inline]
fn norm(v: i32, e: u32) -> i8 {
    sat((v * 32 + ((1 << e) >> 1)) >> e)
}
#[inline]
fn log(v: u32) -> u32 {
    v.checked_ilog2().unwrap_or(0)
}
#[inline]
fn scale(v: u32) -> i8 {
    sat((v as i32 - 4) * 16)
}
#[inline]
fn light(v: u16) -> i8 {
    let e = log(u32::from(v));
    sat((e as i32 - 10) * 16 + ((i32::from(v) * 16) >> e))
}

#[derive(Clone, Copy)]
struct Stencil([usize; 8]);
impl Stencil {
    #[inline]
    fn new(i: usize, w: usize) -> Self {
        let x = i % w;
        let row = i - x;
        if row == 0 {
            let p = i.saturating_sub(1);
            return Self([p, p, p, p, i.saturating_sub(2), p, p, p]);
        }
        let n = i - w;
        let nn = if row >= w * 2 { n - w } else { n };
        let ne = if x + 1 < w { n + 1 } else { n };
        if x == 0 {
            return Self([n, n, n, ne, n, nn, n, n]);
        }
        let l = i - 1;
        Self([
            l,
            n,
            n - 1,
            ne,
            l - usize::from(x >= 2),
            nn,
            n - x.min(2),
            nn - 1,
        ])
    }
}

/// Mutable raster state for one compact band. The first sample is
/// deliberately absent from the rolling history of local errors.
pub(crate) struct Plane {
    width: usize,
    band: usize,
    slopes: [i8; 3],
    guides: Vec<[i32; 3]>,
    signal: Vec<i32>,
    values: Vec<u16>,
    errors: Vec<i32>,
    recent: u32,
}

impl Plane {
    pub(crate) fn new(width: usize, band: usize, slopes: [i8; 3], guides: Vec<[i32; 3]>) -> Self {
        let signal = guides.iter().map(|&row| projection(row, slopes)).collect();
        let n = guides.len();
        Self {
            width,
            band,
            slopes,
            guides,
            signal,
            values: Vec::with_capacity(n),
            errors: Vec::with_capacity(n),
            recent: 0,
        }
    }

    pub(crate) fn finish(self) -> Vec<u16> {
        self.values
    }

    #[inline]
    pub(crate) fn observe(&mut self, y: u16, base: u16) {
        let at = self.values.len();
        self.values.push(y);
        let d = if at == 0 {
            0
        } else {
            i32::from(y) - i32::from(base)
        };
        if at >= 32 {
            self.recent -= self.errors[at - 32].unsigned_abs();
        }
        self.recent += d.unsigned_abs();
        self.errors.push(d);
    }

    #[inline]
    fn exponent(&self, i: usize) -> u32 {
        if i == 0 {
            return 10;
        }
        let n = i.saturating_sub(1).min(32) as u32;
        // The first few sites draw on a small prior of eight counts.
        let pad = 4u32.saturating_sub(n);
        log((self.recent + pad * 8 + (n + pad) / 2) / (n + pad))
    }

    pub(crate) fn context(&self) -> Context {
        let at = self.values.len();
        let g = self.signal[at];
        let e = self.exponent(at);
        let mut x = [0i8; WIDTH];
        let (base, raw, plane) = if at == 0 {
            // Every signal used here is a function of earlier bands alone.
            (clip(g), 0, clip(g))
        } else {
            let k = Stencil::new(at, self.width).0;
            let a = k.map(|j| i32::from(self.values[j]));
            let b = k.map(|j| self.signal[j]);
            let r: [i32; 8] = std::array::from_fn(|i| a[i] - b[i]);
            let [w, n, nw, ne, ww, nn, nww, nnw] = r;
            let m = med(w, n, nw);
            let base = clip(m + g);
            let simple = med(a[0], a[1], a[2]);
            let plane = clip(g + w + n - nw);
            let mut peak_a = 0;
            let mut peak_b = 0;
            for j in 0..8 {
                x[j] = norm(r[j] - m, e);
                x[12 + j] = norm(self.errors[k[j]], e);
                peak_a = peak_a.max((a[j] - simple).unsigned_abs());
                peak_b = peak_b.max((b[j] - g).unsigned_abs());
            }
            x[8] = norm(w + n - nw - m, e);
            x[9] = norm(w + n - 2 * m, e + 1);
            x[10] = norm((w - ww).abs() + (n - ne).abs() + (nw - nww).abs(), e + 1);
            x[11] = norm((n - nn).abs() + (w - nw).abs() + (nw - nnw).abs(), e + 1);
            let er = log(peak_a);
            let eg = log(peak_b);
            for j in 0..8 {
                x[20 + j] = norm(a[j] - simple, er);
                x[28 + j] = norm(b[j] - g, eg);
            }
            x[36] = norm(simple - i32::from(base), e);
            x[37] = norm(i32::from(plane) - i32::from(base), e);
            for j in 0..3 {
                let pred = med(
                    self.guides[k[0]][j],
                    self.guides[k[1]][j],
                    self.guides[k[2]][j],
                );
                x[38 + j] = norm(self.guides[at][j] - pred, e);
            }
            x[41] = scale(er);
            x[42] = scale(eg);
            (base, simple as u16, plane)
        };
        x[43] = (32 - at.min(32)) as i8 * 3;
        x[44..47].copy_from_slice(&self.slopes);
        x[47] = light(base);
        x[48] = scale(e);
        x[49] = if at % self.width == 0 { 96 } else { 0 };
        x[50] = if at < self.width { 96 } else { 0 };
        x[51 + self.band] = 96;
        Context {
            x,
            med: base,
            raw,
            plane,
            exponent: e as u8,
            band: self.band as u8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_few_pixels_and_gate_order() {
        let mut p = Plane::new(
            2,
            1,
            [32, 0, 0],
            vec![[8, 0, 0], [9, 0, 0], [13, 0, 0], [4, 0, 0]],
        );
        let c = p.context();
        assert_eq!((c.med, c.raw, c.plane, c.exponent), (8, 0, 8, 10));
        p.observe(24, c.med);
        let c = p.context();
        assert_eq!((c.med, c.raw, c.plane, c.exponent), (25, 24, 25, 3));
        p.observe(29, c.med);
        let c = p.context();
        assert_eq!((c.med, c.raw, c.plane), (29, 24, 29));
        p.observe(31, c.med);
        let c = p.context();
        assert_eq!((c.med, c.raw, c.plane), (24, 31, 26));
        assert_eq!(c.mean8(0, 0, 0), 192);
        assert_eq!(c.mean8(0, 2048, 2048), 248);
        assert_eq!(c.mean8(0, 1024, 1024), 224);
    }

    #[test]
    fn all_stencil_accesses_precede_the_prediction() {
        for w in 1..=64 {
            for i in 1..64 * w {
                assert!(Stencil::new(i, w).0.into_iter().all(|j| j < i));
            }
        }
    }
    #[test]
    fn extreme_slopes_and_rolling_error_do_not_overflow() {
        for w in [1, 2, 3, 64] {
            let guide = (0..w * 64).map(|i| [65535 * (i % 2) as i32; 3]).collect();
            let mut p = Plane::new(w, 11, [-127; 3], guide);
            for i in 0..w * 64 {
                let c = p.context();
                assert!(!c.x.contains(&i8::MIN));
                assert!(c.exponent <= 15);
                p.observe(if i % 3 == 0 { 65535 } else { 0 }, c.med);
                let total: u32 = p
                    .errors
                    .iter()
                    .rev()
                    .take(32)
                    .map(|v| v.unsigned_abs())
                    .sum();
                assert_eq!(p.recent, total);
            }
        }
    }
}
