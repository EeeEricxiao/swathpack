//! A triangular, content-dependent spectral transform.
//!
//! Only the encoder fits the slopes. The two sides are joined by Q5
//! coefficients carried in each tile. No decoder needs a linear solver.

const UNIT: i64 = 32;
type Gram = [[i64; 3]; 3];

#[inline]
pub(crate) fn projection(guide: [i32; 3], slope: [i8; 3]) -> i32 {
    let mut dot = 0;
    for i in 0..3 {
        dot += guide[i] * i32::from(slope[i]);
    }
    (dot + 16) >> 5
}

fn det(m: Gram) -> i128 {
    let [[a, b, c], [d, e, f], [g, h, i]] = m.map(|r| r.map(i128::from));
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn solve(mut gram: Gram, mut target: [i64; 3], penalty: i64) -> [i8; 3] {
    for (k, row) in gram.iter_mut().enumerate() {
        row[k] += penalty;
    }
    // Fewer than 8192 edges of magnitude <= 65535. Normal equations
    // fit in i64. Limit every entry to 29 magnitude bits before determinants.
    let max = gram
        .iter()
        .flatten()
        .chain(&target)
        .map(|v| v.unsigned_abs())
        .max()
        .unwrap();
    let shift = max.checked_ilog2().unwrap_or_default().saturating_sub(28);
    if shift > 0 {
        for v in gram.iter_mut().flatten().chain(&mut target) {
            *v >>= shift;
        }
    }
    let d = det(gram);
    if d <= 0 {
        return [0; 3];
    }
    let mut result = [0; 3];
    for (j, v) in result.iter_mut().enumerate() {
        let mut replaced = gram;
        for i in 0..3 {
            replaced[i][j] = target[i];
        }
        let numer = det(replaced) * i128::from(UNIT);
        // Nearest integer, exact half steps away from zero.
        let weight = ((numer.abs() + d / 2) / d) * numer.signum();
        *v = weight.clamp(-127, 127) as i8;
    }
    result
}

/// Fit slopes on both axes of the compact grid. An unknown constant
/// offset between bands disappears in the first differences.
pub(crate) fn fit(plane: &[u16], guides: &[[i32; 3]], w: usize) -> [i8; 3] {
    let mut gram = [[0i64; 3]; 3];
    let mut cross = [0i64; 3];
    let mut energy = 0i64;
    let mut count = 0i64;
    let mut add = |i: usize, j: usize| {
        let y = i64::from(plane[i]) - i64::from(plane[j]);
        let mut x = [0; 3];
        for (k, v) in x.iter_mut().enumerate() {
            *v = i64::from(guides[i][k] - guides[j][k]);
        }
        energy += y * y;
        count += 1;
        for k in 0..3 {
            cross[k] += x[k] * y;
            for l in 0..=k {
                gram[k][l] += x[k] * x[l];
            }
        }
    };
    for i in 0..plane.len() {
        if i % w != 0 {
            add(i, i - 1);
        }
        if i >= w {
            add(i, i - w);
        }
    }
    for (k, source) in gram.into_iter().enumerate() {
        energy += source[k];
        for (target, &v) in gram[..k].iter_mut().zip(&source) {
            target[k] = v;
        }
    }
    solve(gram, cross, 1 + 6 * count + (energy >> 10))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_band_and_offset_invariance() {
        let refs = [[1, 0, 2], [8, 0, 1], [7, 2, 0], [13, 19, 0]];
        assert_eq!(fit(&[7; 4], &refs, 2), [0; 3]);
        let a = [100, 501, 97, 222];
        assert_eq!(fit(&a, &refs, 2), fit(&a.map(|x| x + 1100), &refs, 2));
        assert_eq!(fit(&[1], &[[65535; 3]], 1), [0; 3]);
    }
    #[test]
    fn ties_range_and_guide_rounding() {
        let g = [[64, 0, 0], [0, 64, 0], [0, 0, 64]];
        assert_eq!(solve(g, [1, -1, 800], 0), [1, -1, 127]);
        assert_eq!(projection([2, 1, 0], [-8, 0, 0]), 0);
        assert_eq!(projection([2, 1, 0], [8, 0, 0]), 1);
        assert_eq!(projection([65535; 3], [-127; 3]), -780276);
    }
    #[test]
    fn high_contrast_independent_guides() {
        let mut a = Vec::new();
        let mut refs = Vec::new();
        for y in 0..64 {
            for x in 0..64 {
                let p = 65535 * (x % 2);
                let q = 65535 * (y % 2);
                let r = 65535 * ((x + y) % 2);
                a.push(((p + 2 * (65535 - q) + r) / 4) as u16);
                refs.push([p, q, r]);
            }
        }
        assert_eq!(fit(&a, &refs, 64), [8, -16, 8]);
    }
}
