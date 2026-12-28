//! One exact sampling map per resolution. A bit at i means copy i - 1.
//! Never infer the phase, pitch or even the existence of a repeated line.

use crate::{Error, Result, CHANNELS, TILE};

pub(crate) const FAMILIES: [&[usize]; 3] = [&[2, 1, 3, 7], &[4, 5, 6, 12, 10, 11], &[0, 8, 9]];

// B01..B12 followed by B8A, indexed by destination band. Every source
// must precede the destination in FAMILIES flattened from left to right.
pub(crate) const GUIDES: [&[usize]; CHANNELS] = [
    &[1, 2, 3],
    &[2],
    &[],
    &[2, 1],
    &[3, 7, 2],
    &[4, 7, 3],
    &[5, 7, 4],
    &[2, 3, 1],
    &[12, 0, 7],
    &[8, 0, 10],
    &[12, 4, 7],
    &[10, 12, 4],
    &[6, 7, 5],
];

pub(crate) fn check(w: usize, h: usize) -> Result<()> {
    if !(1..=TILE).contains(&w) || !(1..=TILE).contains(&h) {
        return Err(Error("invalid tile dimensions"));
    }
    Ok(())
}

pub(crate) fn shift(words: &[u16]) -> u8 {
    words
        .iter()
        .fold(0u16, |a, &b| a | b)
        .trailing_zeros()
        .min(15) as u8
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Mask {
    pub x: u64,
    pub y: u64,
}

impl Mask {
    /// Compare adjacent lines in the **original** tile for all bands
    /// in a family. Testing just a subset would make recovery ambiguous.
    pub(crate) fn analyze(words: &[u16], w: usize, h: usize, bands: &[usize]) -> Self {
        let equal = |p: usize, q: usize| {
            bands
                .iter()
                .all(|b| words[p * CHANNELS + b] == words[q * CHANNELS + b])
        };
        let mut bits = Self::default();
        for y in 1..h {
            if (y * w..(y + 1) * w).all(|i| equal(i, i - w)) {
                bits.y |= 1 << y;
            }
        }
        for x in 1..w {
            if (x..h * w).step_by(w).all(|i| equal(i, i - 1)) {
                bits.x |= 1 << x;
            }
        }
        bits
    }

    pub(crate) fn grid(self, w: usize, h: usize) -> Result<Grid> {
        let axis = |mask: u64, size: usize| -> Result<Vec<usize>> {
            if mask & 1 != 0 || (size < TILE && mask >> size != 0) {
                return Err(Error("invalid line mask"));
            }
            let mut starts: Vec<_> = (0..size).filter(|&i| (mask >> i) & 1 == 0).collect();
            starts.push(size);
            Ok(starts)
        };
        Ok(Grid {
            x: axis(self.x, w)?,
            y: axis(self.y, h)?,
            pitch: w,
        })
    }
}

/// The last boundary along each axis is exclusive. These boundaries
/// cover the full tile, including short cells at either end of a run.
pub(crate) struct Grid {
    x: Vec<usize>,
    y: Vec<usize>,
    pitch: usize,
}

impl Grid {
    pub(crate) fn width(&self) -> usize {
        self.x.len() - 1
    }
    pub(crate) fn height(&self) -> usize {
        self.y.len() - 1
    }
    pub(crate) fn len(&self) -> usize {
        self.width() * self.height()
    }

    pub(crate) fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.y[..self.height()].iter().flat_map(move |&y| {
            self.x[..self.width()]
                .iter()
                .map(move |&x| y * self.pitch + x)
        })
    }

    /// All cells run left-to-right, then top-to-bottom in the compact grid.
    pub(crate) fn expand(&self, band: usize, small: &[u16], full: &mut [u16]) {
        for (j, yr) in self.y.windows(2).enumerate() {
            for (i, xr) in self.x.windows(2).enumerate() {
                let v = small[j * self.width() + i];
                for y in yr[0]..yr[1] {
                    for x in xr[0]..xr[1] {
                        full[(y * self.pitch + x) * CHANNELS + band] = v;
                    }
                }
            }
        }
    }

    /// Box average of the expanded, previously decoded channels over each
    /// destination footprint, irrespective of either channel's nominal GSD.
    pub(crate) fn guides(&self, band: usize, full: &[u16]) -> Vec<[i32; 3]> {
        let mut result = vec![[0; 3]; self.len()];
        let links = GUIDES[band];
        if links.is_empty() {
            return result;
        }
        for (j, yr) in self.y.windows(2).enumerate() {
            for (i, xr) in self.x.windows(2).enumerate() {
                let row = &mut result[j * self.width() + i];
                let n = ((yr[1] - yr[0]) * (xr[1] - xr[0])) as i32;
                // At most 4096 * 65535, even when the entire tile collapses.
                for y in yr[0]..yr[1] {
                    for x in xr[0]..xr[1] {
                        let k = (y * self.pitch + x) * CHANNELS;
                        for (col, &src) in links.iter().enumerate() {
                            row[col] += i32::from(full[k + src]);
                        }
                    }
                }
                for v in row {
                    *v = (*v + n / 2) / n;
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn references_are_from_complete_earlier_planes() {
        let mut seen = [false; CHANNELS];
        for &b in FAMILIES.iter().flat_map(|&g| g) {
            assert!(!seen[b]);
            for &r in GUIDES[b] {
                assert!(seen[r]);
            }
            seen[b] = true;
        }
        assert!(seen.into_iter().all(|b| b));
        assert_eq!(GUIDES.iter().map(|links| links.len()).sum::<usize>(), 33);
    }

    #[test]
    fn data_define_the_pitch_and_groups() {
        let mut a = vec![0; 6 * 4 * CHANNELS];
        for y in 0..4 {
            for x in 0..6 {
                let row = &mut a[(6 * y + x) * CHANNELS..];
                row[1] = 4 * ((y * 6 + x) as u16);
                row[5] = 8 * (((y + 1) / 3) * 10 + x.div_ceil(2)) as u16;
            }
        }
        assert_eq!(shift(&a), 2);
        assert_eq!(shift(&[0; 13]), 15);
        let m = Mask::analyze(&a, 6, 4, FAMILIES[1]);
        assert_eq!(
            m,
            Mask {
                x: 0b010100,
                y: 0b1010
            }
        );
        let grid = m.grid(6, 4).unwrap();
        assert_eq!(
            grid.positions().collect::<Vec<_>>(),
            [0, 1, 3, 5, 12, 13, 15, 17]
        );
        let small = grid
            .positions()
            .map(|k| a[k * CHANNELS + 5])
            .collect::<Vec<_>>();
        let mut b = vec![0; a.len()];
        grid.expand(5, &small, &mut b);
        for k in 0..24 {
            assert_eq!(a[k * CHANNELS + 5], b[k * CHANNELS + 5]);
        }
        let guide = grid.guides(0, &a);
        assert_eq!(guide[0], [12, 0, 0]);
        assert_eq!(guide[1], [18, 0, 0]);
        assert_eq!(Mask::analyze(&a, 6, 4, FAMILIES[0]), Mask::default());
        assert_eq!(Mask::analyze(&a, 6, 4, FAMILIES[2]), Mask { x: 62, y: 14 });
    }

    #[test]
    fn exact_64_and_singleton_edges() {
        for mask in [
            Mask { x: 1, y: 0 },
            Mask { x: 0, y: 1 },
            Mask { x: 2, y: 0 },
            Mask { x: 0, y: 2 },
        ] {
            assert!(mask.grid(1, 1).is_err());
        }
        let grid = Mask { x: !1, y: !1 }.grid(64, 64).unwrap();
        let a = vec![u16::MAX; CHANNELS * 4096];
        assert_eq!(grid.guides(3, &a), [[65535, 65535, 0]]);
        assert_eq!(grid.positions().collect::<Vec<_>>(), [0]);
    }
}
