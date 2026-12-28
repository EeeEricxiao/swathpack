//! A causal transform for interpolated, smooth and full-resolution bands.
//!
//! Six planes start on the even/even lattice. Complete the even rows
//! before refining odd rows. The two phase bits affect only the order of
//! refinement. All odd same-line samples used as predictors are in the past.

use crate::{grid::MEDIUM, Result};

pub(crate) const ANCHOR: usize = 0;
pub(crate) const SMOOTH: usize = 1;
pub(crate) const FINE: usize = 2;
pub(crate) const DETAIL: usize = 3;

// Odd offsets are even samples on the line. Negative even offsets address
// earlier details. No predictor uses an unavailable positive even offset.
pub(crate) const OFFSETS: [isize; 10] = [-7, -5, -4, -3, -2, -1, 1, 3, 5, 7];
pub(crate) const TAPS: usize = OFFSETS.len();
pub(crate) const STENCILS: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Line {
    /// Signed increment in the selected reconstruction direction.
    pub inc: isize,
    /// Number of samples behind and ahead, saturated at seven.
    pub before: usize,
    pub after: usize,
    /// Distance to a complete earlier line in memory, or zero on the first line.
    pub cross: usize,
    pub vertical: bool,
}

impl Line {
    #[inline]
    pub fn code(self) -> usize {
        self.before * 8 + self.after
    }

    #[inline]
    pub fn tap(self, at: usize, k: isize) -> Option<usize> {
        if k < -(self.before as isize) || k > self.after as isize {
            return None;
        }
        Some(at.wrapping_add_signed(self.inc * k))
    }

    #[inline]
    pub fn gather(self, at: usize, plane: &[u16]) -> [u16; TAPS] {
        OFFSETS.map(|k| self.tap(at, k).map_or(0, |p| plane[p]))
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Site {
    Raster {
        x: usize,
        y: usize,
        stride: usize,
        group: usize,
    },
    Lift {
        line: Line,
        at: usize,
    },
}

impl Site {
    pub(crate) fn at(self, w: usize) -> usize {
        match self {
            Self::Raster { x, y, .. } => y * w + x,
            Self::Lift { at, .. } => at,
        }
    }
}

pub(crate) fn visit<F>(w: usize, h: usize, b: usize, phase: u8, mut f: F) -> Result<()>
where
    F: FnMut(Site) -> Result<()>,
{
    let (stride, group) = if MEDIUM.contains(&b) {
        (2, ANCHOR)
    } else if matches!(b, 0 | 8 | 9) {
        (1, SMOOTH)
    } else {
        (1, FINE)
    };
    for y in (0..h).step_by(stride) {
        for x in (0..w).step_by(stride) {
            f(Site::Raster {
                x,
                y,
                stride,
                group,
            })?;
        }
    }
    if stride == 1 {
        return Ok(());
    }
    // One complete column of horizontal detail on even rows, then one
    // complete row of vertical detail on every column. This also exposes
    // the preceding line's response as a causal feature.
    for vertical in [false, true] {
        let (length, lines, along, across, reverse) = if vertical {
            (h, w, w, 1, phase & 2 != 0)
        } else {
            (w, h.div_ceil(2), 1, w * 2, phase & 1 != 0)
        };
        let odd = length / 2;
        for rank in 0..odd {
            let i = if reverse { odd - 1 - rank } else { rank };
            let pos = i * 2 + 1;
            let far = length - 1 - pos;
            let (before, after) = if reverse { (far, pos) } else { (pos, far) };
            for j in 0..lines {
                let line = Line {
                    inc: if reverse {
                        -(along as isize)
                    } else {
                        along as isize
                    },
                    before: before.min(7),
                    after: after.min(7),
                    cross: if j == 0 { 0 } else { across },
                    vertical,
                };
                f(Site::Lift {
                    line,
                    at: pos * along + j * across,
                })?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_detail_tap_looks_ahead() {
        for w in [1, 2, 3, 4, 5, 6, 7, 8, 15, 32, 61, 62, 63, 64] {
            for h in 1..=64 {
                for phase in 0..4 {
                    let mut seen = vec![false; w * h];
                    visit(w, h, 6, phase, |site| {
                        let i = site.at(w);
                        assert!(!seen[i]);
                        match site {
                            Site::Raster {
                                x,
                                y,
                                stride,
                                group,
                            } => {
                                assert_eq!((x % 2, y % 2, stride, group), (0, 0, 2, ANCHOR));
                            }
                            Site::Lift { line, at } => {
                                assert!(line.code() < STENCILS);
                                for k in OFFSETS {
                                    if let Some(j) = line.tap(at, k) {
                                        assert!(seen[j], "{w}x{h} at {i}, {line:?} relied on {j}");
                                        if line.vertical {
                                            assert_eq!(i % w, j % w);
                                        } else {
                                            assert_eq!(i / w, j / w);
                                        }
                                    }
                                }
                                if line.cross > 0 {
                                    assert!(seen[i - line.cross]);
                                    for k in OFFSETS {
                                        if let Some(j) = line.tap(at - line.cross, k) {
                                            assert!(seen[j]);
                                        }
                                    }
                                }
                            }
                        }
                        seen[i] = true;
                        Ok(())
                    })
                    .unwrap();
                    assert!(seen.into_iter().all(|s| s));
                }
            }
        }
    }

    #[test]
    fn every_band_visits_every_value_once() {
        for b in 0..13 {
            let mut order = vec![];
            visit(13, 11, b, 3, |site| {
                order.push(site.at(13));
                Ok(())
            })
            .unwrap();
            order.sort_unstable();
            assert_eq!(order, (0..13 * 11).collect::<Vec<_>>());
        }
    }
}
