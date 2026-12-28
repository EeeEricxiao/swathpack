//! Compact a 13-channel tile by removing only *exact* duplicate lines.
//! All spectral planes share a pair of line masks and two phase bits.

use crate::{Error, Result, CHANNELS, TILE};

pub(crate) const MEDIUM: [usize; 6] = [10, 11, 4, 5, 6, 12];
pub(crate) const ORDER: [usize; CHANNELS] = [10, 11, 4, 5, 6, 12, 0, 8, 9, 3, 2, 1, 7];
pub(crate) const NO_REF: usize = CHANNELS;

/// Two completely reconstructed planes per band, or a missing marker.
pub(crate) const LINKS: [[usize; 2]; CHANNELS] = [
    [4, 11],
    [2, 3],
    [3, 4],
    [4, 11],
    [11, 10],
    [10, 4],
    [5, 10],
    [12, 2],
    [12, 6],
    [NO_REF, NO_REF],
    [NO_REF, NO_REF],
    [10, NO_REF],
    [6, 5],
];

#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub(crate) struct Grid {
    pub cols: u64,
    pub rows: u64,
    /// Bit 0 reverses horizontal refinement. Bit 1 reverses vertical.
    pub phase: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct Tile {
    pub w: usize,
    pub h: usize,
    /// Channel-major order within the compacted tile.
    pub pixels: Vec<u16>,
}

fn valid(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 || w > TILE || h > TILE {
        return Err(Error("tile size outside 1..=64"));
    }
    Ok(())
}

fn axis(mask: u64, n: usize) -> Result<[usize; TILE]> {
    if mask & 1 != 0 || mask & !(u64::MAX >> (TILE - n)) != 0 {
        return Err(Error("invalid repeated-line mask"));
    }
    let mut map = [0; TILE];
    for i in 1..n {
        map[i] = map[i - 1] + usize::from(mask & (1 << i) == 0);
    }
    Ok(map)
}

impl Grid {
    pub(crate) fn blank(&self, w: usize, h: usize) -> Result<Tile> {
        valid(w, h)?;
        if self.phase > 3 {
            return Err(Error("unknown grid flags"));
        }
        let cw = axis(self.cols, w)?[w - 1] + 1;
        let ch = axis(self.rows, h)?[h - 1] + 1;
        Ok(Tile {
            w: cw,
            h: ch,
            pixels: vec![0; cw * ch * CHANNELS],
        })
    }

    pub(crate) fn expand(&self, tile: &Tile, w: usize, h: usize) -> Result<Vec<u16>> {
        valid(w, h)?;
        let cols = axis(self.cols, w)?;
        let rows = axis(self.rows, h)?;
        if (cols[w - 1] + 1, rows[h - 1] + 1) != (tile.w, tile.h) {
            return Err(Error("inconsistent tile geometry"));
        }
        let mut dst = Vec::with_capacity(w * h * CHANNELS);
        for &y in &rows[..h] {
            for &x in &cols[..w] {
                for b in 0..CHANNELS {
                    dst.push(tile.pixels[(b * tile.h + y) * tile.w + x]);
                }
            }
        }
        Ok(dst)
    }
}

impl Tile {
    /// Expect channel-interleaved samples. Testing equality on original
    /// lines avoids interpreting a single flat band as repeated pixels.
    pub(crate) fn analyze(words: &[u16], w: usize, h: usize) -> Result<(Self, Grid)> {
        valid(w, h)?;
        if words.len() != w * h * CHANNELS {
            return Err(Error("wrong tile length"));
        }
        let mut grid = Grid::default();
        let pitch = w * CHANNELS;
        for y in 1..h {
            let off = y * pitch;
            if words[off..off + pitch] == words[off - pitch..off] {
                grid.rows |= 1 << y;
            }
        }
        for x in 1..w {
            if words.chunks_exact(pitch).all(|line| {
                let off = x * CHANNELS;
                line[off..off + CHANNELS] == line[off - CHANNELS..off]
            }) {
                grid.cols |= 1 << x;
            }
        }
        let mut tile = grid.blank(w, h)?;
        let area = tile.w * tile.h;
        let mut pos = 0;
        for y in 0..h {
            if grid.rows & (1 << y) != 0 {
                continue;
            }
            for x in 0..w {
                if grid.cols & (1 << x) != 0 {
                    continue;
                }
                let base = (y * w + x) * CHANNELS;
                for c in 0..CHANNELS {
                    tile.pixels[c * area + pos] = words[base + c];
                }
                pos += 1;
            }
        }
        debug_assert_eq!(area, pos);
        grid.phase = tile.phase();
        Ok((tile, grid))
    }

    /// Choose one direction per axis. The estimates here are only a proxy
    /// used by the encoder. The decoder consumes the two transmitted bits.
    fn phase(&self) -> u8 {
        let mut phase = 0;
        for (flag, n, lines, dx, dy) in [
            (1, self.w, self.h, 1, self.w),
            (2, self.h, self.w, self.w, 1),
        ] {
            let mut score = [0i64; 2];
            for b in MEDIUM {
                let plane = self.plane(b);
                for y in 0..lines {
                    for x in (3..n.saturating_sub(3)).step_by(2) {
                        let j = y * dy + x * dx;
                        let l = i32::from(plane[j - dx]);
                        let r = i32::from(plane[j + dx]);
                        let ll = i32::from(plane[j - 3 * dx]);
                        let rr = i32::from(plane[j + 3 * dx]);
                        let error = 20 * i32::from(plane[j]) - 12 * (l + r) + 2 * (ll + rr);
                        let shift = 3 * (l - r) - 2 * (ll - rr);
                        score[0] += i64::from((error - shift).abs());
                        score[1] += i64::from((error + shift).abs());
                    }
                }
            }
            if score[1] < score[0] {
                phase |= flag;
            }
        }
        phase
    }

    pub(crate) fn plane(&self, b: usize) -> &[u16] {
        let area = self.w * self.h;
        &self.pixels[b * area..(b + 1) * area]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_order_is_acyclic() {
        let mut available = [false; CHANNELS + 1];
        available[NO_REF] = true;
        assert_eq!(&ORDER[..MEDIUM.len()], MEDIUM.as_slice());
        for b in ORDER {
            assert!(!available[b]);
            for p in LINKS[b] {
                assert!(available[p]);
            }
            available[b] = true;
        }
    }

    #[test]
    fn repeated_lines_at_edges_and_across_runs() {
        for (w, h) in [
            (1, 1),
            (1, 64),
            (63, 1),
            (64, 64),
            (63, 61),
            (18, 39),
            (7, 9),
        ] {
            for n in [1, 2, 5, 64] {
                let words: Vec<_> = (0..w * h * CHANNELS)
                    .map(|i| {
                        let x = i / CHANNELS % w;
                        let y = i / CHANNELS / w;
                        ((y / n) * 991 + (x / n) * 7 + (i % CHANNELS)) as u16
                    })
                    .collect();
                let (tile, grid) = Tile::analyze(&words, w, h).unwrap();
                assert_eq!(tile.w, w.div_ceil(n));
                assert_eq!(tile.h, h.div_ceil(n));
                assert_eq!(grid.expand(&tile, w, h).unwrap(), words);
            }
        }
    }

    #[test]
    fn one_changed_channel_breaks_a_repeat() {
        let mut words = vec![0; 13 * 9];
        words[12 + 4 * 13] = 65535;
        let (t, g) = Tile::analyze(&words, 3, 3).unwrap();
        assert_eq!((t.w, t.h), (3, 3));
        assert_eq!(g.expand(&t, 3, 3).unwrap(), words);
    }

    #[test]
    fn reject_invalid_geometry() {
        for (w, h) in [(0, 1), (1, 0), (65, 10), (1, 128)] {
            assert!(Grid::default().blank(w, h).is_err());
        }
        for cols in [1, 64, u64::MAX] {
            assert!(Grid {
                cols,
                ..Grid::default()
            }
            .blank(6, 7)
            .is_err());
        }
        assert!(Grid {
            phase: 4,
            ..Grid::default()
        }
        .blank(1, 1)
        .is_err());
        assert!(Tile::analyze(&[0; 13], 2, 1).is_err());
    }
}
