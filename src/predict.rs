//! Integer contexts from already reconstructed samples.
//! The observations used for learning are exactly those used by the decoder.

use crate::{
    grid::{Tile, LINKS, NO_REF},
    scan::{Line, Site, DETAIL, OFFSETS, STENCILS, TAPS},
    Error, Result,
};

pub(crate) const WIDTH: usize = 48;
pub(crate) const FILTER_BYTES: usize = STENCILS * TAPS * 2;
const ONE: i32 = 1 << 14;

/// A bank of constant-preserving polyphase filters. Code 8a+b says that
/// at most a earlier and b later positions are available on this line.
pub(crate) struct Filters([[i16; TAPS]; STENCILS]);

impl Filters {
    pub(crate) fn parse(src: &[u8]) -> Result<Self> {
        if src.len() != FILTER_BYTES {
            return Err(Error("wrong filter bank size"));
        }
        let mut rows = [[0i16; TAPS]; STENCILS];
        for (code, row) in rows.iter_mut().enumerate() {
            let low = -((code / 8) as isize);
            let high = (code % 8) as isize;
            for (j, (d, slot)) in OFFSETS.iter().zip(row.iter_mut()).enumerate() {
                let i = (code * TAPS + j) * 2;
                *slot = i16::from_le_bytes([src[i], src[i + 1]]);
                if *slot != 0 && !(low..=high).contains(d) {
                    return Err(Error("filter uses an unavailable neighbor"));
                }
            }
            let sum: i32 = row.iter().map(|&x| i32::from(x)).sum();
            if sum != if code == 0 { 0 } else { ONE } {
                return Err(Error("filter changes constant signals"));
            }
        }
        Ok(Self(rows))
    }

    #[inline]
    fn apply(&self, code: usize, taps: &[u16; TAPS]) -> i32 {
        let mut total = 0i64;
        for (&c, &x) in self.0[code].iter().zip(taps) {
            total += i64::from(c) * i64::from(x);
        }
        ((total + (1 << 10)) >> 11).clamp(0, 8 * 65535) as i32
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Context {
    pub group: usize,
    /// Unit of the neural location correction, as a power of two.
    pub exponent: u32,
    pub base8: i32,
    pub features: [i8; WIDTH],
}

#[inline]
fn sat(x: i32) -> i8 {
    x.clamp(-127, 127) as i8
}
#[inline]
fn norm(x: i32, e: u32) -> i8 {
    sat((x * 48 + ((1 << e) >> 1)) >> e)
}
#[inline]
fn ilog(x: i32) -> u32 {
    x.unsigned_abs().checked_ilog2().unwrap_or(0)
}

/// The head receives an approximate log of intensity and the three
/// exponents used for normalizing. Zero is a legal sample value.
#[inline]
fn light(x: i32) -> i8 {
    let e = ilog(x);
    sat(e as i32 * 12 + ((x * 12) >> e) - 120)
}

#[derive(Debug)]
struct Neighbors {
    values: [i32; 8],
    base: i32,
    exponent: u32,
}

#[derive(Clone, Copy)]
struct Stencil {
    at: usize,
    indices: [usize; 8],
}

impl Stencil {
    fn new(w: usize, x: usize, y: usize, d: usize) -> Self {
        let at = y * w + x;
        let west = if x >= d { at - d } else { at };
        let north = if y >= d { at - w * d } else { at };
        if y == 0 {
            return Self {
                at,
                indices: [
                    west,
                    west,
                    west,
                    west,
                    x.saturating_sub(2 * d),
                    west,
                    west,
                    west,
                ],
            };
        }
        if x == 0 {
            return Self {
                at,
                indices: [
                    north,
                    north,
                    north,
                    if d < w { north + d } else { north },
                    north,
                    y.saturating_sub(2 * d) * w,
                    north,
                    north,
                ],
            };
        }
        let nw = north - d;
        let ne = if x + d < w { north + d } else { north };
        Self {
            at,
            indices: [
                west,
                north,
                nw,
                ne,
                if x >= 2 * d { west - d } else { west },
                if y >= 2 * d { north - w * d } else { north },
                if x >= 2 * d { nw - d } else { nw },
                if y >= 2 * d { nw - w * d } else { nw },
            ],
        }
    }

    #[inline]
    fn around(self, plane: &[u16]) -> Neighbors {
        // First pixel of a band has no spatial neighbors.
        if self.at == 0 {
            return Neighbors {
                values: [0; 8],
                base: 0,
                exponent: 11,
            };
        }
        let values = self.indices.map(|i| i32::from(plane[i]));
        let [w, n, nw, ..] = values;
        let base = (w + n - nw).clamp(w.min(n), w.max(n));
        let deviation = values.iter().map(|v| (v - base).abs()).max().unwrap_or(0);
        Neighbors {
            values,
            base,
            exponent: ilog(deviation),
        }
    }
}

fn spatial(data: &mut [i8], n: &Neighbors) {
    for (dst, &value) in data[..8].iter_mut().zip(n.values.iter()) {
        *dst = norm(value - n.base, n.exponent);
    }
    let [w, north, nw, ne, ww, nn, nww, nnw] = n.values;
    data[8] = norm(w + north - 2 * n.base, n.exponent);
    data[9] = norm(w + north - nw - n.base, n.exponent);
    data[10] = norm(
        (w - ww).abs() + (nw - nww).abs() + (ne - north).abs(),
        n.exponent + 1,
    );
    data[11] = norm(
        (north - nn).abs() + (nw - nnw).abs() + (w - nw).abs(),
        n.exponent + 1,
    );
}

fn spectral(out: &mut [i8], a: &Neighbors, b: &Neighbors, x: i32) {
    let ref_exp = b.exponent;
    out[0] = norm(x - b.base, ref_exp);
    out[1] = norm(x - b.values[0], ref_exp);
    out[2] = norm(x - b.values[1], ref_exp);
    out[3] = norm(b.values[0] - b.base, ref_exp);
    out[4] = norm(b.values[1] - b.base, ref_exp);
    out[5] = norm(b.values[2] - b.base, ref_exp);
    out[6] = norm(b.values[3] - b.base, ref_exp);
    out[7] = light(x);
    out[8] = sat((ref_exp as i32 - 6) * 12);
    // A shrunken local regression is expressed in normalized integer
    // coordinates. There is no division by zero on a constant patch.
    let mut dot = 0i32;
    let mut power = 0i32;
    for i in 0..8 {
        let u = i32::from(norm(a.values[i] - a.base, a.exponent));
        let v = i32::from(norm(b.values[i] - b.base, b.exponent));
        dot += u * v;
        power += v * v;
    }
    out[9] = sat((dot * 32) / (power + 512));
    out[10] = sat(dot * i32::from(out[0]) / (power + 512));
    out[11] = sat((a.exponent as i32 - ref_exp as i32) * 12);
}

impl Context {
    pub(crate) fn build(tile: &Tile, band: usize, site: Site, filters: &Filters) -> Self {
        match site {
            Site::Raster {
                x,
                y,
                stride,
                group,
            } => {
                let stencil = Stencil::new(tile.w, x, y, stride);
                let nearby = stencil.around(tile.plane(band));
                let mut row = [0i8; WIDTH];
                spatial(&mut row[..12], &nearby);
                for (j, r) in LINKS[band].iter().copied().enumerate() {
                    if r == NO_REF {
                        continue;
                    }
                    let plane = tile.plane(r);
                    let aux = stencil.around(plane);
                    spectral(
                        &mut row[12 * (j + 1)..12 * (j + 2)],
                        &nearby,
                        &aux,
                        i32::from(plane[stencil.at]),
                    );
                }
                row[36] = sat((nearby.exponent as i32 - 6) * 12);
                row[37] = light(nearby.base);
                row[38] = if x == 0 { 96 } else { 0 };
                row[39] = if y == 0 { 96 } else { 0 };
                row[40] = if x < 2 * stride { 64 } else { 0 };
                row[41] = if y < 2 * stride { 64 } else { 0 };
                row[42 + slot(band)] = 96;
                Self {
                    group,
                    exponent: nearby.exponent,
                    base8: nearby.base * 8,
                    features: row,
                }
            }
            Site::Lift { at, line } => Self::refine(tile, band, at, line, filters),
        }
    }

    fn refine(tile: &Tile, band: usize, at: usize, line: Line, filters: &Filters) -> Self {
        let main = tile.plane(band);
        let taps = line.gather(at, main);
        let base8 = filters.apply(line.code(), &taps);
        let base = (base8 + 4) >> 3;
        let mut row = [0i8; WIDTH];
        let present = OFFSETS.map(|k| line.tap(at, k).is_some());
        let delta: [i32; TAPS] = std::array::from_fn(|i| {
            if present[i] {
                i32::from(taps[i]) - base
            } else {
                0
            }
        });
        let e = ilog(delta.iter().map(|v| v.abs()).max().unwrap_or(0));
        for i in 0..TAPS {
            row[i] = norm(delta[i], e);
        }
        // A long stencil nearly removes the interpolation component. Reserve
        // finer units for its correction than at a one-sided image edge.
        let reduction = if line.before >= 5 && line.after >= 5 {
            7
        } else if line.before >= 3 && line.after >= 3 {
            4
        } else if line.before > 0 && line.after > 0 {
            2
        } else {
            0
        };
        let exponent = e.saturating_sub(reduction);
        row[10] = sat(((base8 - 8 * base) * 24).clamp(-127, 127));
        row[11] = sat((e as i32 - 6) * 12);
        if line.cross != 0 {
            let j = at - line.cross;
            let adj = line.gather(j, main);
            let estimate = filters.apply(line.code(), &adj);
            let err = i32::from(main[j]) * 8 - estimate;
            row[12] = norm(err, exponent + 3);
            row[13] = sat(err.abs() * 8);
            row[14] = norm(i32::from(main[j]) - base, e);
            row[15] = sat((((estimate + 4) & 7) - 4) * 24);
            row[16] = 96;
            row[17] = sat((ilog(err) as i32 - 4) * 12);
        }
        for (j, r) in LINKS[band].iter().copied().enumerate() {
            if r == NO_REF {
                continue;
            }
            let plane = tile.plane(r);
            let neighbors = line.gather(at, plane);
            let guess = filters.apply(line.code(), &neighbors);
            let err = 8 * i32::from(plane[at]) - guess;
            let start = 18 + 6 * j;
            row[start] = norm(err, exponent + 3);
            row[start + 1] = sat(err.abs() * 8);
            row[start + 2] = sat((ilog(err) as i32 - 4) * 12);
            row[start + 3] = sat((((guess + 4) & 7) - 4) * 24);
            row[start + 4] = light(i32::from(plane[at]));
            row[start + 5] = 96;
        }
        row[30] = sat((line.before as i32 - 3) * 24);
        row[31] = sat((line.after as i32 - 3) * 24);
        row[32] = if line.vertical { 96 } else { 0 };
        row[33] = if line.inc < 0 { 96 } else { 0 };
        row[34] = sat((exponent as i32 - 5) * 12);
        row[35] = light(base);
        for (i, (before, count)) in [
            (true, 1),
            (true, 3),
            (true, 5),
            (false, 1),
            (false, 3),
            (false, 5),
        ]
        .into_iter()
        .enumerate()
        {
            let available = if before { line.before } else { line.after };
            row[36 + i] = if available < count { 96 } else { 0 };
        }
        row[42 + slot(band)] = 96;
        Self {
            group: DETAIL,
            exponent,
            base8,
            features: row,
        }
    }
}

/// Position within the band's group in the deployed order.
fn slot(band: usize) -> usize {
    [0, 2, 1, 0, 2, 3, 4, 3, 1, 2, 0, 1, 5][band]
}

#[cfg(test)]
pub(crate) fn nearest_bytes() -> Vec<u8> {
    let mut raw = vec![0; FILTER_BYTES];
    for code in 1..STENCILS {
        let j = if code >= 8 { 5 } else { 6 };
        let off = (code * TAPS + j) * 2;
        raw[off..off + 2].copy_from_slice(&(ONE as i16).to_le_bytes());
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        grid::{Grid, ORDER},
        scan::visit,
    };

    #[test]
    fn all_inputs_are_available_to_the_decoder() {
        let filters = Filters::parse(&nearest_bytes()).unwrap();
        let mut seed = 3819u32;
        for (w, h) in [
            (1, 1),
            (2, 2),
            (3, 1),
            (1, 4),
            (8, 15),
            (19, 8),
            (23, 27),
            (62, 63),
            (64, 64),
        ] {
            let mut reference = Grid::default().blank(w, h).unwrap();
            for v in &mut reference.pixels {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = match seed & 7 {
                    0 => u16::MAX,
                    1 => 0,
                    _ => (seed >> 16) as u16,
                };
            }
            for phase in 0..4 {
                let mut partial = Grid::default().blank(w, h).unwrap();
                for b in ORDER {
                    visit(w, h, b, phase, |site| {
                        let expected = Context::build(&reference, b, site, &filters);
                        assert_eq!(
                            Context::build(&partial, b, site, &filters),
                            expected,
                            "{w}x{h} band {b} phase {phase} {site:?}"
                        );
                        assert!((0..=8 * 65535).contains(&expected.base8));
                        assert!(expected.exponent <= 15 && expected.group < 4);
                        assert!(!expected.features.contains(&i8::MIN));
                        let index = b * w * h + site.at(w);
                        partial.pixels[index] = reference.pixels[index];
                        Ok(())
                    })
                    .unwrap();
                }
                assert_eq!(partial.pixels, reference.pixels);
            }
        }
    }

    #[test]
    fn filter_rejects_missing_taps_or_wrong_dc_gain() {
        let mut raw = nearest_bytes();
        assert!(Filters::parse(&raw[..FILTER_BYTES - 1]).is_err());
        raw[1] = 1;
        assert!(Filters::parse(&raw).is_err());
        raw[1] = 0;
        raw[2 * (TAPS + 6)] = 1;
        assert!(Filters::parse(&raw).is_err());
        raw[2 * (TAPS + 6)] = 0;
        // Code 1 has only +1. Preserve the row sum but move to -1.
        raw.swap(2 * (TAPS + 5) + 1, 2 * (TAPS + 6) + 1);
        assert!(Filters::parse(&raw).is_err());
    }

    #[test]
    fn filter_saturates_only_after_a_wide_accumulation() {
        let mut raw = nearest_bytes();
        let values = [
            32767i16, 32767, 32767, 32767, 0, -32768, -32768, -32768, -16380, 0,
        ];
        let mut i = (STENCILS - 1) * TAPS * 2;
        for v in values {
            raw[i..i + 2].copy_from_slice(&v.to_le_bytes());
            i += 2;
        }
        let filters = Filters::parse(&raw).unwrap();
        assert_eq!(filters.apply(63, &[65535; TAPS]), 65535 * 8);
        let mut taps = [0; TAPS];
        taps[..4].fill(65535);
        assert_eq!(filters.apply(63, &taps), 65535 * 8);
        taps[..4].fill(0);
        taps[5..].fill(65535);
        assert_eq!(filters.apply(63, &taps), 0);
    }

    #[test]
    fn band_indicator_is_unique_within_a_group() {
        let filters = Filters::parse(&nearest_bytes()).unwrap();
        let tile = Grid::default().blank(2, 2).unwrap();
        let mut used = [[None; 6]; 4];
        for b in ORDER {
            visit(2, 2, b, 0, |site| {
                let context = Context::build(&tile, b, site, &filters);
                let bits = &context.features[42..];
                assert_eq!(bits.iter().filter(|&&v| v != 0).count(), 1);
                let place = bits.iter().position(|&v| v == 96).unwrap();
                let slot = &mut used[context.group][place];
                assert_eq!(*slot.get_or_insert(b), b);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(used.map(|g| g.iter().flatten().count()), [6, 3, 4, 6]);
    }
}
