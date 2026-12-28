//! Training adapters. The deployed encoder and decoder do not need this
//! module. Learning reuses the exact order, phase decision and input features.

use crate::{
    entropy::GROUPS,
    grid::{Tile, MEDIUM, ORDER},
    predict::{Context, Filters, WIDTH},
    scan::{visit, Site, TAPS},
    Error, Model, Result, TILE,
};

/// Downsample observations independently of their values using the high
/// bits of a 64-bit linear congruential sequence. Shift zero keeps all.
pub struct Sampler {
    state: u64,
    ceiling: u64,
}

impl Sampler {
    pub fn new(seed: u64, shift: u32) -> Result<Self> {
        if shift > 24 {
            return Err(Error("sampling shift outside 0..=24"));
        }
        Ok(Self {
            state: seed,
            ceiling: u64::MAX >> shift,
        })
    }

    fn keep(&mut self) -> bool {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state <= self.ceiling
    }

    /// Rows for fitting constant-preserving filters. Columns are tap code,
    /// band index, actual sample, then ten neighbors in scan order.
    pub fn taps(&mut self, pixels: &[u16], out: &mut Vec<u8>) -> Result<()> {
        let (tile, grid) = Tile::analyze(pixels, TILE, TILE)?;
        for band in MEDIUM {
            visit(tile.w, tile.h, band, grid.phase, |site| {
                if let Site::Lift { line, at } = site {
                    if self.keep() {
                        let plane = tile.plane(band);
                        out.extend_from_slice(&[line.code() as u8, band as u8]);
                        out.extend_from_slice(&plane[at].to_le_bytes());
                        let taps: [u16; TAPS] = line.gather(at, plane);
                        for value in taps {
                            out.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// 48 signed feature bytes and 8 bytes of supervision and metadata.
pub const ROW: usize = WIDTH + 8;

/// Compile a checked Q14 bank once for the entire training partition.
pub struct Extractor(Filters);

impl Extractor {
    pub fn new(bank: &[u8]) -> Result<Self> {
        Filters::parse(bank).map(Self)
    }

    /// Output is grouped by network. Each record has exactly `ROW` bytes.
    pub fn rows(
        &self,
        pixels: &[u16],
        sample: &mut Sampler,
        out: &mut [Vec<u8>; GROUPS],
    ) -> Result<()> {
        let (tile, grid) = Tile::analyze(pixels, TILE, TILE)?;
        for band in ORDER {
            visit(tile.w, tile.h, band, grid.phase, |site| {
                if sample.keep() {
                    let ctx = Context::build(&tile, band, site, &self.0);
                    let y = tile.plane(band)[site.at(tile.w)];
                    let dest = &mut out[ctx.group];
                    dest.extend_from_slice(&ctx.features.map(|v| v as u8));
                    dest.extend_from_slice(&ctx.base8.to_le_bytes());
                    dest.extend_from_slice(&y.to_le_bytes());
                    dest.extend_from_slice(&[ctx.exponent as u8, band as u8]);
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Re-run one extracted row with frozen integer weights. Used for independent
/// numerical comparisons with the training implementation after export.
pub fn estimate(model: &Model, group: usize, row: &[u8; ROW]) -> Result<(i32, i32)> {
    let (x, tail) = row.split_first_chunk::<WIDTH>().unwrap();
    let base8 = i32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let exponent = u32::from(tail[6]);
    if group >= GROUPS
        || x.contains(&128)
        || exponent > 15
        || !(0..=8 * 65535).contains(&base8)
        || tail[7] >= 13
    {
        return Err(Error("invalid observation"));
    }
    Ok(model.estimate(&Context {
        group,
        features: x.map(|v| v as i8),
        base8,
        exponent,
    }))
}

/// Diagnostics for one coded sample, before entropy normalization.
/// Exact repeated lines have no events and keep all fields at zero.
#[derive(Clone, Copy, Default, Debug)]
pub struct Prediction {
    /// Absolute network prediction in eighths of an unsigned count.
    pub mean8: i32,
    /// Scale used in the table lookup, expressed in quarter octaves.
    pub level: i8,
    /// Coarse-symbol mass out of 32768. Zero indicates an exact line repeat.
    pub frequency: u16,
    /// Additional equiprobable bits, including the full word on escape.
    pub literal_bits: u8,
    /// Coarse grid, smooth, fine or detail network.
    pub group: u8,
    /// Zero-based event position in the decoding order.
    pub rank: u16,
}

/// Predict every retained interleaved sample of a single tile. The ideal
/// information is 15 − log2(frequency) + literal_bits. This excludes the
/// envelope, masks, directory, ANS state and byte rounding. A raw fallback
/// still has predictions, but its transmitted payload uses literal samples.
pub fn trace(
    pixels: &[u16],
    width: usize,
    height: usize,
    model: &Model,
) -> Result<Vec<Prediction>> {
    let (tile, grid) = Tile::analyze(pixels, width, height)?;
    let xs: Vec<_> = (0..width).filter(|x| grid.cols & (1 << x) == 0).collect();
    let ys: Vec<_> = (0..height).filter(|y| grid.rows & (1 << y) == 0).collect();
    let mut result = vec![Prediction::default(); pixels.len()];
    let mut rank = 0u16;
    for band in ORDER {
        visit(tile.w, tile.h, band, grid.phase, |site| {
            let ctx = Context::build(&tile, band, site, &model.filters);
            let (mean8, level) = model.estimate(&ctx);
            let distribution = crate::entropy::Distribution::new(ctx.group, mean8, level);
            let i = site.at(tile.w);
            let pos = ys[i / tile.w] * width + xs[i % tile.w];
            let (frequency, literal_bits) =
                distribution.allocation(&model.tables, pixels[pos * crate::CHANNELS + band]);
            result[pos * crate::CHANNELS + band] = Prediction {
                mean8,
                level: level as i8,
                frequency,
                literal_bits,
                group: ctx.group as u8,
                rank,
            };
            // 64 × 64 × 13 events at most.
            rank += 1;
            Ok(())
        })?;
    }
    Ok(result)
}

/// CRC used to cross-check the Rust and Python benchmark order.
pub fn crc(data: &[u8]) -> u32 {
    crate::checksum::crc32(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::test_model_bytes, predict::nearest_bytes, CHANNELS};

    #[test]
    fn downsampling_is_repeatable_and_does_not_touch_targets() {
        let input: Vec<u16> = (0..TILE * TILE * CHANNELS).map(|i| i as u16).collect();
        let extractor = Extractor::new(&nearest_bytes()).unwrap();
        let model = Model::parse(&test_model_bytes()).unwrap();
        let mut out = Default::default();
        extractor
            .rows(&input, &mut Sampler::new(9, 0).unwrap(), &mut out)
            .unwrap();
        assert_eq!(
            out.each_ref().map(|b| b.len() / ROW),
            [6144, 12288, 16384, 18432]
        );
        let mut used = vec![false; input.len()];
        for (group, stream) in out.iter().enumerate() {
            for row in stream.chunks_exact(ROW) {
                let y = u16::from_le_bytes([row[WIDTH + 4], row[WIDTH + 5]]) as usize;
                assert!(!used[y]);
                assert_eq!(row[WIDTH + 7] as usize, y % CHANNELS);
                used[y] = true;
                let (m, l) = estimate(&model, group, row.try_into().unwrap()).unwrap();
                assert_eq!(
                    m,
                    i32::from_le_bytes(row[WIDTH..WIDTH + 4].try_into().unwrap())
                );
                assert_eq!(l, i32::from(row[WIDTH + 6]) * 4);
            }
        }
        assert!(used.into_iter().all(|v| v));
        let mut taps = vec![];
        Sampler::new(71, 0)
            .unwrap()
            .taps(&input, &mut taps)
            .unwrap();
        assert_eq!(taps.len(), 18432 * 24);
        let subset = |seed| {
            let mut sample = vec![];
            Sampler::new(seed, 4)
                .unwrap()
                .taps(&input, &mut sample)
                .unwrap();
            sample
        };
        let sample = subset(123);
        assert_eq!(sample, subset(123));
        assert_ne!(sample, subset(124));
        assert!((900..1400).contains(&(sample.len() / 24)));
    }

    #[test]
    fn information_matches_stream_and_repeats_have_no_events() {
        let model = crate::eurosat();
        for (w, h, repeat) in [
            (13, 11, 1),
            (3, 61, 2),
            (64, 64, 1),
            (64, 64, 3),
            (12, 9, 64),
        ] {
            let pixels: Vec<_> = (0..w * h * CHANNELS)
                .map(|i| {
                    let p = i / CHANNELS;
                    (850 + (p % w / repeat) * 3 + (p / w / repeat) * 9 + 33 * (i % CHANNELS)) as u16
                })
                .collect();
            let events = trace(&pixels, w, h, &model).unwrap();
            let mut positions = Vec::new();
            let mut info = 0.0;
            for (i, event) in events.iter().enumerate() {
                let p = i / CHANNELS;
                let skip = (p % w) % repeat != 0 || (p / w) % repeat != 0;
                assert_eq!(skip, event.frequency == 0);
                if !skip {
                    assert!(event.mean8 >= 0 && event.mean8 <= 65535 * 8);
                    assert!((-16..=63).contains(&event.level));
                    assert!(event.group < 4 && event.literal_bits <= 16);
                    positions.push(event.rank as usize);
                    info +=
                        15.0 - f64::from(event.frequency).log2() + f64::from(event.literal_bits);
                }
            }
            positions.sort_unstable();
            assert!(positions.iter().copied().eq(0..positions.len()));
            let payload = crate::tile::encode(&pixels, w, h, &model).unwrap();
            assert_ne!(payload[0], 0);
            let overhead = 1 + 4 + 8 * (payload[0] & 12).count_ones() as usize;
            let bits = (payload.len() - overhead) * 8;
            // Terminal state carries up to eight bits. This numerical
            // check is specific to these fixtures, not a format invariant.
            assert!((bits as f64 - info).abs() < 10.);
        }
        assert!(trace(&[], 1, 1, &model).is_err());
        assert!(trace(&[], 65, 1, &model).is_err());
    }

    #[test]
    fn input_validation() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let mut row = [0; ROW];
        assert!(estimate(&model, 4, &row).is_err());
        for index in [0, WIDTH + 3, WIDTH + 6, WIDTH + 7] {
            row[index] = 128;
            assert!(estimate(&model, 2, &row).is_err());
            row[index] = 0;
        }
        assert!(Sampler::new(0, 25).is_err());
        assert!(Sampler::new(0, 1).unwrap().taps(&[], &mut vec![]).is_err());
        assert!(Extractor::new(&[]).is_err());
    }
}
