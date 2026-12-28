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
