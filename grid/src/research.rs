//! Optional feature extraction and entropy diagnostics.

use crate::{
    context::{expert, Context, WIDTH},
    entropy::{Distribution, GROUPS},
    map, tile, Error, Model, Result, TILE,
};

/// CRC used for independent sample and archive checks.
pub fn crc(data: &[u8]) -> u32 {
    crate::checksum::crc32(data)
}

/// Number of bytes per observation. Features, three candidates, one label
/// and four metadata bytes, all in storage order.
pub const ROW: usize = WIDTH + 12;

/// Independently subsample events by traversal order, without looking at
/// the label, predicted value or subsequent coding cost.
pub struct Extractor {
    state: u64,
    threshold: u64,
    spectral: bool,
}

impl Extractor {
    pub fn new(seed: u64, shift: u32, spectral: bool) -> Result<Self> {
        if shift > 24 {
            return Err(Error("sampling shift outside 0..=24"));
        }
        Ok(Self {
            state: seed,
            threshold: u64::MAX >> shift,
            spectral,
        })
    }

    pub fn collect(&mut self, words: &[u16], out: &mut [Vec<u8>; GROUPS]) -> Result<()> {
        tile::walk(words, TILE, TILE, self.spectral, |c, y, _| {
            self.state = self
                .state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if self.state <= self.threshold {
                let group = expert(usize::from(c.band));
                let row = &mut out[group];
                row.extend_from_slice(&c.x.map(|v| v as u8));
                for word in [c.med, c.raw, c.plane, y] {
                    row.extend_from_slice(&word.to_le_bytes());
                }
                row.extend_from_slice(&[c.exponent, c.band, group as u8, 0]);
            }
        })?;
        Ok(())
    }
}

/// Re-evaluate a serialized record without using the target word.
pub fn estimate(model: &Model, row: &[u8; ROW]) -> Result<(i32, i32)> {
    let (data, meta) = row.split_first_chunk::<WIDTH>().unwrap();
    let at = |i| u16::from_le_bytes([meta[i], meta[i + 1]]);
    if data.contains(&128)
        || meta[8] > 15
        || meta[9] >= 13
        || expert(usize::from(meta[9])) != usize::from(meta[10])
        || meta[11] != 0
    {
        return Err(Error("invalid grid training record"));
    }
    let c = Context {
        x: data.map(|v| v as i8),
        med: at(0),
        raw: at(2),
        plane: at(4),
        exponent: meta[8],
        band: meta[9],
    };
    Ok(model.estimate(&c))
}

/// One prediction per interleaved word. Zero frequency denotes a copied line.
/// Rates exclude masks, slopes, framing, final state and byte rounding.
#[derive(Clone, Copy, Default, Debug)]
pub struct Prediction {
    pub mean8: i32,
    pub level: i8,
    pub rank: u16,
    pub frequency: u16,
    pub literal_bits: u8,
    pub group: u8,
    pub shift: u8,
    pub med: u16,
    pub raw: u16,
    pub plane: u16,
}

/// Return the metadata as well as the allocations before literal fallback.
pub fn trace(
    words: &[u16],
    w: usize,
    h: usize,
    model: &Model,
) -> Result<(Vec<u8>, Vec<Prediction>)> {
    map::check(w, h)?;
    if words.len() != w * h * crate::CHANNELS {
        return Err(Error("incorrect number of samples"));
    }
    let shift = map::shift(words);
    let mut result = vec![Prediction::default(); words.len()];
    let mut rank = 0;
    let meta = tile::walk(words, w, h, model.spectral(), |ctx, y, i| {
        let (mean8, level) = model.estimate(ctx);
        let group = expert(usize::from(ctx.band));
        let d = Distribution::new(group, mean8, level);
        let (frequency, literal_bits) = d.allocation(&model.tables, y);
        result[i] = Prediction {
            mean8,
            level: level as i8,
            rank,
            frequency,
            literal_bits,
            group: group as u8,
            shift,
            med: ctx.med,
            raw: ctx.raw,
            plane: ctx.plane,
        };
        rank += 1;
    })?;
    Ok((meta, result))
}
