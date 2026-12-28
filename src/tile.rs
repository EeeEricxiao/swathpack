//! Independent coding unit. The header transmits two phase bits and
//! optional exact line masks. Raw fallback caps expansion at one byte
//! per tile before the outer directory and integrity checks.

use crate::{
    entropy::{Decoder, Encoder},
    grid::{Grid, Tile, ORDER},
    predict::Context,
    scan::visit,
    Error, Model, Result, CHANNELS, TILE,
};

const PACKED: u8 = 128;
const COLS: u8 = 4;
const ROWS: u8 = 8;

pub(crate) fn encode(words: &[u16], w: usize, h: usize, model: &Model) -> Result<Vec<u8>> {
    let (tile, grid) = Tile::analyze(words, w, h)?;
    let mut encoder = Encoder::new(&model.tables, tile.pixels.len());
    for band in ORDER {
        let plane = tile.plane(band);
        visit(tile.w, tile.h, band, grid.phase, |site| {
            let ctx = Context::build(&tile, band, site, &model.filters);
            encoder.push(model.distribution(&ctx), plane[site.at(tile.w)]);
            Ok(())
        })?;
    }
    let mut data = vec![PACKED | grid.phase];
    for (flag, mask) in [(COLS, grid.cols), (ROWS, grid.rows)] {
        if mask != 0 {
            data[0] |= flag;
            data.extend_from_slice(&mask.to_le_bytes());
        }
    }
    data.extend_from_slice(&encoder.finish());
    if data.len() > words.len() * 2 {
        data.clear();
        data.push(0);
        for word in words {
            data.extend_from_slice(&word.to_le_bytes());
        }
    }
    Ok(data)
}

fn read_mask(data: &mut &[u8], present: bool) -> Result<u64> {
    if !present {
        return Ok(0);
    }
    let (word, tail) = data
        .split_first_chunk::<8>()
        .ok_or(Error("truncated line mask"))?;
    *data = tail;
    let value = u64::from_le_bytes(*word);
    if value == 0 {
        return Err(Error("redundant line mask"));
    }
    Ok(value)
}

pub(crate) fn decode(payload: &[u8], w: usize, h: usize, model: &Model) -> Result<Vec<u16>> {
    if !(1..=TILE).contains(&w) || !(1..=TILE).contains(&h) {
        return Err(Error("invalid tile dimensions"));
    }
    let raw = w * h * CHANNELS * 2;
    let Some((&tag, mut tail)) = payload.split_first() else {
        return Err(Error("missing tile header"));
    };
    if tag == 0 {
        if tail.len() != raw {
            return Err(Error("wrong raw tile length"));
        }
        return Ok(tail
            .chunks_exact(2)
            .map(|v| u16::from_le_bytes([v[0], v[1]]))
            .collect());
    }
    if tag & 0xf0 != PACKED || tail.len() >= raw {
        return Err(Error("unknown or oversized packed tile"));
    }
    let grid = Grid {
        phase: tag & 3,
        cols: read_mask(&mut tail, tag & COLS != 0)?,
        rows: read_mask(&mut tail, tag & ROWS != 0)?,
    };
    let mut tile = grid.blank(w, h)?;
    let mut decoder = Decoder::new(&model.tables, tail)?;
    for band in ORDER {
        let start = band * tile.w * tile.h;
        visit(tile.w, tile.h, band, grid.phase, |site| {
            let ctx = Context::build(&tile, band, site, &model.filters);
            let value = decoder.pop(model.distribution(&ctx))?;
            tile.pixels[start + site.at(tile.w)] = value;
            Ok(())
        })?;
    }
    decoder.finish()?;
    grid.expand(&tile, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::test_model_bytes;

    #[test]
    fn raw_fallback_and_compact_paths() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let mut paths = [false; 2];
        let mut state = 123456u32;
        for (w, h) in [
            (1, 1),
            (2, 1),
            (1, 64),
            (5, 17),
            (36, 1),
            (13, 21),
            (63, 62),
            (64, 64),
        ] {
            for p in 0..5 {
                let mut words = Vec::new();
                for j in 0..h {
                    for i in 0..w {
                        for band in 0..CHANNELS {
                            state = state.wrapping_mul(1103515245).wrapping_add(12345);
                            words.push(match p {
                                0 => 0,
                                1 => u16::MAX,
                                2 => ((i / 2 + j / 3 + band) * 2) as u16,
                                3 => ((i ^ j ^ band) % 4) as u16,
                                _ => (state >> 16) as u16,
                            });
                        }
                    }
                }
                let encoded = encode(&words, w, h, &model).unwrap();
                assert!(encoded.len() <= words.len() * 2 + 1);
                assert_eq!(decode(&encoded, w, h, &model).unwrap(), words);
                paths[usize::from(encoded[0] != 0)] = true;
                if p == 4 && w == 64 {
                    assert_eq!(encoded[0], 0);
                }
            }
        }
        assert_eq!(paths, [true, true]);
    }

    #[test]
    fn rejects_bad_headers_and_incomplete_entropy_streams() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let good = encode(&[0; 13 * 7 * 11], 7, 11, &model).unwrap();
        assert_eq!(good[0], PACKED | COLS | ROWS);
        for n in 0..good.len() {
            assert!(decode(&good[..n], 7, 11, &model).is_err());
        }
        let mut b = good.clone();
        b.push(0);
        assert!(decode(&b, 7, 11, &model).is_err());
        b = good.clone();
        b[1..9].fill(0);
        assert!(decode(&b, 7, 11, &model).is_err());
        b[1] = 1;
        assert!(decode(&b, 7, 11, &model).is_err());
        for tag in [0, 1, 64, 127, 144, 255] {
            let mut b = good.clone();
            b[0] = tag;
            assert!(decode(&b, 7, 11, &model).is_err());
        }
        let oversized = vec![PACKED; 27];
        assert!(decode(&oversized, 1, 1, &model).is_err());
        assert!(decode(&[0], 1, 1, &model).is_err());
        assert!(decode(&good, 0, 1, &model).is_err());
        assert!(decode(&good, 1, usize::MAX, &model).is_err());
    }
}
