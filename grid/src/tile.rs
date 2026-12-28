//! Traversal shared by the deployed encoder and training instrumentation.

use crate::{
    context::{Context, Plane},
    entropy::{Decoder, Encoder},
    lift,
    map::{self, Mask, FAMILIES, GUIDES},
    Error, Model, Result, CHANNELS,
};

const TAG: u8 = 0x90;

fn features(full: &[u16], grid: &map::Grid, band: usize, spectral: bool) -> Vec<[i32; 3]> {
    if spectral {
        grid.guides(band, full)
    } else {
        vec![[0; 3]; grid.len()]
    }
}

/// Return side information in wire order. The callback sees each coded
/// source exactly once, indexed in the original interleaved tile.
pub(crate) fn walk(
    words: &[u16],
    w: usize,
    h: usize,
    spectral: bool,
    mut take: impl FnMut(&Context, u16, usize),
) -> Result<Vec<u8>> {
    map::check(w, h)?;
    if words.len() != w * h * CHANNELS {
        return Err(Error("incorrect number of samples"));
    }
    let shift = map::shift(words);
    let full: Vec<_> = words.iter().map(|v| v >> shift).collect();
    let mut meta = vec![TAG | shift, 0];
    for (i, group) in FAMILIES.iter().enumerate() {
        let mask = Mask::analyze(&full, w, h, group);
        let grid = mask.grid(w, h)?;
        for (j, bits) in [mask.x, mask.y].into_iter().enumerate() {
            if bits != 0 {
                meta[1] |= 1 << (2 * i + j);
                meta.extend_from_slice(&bits.to_le_bytes());
            }
        }
        for &b in *group {
            let plane: Vec<_> = grid.positions().map(|p| full[p * CHANNELS + b]).collect();
            let guides = features(&full, &grid, b, spectral);
            let slopes = if spectral && !GUIDES[b].is_empty() {
                let fitted = lift::fit(&plane, &guides, grid.width());
                meta.extend(fitted[..GUIDES[b].len()].iter().map(|&v| v as u8));
                fitted
            } else {
                [0; 3]
            };
            let mut state = Plane::new(grid.width(), b, slopes, guides);
            for (pos, y) in grid.positions().zip(plane) {
                let ctx = state.context();
                take(&ctx, y, pos * CHANNELS + b);
                state.observe(y, ctx.med);
            }
        }
    }
    Ok(meta)
}

pub(crate) fn encode(words: &[u16], w: usize, h: usize, model: &Model) -> Result<Vec<u8>> {
    let mut writer = Encoder::new(&model.tables, words.len());
    let mut data = walk(words, w, h, model.spectral(), |c, y, _| {
        writer.push(model.distribution(c), y)
    })?;
    data.extend_from_slice(&writer.finish());
    if data.len() > words.len() * 2 {
        data.clear();
        data.push(0);
        for word in words {
            data.extend_from_slice(&word.to_le_bytes());
        }
    }
    Ok(data)
}

fn mask(data: &mut &[u8], set: u8) -> Result<u64> {
    if set == 0 {
        return Ok(0);
    }
    let (head, rest) = data
        .split_first_chunk::<8>()
        .ok_or(Error("truncated resolution mask"))?;
    let value = u64::from_le_bytes(*head);
    if value == 0 {
        return Err(Error("redundant resolution mask"));
    }
    *data = rest;
    Ok(value)
}

struct Family {
    mask: Mask,
    slopes: Vec<[i8; 3]>,
}

fn parse(data: &mut &[u8], spectral: bool) -> Result<Vec<Family>> {
    let (&flags, rest) = data.split_first().ok_or(Error("missing grid flags"))?;
    if flags & 0xc0 != 0 {
        return Err(Error("unknown grid flag"));
    }
    *data = rest;
    let mut families = Vec::with_capacity(FAMILIES.len());
    for (i, group) in FAMILIES.iter().enumerate() {
        let bits = flags >> (2 * i);
        let mask = Mask {
            x: mask(data, bits & 1)?,
            y: mask(data, bits & 2)?,
        };
        let mut slopes = vec![[0; 3]; group.len()];
        if spectral {
            for (&b, row) in group.iter().zip(&mut slopes) {
                for v in row.iter_mut().take(GUIDES[b].len()) {
                    let (&byte, rest) = data
                        .split_first()
                        .ok_or(Error("truncated spectral predictor"))?;
                    if byte == 128 {
                        return Err(Error("invalid Q5 coefficient"));
                    }
                    *v = byte as i8;
                    *data = rest;
                }
            }
        }
        families.push(Family { mask, slopes });
    }
    Ok(families)
}

pub(crate) fn decode(payload: &[u8], w: usize, h: usize, model: &Model) -> Result<Vec<u16>> {
    map::check(w, h)?;
    let n = w * h * CHANNELS;
    let (&tag, mut rest) = payload
        .split_first()
        .ok_or(Error("missing grid tile header"))?;
    if tag == 0 {
        if rest.len() != n * 2 {
            return Err(Error("wrong literal tile length"));
        }
        return Ok(rest
            .chunks_exact(2)
            .map(|v| u16::from_le_bytes([v[0], v[1]]))
            .collect());
    }
    if tag & 0xf0 != TAG || payload.len() > 2 * n {
        return Err(Error("unexpected or oversized grid tile"));
    }
    let shift = tag & 15;
    let ceiling = u16::MAX >> shift;
    let families = parse(&mut rest, model.spectral())?;
    let mut reader = Decoder::new(&model.tables, rest)?;
    let mut full = vec![0; n];
    for (family, group) in families.into_iter().zip(FAMILIES) {
        let grid = family.mask.grid(w, h)?;
        for (&b, slopes) in group.iter().zip(family.slopes) {
            let guides = features(&full, &grid, b, model.spectral());
            let mut state = Plane::new(grid.width(), b, slopes, guides);
            for _ in 0..grid.len() {
                let ctx = state.context();
                let y = reader.pop(model.distribution(&ctx))?;
                if y > ceiling {
                    return Err(Error("shifted word outside original range"));
                }
                state.observe(y, ctx.med);
            }
            grid.expand(b, &state.finish(), &mut full);
        }
        if Mask::analyze(&full, w, h, group) != family.mask {
            return Err(Error("noncanonical grid masks"));
        }
    }
    reader.finish()?;
    for word in &mut full {
        *word <<= shift;
    }
    if map::shift(&full) != shift {
        return Err(Error("noncanonical shift"));
    }
    Ok(full)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::test_model_bytes;
    #[test]
    fn atypical_phases_odd_edges_and_full_range() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        for (w, h) in [
            (1, 1),
            (1, 64),
            (64, 1),
            (2, 27),
            (31, 11),
            (14, 17),
            (64, 64),
        ] {
            for k in [0, 1, 2, 4, 12, 15] {
                let mut words = Vec::new();
                for y in 0..h {
                    for x in 0..w {
                        for b in 0..CHANNELS {
                            let d = 1 + b % 6;
                            let val = 37 * x / d + 9 * y / d + 51 * b;
                            words.push((val as u16) << k);
                        }
                    }
                }
                let code = encode(&words, w, h, &model).unwrap();
                assert!(code.len() <= 1 + 2 * words.len());
                assert_eq!(decode(&code, w, h, &model).unwrap(), words);
            }
        }
    }

    #[test]
    fn malformed_side_streams_and_noncanonical_tags() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let image = vec![12; CHANNELS * 64 * 64];
        let ok = encode(&image, 64, 64, &model).unwrap();
        assert_eq!(&ok[..2], &[TAG | 2, 63]);
        assert_eq!(decode(&ok, 64, 64, &model).unwrap(), image);
        for i in 0..ok.len() {
            assert!(decode(&ok[..i], 64, 64, &model).is_err());
        }
        for (i, v) in [(0, 128), (1, 255), (2, 1), (18, 128)] {
            let mut b = ok.clone();
            b[i] = v;
            assert!(decode(&b, 64, 64, &model).is_err());
        }
        let mut b = ok.clone();
        b[2..10].fill(0);
        assert!(decode(&b, 64, 64, &model).is_err());
        b = ok.clone();
        b.push(0);
        assert!(decode(&b, 64, 64, &model).is_err());
        let mut zero = encode(&vec![0; CHANNELS * 64 * 64], 64, 64, &model).unwrap();
        zero[0] = TAG | 3;
        assert!(decode(&zero, 64, 64, &model).is_err());
        assert!(decode(&[0; 4], 1, 1, &model).is_err());
        assert!(decode(&ok, 0, 1, &model).is_err());
        assert!(encode(&[1; 3], 1, 1, &model).is_err());
    }
}
