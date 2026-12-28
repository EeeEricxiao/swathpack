//! Frozen integer networks. A decoder never needs a floating-point
//! contraction, a math library, or advice about rounding from the host.

use crate::{
    checksum::crc32,
    entropy::{Distribution, Tables, GROUPS},
    predict::{Context, Filters, FILTER_BYTES, WIDTH},
    Error, Result,
};

const SIGNATURE: &[u8; 8] = b"SWN1\r\n\x1a\n";
const H1: usize = 32;
const H2: usize = 16;
const HEAD: usize = 2;
const MAX_BIAS: i32 = 1 << 20;

// P pairs of inputs, M outputs. Expand from int8 only once when loading.
// The two products for an output sit next to each other in memory so the
// compiler can vectorize the dot product without target-specific intrinsics.
struct Dense<const P: usize, const M: usize> {
    weights: [[[i16; 2]; M]; P],
    bias: [i32; M],
}

impl<const P: usize, const M: usize> Dense<P, M> {
    const BYTES: usize = 2 * P * M + M * 4;

    fn read(data: &mut &[u8]) -> Result<Self> {
        // The entry point verifies the exact size before slicing any layer.
        let (packed, tail) = data.split_at(Self::BYTES);
        *data = tail;
        let mut weights = [[[0; 2]; M]; P];
        let mut bias = [0; M];
        // Files use output-major order, like a PyTorch linear layer.
        for (j, row) in packed[..2 * P * M].chunks_exact(2 * P).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                if v == 128 {
                    return Err(Error("weight outside signed symmetric range"));
                }
                weights[i / 2][j][i % 2] = i16::from(v as i8);
            }
        }
        for (dst, word) in bias.iter_mut().zip(packed[2 * P * M..].chunks_exact(4)) {
            *dst = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            if !(-MAX_BIAS..=MAX_BIAS).contains(dst) {
                return Err(Error("layer bias outside range"));
            }
        }
        Ok(Self { weights, bias })
    }

    #[inline(always)]
    fn apply<const N: usize>(&self, x: &[i8; N]) -> [i32; M] {
        assert_eq!(N, 2 * P);
        // The wrapping operations tell the vectorizer that lanes are
        // independent even with overflow checks enabled. No valid partial
        // sum wraps. Its magnitude is at most 2^20 + 48 * 127^2 < 2^21.
        let mut acc = self.bias;
        for (pair, row) in x.chunks_exact(2).zip(&self.weights) {
            let (p, q) = (i32::from(pair[0]), i32::from(pair[1]));
            for (a, &[u, v]) in acc.iter_mut().zip(row) {
                *a = a.wrapping_add((p * i32::from(u)).wrapping_add(q * i32::from(v)));
            }
        }
        acc
    }
}

struct Network {
    first: Dense<{ WIDTH / 2 }, H1>,
    second: Dense<{ H1 / 2 }, H2>,
    head: Dense<{ H2 / 2 }, HEAD>,
    constant: bool,
}

#[inline]
fn activate<const SHIFT: u32>(v: i32) -> i8 {
    ((v + (1 << (SHIFT - 1))) >> SHIFT).clamp(0, 127) as i8
}

impl Network {
    const BYTES: usize = Dense::<{ WIDTH / 2 }, H1>::BYTES
        + Dense::<{ H1 / 2 }, H2>::BYTES
        + Dense::<{ H2 / 2 }, HEAD>::BYTES;

    fn read(data: &mut &[u8]) -> Result<Self> {
        let first = Dense::read(data)?;
        let second = Dense::read(data)?;
        let head = Dense::read(data)?;
        let constant = head.weights == [[[0; 2]; HEAD]; H2 / 2];
        Ok(Self {
            first,
            second,
            head,
            constant,
        })
    }

    #[inline]
    fn predict(&self, x: &[i8; WIDTH]) -> [i32; HEAD] {
        if self.constant {
            return self.head.bias;
        }
        // Input, hidden activations and the two affine outputs represent
        // multiples of 1/64, 1/32 and 1/2048 respectively. Both hidden
        // weight matrices use units of 1/128, the last one 1/64.
        let h1 = self.first.apply(x).map(activate::<8>);
        let h2 = self.second.apply(&h1).map(activate::<7>);
        self.head.apply(&h2)
    }
}

/// Read-only predictor and entropy tables shared by the sender and receiver.
/// The CRC identifies accidental mismatches. It does not authenticate a model.
pub struct Model {
    id: u32,
    pub(crate) filters: Filters,
    networks: [Network; GROUPS],
    pub(crate) tables: Tables,
}

impl Model {
    /// Exact byte length of the version-one wire representation.
    pub const BYTES: usize =
        SIGNATURE.len() + FILTER_BYTES + Network::BYTES * GROUPS + Tables::BYTES + 4;

    /// Check structure, CRC, numerical ranges and all probability tables.
    pub fn parse(file: &[u8]) -> Result<Self> {
        if file.len() != Self::BYTES || !file.starts_with(SIGNATURE) {
            return Err(Error("wrong model version or size"));
        }
        let (bytes, checksum) = file.split_at(Self::BYTES - 4);
        let id = crc32(bytes);
        if id.to_le_bytes() != checksum {
            return Err(Error("model checksum mismatch"));
        }
        let (filters, mut data) = bytes[SIGNATURE.len()..].split_at(FILTER_BYTES);
        let filters = Filters::parse(filters)?;
        let networks = [
            Network::read(&mut data)?,
            Network::read(&mut data)?,
            Network::read(&mut data)?,
            Network::read(&mut data)?,
        ];
        let tables = Tables::read(data)?;
        Ok(Self {
            id,
            filters,
            networks,
            tables,
        })
    }

    /// Model CRC as stored in a packed image.
    pub fn id(&self) -> u32 {
        self.id
    }

    #[inline]
    pub(crate) fn estimate(&self, ctx: &Context) -> (i32, i32) {
        let [delta, log_sd] = self.networks[ctx.group].predict(&ctx.features);
        // Signed divisions round toward the nearest integer, ties toward
        // positive infinity, including for negative corrections.
        let correction = ((i64::from(delta) << ctx.exponent) + 128) >> 8;
        let mu8 = (i64::from(ctx.base8) + correction).clamp(0, 65535 * 8);
        let level = ctx.exponent as i32 * 4 + ((log_sd + 256) >> 9);
        (mu8 as i32, level.clamp(-16, 63))
    }

    #[inline]
    pub(crate) fn distribution(&self, ctx: &Context) -> Distribution {
        let (mu8, level) = self.estimate(ctx);
        Distribution::new(ctx.group, mu8, level)
    }
}

#[cfg(test)]
pub(crate) fn test_model_bytes() -> Vec<u8> {
    use crate::entropy::{CONTEXTS, SYMBOLS};
    let mut file = Vec::with_capacity(Model::BYTES);
    file.extend_from_slice(SIGNATURE);
    file.extend(crate::predict::nearest_bytes());
    for _ in 0..GROUPS {
        file.resize(file.len() + Network::BYTES, 0);
    }
    for _ in 0..CONTEXTS {
        for i in 0..SYMBOLS {
            let count = match i {
                32 => 20384u16,
                31 | 33 => 4096,
                65 => 3200,
                _ => 16,
            };
            file.extend_from_slice(&count.to_le_bytes());
        }
    }
    file.extend_from_slice(&crc32(&file).to_le_bytes());
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sign(file: &mut [u8]) {
        let (body, tail) = file.split_at_mut(Model::BYTES - 4);
        tail.copy_from_slice(&crc32(body).to_le_bytes());
    }

    #[test]
    fn byte_layout_and_model_checks() {
        let file = test_model_bytes();
        assert_eq!(file.len(), Model::BYTES);
        let model = Model::parse(&file).unwrap();
        assert_eq!(model.id(), crc32(&file[..file.len() - 4]));
        for i in [0, 8, 12, 100, Model::BYTES - 5, Model::BYTES - 1] {
            let mut b = file.clone();
            b[i] ^= 1;
            assert!(Model::parse(&b).is_err());
            assert!(Model::parse(&b[..i]).is_err());
        }
        let offset = SIGNATURE.len() + FILTER_BYTES;
        for (start, bytes) in [
            (offset, vec![128]),
            (offset + H1 * WIDTH, i32::MIN.to_le_bytes().to_vec()),
            (offset + GROUPS * Network::BYTES, vec![0, 0]),
        ] {
            let mut b = file.clone();
            b[start..start + bytes.len()].copy_from_slice(&bytes);
            sign(&mut b);
            assert!(Model::parse(&b).is_err());
        }
    }

    #[test]
    fn rounding_and_saturation() {
        assert_eq!(
            [-128, 0, 127, 128, 129, 32640].map(activate::<8>),
            [0, 0, 0, 1, 1, 127]
        );
        let mut model = Model::parse(&test_model_bytes()).unwrap();
        let mut ctx = Context {
            group: 2,
            features: [0; WIDTH],
            base8: 500,
            exponent: 0,
        };
        for (a, b, mu, l) in [
            (128, 256, 501, 1),
            (-128, -256, 500, 0),
            (-129, -257, 499, -1),
            (127, 255, 500, 0),
        ] {
            model.networks[2].head.bias = [a, b];
            assert_eq!(model.estimate(&ctx), (mu, l));
        }
        ctx.exponent = 15;
        model.networks[2].head.bias = [MAX_BIAS, -MAX_BIAS];
        assert_eq!(model.estimate(&ctx), (8 * 65535, -16));
        model.networks[2].head.bias = [-MAX_BIAS, MAX_BIAS];
        assert_eq!(model.estimate(&ctx), (0, 63));
    }

    #[test]
    fn transposed_matrices_and_two_hidden_layers() {
        let mut file = test_model_bytes();
        let off = SIGNATURE.len() + FILTER_BYTES + 3 * Network::BYTES;
        let first = off;
        let second = first + Dense::<{ WIDTH / 2 }, H1>::BYTES;
        let last = second + Dense::<{ H1 / 2 }, H2>::BYTES;
        file[first + 2 * WIDTH + 3] = (-80i8) as u8;
        file[second + 10 * H1 + 2] = 64;
        file[last + 10] = 64;
        file[last + H2 + 10] = (-64i8) as u8;
        sign(&mut file);
        let model = Model::parse(&file).unwrap();
        let mut ctx = Context {
            group: 3,
            features: [0; WIDTH],
            base8: 80,
            exponent: 4,
        };
        ctx.features[3] = -64;
        // Hidden values 20 and 10, then +640 and -640.
        assert_eq!(model.estimate(&ctx), (120, 15));
        ctx.group = 0;
        assert_eq!(model.estimate(&ctx), (80, 16));
    }
}
