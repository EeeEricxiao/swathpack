//! A byte-normalized rANS stack. One event is a signed coarse residual
//! followed by zero or more equiprobable low bits. Rare large residuals
//! use an escape followed by the complete unsigned word.

use crate::{Error, Result};

const PREC: u32 = 15;
const TOTAL: u32 = 1 << PREC;
const LOWER: u32 = 1 << 23;
const LIMIT: u32 = LOWER << 8;

pub(crate) const GROUPS: usize = 4;
pub(crate) const LEVELS: usize = 28;
pub(crate) const FRACTIONS: usize = 5;
pub(crate) const CONTEXTS: usize = GROUPS * LEVELS * FRACTIONS;
const RADIUS: i32 = 32;
const ESCAPE: usize = (2 * RADIUS + 1) as usize;
pub(crate) const SYMBOLS: usize = ESCAPE + 1;

type Row = [u16; SYMBOLS + 1];

/// Every row is strictly increasing, starts at zero and ends at 32768.
/// Never construct an entropy reader with an unchecked frequency table.
pub(crate) struct Tables(Vec<Row>);

impl Tables {
    pub(crate) const BYTES: usize = CONTEXTS * SYMBOLS * 2;

    pub(crate) fn read(src: &[u8]) -> Result<Self> {
        if src.len() != Self::BYTES {
            return Err(Error("wrong entropy table size"));
        }
        let mut rows = Vec::with_capacity(CONTEXTS);
        for chunk in src.chunks_exact(SYMBOLS * 2) {
            let mut row = [0; SYMBOLS + 1];
            let mut sum = 0u32;
            for (slot, word) in row[1..].iter_mut().zip(chunk.chunks_exact(2)) {
                let count = u16::from_le_bytes([word[0], word[1]]) as u32;
                sum += count;
                if count == 0 || sum > TOTAL {
                    return Err(Error("invalid entropy frequency"));
                }
                *slot = sum as u16;
            }
            if sum != TOTAL {
                return Err(Error("incomplete entropy distribution"));
            }
            rows.push(row);
        }
        Ok(Self(rows))
    }
}

/// A center in eighths of one sensor count and log2 scale in quarter octaves.
/// This view is derived at the decoder too. No per-sample side stream.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Distribution {
    center: i32,
    orientation: i32,
    bits: u32,
    row: usize,
}

impl Distribution {
    pub(crate) fn new(group: usize, mu8: i32, log_quarters: i32) -> Self {
        debug_assert!(group < GROUPS);
        let mu8 = mu8.clamp(0, 8 * 65535);
        let center = (mu8 + 4) >> 3;
        let level = log_quarters.clamp(-16, 63);
        let bits = ((level - 8).max(0) >> 2) as u32;
        let reduced = level - 4 * bits as i32;
        let half = (1 << bits) >> 1;
        // Coarsening an even-width block of integers shifts its midpoint by
        // minus half an integer. Fold both signs into a single table family.
        let fraction = (mu8 - 8 * center + if bits > 0 { 4 } else { 0 } + half) >> bits;
        let orientation = if fraction < 0 { -1 } else { 1 };
        let row = (group * LEVELS + (reduced + 16) as usize) * FRACTIONS
            + fraction.unsigned_abs() as usize;
        debug_assert!((-16..=11).contains(&reduced) && fraction.abs() <= 4);
        Self {
            center,
            orientation,
            bits,
            row,
        }
    }

    #[cfg(feature = "research")]
    pub(crate) fn allocation(self, tables: &Tables, value: u16) -> (u16, u8) {
        let (symbol, k, _) = self.split(value);
        let row = &tables.0[self.row];
        (row[symbol + 1] - row[symbol], k as u8)
    }

    fn split(self, value: u16) -> (usize, u32, u32) {
        let step = 1 << self.bits;
        let shifted = i32::from(value) - self.center + (step >> 1);
        let q = (shifted >> self.bits) * self.orientation;
        if q.abs() > RADIUS {
            (ESCAPE, 16, u32::from(value))
        } else {
            (
                (q + RADIUS) as usize,
                self.bits,
                (shifted & (step - 1)) as u32,
            )
        }
    }

    fn join(self, symbol: usize, low: u32) -> Result<u16> {
        if symbol == ESCAPE {
            let value = low as u16;
            if self.split(value).0 != ESCAPE {
                return Err(Error("unnecessary entropy escape"));
            }
            return Ok(value);
        }
        let step = 1 << self.bits;
        let q = (symbol as i32 - RADIUS) * self.orientation;
        let value = self.center + q * step + low as i32 - (step >> 1);
        u16::try_from(value).map_err(|_| Error("residual outside uint16 range"))
    }
}

#[derive(Clone, Copy)]
struct Event {
    start: u16,
    frequency: u16,
    low: u16,
    bits: u8,
}

pub(crate) struct Encoder<'a> {
    tables: &'a Tables,
    events: Vec<Event>,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(tables: &'a Tables, capacity: usize) -> Self {
        Self {
            tables,
            events: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn push(&mut self, d: Distribution, value: u16) {
        let row = &self.tables.0[d.row];
        let (symbol, bits, low) = d.split(value);
        self.events.push(Event {
            start: row[symbol],
            frequency: row[symbol + 1] - row[symbol],
            low: low as u16,
            bits: bits as u8,
        });
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.events.len());
        let mut state = LOWER;
        for e in self.events.into_iter().rev() {
            // A uniform low-bit word is decoded second, so push it first.
            let k = u32::from(e.bits);
            if k > 0 {
                while state >= LIMIT >> k {
                    bytes.push(state as u8);
                    state >>= 8;
                }
                state = (state << k) | u32::from(e.low);
            }
            let f = u32::from(e.frequency);
            while state >= (LIMIT >> PREC) * f {
                bytes.push(state as u8);
                state >>= 8;
            }
            state = ((state / f) << PREC) + (state % f) + u32::from(e.start);
            debug_assert!((LOWER..LIMIT).contains(&state));
        }
        // Reversing a big-endian suffix makes the leading state little endian.
        bytes.extend_from_slice(&state.to_be_bytes());
        bytes.reverse();
        bytes
    }
}

pub(crate) struct Decoder<'a> {
    state: u32,
    tail: &'a [u8],
    tables: &'a Tables,
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(tables: &'a Tables, data: &'a [u8]) -> Result<Self> {
        let Some((word, tail)) = data.split_first_chunk::<4>() else {
            return Err(Error("missing entropy state"));
        };
        let state = u32::from_le_bytes(*word);
        if !(LOWER..LIMIT).contains(&state) {
            return Err(Error("invalid entropy state"));
        }
        Ok(Self {
            state,
            tail,
            tables,
        })
    }

    fn normalize(&mut self) -> Result<()> {
        while self.state < LOWER {
            let Some((&next, tail)) = self.tail.split_first() else {
                return Err(Error("truncated entropy stream"));
            };
            self.tail = tail;
            self.state = (self.state << 8) | u32::from(next);
        }
        Ok(())
    }

    pub(crate) fn pop(&mut self, d: Distribution) -> Result<u16> {
        let row = &self.tables.0[d.row];
        let slot = (self.state & (TOTAL - 1)) as u16;
        let symbol = row.partition_point(|&start| start <= slot) - 1;
        let f = u32::from(row[symbol + 1] - row[symbol]);
        self.state = f * (self.state >> PREC) + u32::from(slot - row[symbol]);
        self.normalize()?;
        let k = if symbol == ESCAPE { 16 } else { d.bits };
        let bits = self.state & ((1 << k) - 1);
        self.state >>= k;
        self.normalize()?;
        d.join(symbol, bits)
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.state == LOWER && self.tail.is_empty() {
            Ok(())
        } else {
            Err(Error("noncanonical entropy termination"))
        }
    }
}

#[cfg(test)]
pub(crate) fn sample_tables() -> Tables {
    let mut bytes = Vec::with_capacity(Tables::BYTES);
    for r in 0..CONTEXTS {
        for i in 0..SYMBOLS {
            let count = if i == r % SYMBOLS {
                TOTAL - (SYMBOLS as u32 - 1)
            } else {
                1
            };
            bytes.extend_from_slice(&(count as u16).to_le_bytes());
        }
    }
    Tables::read(&bytes).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_tables() {
        assert!(Tables::read(&[]).is_err());
        assert!(Tables::read(&vec![0; Tables::BYTES]).is_err());
        assert!(Tables::read(&vec![255; Tables::BYTES]).is_err());
        assert!(Tables::read(&[1u16.to_le_bytes()].repeat(Tables::BYTES / 2).concat()).is_err());
    }

    #[test]
    fn signed_partition_is_exact() {
        for level in [-16, 0, 11, 12, 16, 31, 48, 63] {
            for center in [0, 8 * 32768 + 4, 8 * 65535] {
                let d = Distribution::new(0, center, level);
                for y in 0..=u16::MAX {
                    let (s, k, b) = d.split(y);
                    assert!(s <= ESCAPE && b < 1 << k);
                    assert_eq!(d.join(s, b), Ok(y));
                }
            }
        }
    }

    fn sample() -> Vec<(Distribution, u16)> {
        let mut n = 0u32;
        let mut events = vec![];
        for j in -20..=68 {
            for i in 0..8 {
                for g in 0..4 {
                    n = n.wrapping_mul(1664525).wrapping_add(1013904223);
                    let d = Distribution::new(g, 2048 * 8 + i, j);
                    let value = if i % 2 == 0 {
                        n as u16
                    } else {
                        2048 + ((n >> 26) as u16) - 32
                    };
                    events.push((d, value));
                }
            }
        }
        events
    }
    fn encode(table: &Tables, input: &[(Distribution, u16)]) -> Vec<u8> {
        let mut sink = Encoder::new(table, input.len());
        for &(d, y) in input {
            sink.push(d, y);
        }
        sink.finish()
    }

    fn verify(table: &Tables, input: &[(Distribution, u16)], data: &[u8]) -> Result<()> {
        let mut source = Decoder::new(table, data)?;
        for &(d, y) in input {
            if source.pop(d)? != y {
                return Err(Error("decoded different value"));
            }
        }
        source.finish()
    }

    #[test]
    fn round_trip_with_skewed_models_escapes_and_coarsening() {
        let tables = sample_tables();
        let sample = sample();
        let data = encode(&tables, &sample);
        // Shared Python/Rust conformance vector (tests/test_ans.py).
        assert_eq!(
            (data.len(), crate::checksum::crc32(&data)),
            (8834, 0xd17a_db09)
        );
        assert_eq!(encode(&tables, &sample), data);
        verify(&tables, &sample, &data).unwrap();
        assert_eq!(encode(&tables, &[]), LOWER.to_le_bytes());
    }

    #[test]
    fn truncated_or_extended_messages_do_not_terminate() {
        let table = sample_tables();
        let sample = &sample()[..35];
        let mut data = encode(&table, sample);
        for len in 0..data.len() {
            assert!(verify(&table, sample, &data[..len]).is_err());
        }
        data.push(0);
        assert!(verify(&table, sample, &data).is_err());
        assert!(Decoder::new(&table, &[255; 8]).is_err());
        assert!(Decoder::new(&table, &[0; 8]).is_err());
    }

    #[test]
    fn redundant_escape_or_invalid_value() {
        let d = Distribution::new(2, 0, -12);
        assert!(d.join(ESCAPE, 28).is_err());
        assert!(d.join(31, 0).is_err());
        assert_eq!(d.join(ESCAPE, 33), Ok(33));
    }
}
