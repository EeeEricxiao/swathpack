//! A small synchronous ABI used inside one dedicated browser Worker.
//! Buffers belong to Rust. JavaScript fills only the scratch slice returned
//! by sw_input and copies outputs before calling the next mutating function.

#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use swathpack::research::{crc, trace};
use swathpack::{eurosat, pack, Archive, Layout, Model, CHANNELS, TILE};

const PLAIN_LIMIT: usize = 8 << 20;
const INPUT_LIMIT: usize = PLAIN_LIMIT + (128 << 10);
const MAX_AXIS: usize = 4096;
const TRACE_STRIDE: usize = 12;

const LENGTH: u32 = 1;
const TIFF: u32 = 2;
const CONTAINER: u32 = 3;
const BAD_DATA: u32 = 4;
const MISMATCH: u32 = 5;
const NO_TILE: u32 = 6;
const DIMS: u32 = 7;
const RAW: u32 = 8;
const WRONG_MODEL: u32 = 9;

struct Run {
    header: Layout,
    packed: Vec<u8>,
    plain: Vec<u8>,
    checksum: u32,
    // 1 is the supported TIFF subset, 2 interleaved raw, 3 opaque envelope.
    file_type: usize,
    compared: bool,
}

fn check(layout: Layout) -> Result<(), u32> {
    if layout.width > MAX_AXIS || layout.height > MAX_AXIS {
        return Err(DIMS);
    }
    if layout.decoded_len().map_err(|_| DIMS)? > PLAIN_LIMIT {
        return Err(LENGTH);
    }
    Ok(())
}

fn process(model: &Model, input: &[u8], w: usize, h: usize) -> Result<Run, u32> {
    if input.is_empty() || input.len() > INPUT_LIMIT {
        return Err(LENGTH);
    }
    let raw = w != 0 || h != 0;
    let archive_input = !raw && input.starts_with(b"SWP1");
    let packed = if archive_input {
        input.to_vec()
    } else {
        if input.len() > PLAIN_LIMIT {
            return Err(LENGTH);
        }
        let layout = if raw {
            let spec = Layout {
                width: w,
                height: h,
                prefix: 0,
                suffix: 0,
            };
            check(spec)?;
            if spec.decoded_len().map_err(|_| RAW)? != input.len() {
                return Err(RAW);
            }
            spec
        } else {
            Layout::from_tiff(input).map_err(|_| TIFF)?
        };
        check(layout)?;
        pack(input, layout, model).map_err(|_| BAD_DATA)?
    };
    let archive = Archive::with_limit(&packed, PLAIN_LIMIT).map_err(|_| CONTAINER)?;
    let header = archive.layout();
    check(header)?;
    if archive.model_id() != model.id() {
        return Err(WRONG_MODEL);
    }
    let plain = archive.unpack(model).map_err(|_| BAD_DATA)?;
    if !archive_input && plain != input {
        return Err(MISMATCH);
    }
    let file_type = if header.prefix == 0 && header.suffix == 0 {
        2
    } else if Layout::from_tiff(&plain).ok() == Some(header) {
        1
    } else {
        3
    };
    let checksum = crc(&plain);
    Ok(Run {
        header,
        packed,
        plain,
        file_type,
        compared: !archive_input,
        checksum,
    })
}

impl Run {
    fn inspect(&self, model: &Model, col: usize, row: usize) -> Result<Vec<u8>, u32> {
        let l = self.header;
        if col >= l.columns() || row >= l.rows() {
            return Err(NO_TILE);
        }
        let (x, y) = (col * TILE, row * TILE);
        let w = (l.width - x).min(TILE);
        let h = (l.height - y).min(TILE);
        let mut words = Vec::with_capacity(w * h * CHANNELS);
        for line in y..y + h {
            let at = l.prefix + (line * l.width + x) * CHANNELS * 2;
            let src = &self.plain[at..at + w * CHANNELS * 2];
            words.extend(
                src.chunks_exact(2)
                    .map(|v| u16::from_le_bytes([v[0], v[1]])),
            );
        }
        let entries = trace(&words, w, h, model).map_err(|_| NO_TILE)?;
        let mut out = Vec::with_capacity(entries.len() * TRACE_STRIDE);
        for code in entries {
            out.extend(code.mean8.to_le_bytes());
            out.extend([code.level as u8, code.group]);
            out.extend(code.frequency.to_le_bytes());
            out.extend([code.literal_bits, 0]);
            out.extend(code.rank.to_le_bytes());
        }
        Ok(out)
    }
}

struct Lab {
    weights: Model,
    input: Vec<u8>,
    result: Option<Run>,
    codes: Vec<u8>,
}
thread_local! {
    static LAB:RefCell<Lab>=RefCell::new(Lab{
        weights:eurosat(),
        input:Vec::new(),
        result:None,
        codes:Vec::new(),
    });
}

/// Allocate writable input and invalidate all previous handles.
#[unsafe(no_mangle)]
pub extern "C" fn sw_input(size: usize) -> *mut u8 {
    LAB.with_borrow_mut(|lab| {
        lab.result = None;
        lab.codes.clear();
        lab.input.clear();
        if size == 0 || size > INPUT_LIMIT || lab.input.try_reserve_exact(size).is_err() {
            return std::ptr::null_mut();
        }
        lab.input.resize(size, 0);
        lab.input.as_mut_ptr()
    })
}

/// Nonzero dimensions request raw input. Return zero on success.
#[unsafe(no_mangle)]
pub extern "C" fn sw_process(width: usize, height: usize) -> u32 {
    LAB.with_borrow_mut(|lab| {
        lab.result = None;
        lab.codes.clear();
        let bytes = std::mem::take(&mut lab.input);
        match process(&lab.weights, &bytes, width, height) {
            Ok(run) => {
                lab.result = Some(run);
                0
            }
            Err(code) => code,
        }
    })
}

/// Produce one trace for the indicated zero-based tile.
#[unsafe(no_mangle)]
pub extern "C" fn sw_trace(col: usize, row: usize) -> u32 {
    LAB.with_borrow_mut(|lab| {
        lab.codes.clear();
        let Some(run) = &lab.result else {
            return NO_TILE;
        };
        match run.inspect(&lab.weights, col, row) {
            Ok(v) => {
                lab.codes = v;
                0
            }
            Err(code) => code,
        }
    })
}

/// Read-only view into Wasm memory. Copy it before running more operations.
#[unsafe(no_mangle)]
pub extern "C" fn sw_data(which: usize) -> *const u8 {
    LAB.with_borrow(|lab| {
        let Some(run) = &lab.result else {
            return std::ptr::null();
        };
        match which {
            0 => run.packed.as_ptr(),
            1 => run.plain.as_ptr(),
            2 if !lab.codes.is_empty() => lab.codes.as_ptr(),
            _ => std::ptr::null(),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sw_meta(which: usize) -> usize {
    LAB.with_borrow(|lab| {
        let Some(run) = &lab.result else {
            return 0;
        };
        match which {
            0 => run.packed.len(),
            1 => run.plain.len(),
            2 => lab.codes.len(),
            3 => run.header.width,
            4 => run.header.height,
            5 => run.header.prefix,
            6 => run.header.suffix,
            7 => run.file_type,
            8 => usize::from(run.compared),
            9 => run.checksum as usize,
            10 => lab.weights.id() as usize,
            _ => 0,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_and_fixtures() {
        let model = eurosat();
        assert!(matches!(process(&model, &[], 0, 0), Err(LENGTH)));
        assert!(matches!(process(&model, &[1], 1, 1), Err(RAW)));
        assert!(matches!(process(&model, &[1], 0, 0), Err(TIFF)));
        assert!(matches!(process(&model, b"SWP1", 0, 0), Err(CONTAINER)));
        assert!(matches!(process(&model, &[1], usize::MAX, 1), Err(DIMS)));
        assert!(matches!(process(&model, &[1], 1024, 1024), Err(LENGTH)));
        let known = include_bytes!("../../../tests/vectors/corners.swp");
        let file = process(&model, known, 0, 0).unwrap();
        assert!(!file.compared);
        assert_eq!(file.file_type, 2);
        assert_eq!(file.inspect(&model, 1, 1).unwrap().len(), 3 * 9 * 13 * 12);
        assert!(file.inspect(&model, 2, 0).is_err());
        let back = process(&model, &file.plain, 67, 73).unwrap();
        assert_eq!(back.packed, known);
        assert!(back.compared);
        let mut corrupted = known.to_vec();
        *corrupted.last_mut().unwrap() ^= 5;
        assert!(matches!(process(&model, &corrupted, 0, 0), Err(BAD_DATA)));
    }

    #[test]
    fn starts_empty_and_clears_on_error() {
        assert!(sw_input(INPUT_LIMIT + 1).is_null());
        assert_eq!(sw_process(0, 0), LENGTH);
        assert!(sw_data(2).is_null());
        assert_eq!(sw_trace(0, 0), NO_TILE);
        assert!(!sw_input(5 * 7 * 26).is_null());
        assert_eq!(sw_process(5, 7), 0);
        assert_eq!(sw_meta(1), 5 * 7 * 26);
        assert_eq!(sw_meta(8), 1);
        assert_eq!(sw_trace(0, 0), 0);
        assert_eq!(sw_meta(2), 5 * 7 * 13 * 12);
        assert_eq!(sw_trace(100, 0), NO_TILE);
        assert!(sw_data(2).is_null());
        assert_eq!(sw_meta(2), 0);
        assert!(sw_input(0).is_null());
        assert_eq!(sw_meta(1), 0);
        assert!(sw_data(1).is_null());
    }
}
