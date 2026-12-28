//! A small synchronous ABI used inside one dedicated browser Worker.
//! Buffers belong to Rust. JavaScript fills only the scratch slice returned
//! by sw_input and copies outputs before calling the next mutating function.

#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use swathgrid::{Archive, Codec, Layout, Profile, Window, CHANNELS, TILE};
use swathpack::research::crc;

const PLAIN_LIMIT: usize = 8 << 20;
const INPUT_LIMIT: usize = PLAIN_LIMIT + (128 << 10);
const MAX_AXIS: usize = 4096;
const EURO_STRIDE: usize = 12;
const GRID_STRIDE: usize = 18;

const LENGTH: u32 = 1;
const TIFF: u32 = 2;
const CONTAINER: u32 = 3;
const BAD_DATA: u32 = 4;
const MISMATCH: u32 = 5;
const NO_TILE: u32 = 6;
const DIMS: u32 = 7;
const RAW: u32 = 8;
const WRONG_MODEL: u32 = 9;
const BAD_RECT: u32 = 11;

struct Run {
    header: Layout,
    packed: Vec<u8>,
    plain: Vec<u8>,
    checksum: u32,
    // 1 is the supported TIFF subset, 2 interleaved raw, 3 opaque envelope.
    file_type: usize,
    compared: bool,
    model: u32,
    profile: Profile,
    sizes: [usize; 2],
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

fn process(codec: &Codec, input: &[u8], w: usize, h: usize, requested: usize) -> Result<Run, u32> {
    if input.is_empty() || input.len() > INPUT_LIMIT {
        return Err(LENGTH);
    }
    let raw = w != 0 || h != 0;
    let archive_input = !raw && input.starts_with(b"SWP1");
    let choice = match requested {
        0 => Profile::Auto,
        1 => Profile::EuroSat,
        2 => Profile::Grid,
        _ => return Err(WRONG_MODEL),
    };
    let mut sizes = [0, 0];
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
        let file = codec.encode(input, layout, choice).map_err(|_| BAD_DATA)?;
        sizes = [
            file.eurosat_bytes.unwrap_or_default(),
            file.grid_bytes.unwrap_or_default(),
        ];
        file.bytes
    };
    let archive = Archive::with_limit(&packed, PLAIN_LIMIT).map_err(|_| CONTAINER)?;
    let header = archive.layout();
    check(header)?;
    let model = archive.model_id();
    let profile = codec.identify(model).map_err(|_| WRONG_MODEL)?;
    let plain = codec
        .decode(&packed, None, PLAIN_LIMIT)
        .map_err(|_| BAD_DATA)?;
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
        model,
        profile,
        sizes,
        checksum,
    })
}

impl Run {
    fn crop(&self, codec: &Codec, area: Window) -> Result<Vec<u8>, u32> {
        let layout = self.header;
        if area.width == 0
            || area.height == 0
            || area.x >= layout.width
            || area.y >= layout.height
            || area.width > layout.width - area.x
            || area.height > layout.height - area.y
        {
            return Err(BAD_RECT);
        }
        let bytes = codec
            .decode(&self.packed, Some(area), PLAIN_LIMIT)
            .map_err(|_| BAD_DATA)?;
        let stride = area.width * CHANNELS * 2;
        if bytes.len() != stride * area.height {
            return Err(MISMATCH);
        }
        for (row, data) in bytes.chunks_exact(stride).enumerate() {
            let p = layout.prefix + ((area.y + row) * layout.width + area.x) * CHANNELS * 2;
            if data != &self.plain[p..p + stride] {
                return Err(MISMATCH);
            }
        }
        Ok(bytes)
    }

    fn inspect(&self, codec: &Codec, col: usize, row: usize) -> Result<Vec<u8>, u32> {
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
        if self.profile == Profile::Grid {
            let model = codec.grid().ok_or(WRONG_MODEL)?;
            let (_, entries) =
                swathgrid::research::trace(&words, w, h, model).map_err(|_| NO_TILE)?;
            let mut out = Vec::with_capacity(entries.len() * GRID_STRIDE);
            for code in entries {
                out.extend(code.mean8.to_le_bytes());
                out.extend([code.level as u8, code.group]);
                out.extend(code.frequency.to_le_bytes());
                out.extend([code.literal_bits, code.shift]);
                out.extend(code.rank.to_le_bytes());
                out.extend(code.med.to_le_bytes());
                out.extend(code.raw.to_le_bytes());
                out.extend(code.plane.to_le_bytes());
            }
            return Ok(out);
        }
        let model = codec.eurosat().ok_or(WRONG_MODEL)?;
        let entries = swathpack::research::trace(&words, w, h, model).map_err(|_| NO_TILE)?;
        let mut out = Vec::with_capacity(entries.len() * EURO_STRIDE);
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
    weights: Codec,
    input: Vec<u8>,
    result: Option<Run>,
    codes: Vec<u8>,
    crop: Vec<u8>,
}
thread_local! {
    static LAB:RefCell<Lab>=RefCell::new(Lab{
        weights:Codec::default(),
        input:Vec::new(),
        result:None,
        codes:Vec::new(),
        crop:Vec::new(),
    });
}

/// Allocate writable input and invalidate all previous handles.
#[unsafe(no_mangle)]
pub extern "C" fn sw_input(size: usize) -> *mut u8 {
    LAB.with_borrow_mut(|lab| {
        lab.result = None;
        lab.codes.clear();
        lab.crop.clear();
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
    sw_process_profile(width, height, 1)
}

/// Profile 0 tries both, 1 forces interpolation and 2 forces grid coding.
/// Archive inputs use their own declared model in each case.
#[unsafe(no_mangle)]
pub extern "C" fn sw_process_profile(width: usize, height: usize, profile: usize) -> u32 {
    LAB.with_borrow_mut(|lab| {
        lab.result = None;
        lab.codes.clear();
        lab.crop.clear();
        let bytes = std::mem::take(&mut lab.input);
        match process(&lab.weights, &bytes, width, height, profile) {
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

/// Decode only the requested tiles from the packed file. The full input is
/// present in this demo so the returned slice can be independently checked.
#[unsafe(no_mangle)]
pub extern "C" fn sw_window(x: usize, y: usize, width: usize, height: usize) -> u32 {
    LAB.with_borrow_mut(|lab| {
        lab.crop.clear();
        let Some(run) = &lab.result else {
            return BAD_RECT;
        };
        match run.crop(
            &lab.weights,
            Window {
                x,
                y,
                width,
                height,
            },
        ) {
            Ok(v) => {
                lab.crop = v;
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
            3 if !lab.crop.is_empty() => lab.crop.as_ptr(),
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
            10 => run.model as usize,
            11 => {
                if run.profile == Profile::Grid {
                    2
                } else {
                    1
                }
            }
            12 => run.sizes[0],
            13 => run.sizes[1],
            14 => lab.crop.len(),
            _ => 0,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_and_fixtures() {
        let model = Codec::default();
        assert!(matches!(process(&model, &[], 0, 0, 1), Err(LENGTH)));
        assert!(matches!(process(&model, &[1], 1, 1, 1), Err(RAW)));
        assert!(matches!(process(&model, &[1], 0, 0, 1), Err(TIFF)));
        assert!(matches!(process(&model, b"SWP1", 0, 0, 1), Err(CONTAINER)));
        assert!(matches!(process(&model, &[1], usize::MAX, 1, 1), Err(DIMS)));
        assert!(matches!(process(&model, &[1], 1024, 1024, 1), Err(LENGTH)));
        let known = include_bytes!("../../../tests/vectors/corners.swp");
        let file = process(&model, known, 0, 0, 1).unwrap();
        assert!(!file.compared);
        assert_eq!(file.file_type, 2);
        assert_eq!(file.inspect(&model, 1, 1).unwrap().len(), 3 * 9 * 13 * 12);
        assert!(file.inspect(&model, 2, 0).is_err());
        let back = process(&model, &file.plain, 67, 73, 1).unwrap();
        assert_eq!(back.packed, known);
        assert!(back.compared);
        let mut corrupted = known.to_vec();
        *corrupted.last_mut().unwrap() ^= 5;
        assert!(matches!(
            process(&model, &corrupted, 0, 0, 1),
            Err(BAD_DATA)
        ));
    }

    #[test]
    fn profiles_and_shifted_integer_predictions() {
        let codec = Codec::default();
        let values: Vec<u8> = (0..64 * 64 * 13)
            .flat_map(|i| ((4 * (i % 13 + 23)) as u16).to_le_bytes())
            .collect();
        let original = process(&codec, &values, 64, 64, 1).unwrap();
        let grid = process(&codec, &values, 64, 64, 2).unwrap();
        let best = process(&codec, &values, 64, 64, 0).unwrap();
        assert_eq!(grid.plain, values);
        assert_eq!(best.sizes, [original.packed.len(), grid.packed.len()]);
        assert_eq!(best.packed.len(), *best.sizes.iter().min().unwrap());
        let trace = grid.inspect(&codec, 0, 0).unwrap();
        assert_eq!(trace.len(), 64 * 64 * 13 * GRID_STRIDE);
        for event in trace.chunks_exact(GRID_STRIDE).take(13) {
            assert_eq!(event[9], 2);
        }
        assert!(trace[13 * GRID_STRIDE..].iter().all(|&b| b == 0));
        let back = process(&codec, &grid.packed, 0, 0, 1).unwrap();
        assert_eq!(back.profile, Profile::Grid);
        assert_eq!(back.plain, values);
        assert_eq!(process(&codec, &values, 64, 64, 3).err(), Some(WRONG_MODEL));
    }

    #[test]
    fn windows_cross_tile_boundaries_and_invalidate_old_output() {
        let model = Codec::default();
        let src = include_bytes!("../../../tests/vectors/corners.swp");
        let raw = process(&model, src, 0, 0, 0).unwrap().plain;
        let win = Window {
            x: 61,
            y: 60,
            width: 6,
            height: 13,
        };
        let expected: Vec<u8> = raw
            .chunks_exact(67 * 26)
            .skip(60)
            .flat_map(|row| row[61 * 26..].iter().copied())
            .collect();
        for profile in [1, 2] {
            let mut run = process(&model, &raw, 67, 73, profile).unwrap();
            assert_eq!(run.crop(&model, win).unwrap(), expected);
            assert_eq!(
                run.crop(
                    &model,
                    Window {
                        width: usize::MAX,
                        ..win
                    }
                ),
                Err(BAD_RECT)
            );
            run.plain[60 * 67 * 26 + 61 * 26] ^= 1;
            assert_eq!(run.crop(&model, win), Err(MISMATCH));
        }
        assert_eq!(sw_window(0, 0, 1, 1), BAD_RECT);
        assert!(!sw_input(13 * 26).is_null());
        assert_eq!(sw_process_profile(13, 1, 2), 0);
        assert_eq!(sw_window(2, 0, 11, 1), 0);
        assert!(!sw_data(3).is_null());
        assert_eq!(sw_meta(14), 11 * 26);
        assert_eq!(sw_window(0, 0, 0, 1), BAD_RECT);
        assert!(sw_data(3).is_null());
        assert_eq!(sw_meta(14), 0);
        assert_eq!(sw_window(0, 0, 1, 1), 0);
        assert!(sw_input(0).is_null());
        assert_eq!(sw_meta(14), 0);
        assert!(sw_data(3).is_null());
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
