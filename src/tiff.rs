//! A narrow TIFF reader for identifying one contiguous, unmodified raster.
//! Unknown metadata is opaque and is copied verbatim. No external codec
//! needs to interpret geotags in order to recover the input file bytes.

use crate::{pack, Error, Layout, Model, Result, CHANNELS, MAX_BYTES};

const BAD: Error = Error("truncated or inconsistent TIFF structure");

fn bytes(src: &[u8], pos: usize, n: usize) -> Result<&[u8]> {
    src.get(pos..pos.checked_add(n).ok_or(BAD)?).ok_or(BAD)
}
fn short(slice: &[u8]) -> usize {
    u16::from_le_bytes([slice[0], slice[1]]) as usize
}
fn long(slice: &[u8]) -> usize {
    u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize
}

#[derive(Clone, Copy)]
struct Numbers<'a> {
    data: &'a [u8],
    offset: usize,
    size: usize,
    len: usize,
}

impl Numbers<'_> {
    fn get(self, i: usize) -> Result<usize> {
        if i >= self.len {
            return Err(BAD);
        }
        let src = &self.data[i * self.size..];
        Ok(if self.size == 2 {
            short(src)
        } else {
            long(src)
        })
    }
    fn all(self, value: usize) -> Result<bool> {
        if self.len != CHANNELS || self.size != 2 {
            return Ok(false);
        }
        for i in 0..self.len {
            if self.get(i)? != value {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct Directory<'a> {
    file: &'a [u8],
    entries: &'a [u8],
    start: usize,
    end: usize,
}

impl<'a> Directory<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        if data.len() > MAX_BYTES {
            return Err(Error("TIFF exceeds size limit"));
        }
        if !data.starts_with(b"II*\x00") {
            return Err(Error("expected a little-endian classic TIFF"));
        }
        let start = long(bytes(data, 4, 4)?);
        if start < 8 {
            return Err(BAD);
        }
        let n = short(bytes(data, start, 2)?);
        let entries = bytes(data, start + 2, n * 12)?;
        let next = start + 2 + n * 12;
        if long(bytes(data, next, 4)?) != 0 {
            return Err(Error("multiple TIFF images are not supported"));
        }
        Ok(Self {
            file: data,
            entries,
            start,
            end: next + 4,
        })
    }

    fn field(&self, tag: usize) -> Result<Option<Numbers<'a>>> {
        let mut found = None;
        for (i, entry) in self.entries.chunks_exact(12).enumerate() {
            if short(entry) != tag {
                continue;
            }
            if found.is_some() {
                return Err(Error("duplicate TIFF tag"));
            }
            let size: usize = match short(&entry[2..]) {
                3 => 2,
                4 => 4,
                _ => return Err(Error("expected SHORT or LONG TIFF value")),
            };
            let len = long(&entry[4..]);
            let n = len.checked_mul(size).ok_or(BAD)?;
            if len == 0 {
                return Err(BAD);
            }
            let offset = if n <= 4 {
                self.start + 2 + i * 12 + 8
            } else {
                long(&entry[8..])
            };
            if offset < 8 {
                return Err(BAD);
            }
            found = Some(Numbers {
                data: bytes(self.file, offset, n)?,
                offset,
                size,
                len,
            });
        }
        Ok(found)
    }

    fn required(&self, tag: usize) -> Result<Numbers<'a>> {
        self.field(tag)?.ok_or(Error("missing required TIFF field"))
    }

    fn scalar(&self, tag: usize, default: Option<usize>) -> Result<usize> {
        match self.field(tag)? {
            Some(a) if a.len == 1 => a.get(0),
            Some(_) => Err(Error("expected scalar TIFF field")),
            None => default.ok_or(Error("missing TIFF dimension or channel count")),
        }
    }
}

impl Layout {
    /// Inspect an uncompressed little-endian classic TIFF with one image.
    /// Require 13 interleaved uint16 channels and adjacent strips. TIFF tiles,
    /// compression, prediction, rotated orientations and multiple pages are
    /// outside this profile. Geolocation fields are optional and opaque.
    pub fn from_tiff(data: &[u8]) -> Result<Self> {
        let dir = Directory::new(data)?;
        let width = dir.scalar(256, None)?;
        let height = dir.scalar(257, None)?;
        let mut layout = Self {
            width,
            height,
            prefix: 0,
            suffix: 0,
        };
        let raster = layout.decoded_len()?;
        if dir.scalar(277, None)? != CHANNELS || !dir.required(258)?.all(16)? {
            return Err(Error("TIFF must contain 13 channels of 16 bits each"));
        }
        if let Some(format) = dir.field(339)? {
            if !format.all(1)? {
                return Err(Error("TIFF must contain unsigned integer samples"));
            }
        }
        for tag in [259, 274, 284, 317] {
            if dir.scalar(tag, Some(1))? != 1 {
                return Err(Error(
                    "unsupported compression, orientation, planar layout or predictor",
                ));
            }
        }
        for tag in [322, 323, 324, 325, 330] {
            if dir.field(tag)?.is_some() {
                return Err(Error("tiled or nested TIFF is not supported"));
            }
        }
        let lines = dir.scalar(278, Some(height))?.min(height);
        if lines == 0 {
            return Err(Error("invalid rows per strip"));
        }
        let n = height.div_ceil(lines);
        let offsets = dir.required(273)?;
        let sizes = dir.required(279)?;
        if offsets.len != n || sizes.len != n {
            return Err(Error("inconsistent number of strips"));
        }
        let start = offsets.get(0)?;
        if start < 8 || start > data.len() || raster > data.len() - start {
            return Err(BAD);
        }
        let end = start + raster;
        let overlaps = |a: usize, b: usize| a < end && b > start;
        if overlaps(dir.start, dir.end) {
            return Err(Error("directory overlaps TIFF image"));
        }
        for tag in [258, 273, 279, 339] {
            if let Some(f) = dir.field(tag)? {
                if overlaps(f.offset, f.offset + f.data.len()) {
                    return Err(Error("TIFF field overlaps sample data"));
                }
            }
        }
        let pitch = width * CHANNELS * 2;
        for i in 0..n {
            let y = i * lines;
            if offsets.get(i)? != start + y * pitch
                || sizes.get(i)? != (height - y).min(lines) * pitch
            {
                return Err(Error("expected adjacent full-width TIFF strips"));
            }
        }
        layout.prefix = start;
        layout.suffix = data.len() - end;
        Ok(layout)
    }
}

/// Preserve a supported GeoTIFF or TIFF byte for byte.
pub fn pack_tiff(data: &[u8], model: &Model) -> Result<Vec<u8>> {
    pack(data, Layout::from_tiff(data)?, model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::test_model_bytes, Archive};

    const STRIPS: u32 = 200;
    const COUNTS: u32 = 212;
    const START: u32 = 224;
    const STEP: u32 = 26 * 3;
    const FIELDS: [(u16, u16, u32, u32); 11] = [
        (256, 3, 1, 3),
        (257, 4, 1, 5),
        (258, 3, 13, 148),
        (259, 3, 1, 1),
        (273, 4, 3, STRIPS),
        (274, 3, 1, 1),
        (277, 3, 1, 13),
        (278, 4, 1, 2),
        (279, 4, 3, COUNTS),
        (284, 3, 1, 1),
        (339, 3, 13, 174),
    ];

    fn set(data: &mut [u8], offset: usize, v: u32) {
        data[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn example() -> Vec<u8> {
        let mut a = vec![0; START as usize];
        a[..4].copy_from_slice(b"II*\x00");
        set(&mut a, 4, 8);
        a[8] = FIELDS.len() as u8;
        for (i, (tag, ty, n, v)) in FIELDS.iter().copied().enumerate() {
            let p = 10 + i * 12;
            a[p..p + 2].copy_from_slice(&tag.to_le_bytes());
            a[p + 2..p + 4].copy_from_slice(&ty.to_le_bytes());
            set(&mut a, p + 4, n);
            set(&mut a, p + 8, v);
        }
        for i in 0..13 {
            a[148 + i * 2] = 16;
            a[174 + i * 2] = 1;
        }
        for j in 0..3 {
            set(&mut a, STRIPS as usize + 4 * j, START + 2 * STEP * j as u32);
            set(
                &mut a,
                COUNTS as usize + 4 * j,
                if j == 2 { STEP } else { STEP * 2 },
            );
        }
        a.extend((0..(STEP * 5)).map(|i| i as u8));
        a.extend_from_slice(b"suffix");
        a
    }

    #[test]
    fn multi_strip_file_with_short_last_strip() {
        let file = example();
        let layout = Layout {
            width: 3,
            height: 5,
            prefix: 224,
            suffix: 6,
        };
        assert_eq!(Layout::from_tiff(&file).unwrap(), layout);
        let model = Model::parse(&test_model_bytes()).unwrap();
        let coded = pack_tiff(&file, &model).unwrap();
        let view = Archive::open(&coded).unwrap();
        assert_eq!(view.layout(), layout);
        assert_eq!(view.prefix(), &file[..224]);
        assert_eq!(view.suffix(), b"suffix");
        assert_eq!(view.unpack(&model).unwrap(), file);
    }

    #[test]
    fn rejects_ambiguous_or_truncated_images() {
        let file = example();
        for n in 0..file.len() - 6 {
            assert!(Layout::from_tiff(&file[..n]).is_err());
        }
        for (tag, bad) in [
            (256, 0),
            (257, u32::MAX),
            (258, 220),
            (259, 5),
            (273, 8),
            (274, 5),
            (277, 12),
            (278, 0),
            (279, 214),
            (284, 2),
            (339, 144),
        ] {
            let mut a = file.clone();
            let i = FIELDS.iter().position(|entry| entry.0 == tag).unwrap();
            set(&mut a, 10 + 12 * i + 8, bad);
            assert!(Layout::from_tiff(&a).is_err(), "{tag}");
        }
        for (i, bad) in [
            (0, 0),
            (4, u32::MAX),
            (8, u32::MAX),
            (12, 1),
            (14, u32::MAX),
            (142, 22),
            (200, 16),
            (204, 390),
            (212, 12),
            (220, STEP - 1),
        ] {
            let mut a = file.clone();
            set(&mut a, i, bad);
            assert!(Layout::from_tiff(&a).is_err(), "{i}");
        }
    }
}
