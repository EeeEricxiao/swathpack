//! Independently decodable tiles with a checked, constant-time directory.
//!
//! A complete read recovers the unmodified byte envelope as well as the
//! interleaved image. A window read verifies only the intersected tiles.

use crate::{checksum::crc32, tile, Error, Model, Result, CHANNELS, TILE};

const MAGIC: &[u8; 8] = b"SWP1\r\n\x1a\n";
const FIXED: usize = 28;
const ENTRY: usize = 12;
const STRIDE: usize = CHANNELS * 2;
/// Encoders and decoders support at most 512 MiB per uncompressed file.
pub const MAX_BYTES: usize = 512 << 20;

fn get(buf: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])
}

fn put(buf: &mut [u8], i: usize, value: u32) {
    buf[i..i + 4].copy_from_slice(&value.to_le_bytes());
}

fn allocate(size: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| Error("cannot allocate raster buffer"))?;
    data.resize(size, 0);
    Ok(data)
}

/// Dimensions of the coded image and the bytes kept verbatim around its raster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub width: usize,
    pub height: usize,
    pub prefix: usize,
    pub suffix: usize,
}

/// Rectangle in image coordinates. Origin is the top left pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Layout {
    /// Compute the complete decoded size before any large allocation.
    pub fn decoded_len(self) -> Result<usize> {
        if self.width == 0 || self.height == 0 {
            return Err(Error("empty image"));
        }
        self.width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(STRIDE))
            .and_then(|n| n.checked_add(self.prefix))
            .and_then(|n| n.checked_add(self.suffix))
            .filter(|&n| n <= MAX_BYTES)
            .ok_or(Error("decoded file exceeds size limit"))
    }

    pub fn columns(self) -> usize {
        self.width.div_ceil(TILE)
    }
    pub fn rows(self) -> usize {
        self.height.div_ceil(TILE)
    }

    fn count(self) -> usize {
        self.columns() * self.rows()
    }

    fn footprint(self, i: usize) -> Window {
        let x = i % self.columns() * TILE;
        let y = i / self.columns() * TILE;
        Window {
            x,
            y,
            width: TILE.min(self.width - x),
            height: TILE.min(self.height - y),
        }
    }
}

fn gather(src: &[u8], pitch: usize, window: Window) -> Vec<u8> {
    let mut out = Vec::with_capacity(window.width * window.height * STRIDE);
    for y in window.y..window.y + window.height {
        let begin = (pitch * y + window.x) * STRIDE;
        out.extend_from_slice(&src[begin..begin + window.width * STRIDE]);
    }
    out
}

fn scatter(from: Window, tile: &[u8], to: Window, sink: &mut [u8]) {
    let x = from.x.max(to.x);
    let end_x = (from.x + from.width).min(to.x + to.width);
    let end_y = (from.y + from.height).min(to.y + to.height);
    let len = (end_x - x) * STRIDE;
    for y in from.y.max(to.y)..end_y {
        let src = ((y - from.y) * from.width + (x - from.x)) * STRIDE;
        let dst = ((y - to.y) * to.width + (x - to.x)) * STRIDE;
        sink[dst..dst + len].copy_from_slice(&tile[src..src + len]);
    }
}

/// Pack one little-endian, pixel-interleaved 13-band raster without metadata.
pub fn pack_raw(data: &[u8], width: usize, height: usize, model: &Model) -> Result<Vec<u8>> {
    pack(
        data,
        Layout {
            width,
            height,
            prefix: 0,
            suffix: 0,
        },
        model,
    )
}

/// Preserve the complete input file, including `prefix` and `suffix` bytes
/// around a 13-channel little-endian pixel-interleaved uint16 rectangle.
pub fn pack(data: &[u8], layout: Layout, model: &Model) -> Result<Vec<u8>> {
    if layout.decoded_len()? != data.len() {
        return Err(Error("wrong source byte count"));
    }
    let start = FIXED + ENTRY * layout.count();
    let check = start + layout.prefix + layout.suffix;
    let base = check + 4;
    let mut output = allocate(base)?;
    output[..8].copy_from_slice(MAGIC);
    put(&mut output, 8, model.id());
    for (j, v) in [layout.width, layout.height, layout.prefix, layout.suffix]
        .into_iter()
        .enumerate()
    {
        put(&mut output, 12 + 4 * j, v as u32);
    }
    output[start..start + layout.prefix].copy_from_slice(&data[..layout.prefix]);
    output[start + layout.prefix..check].copy_from_slice(&data[data.len() - layout.suffix..]);
    let pixels = &data[layout.prefix..data.len() - layout.suffix];
    for i in 0..layout.count() {
        let window = layout.footprint(i);
        let raw = gather(pixels, layout.width, window);
        let words: Vec<u16> = raw
            .chunks_exact(2)
            .map(|w| u16::from_le_bytes([w[0], w[1]]))
            .collect();
        let coded = tile::encode(&words, window.width, window.height, model)?;
        output
            .try_reserve(coded.len())
            .map_err(|_| Error("cannot allocate packed file"))?;
        output.extend_from_slice(&coded);
        let offset = FIXED + i * ENTRY;
        let end = output.len() - base;
        put(&mut output, offset, end as u32);
        put(&mut output, offset + 4, crc32(&coded));
        put(&mut output, offset + 8, crc32(&raw));
    }
    let crc = crc32(&output[..check]);
    put(&mut output, check, crc);
    Ok(output)
}

/// Zero-copy view of a validated file directory. Constructing this view does
/// not read tile payloads. A payload CRC and a reconstruction CRC are checked
/// when the corresponding tile is decoded.
#[derive(Debug)]
pub struct Archive<'a> {
    layout: Layout,
    model_id: u32,
    directory: &'a [u8],
    prefix: &'a [u8],
    suffix: &'a [u8],
    tiles: &'a [u8],
}

impl<'a> Archive<'a> {
    pub fn open(data: &'a [u8]) -> Result<Self> {
        Self::with_limit(data, MAX_BYTES)
    }

    /// Bound the uncompressed byte size even when only requesting a window.
    pub fn with_limit(data: &'a [u8], max_decoded: usize) -> Result<Self> {
        if data.len() < FIXED || !data.starts_with(MAGIC) {
            return Err(Error("wrong container signature"));
        }
        let layout = Layout {
            width: get(data, 12) as usize,
            height: get(data, 16) as usize,
            prefix: get(data, 20) as usize,
            suffix: get(data, 24) as usize,
        };
        if layout.decoded_len()? > max_decoded {
            return Err(Error("decoded byte budget exceeded"));
        }
        // count <= width*height <= MAX_BYTES/26, so even a 32-bit host
        // can compute the maximum directory and payload offsets below.
        let entries = FIXED + layout.count() * ENTRY;
        let split = entries + layout.prefix;
        let check = split + layout.suffix;
        if data.len() < check + 4 {
            return Err(Error("truncated directory or image envelope"));
        }
        if get(data, check) != crc32(&data[..check]) {
            return Err(Error("directory checksum mismatch"));
        }
        let directory = &data[FIXED..entries];
        let tiles = &data[check + 4..];
        let mut last = 0usize;
        for i in 0..layout.count() {
            let end = get(directory, ENTRY * i) as usize;
            let size = end
                .checked_sub(last)
                .ok_or(Error("directory offsets are not monotone"))?;
            let area = layout.footprint(i);
            if !(5..=1 + area.width * area.height * STRIDE).contains(&size) || end > tiles.len() {
                return Err(Error("invalid tile extent"));
            }
            last = end;
        }
        if last != tiles.len() {
            return Err(Error("unexpected bytes after the last tile"));
        }
        Ok(Self {
            layout,
            model_id: get(data, 8),
            directory,
            prefix: &data[entries..split],
            suffix: &data[split..check],
            tiles,
        })
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn model_id(&self) -> u32 {
        self.model_id
    }
    /// Original bytes before the sample array.
    pub fn prefix(&self) -> &'a [u8] {
        self.prefix
    }
    /// Original bytes following the sample array.
    pub fn suffix(&self) -> &'a [u8] {
        self.suffix
    }

    fn payload(&self, i: usize) -> &'a [u8] {
        let offset = ENTRY * i;
        let start = if i == 0 {
            0
        } else {
            get(self.directory, offset - ENTRY) as usize
        };
        let end = get(self.directory, offset) as usize;
        &self.tiles[start..end]
    }

    /// Size of one tile payload in bytes, excluding the shared directory.
    pub fn tile_size(&self, column: usize, row: usize) -> Result<usize> {
        if column >= self.layout.columns() || row >= self.layout.rows() {
            return Err(Error("tile index out of bounds"));
        }
        Ok(self.payload(row * self.layout.columns() + column).len())
    }

    fn recover(&self, i: usize, model: &Model) -> Result<Vec<u8>> {
        let data = self.payload(i);
        if crc32(data) != get(self.directory, ENTRY * i + 4) {
            return Err(Error("tile checksum mismatch"));
        }
        let site = self.layout.footprint(i);
        let words = tile::decode(data, site.width, site.height, model)?;
        let mut raw = Vec::with_capacity(words.len() * 2);
        for word in words {
            raw.extend_from_slice(&word.to_le_bytes());
        }
        if crc32(&raw) != get(self.directory, ENTRY * i + 8) {
            return Err(Error("reconstructed samples do not match checksum"));
        }
        Ok(raw)
    }

    fn render(&self, model: &Model, area: Window, dst: &mut [u8]) -> Result<()> {
        for row in area.y / TILE..(area.y + area.height).div_ceil(TILE) {
            for col in area.x / TILE..(area.x + area.width).div_ceil(TILE) {
                let i = row * self.layout.columns() + col;
                let decoded = self.recover(i, model)?;
                scatter(self.layout.footprint(i), &decoded, area, dst);
            }
        }
        Ok(())
    }

    fn check_id(&self, model: &Model) -> Result<()> {
        if model.id() != self.model_id {
            return Err(Error("different entropy model required"));
        }
        Ok(())
    }

    /// Interleaved raw bytes for an arbitrary nonempty rectangle. The
    /// rectangle may cross tile boundaries. Metadata is never prepended.
    pub fn window(&self, area: Window, model: &Model) -> Result<Vec<u8>> {
        self.check_id(model)?;
        if area.width == 0
            || area.height == 0
            || area.x >= self.layout.width
            || area.y >= self.layout.height
            || area.width > self.layout.width - area.x
            || area.height > self.layout.height - area.y
        {
            return Err(Error("window outside image"));
        }
        let mut out = allocate(area.width * area.height * STRIDE)?;
        self.render(model, area, &mut out)?;
        Ok(out)
    }

    /// Reconstruct and check every tile and restore the original envelope.
    pub fn unpack(&self, model: &Model) -> Result<Vec<u8>> {
        self.check_id(model)?;
        let mut out = allocate(self.layout.decoded_len()?)?;
        let end = out.len() - self.layout.suffix;
        out[..self.layout.prefix].copy_from_slice(self.prefix);
        out[end..].copy_from_slice(self.suffix);
        let full = Window {
            x: 0,
            y: 0,
            width: self.layout.width,
            height: self.layout.height,
        };
        self.render(model, full, &mut out[self.layout.prefix..end])?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::test_model_bytes;

    fn sample(width: usize, height: usize) -> (Layout, Vec<u8>) {
        let layout = Layout {
            width,
            height,
            prefix: 13,
            suffix: 25,
        };
        let mut original = vec![25; 13];
        for y in 0..height {
            for x in 0..width {
                for b in 0..CHANNELS {
                    let value = ((x / 3) * 7 + y * 11 + b * 101) as u16;
                    original.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        original.extend([23; 25]);
        (layout, original)
    }

    #[test]
    fn envelope_and_crossing_rectangles() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let (layout, raw) = sample(135, 97);
        let bytes = pack(&raw, layout, &model).unwrap();
        let archive = Archive::open(&bytes).unwrap();
        assert_eq!(archive.layout(), layout);
        assert_eq!(archive.model_id(), model.id());
        assert_eq!(archive.prefix(), [25; 13]);
        assert_eq!(archive.suffix(), [23; 25]);
        assert_eq!(archive.unpack(&model).unwrap(), raw);
        assert_eq!((layout.columns(), layout.rows()), (3, 2));
        let mut total = 0;
        for j in 0..layout.rows() {
            for i in 0..layout.columns() {
                total += archive.tile_size(i, j).unwrap();
            }
        }
        assert_eq!(total, archive.tiles.len());
        assert!(archive.tile_size(3, 0).is_err());
        for (x, y, width, height) in [
            (0, 0, 1, 1),
            (134, 96, 1, 1),
            (63, 63, 2, 2),
            (5, 6, 130, 85),
            (0, 0, 64, 64),
            (64, 0, 64, 97),
            (120, 55, 15, 42),
        ] {
            let rect = Window {
                x,
                y,
                width,
                height,
            };
            let result = archive.window(rect, &model).unwrap();
            let mut reference = vec![];
            for row in y..y + height {
                let start = layout.prefix + (row * layout.width + x) * STRIDE;
                reference.extend_from_slice(&raw[start..start + width * STRIDE]);
            }
            assert_eq!(result, reference);
        }
        for (x, y, width, height) in [
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (135, 0, 1, 1),
            (134, 96, 2, 1),
            (1, 1, usize::MAX, 1),
            (1, usize::MAX, 1, 1),
        ] {
            assert!(archive
                .window(
                    Window {
                        x,
                        y,
                        width,
                        height
                    },
                    &model
                )
                .is_err());
        }
        assert!(Archive::with_limit(&bytes, raw.len() - 1).is_err());
        assert!(Archive::with_limit(&bytes, raw.len()).is_ok());
    }

    #[test]
    fn corrupt_remote_tile_does_not_prevent_a_local_read() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let raw = vec![0; 65 * 65 * STRIDE];
        let mut bytes = pack_raw(&raw, 65, 65, &model).unwrap();
        *bytes.last_mut().unwrap() ^= 8;
        let archive = Archive::open(&bytes).unwrap();
        let rect = Window {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        };
        assert_eq!(
            archive.window(rect, &model).unwrap(),
            vec![0; 64 * 64 * STRIDE]
        );
        assert!(archive
            .window(Window { x: 1, y: 1, ..rect }, &model)
            .is_err());
        assert!(archive.unpack(&model).is_err());
    }

    fn recheck(bytes: &mut [u8], n: usize) {
        let offset = FIXED + n * ENTRY;
        let value = crc32(&bytes[..offset]);
        put(bytes, offset, value);
    }

    #[test]
    fn malformed_and_rechecksummed_headers() {
        let model = Model::parse(&test_model_bytes()).unwrap();
        let good = pack_raw(&vec![4; 65 * STRIDE], 65, 1, &model).unwrap();
        for i in 0..good.len() {
            assert!(Archive::open(&good[..i]).is_err());
            let mut bad = good.clone();
            bad[i] ^= 1;
            assert!(Archive::open(&bad).and_then(|a| a.unpack(&model)).is_err());
        }
        for (index, value) in [
            (12, 0),
            (12, u32::MAX),
            (16, 0),
            (20, u32::MAX),
            (24, u32::MAX),
            (FIXED, 4),
            (FIXED, u32::MAX),
            (FIXED + ENTRY, 5),
        ] {
            let mut b = good.clone();
            put(&mut b, index, value);
            recheck(&mut b, 2);
            assert!(Archive::open(&b).is_err());
        }
        for (index, message) in [
            (8, "different entropy model required"),
            (FIXED + 8, "reconstructed samples do not match checksum"),
        ] {
            let mut b = good.clone();
            b[index] ^= 2;
            recheck(&mut b, 2);
            let a = Archive::open(&b).unwrap();
            assert_eq!(a.unpack(&model).unwrap_err().to_string(), message);
        }
        let mut extended = good;
        extended.push(0);
        assert!(Archive::open(&extended).is_err());
        assert!(pack_raw(&[0], usize::MAX, usize::MAX, &model).is_err());
        assert!(pack_raw(&[], 0, 1, &model).is_err());
        assert!(pack_raw(&[], 1, 1, &model).is_err());
    }
}
