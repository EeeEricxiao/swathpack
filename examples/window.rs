//! Create a small multispectral raster and recover a window crossing four tiles.
//! Run with `cargo run --release --example window --offline --locked`.

use swathpack::{eurosat, pack_raw, Archive, Result, Window, CHANNELS};

fn main() -> Result<()> {
    let (width, height) = (141, 83);
    let mut source = Vec::with_capacity(width * height * CHANNELS * 2);
    for y in 0..height {
        for x in 0..width {
            for band in 0..CHANNELS {
                let reading = 60 * band + 2 * x + y + (x * y + band) % 17;
                source.extend_from_slice(&(reading as u16).to_le_bytes());
            }
        }
    }

    let model = eurosat();
    let packed = pack_raw(&source, width, height, &model)?;
    let image = Archive::with_limit(&packed, 512 * 1024)?;
    let region = Window {
        x: 58,
        y: 61,
        width: 24,
        height: 12,
    };
    let crop = image.window(region, &model)?;
    for i in 0..region.height {
        let offset = ((region.y + i) * width + region.x) * CHANNELS * 2;
        let stride = region.width * CHANNELS * 2;
        assert_eq!(
            crop[i * stride..(i + 1) * stride],
            source[offset..offset + stride]
        );
    }
    println!(
        "{} encoded bytes across {} tiles, {} verified window bytes",
        packed.len(),
        image.layout().columns() * image.layout().rows(),
        crop.len()
    );
    Ok(())
}
