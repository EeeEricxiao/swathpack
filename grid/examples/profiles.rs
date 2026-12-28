//! Try both profiles and verify a nine-tile crop without touching the filesystem.

use swathgrid::{Codec, Layout, Profile, Window, CHANNELS};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let codec = Codec::default();
    let encoded = include_bytes!("../../web/samples/ridges.swp");
    let limit = 2 << 20;
    let source = codec.decode(encoded, None, limit)?;
    let layout = Layout::from_tiff(&source)?;
    let best = codec.encode(&source, layout, Profile::Auto)?;
    assert_eq!(best.bytes, encoded);
    assert_eq!(best.profile, Profile::Grid);
    println!(
        "Grid used {} B, EuroSAT used {} B",
        best.grid_bytes.unwrap(),
        best.eurosat_bytes.unwrap()
    );

    let win = Window {
        x: 63,
        y: 63,
        width: 128,
        height: 128,
    };
    let crop = codec.decode(&best.bytes, Some(win), limit)?;
    let width = win.width * CHANNELS * 2;
    assert_eq!(crop.len(), win.height * width);
    for (y, row) in crop.chunks_exact(width).enumerate() {
        let start = layout.prefix + ((win.y + y) * layout.width + win.x) * CHANNELS * 2;
        assert_eq!(row, &source[start..start + width]);
    }
    println!("Verified {} bytes across nine tiles", crop.len());
    Ok(())
}
