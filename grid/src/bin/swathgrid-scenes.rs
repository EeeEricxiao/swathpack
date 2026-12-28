//! In-memory latency and reconstruction checks on entire 512-square scenes.
//! Timed calls use one thread. File reads and verification run outside them.

#![forbid(unsafe_code)]

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use swathgrid::{pack_raw, research::crc, Archive, Model, Window, CHANNELS, TILE};

type Failure = Box<dyn Error>;
const SIDE: usize = 512;
const STRIDE: usize = CHANNELS * 2;
const WINDOWS: [(usize, usize, usize); 4] = [
    (144, 144, 32),
    (176, 176, 32),
    (128, 128, 128),
    (160, 160, 128),
];

fn check_window(
    a: &Archive<'_>,
    model: &Model,
    index: usize,
    source: &[u8],
) -> Result<(usize, usize, u128, u32), Failure> {
    let (x, y, span) = WINDOWS[index];
    let area = Window {
        x,
        y,
        width: span,
        height: span,
    };
    let mut bytes = 0;
    let mut tiles = 0;
    for row in y / TILE..(y + span).div_ceil(TILE) {
        for column in x / TILE..(x + span).div_ceil(TILE) {
            tiles += 1;
            bytes += a.tile_size(column, row)?;
        }
    }
    let start = Instant::now();
    let cropped = a.window(area, model)?;
    let ns = start.elapsed().as_nanos();
    if cropped.len() != span * span * STRIDE {
        return Err("wrong window shape".into());
    }
    for (j, row) in cropped.chunks_exact(span * STRIDE).enumerate() {
        let pos = ((j + y) * SIDE + x) * STRIDE;
        if source[pos..pos + row.len()] != *row {
            return Err("window differs from source".into());
        }
    }
    Ok((tiles, bytes, ns, crc(&cropped)))
}

fn run(source: &[u8], model: &Model, site: usize, out: &mut impl Write) -> Result<(), Failure> {
    let start = Instant::now();
    let file = pack_raw(source, SIDE, SIDE, model)?;
    let encode = start.elapsed().as_nanos();
    let start = Instant::now();
    let a = Archive::open(&file)?;
    let open = start.elapsed().as_nanos();
    let start = Instant::now();
    let decoded = a.unpack(model)?;
    let full = start.elapsed().as_nanos();
    if decoded != source {
        return Err("full raster mismatch".into());
    }
    let raw_crc = crc(source);
    let packed_crc = crc(&file);
    let size = file.len();
    for pass in 0..5 {
        for k in 0..WINDOWS.len() {
            let index = (site + pass + k) % WINDOWS.len();
            let (x, y, span) = WINDOWS[index];
            let (tiles, bytes, ns, window_crc) = check_window(&a, model, index, source)?;
            writeln!(
                out,
                concat!(
                    "{},{:08x},{:08x},{},{},{},{},",
                    "{},{},{},{},{},{},{},{},{:08x}"
                ),
                site,
                raw_crc,
                packed_crc,
                size,
                encode,
                open,
                full,
                pass,
                index,
                x,
                y,
                span,
                tiles,
                bytes,
                ns,
                window_crc
            )?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Failure> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() < 3 {
        return Err("swathgrid-scenes MODEL OUT.csv SITE_1.raw [SITE_2.raw ...]".into());
    }
    let model = Model::parse(&fs::read(&args[0])?)?;
    let mut out = BufWriter::new(File::create_new(&args[1])?);
    writeln!(
        out,
        concat!(
            "index,source_crc32,packed_crc32,bytes,encode_ns,open_ns,full_ns,",
            "pass,window,x,y,width,tiles,tile_bytes,window_ns,window_crc32"
        )
    )?;
    for (i, name) in args[2..].iter().enumerate() {
        let file = Path::new(name);
        if file.metadata()?.len() != (SIDE * SIDE * STRIDE) as u64 {
            return Err("expected one 512 x 512 x 13 interleaved uint16 file".into());
        }
        let source = fs::read(file)?;
        if i == 0 {
            // Warm up on a single tile from the first member.
            let chip = &source[..TILE * TILE * STRIDE];
            let packed = pack_raw(chip, TILE, TILE, &model)?;
            if Archive::open(&packed)?.unpack(&model)? != chip {
                return Err("warmup mismatch".into());
            }
        }
        run(&source, &model, i, &mut out)?;
        out.flush()?;
        println!("scene {}/{} verified", i + 1, args.len() - 2);
    }
    Ok(())
}
