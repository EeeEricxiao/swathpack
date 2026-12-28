//! Measure complete independent byte streams, checking every reconstruction.
//! Parallel collection reports sizes. Use one worker for latency studies.

#![forbid(unsafe_code)]

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    thread,
    time::Instant,
};
use swathgrid::{pack_tiff, research::crc, Archive, Model, CHANNELS, TILE};

const RASTER: usize = TILE * TILE * CHANNELS * 2;
type Failure = Box<dyn Error + Send + Sync>;

struct Line {
    index: usize,
    input: u32,
    compressed: u32,
    total: usize,
    tile: usize,
    encode: u128,
    decode: u128,
}

fn measure(
    model: &Model,
    source: &[u8],
    index: usize,
    export: Option<&Path>,
) -> Result<Line, Failure> {
    let start = Instant::now();
    let packed = pack_tiff(source, model)?;
    let encode = start.elapsed().as_nanos();
    let start = Instant::now();
    let archive = Archive::open(&packed)?;
    let decoded = archive.unpack(model)?;
    let decode = start.elapsed().as_nanos();
    if source != decoded {
        return Err(format!("round trip failed for chip {index}").into());
    }
    if archive.layout().width != TILE || archive.layout().height != TILE {
        return Err("expected one 64 by 64 chip".into());
    }
    if let Some(out) = export {
        let mut f = File::create_new(out.join(format!("{index:05}.swp")))?;
        f.write_all(&packed)?;
        f.flush()?;
    }
    Ok(Line {
        index,
        input: crc(source),
        compressed: crc(&packed),
        total: packed.len(),
        tile: archive.tile_size(0, 0)?,
        encode,
        decode,
    })
}

struct Input {
    headers: Vec<u8>,
    pixels: Vec<u8>,
    count: usize,
    prefix: usize,
}

impl Input {
    fn read(path: &Path) -> Result<Self, Failure> {
        let pixels = fs::read(path.join("pixels.raw"))?;
        let headers = fs::read(path.join("headers.bin"))?;
        let count = pixels.len() / RASTER;
        if count == 0
            || pixels.len() % RASTER != 0
            || headers.is_empty()
            || headers.len() % count != 0
        {
            return Err("expected complete chip streams with equal header lengths".into());
        }
        let prefix = headers.len() / count;
        Ok(Self {
            headers,
            pixels,
            count,
            prefix,
        })
    }

    fn chip(&self, i: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.prefix + RASTER);
        v.extend_from_slice(&self.headers[self.prefix * i..self.prefix * (i + 1)]);
        v.extend_from_slice(&self.pixels[RASTER * i..RASTER * (i + 1)]);
        v
    }

    fn collect(
        &self,
        model: &Model,
        workers: usize,
        export: Option<&Path>,
    ) -> Result<Vec<Line>, Failure> {
        thread::scope(|scope| {
            let mut handles = vec![];
            for rank in 0..workers {
                handles.push(scope.spawn(move || {
                    let mut results = vec![];
                    for i in (rank..self.count).step_by(workers) {
                        let bytes = self.chip(i);
                        results.push(measure(model, &bytes, i, export)?);
                    }
                    Ok::<_, Failure>(results)
                }));
            }
            let mut rows = Vec::with_capacity(self.count);
            for handle in handles {
                rows.extend(
                    handle
                        .join()
                        .map_err(|_| "a measurement worker panicked")??,
                );
            }
            rows.sort_unstable_by_key(|r| r.index);
            Ok(rows)
        })
    }
}

fn main() -> Result<(), Failure> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if !(4..=5).contains(&args.len()) {
        return Err("swathgrid-bench MODEL STREAM_FOLDER WORKERS OUT.csv [NEW_PACKED_DIR]".into());
    }
    let model = Model::parse(&fs::read(&args[0])?)?;
    let workers: usize = args[2].to_str().ok_or("worker count")?.parse()?;
    if !(1..=32).contains(&workers) {
        return Err("need 1 to 32 workers".into());
    }
    let input = Input::read(Path::new(&args[1]))?;
    if Path::new(&args[3]).try_exists()? {
        return Err("output exists".into());
    }
    if workers == 1 {
        for _ in 0..3 {
            measure(&model, &input.chip(0), 0, None)?;
        }
    }
    let export = args.get(4).map(Path::new);
    if let Some(root) = export {
        fs::create_dir(root)?;
    }
    let start = Instant::now();
    let rows = input.collect(&model, workers, export)?;
    let mut out = BufWriter::new(File::create_new(&args[3])?);
    writeln!(
        out,
        "position,source_crc32,model_crc32,packed_crc32,bytes,tile_bytes,encode_ns,decode_ns"
    )?;
    let mut bytes = 0u64;
    for row in rows {
        bytes += row.total as u64;
        writeln!(
            out,
            "{},{:08x},{:08x},{:08x},{},{},{},{}",
            row.index,
            row.input,
            model.id(),
            row.compressed,
            row.total,
            row.tile,
            row.encode,
            row.decode
        )?;
    }
    out.flush()?;
    let bps = bytes as f64 * 8.0 / ((input.count * RASTER / 2) as f64);
    println!(
        "{} verified chips, {bytes} bytes, {bps:.6} bits/sample, {:.2}s wall",
        input.count,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
