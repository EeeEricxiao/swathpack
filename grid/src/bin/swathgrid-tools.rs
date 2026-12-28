//! Offline extraction for the reproducible training pipeline. No network I/O.

#![forbid(unsafe_code)]

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};
use swathgrid::{
    research::{estimate, Extractor, ROW},
    Model, CHANNELS, TILE,
};

type Outcome = Result<(), Box<dyn Error>>;

fn raster_file(input: &Path) -> Result<BufReader<File>, Box<dyn Error>> {
    let source = File::open(input)?;
    let n = source.metadata()?.len();
    if n == 0 || n % (TILE * TILE * CHANNELS * 2) as u64 != 0 {
        return Err("incomplete chip stream".into());
    }
    Ok(BufReader::new(source))
}

fn extract(source: &mut BufReader<File>, mut extractor: Extractor, out: &Path) -> Outcome {
    fs::create_dir(out)?;
    let files = (0..4)
        .map(|i| File::create_new(out.join(format!("{i}.bin"))))
        .collect::<Result<Vec<_>, _>>()?;
    let mut writers: Vec<_> = files.into_iter().map(BufWriter::new).collect();
    let mut packed = vec![0; TILE * TILE * CHANNELS * 2];
    let mut words = vec![0; TILE * TILE * CHANNELS];
    let mut streams: [Vec<u8>; 4] = Default::default();
    let mut chips = 0;
    let mut count = [0u64; 4];
    while !source.fill_buf()?.is_empty() {
        source.read_exact(&mut packed)?;
        for (y, raw) in words.iter_mut().zip(packed.chunks_exact(2)) {
            *y = u16::from_le_bytes([raw[0], raw[1]]);
        }
        extractor.collect(&words, &mut streams)?;
        for (i, writer) in writers.iter_mut().enumerate() {
            writer.write_all(&streams[i])?;
            count[i] += streams[i].len() as u64;
            streams[i].clear();
        }
        chips += 1;
        if chips % 2048 == 0 {
            eprintln!("{chips} chips");
        }
    }
    for writer in &mut writers {
        writer.flush()?;
    }
    println!("{chips} chips, bytes {count:?}");
    Ok(())
}

fn predict(model: &Path, input: &Path, out: &Path) -> Outcome {
    let model = Model::parse(&fs::read(model)?)?;
    let mut reader = BufReader::new(File::open(input)?);
    let mut output = BufWriter::new(File::create_new(out)?);
    let mut buf = [0; ROW];
    while !reader.fill_buf()?.is_empty() {
        reader.read_exact(&mut buf)?;
        let (mean, scale) = estimate(&model, &buf)?;
        output.write_all(&mean.to_le_bytes())?;
        output.write_all(&scale.to_le_bytes())?;
    }
    output.flush()?;
    Ok(())
}

fn main() -> Outcome {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let path = |i: usize| Path::new(&args[i]);
    let arg = |i: usize| args[i].to_str().unwrap_or("");
    match args.first().and_then(|v| v.to_str()) {
        Some("rows") if args.len() == 6 => {
            let spectral = match arg(5) {
                "joint" => true,
                "spatial" => false,
                _ => return Err("expected joint or spatial".into()),
            };
            let mut source = raster_file(path(1))?;
            let sampler = Extractor::new(arg(4).parse()?, arg(3).parse()?, spectral)?;
            extract(&mut source, sampler, path(2))
        }
        Some("estimate") if args.len() == 4 => predict(path(1), path(2), path(3)),
        _ => Err(concat!(
            "swathgrid-tools rows PIXELS OUTPUT_DIR SHIFT SEED joint|spatial",
            " or estimate MODEL ROWS OUTPUT"
        )
        .into()),
    }
}
