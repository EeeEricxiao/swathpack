//! Local file-to-file CLI. An existing destination is never opened for writing.

#![forbid(unsafe_code)]

use std::{
    env,
    error::Error,
    ffi::OsString,
    fs::File,
    io::{Read, Write},
    path::Path,
    process::ExitCode,
};
use swathgrid::{Archive, Codec, Layout, Model, Profile, Window, MAX_BYTES};

type Failure = Box<dyn Error>;
const HELP: &str = r#"swathgrid 0.2.0      Lossless 13-band raster codec

Usage
  swathgrid [--profile auto|grid|eurosat] pack INPUT.tif OUTPUT.swp
  swathgrid [--profile auto|grid|eurosat] raw WIDTH HEIGHT INPUT.raw OUTPUT.swp
  swathgrid unpack INPUT.swp OUTPUT
  swathgrid crop X Y WIDTH HEIGHT INPUT.swp OUTPUT.raw
  swathgrid check INPUT.swp
  swathgrid info INPUT.swp

Auto tries both embedded models, then writes the smaller entire file.
Grid uses resolution masks and spectral lifting. Eurosat uses interpolation.
Decoding selects the embedded model by ID. Supply --model FILE.swn before
a coding command to use only that SWN1 or SWN2 model.
Crops contain little-endian interleaved uint16 samples, origin at (0,0).
The decoded limit is 512 MiB. Outputs must be new paths."#;

fn label(p: Profile) -> &'static str {
    match p {
        Profile::Grid => "grid",
        Profile::EuroSat => "eurosat",
        Profile::Auto => "auto",
    }
}

fn read(path: &Path, limit: usize) -> Result<Vec<u8>, Failure> {
    let f = File::open(path)?;
    let meta = f.metadata()?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return Err("input is not a regular file within the size budget".into());
    }
    let mut data = Vec::new();
    data.try_reserve_exact(meta.len() as usize)?;
    f.take(limit as u64 + 1).read_to_end(&mut data)?;
    if data.len() != meta.len() as usize {
        return Err("input length changed during read".into());
    }
    Ok(data)
}

fn write(path: &Path, data: &[u8]) -> Result<(), Failure> {
    let mut f = File::create_new(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    Ok(())
}

fn number(s: &OsString) -> Result<usize, Failure> {
    Ok(s.to_str()
        .ok_or("expected a positive integer or zero")?
        .parse()?)
}

fn run(args: &[OsString]) -> Result<(), Failure> {
    if args.is_empty() || args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    if args.len() == 1 && args[0] == "--version" {
        println!("swathgrid {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let mut external = None;
    let mut choice = None;
    let rest = if args.len() >= 3 && args[0] == "--model" {
        external = Some(Path::new(&args[1]));
        &args[2..]
    } else if args.len() >= 3 && args[0] == "--profile" {
        choice = Some(match args[1].to_str() {
            Some("grid") => Profile::Grid,
            Some("eurosat") => Profile::EuroSat,
            Some("auto") => Profile::Auto,
            _ => return Err("expected auto, grid or eurosat".into()),
        });
        &args[2..]
    } else {
        args
    };
    let action = rest[0].to_str().ok_or("invalid command")?;
    let count = match action {
        "pack" | "unpack" => 3,
        "raw" => 5,
        "crop" => 7,
        "info" | "check" => 2,
        _ => return Err("unknown command, see --help".into()),
    };
    if rest.len() != count {
        return Err("wrong argument count, see --help".into());
    }
    if choice.is_some() && !matches!(action, "pack" | "raw") {
        return Err("--profile is used only for encoding".into());
    }
    let has_output = count > 2;
    let source = Path::new(&rest[count - 1 - usize::from(has_output)]);
    let dest = Path::new(&rest[count - 1]);
    if has_output && dest.try_exists()? {
        return Err("destination exists, choose a new path".into());
    }
    // Even a worst-case file with a 1-pixel-wide raster uses less than
    // 1% overhead at this size. Leave room for a directory and envelope.
    let limit = if matches!(action, "raw" | "pack") {
        MAX_BYTES
    } else {
        MAX_BYTES + (8 << 20)
    };
    let input = read(source, limit)?;
    if action == "info" {
        if external.is_some() {
            return Err("info needs no model".into());
        }
        let a = Archive::open(&input)?;
        let l = a.layout();
        println!(
            concat!(
                "{{\"width\":{},\"height\":{},\"bands\":13,\"tile\":64,",
                "\"columns\":{},\"rows\":{},\"prefix\":{},\"suffix\":{},",
                "\"model_crc32\":\"{:08x}\",\"file_bytes\":{},\"decoded_bytes\":{}}}"
            ),
            l.width,
            l.height,
            l.columns(),
            l.rows(),
            l.prefix,
            l.suffix,
            a.model_id(),
            input.len(),
            l.decoded_len()?
        );
        return Ok(());
    }
    let codec = if let Some(file) = external {
        Codec::with_model(&read(file, Model::BYTES.max(swathpack::Model::BYTES))?)?
    } else {
        Codec::default()
    };
    if matches!(action, "pack" | "raw") {
        let layout = if action == "pack" {
            Layout::from_tiff(&input)?
        } else {
            Layout {
                width: number(&rest[1])?,
                height: number(&rest[2])?,
                prefix: 0,
                suffix: 0,
            }
        };
        let encoded = codec.encode(&input, layout, choice.unwrap_or(Profile::Auto))?;
        write(dest, &encoded.bytes)?;
        println!(
            "{} bytes -> {} bytes ({})",
            input.len(),
            encoded.bytes.len(),
            label(encoded.profile)
        );
        if let (Some(g), Some(e)) = (encoded.grid_bytes, encoded.eurosat_bytes) {
            println!("grid {g} bytes, eurosat {e} bytes");
        }
        return Ok(());
    }
    let rect = if action == "crop" {
        Some(Window {
            x: number(&rest[1])?,
            y: number(&rest[2])?,
            width: number(&rest[3])?,
            height: number(&rest[4])?,
        })
    } else {
        None
    };
    let result = codec.decode(&input, rect, MAX_BYTES)?;
    if has_output {
        write(dest, &result)?;
        println!("{} bytes -> {} bytes", input.len(), result.len());
    } else {
        println!("Verified {} reconstructed bytes", result.len());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(&env::args_os().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("swathgrid: {e}");
            ExitCode::FAILURE
        }
    }
}
