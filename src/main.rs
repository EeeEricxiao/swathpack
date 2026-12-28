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
use swathpack::{eurosat, pack_raw, pack_tiff, Archive, Model, Window, MAX_BYTES};

type Failure = Box<dyn Error>;
const HELP: &str = r#"swathpack 0.1.0      Lossless 13-band raster codec

Usage
  swathpack pack INPUT.tif OUTPUT.swp
  swathpack raw WIDTH HEIGHT INPUT.raw OUTPUT.swp
  swathpack unpack INPUT.swp OUTPUT
  swathpack crop X Y WIDTH HEIGHT INPUT.swp OUTPUT.raw
  swathpack check INPUT.swp
  swathpack info INPUT.swp

All coding commands accept --model FILE.swn before the command.
The default model is embedded. Input and output paths must be different.
No overwrite. Crops are raw uint16 little-endian interleaved samples.
Coordinates start at (0,0) in the upper left. File limit is 512 MiB decoded."#;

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
        println!("swathpack {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let (external, rest) = if args.len() >= 3 && args[0] == "--model" {
        (Some(Path::new(&args[1])), &args[2..])
    } else {
        (None, args)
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
    let model = if let Some(file) = external {
        Model::parse(&read(file, Model::BYTES)?)?
    } else {
        eurosat()
    };
    let result = match action {
        "pack" => pack_tiff(&input, &model)?,
        "raw" => pack_raw(&input, number(&rest[1])?, number(&rest[2])?, &model)?,
        "crop" => Archive::open(&input)?.window(
            Window {
                x: number(&rest[1])?,
                y: number(&rest[2])?,
                width: number(&rest[3])?,
                height: number(&rest[4])?,
            },
            &model,
        )?,
        "check" | "unpack" => Archive::open(&input)?.unpack(&model)?,
        _ => unreachable!(),
    };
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
            eprintln!("swathpack: {e}");
            ExitCode::FAILURE
        }
    }
}
