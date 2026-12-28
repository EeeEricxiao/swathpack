//! Byte-exact coding of 13-channel unsigned 16-bit images.
//! Inference and entropy decoding use only integer operations.

#![forbid(unsafe_code)]

use std::{error, fmt};

mod checksum;
mod container;
mod entropy;
mod grid;
mod model;
mod predict;
mod scan;
mod tiff;
mod tile;

#[cfg(feature = "research")]
pub mod research;

/// Channel count in every raster.
pub const CHANNELS: usize = 13;
/// Each tile is an independent coding unit, up to 64 pixels on each axis.
pub const TILE: usize = 64;

/// A structural error encountered before producing an output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Error(&'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl error::Error for Error {}

pub use container::{pack, pack_raw, Archive, Layout, Window, MAX_BYTES};
pub use model::Model;
pub use tiff::pack_tiff;

pub type Result<T> = std::result::Result<T, Error>;

/// The 84,332-byte lead model fitted on the training region manifest.
/// The file is embedded so normal use requires no model download.
pub const EURO_SAT_V1: &[u8; Model::BYTES] = include_bytes!("../models/eurosat-v1.swn");

/// Parse the embedded model once and reuse it for independent images.
pub fn eurosat() -> Model {
    Model::parse(EURO_SAT_V1).expect("the embedded model should match the runtime version")
}
