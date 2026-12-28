//! Resolution-aware SwathPack profile with compact grids, Q5 spectral
//! regression and quantized gates for locally adaptive prediction.
//!
//! This crate builds inside the source checkout. The directory, checksum,
//! TIFF reader and entropy primitives come directly from the first profile.
//! New compressed tiles have a disjoint tag range and require an SWN2 model.

#![forbid(unsafe_code)]

use std::{error, fmt};

#[path = "../../src/checksum.rs"]
mod checksum;
#[path = "../../src/container.rs"]
mod container;
#[path = "../../src/entropy.rs"]
mod entropy;
#[path = "../../src/tiff.rs"]
mod tiff;

mod context;
mod lift;
mod map;
mod model;
mod profiles;
mod tile;

#[cfg(feature = "research")]
pub mod research;

pub use container::{pack, pack_raw, Archive, Layout, Window, MAX_BYTES};
pub use model::Model;
pub use profiles::{Codec, CodecError, Encoded, Profile};
pub use swathpack::{CHANNELS, TILE};
pub use tiff::pack_tiff;

/// An invalid image, stream or model, or a failed integrity check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Error(&'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The lead predictor and probability tables for the grid profile.
pub const CLOUDSEN_V2: &[u8; Model::BYTES] = include_bytes!("../models/cloudsen12-v2.swn");

/// Parse the built-in SWN2 weights once for use with explicit grid APIs.
pub fn cloudsen() -> Model {
    Model::parse(CLOUDSEN_V2).expect("built-in grid model must match the decoder")
}
