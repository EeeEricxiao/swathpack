//! Whole-file selection and transparent reading of both SwathPack models.

use crate::{pack, Archive, Error, Layout, Model, Window};
use std::fmt;

/// Which encoder to try. The choice applies to the entire file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Profile {
    /// Try both compatible models and select the shorter archive.
    /// Ties prefer EuroSAT. A single installed model selects itself.
    Auto,
    /// Use the model for compact grids and spectral lifting.
    Grid,
    /// Use the original interpolation model.
    EuroSat,
}

/// A complete SWP1 file and the observed sizes among requested alternatives.
pub struct Encoded {
    pub bytes: Vec<u8>,
    pub profile: Profile,
    pub grid_bytes: Option<usize>,
    pub eurosat_bytes: Option<usize>,
}

/// Failures from either of the two integer codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecError {
    Grid(Error),
    EuroSat(swathpack::Error),
    MissingModel,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Grid(e) => e.fmt(f),
            Self::EuroSat(e) => e.fmt(f),
            Self::MissingModel => {
                f.write_str("the requested model is unavailable or has a different ID")
            }
        }
    }
}
impl std::error::Error for CodecError {}

impl From<Error> for CodecError {
    fn from(e: Error) -> Self {
        Self::Grid(e)
    }
}
impl From<swathpack::Error> for CodecError {
    fn from(e: swathpack::Error) -> Self {
        Self::EuroSat(e)
    }
}

/// One or two parsed models reusable across many files.
pub struct Codec {
    grid: Option<Model>,
    eurosat: Option<swathpack::Model>,
}

impl Default for Codec {
    fn default() -> Self {
        Self {
            grid: Some(crate::cloudsen()),
            eurosat: Some(swathpack::eurosat()),
        }
    }
}

impl Codec {
    /// Use only an explicitly supplied SWN1 or SWN2 model.
    pub fn with_model(data: &[u8]) -> Result<Self, CodecError> {
        if data.starts_with(b"SWN1") {
            Ok(Self {
                grid: None,
                eurosat: Some(swathpack::Model::parse(data)?),
            })
        } else {
            Ok(Self {
                grid: Some(Model::parse(data)?),
                eurosat: None,
            })
        }
    }

    pub fn grid(&self) -> Option<&Model> {
        self.grid.as_ref()
    }
    pub fn eurosat(&self) -> Option<&swathpack::Model> {
        self.eurosat.as_ref()
    }

    /// Identify which installed predictor is needed for a parsed directory.
    /// The model CRC identifies accidental mismatches.
    pub fn identify(&self, id: u32) -> Result<Profile, CodecError> {
        if self.grid().is_some_and(|m| m.id() == id) {
            return Ok(Profile::Grid);
        }
        if self.eurosat().is_some_and(|m| m.id() == id) {
            return Ok(Profile::EuroSat);
        }
        Err(CodecError::MissingModel)
    }

    /// Encode a raster and any original bytes surrounding it.
    /// Auto selection requires space for both candidate archives.
    pub fn encode(
        &self,
        source: &[u8],
        layout: Layout,
        choice: Profile,
    ) -> Result<Encoded, CodecError> {
        let grid = self
            .grid()
            .filter(|_| choice != Profile::EuroSat)
            .map(|m| pack(source, layout, m))
            .transpose()?;
        let eurosat = self
            .eurosat()
            .filter(|_| choice != Profile::Grid)
            .map(|m| {
                swathpack::pack(
                    source,
                    swathpack::Layout {
                        width: layout.width,
                        height: layout.height,
                        prefix: layout.prefix,
                        suffix: layout.suffix,
                    },
                    m,
                )
            })
            .transpose()?;
        let grid_bytes = grid.as_ref().map(Vec::len);
        let eurosat_bytes = eurosat.as_ref().map(Vec::len);
        let (profile, bytes) = match (grid, eurosat) {
            (Some(a), Some(b)) if a.len() < b.len() => (Profile::Grid, a),
            (_, Some(b)) => (Profile::EuroSat, b),
            (Some(a), None) => (Profile::Grid, a),
            (None, None) => return Err(CodecError::MissingModel),
        };
        Ok(Encoded {
            bytes,
            profile,
            grid_bytes,
            eurosat_bytes,
        })
    }

    /// Restore the entire file, or verify just the tiles for a rectangular
    /// raw crop. The limit always applies to the full, original file.
    pub fn decode(
        &self,
        bytes: &[u8],
        area: Option<Window>,
        limit: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let archive = Archive::with_limit(bytes, limit)?;
        let id = archive.model_id();
        if let Some(m) = self.grid().filter(|m| m.id() == id) {
            return Ok(match area {
                Some(rect) => archive.window(rect, m)?,
                None => archive.unpack(m)?,
            });
        }
        if let Some(m) = self.eurosat().filter(|m| m.id() == id) {
            let other = swathpack::Archive::with_limit(bytes, limit)?;
            return Ok(match area {
                Some(r) => other.window(
                    swathpack::Window {
                        x: r.x,
                        y: r.y,
                        width: r.width,
                        height: r.height,
                    },
                    m,
                )?,
                None => other.unpack(m)?,
            });
        }
        Err(CodecError::MissingModel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_orders_and_external_models() {
        let app = Codec::default();
        let g = Codec::with_model(crate::CLOUDSEN_V2).unwrap();
        let e = Codec::with_model(swathpack::EURO_SAT_V1).unwrap();
        let old = include_bytes!("../../web/samples/river.swp");
        let layout = Archive::open(old).unwrap().layout();
        let plain = app.decode(old, None, 1 << 20).unwrap();
        let classic = app.encode(&plain, layout, Profile::EuroSat).unwrap();
        let grid = app.encode(&plain, layout, Profile::Grid).unwrap();
        let best = app.encode(&plain, layout, Profile::Auto).unwrap();
        assert_eq!(classic.bytes, old);
        assert_eq!(grid.eurosat_bytes, None);
        assert_eq!(classic.grid_bytes, None);
        assert_eq!(best.bytes.len(), grid.bytes.len().min(old.len()));
        assert_eq!(best.grid_bytes, Some(grid.bytes.len()));
        assert_eq!(best.eurosat_bytes, Some(old.len()));
        assert_eq!(
            app.identify(Archive::open(&best.bytes).unwrap().model_id())
                .unwrap(),
            best.profile
        );
        assert_eq!(g.decode(&grid.bytes, None, plain.len()).unwrap(), plain);
        assert_eq!(
            e.decode(&grid.bytes, None, 1 << 20),
            Err(CodecError::MissingModel)
        );
        assert!(g.decode(old, None, 1 << 20).is_err());
        assert!(e.encode(&plain, layout, Profile::Grid).is_err());
        assert!(app.decode(old, None, plain.len() - 1).is_err());
        let rect = Some(Window {
            x: 11,
            y: 23,
            width: 7,
            height: 9,
        });
        assert_eq!(
            app.decode(&grid.bytes, rect, plain.len()).unwrap(),
            app.decode(old, rect, plain.len()).unwrap()
        );
        assert_eq!(
            g.encode(&plain, layout, Profile::Auto).unwrap().bytes,
            grid.bytes
        );
        assert_eq!(e.encode(&plain, layout, Profile::Auto).unwrap().bytes, old);
    }

    #[test]
    fn ties_favor_the_earlier_profile() {
        let layout = Layout {
            width: 1,
            height: 1,
            prefix: 0,
            suffix: 0,
        };
        let bytes: Vec<u8> = (0..26).map(|v| v * 7).collect();
        let app = Codec::default();
        let auto = app.encode(&bytes, layout, Profile::Auto).unwrap();
        assert_eq!(auto.grid_bytes, auto.eurosat_bytes);
        assert_eq!(auto.profile, Profile::EuroSat);
    }
}
