use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

use bincode::Options;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// File header identifying a `pyspart` archive and format version.
const FILE_MAGIC: &[u8; 8] = b"SPARTPY\x01";

/// Hard upper bound on bincode allocations during deserialization (1 GiB).
const MAX_DESERIALIZE_BYTES: u64 = 1024 * 1024 * 1024;

/// Discriminant written after [`FILE_MAGIC`] so `load` rejects mismatched tree files
/// before running bincode or unpickling any payload.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeKind {
    Quadtree = 1,
    Octree = 2,
    KdTree2D = 3,
    KdTree3D = 4,
    RTree2D = 5,
    RTree3D = 6,
    RStarTree2D = 7,
    RStarTree3D = 8,
}

impl TreeKind {
    fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Quadtree),
            2 => Some(Self::Octree),
            3 => Some(Self::KdTree2D),
            4 => Some(Self::KdTree3D),
            5 => Some(Self::RTree2D),
            6 => Some(Self::RTree3D),
            7 => Some(Self::RStarTree2D),
            8 => Some(Self::RStarTree3D),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Quadtree => "Quadtree",
            Self::Octree => "Octree",
            Self::KdTree2D => "KdTree2D",
            Self::KdTree3D => "KdTree3D",
            Self::RTree2D => "RTree2D",
            Self::RTree3D => "RTree3D",
            Self::RStarTree2D => "RStarTree2D",
            Self::RStarTree3D => "RStarTree3D",
        }
    }
}

/// Serializes `tree` into memory before opening `path`, so a serialization error
/// (such as an unpicklable payload) never creates or truncates the target file.
pub fn save_tree<T: Serialize>(tree: &T, kind: TreeKind, path: &str) -> PyResult<()> {
    let mut buffer = Vec::with_capacity(FILE_MAGIC.len() + 1 + 256);
    buffer.extend_from_slice(FILE_MAGIC);
    buffer.push(kind as u8);

    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .serialize_into(&mut buffer, tree)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&buffer)?;
    writer.flush()?;
    Ok(())
}

/// Reads and validates the `pyspart` header and deserializes a tree with a bounded bincode reader.
pub fn load_tree<T: DeserializeOwned>(expected: TreeKind, path: &str) -> PyResult<T> {
    let file = File::open(path)?;
    let limit = match file.metadata() {
        Ok(meta) if meta.is_file() => meta
            .len()
            .saturating_mul(8)
            .clamp(4096, MAX_DESERIALIZE_BYTES),
        _ => MAX_DESERIALIZE_BYTES,
    };

    let mut reader = BufReader::new(file);
    let mut header = [0u8; 9];
    reader
        .read_exact(&mut header)
        .map_err(|_| PyValueError::new_err("Invalid or truncated spart file"))?;

    if &header[..8] != FILE_MAGIC {
        return Err(PyValueError::new_err(
            "Invalid or unsupported spart file format",
        ));
    }

    let actual = TreeKind::from_u8(header[8]).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Unknown tree type tag in spart file: {}",
            header[8]
        ))
    })?;
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "Tree type mismatch: file contains {}, cannot load as {}",
            actual.name(),
            expected.name()
        )));
    }

    let tree = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .reject_trailing_bytes()
        .with_limit(limit)
        .deserialize_from(&mut reader)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let mut extra = [0u8; 1];
    if reader.read(&mut extra)? != 0 {
        return Err(PyValueError::new_err(
            "Unexpected trailing bytes in spart file",
        ));
    }

    Ok(tree)
}
