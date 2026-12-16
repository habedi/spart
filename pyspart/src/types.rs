use pyo3::basic::CompareOp;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A wrapper around Py<PyAny> to allow it to be used as a generic parameter in spart's data structures.
pub struct PyData(pub Py<PyAny>);

impl Clone for PyData {
    fn clone(&self) -> Self {
        Python::attach(|py| PyData(self.0.clone_ref(py)))
    }
}

/// Compares two Python objects with identity short-circuiting so non-reflexive objects
/// (such as `float("nan")` or NumPy arrays) still compare equal to themselves, matching Python
/// container semantics.
pub(crate) fn py_obj_eq(a: &Py<PyAny>, b: &Py<PyAny>) -> bool {
    if a.is(b) {
        return true;
    }
    Python::attach(|py| match a.bind(py).rich_compare(b, CompareOp::Eq) {
        Ok(result) => result.is_truthy().unwrap_or(false),
        Err(_) => false,
    })
}

impl PartialEq for PyData {
    fn eq(&self, other: &Self) -> bool {
        py_obj_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for PyData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Python::attach(|py| {
            let repr = self
                .0
                .bind(py)
                .repr()
                .map(|r| r.to_string())
                .unwrap_or_else(|_| "<repr failed>".to_string());
            write!(f, "PyData({})", repr)
        })
    }
}

impl Serialize for PyData {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        Python::attach(|py| {
            let pickle = py.import("pickle").map_err(serde::ser::Error::custom)?;
            let bound_self = self.0.bind(py);
            let bytes = pickle
                .call_method1("dumps", (bound_self,))
                .map_err(serde::ser::Error::custom)?;
            let bytes: &[u8] = bytes.extract().map_err(serde::ser::Error::custom)?;
            serializer.serialize_bytes(bytes)
        })
    }
}

impl<'de> Deserialize<'de> for PyData {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let bytes: Vec<u8> = Vec::deserialize(deserializer)?;
        Python::attach(|py| {
            let pickle = py.import("pickle").map_err(serde::de::Error::custom)?;
            let obj = pickle
                .call_method("loads", (PyBytes::new(py, &bytes),), None)
                .map_err(serde::de::Error::custom)?;
            Ok(PyData(obj.into()))
        })
    }
}
