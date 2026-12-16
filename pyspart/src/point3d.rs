use pyo3::basic::CompareOp;
use pyo3::prelude::*;
use spart::geometry::Point3D;

use crate::types::{PyData, py_obj_eq};

#[pyclass(name = "Point3D", get_all, from_py_object)]
#[derive(Debug)]
pub struct PyPoint3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub data: Py<PyAny>,
}

impl Clone for PyPoint3D {
    fn clone(&self) -> Self {
        Python::attach(|py| PyPoint3D {
            x: self.x,
            y: self.y,
            z: self.z,
            data: self.data.clone_ref(py),
        })
    }
}

impl PartialEq for PyPoint3D {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x
            && self.y == other.y
            && self.z == other.z
            && py_obj_eq(&self.data, &other.data)
    }
}

#[pymethods]
impl PyPoint3D {
    #[new]
    fn new(x: f64, y: f64, z: f64, data: Py<PyAny>) -> Self {
        PyPoint3D { x, y, z, data }
    }

    /// Python equality comparison (`==` and `!=`), returning `NotImplemented` for other types
    /// and ordering operators.
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        let is_eq = self.eq(&other.borrow());
        match op {
            CompareOp::Eq => Ok(is_eq.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!is_eq).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
}

impl From<PyPoint3D> for Point3D<PyData> {
    fn from(p: PyPoint3D) -> Self {
        Point3D::new(p.x, p.y, p.z, Some(PyData(p.data)))
    }
}

impl From<&Point3D<PyData>> for PyPoint3D {
    fn from(p: &Point3D<PyData>) -> Self {
        Python::attach(|py| PyPoint3D {
            x: p.x,
            y: p.y,
            z: p.z,
            data: match p.data.as_ref() {
                Some(data) => data.0.clone_ref(py),
                None => py.None(),
            },
        })
    }
}

impl From<Point3D<PyData>> for PyPoint3D {
    fn from(p: Point3D<PyData>) -> Self {
        (&p).into()
    }
}
