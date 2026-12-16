use pyo3::basic::CompareOp;
use pyo3::prelude::*;
use spart::geometry::Point2D;

use crate::types::{PyData, py_obj_eq};

#[pyclass(name = "Point2D", get_all, from_py_object)]
#[derive(Debug)]
pub struct PyPoint2D {
    pub x: f64,
    pub y: f64,
    pub data: Py<PyAny>,
}

impl Clone for PyPoint2D {
    fn clone(&self) -> Self {
        Python::attach(|py| PyPoint2D {
            x: self.x,
            y: self.y,
            data: self.data.clone_ref(py),
        })
    }
}

impl PartialEq for PyPoint2D {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x && self.y == other.y && py_obj_eq(&self.data, &other.data)
    }
}

#[pymethods]
impl PyPoint2D {
    #[new]
    fn new(x: f64, y: f64, data: Py<PyAny>) -> Self {
        PyPoint2D { x, y, data }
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

impl From<PyPoint2D> for Point2D<PyData> {
    fn from(p: PyPoint2D) -> Self {
        Point2D::new(p.x, p.y, Some(PyData(p.data)))
    }
}

impl From<&Point2D<PyData>> for PyPoint2D {
    fn from(p: &Point2D<PyData>) -> Self {
        Python::attach(|py| PyPoint2D {
            x: p.x,
            y: p.y,
            data: match p.data.as_ref() {
                Some(data) => data.0.clone_ref(py),
                None => py.None(),
            },
        })
    }
}

impl From<Point2D<PyData>> for PyPoint2D {
    fn from(p: Point2D<PyData>) -> Self {
        (&p).into()
    }
}
