use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

use spart::geometry::{EuclideanDistance, Point2D, Point3D};
use spart::index::SpatialIndex;
use spart::rstar_tree::RStarTree;

use crate::geometry::{PyCube, PyRectangle};
use crate::io::{TreeKind, load_tree, save_tree};
use crate::point2d::PyPoint2D;
use crate::point3d::PyPoint3D;
use crate::types::PyData;

#[pyclass(name = "RStarTree2D")]
pub struct PyRStarTree2D {
    tree: RStarTree<Point2D<PyData>>,
}

#[pymethods]
impl PyRStarTree2D {
    #[new]
    fn new(max_entries: usize) -> PyResult<Self> {
        let tree = RStarTree::new(max_entries).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyRStarTree2D { tree })
    }

    fn insert(&mut self, point: PyPoint2D) {
        self.tree.insert(point.into())
    }

    fn insert_bulk(&mut self, points: Vec<PyPoint2D>) {
        let rust_points: Vec<Point2D<PyData>> = points.into_iter().map(|p| p.into()).collect();
        self.tree.insert_bulk(rust_points);
    }

    fn delete(&mut self, point: PyPoint2D) -> bool {
        let p: Point2D<PyData> = point.into();
        self.tree.delete(&p)
    }

    fn range_search(&self, point: PyPoint2D, radius: f64) -> Vec<PyPoint2D> {
        let p: Point2D<PyData> = point.into();
        self.tree
            .range_search::<EuclideanDistance>(&p, radius)
            .into_iter()
            .map(|p| p.into())
            .collect()
    }

    fn knn_search(&self, point: PyPoint2D, k: usize) -> Vec<PyPoint2D> {
        let p: Point2D<PyData> = point.into();
        self.tree
            .knn_search::<EuclideanDistance>(&p, k)
            .into_iter()
            .map(|p| p.into())
            .collect()
    }

    /// Number of points held in the tree.
    fn __len__(&self) -> usize {
        self.tree.len()
    }

    /// Number of points held in the tree.
    ///
    /// Returns:
    ///     int: The number of points.
    fn len(&self) -> usize {
        self.tree.len()
    }

    /// Whether the tree holds no points.
    ///
    /// Returns:
    ///     bool: True when the tree is empty.
    fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Removes every point from the tree.
    fn clear(&mut self) {
        self.tree.clear();
    }

    /// Whether an equal point is stored in the tree.
    ///
    /// Args:
    ///     point (object): The object to look for. Non-`Point2D` values return False.
    ///
    /// Returns:
    ///     bool: True when an equal point is stored.
    fn __contains__(&self, point: &Bound<'_, PyAny>) -> bool {
        let Ok(point) = point.extract::<PyPoint2D>() else {
            return false;
        };
        let p: Point2D<PyData> = point.into();
        self.tree.contains(&p)
    }

    /// Whether an equal point is stored in the tree.
    ///
    /// Args:
    ///     point (Point2D): The point to look for.
    ///
    /// Returns:
    ///     bool: True when an equal point is stored.
    fn contains(&self, point: PyPoint2D) -> bool {
        let p: Point2D<PyData> = point.into();
        self.tree.contains(&p)
    }

    /// Finds all points inside a query box.
    ///
    /// Args:
    ///     query (RectangleDict): The box to search, as a dict of x, y, width, height.
    ///
    /// Returns:
    ///     list[Point2D]: All points inside the box.
    fn range_search_bbox(&self, query: PyRectangle) -> Vec<PyPoint2D> {
        self.tree
            .range_search_bbox(&query.0)
            .into_iter()
            .map(|p| p.into())
            .collect()
    }

    /// Saves the tree to a file.
    ///
    /// Args:
    ///     path (str): The path to the file.
    fn save(&self, path: &str) -> PyResult<()> {
        save_tree(&self.tree, TreeKind::RStarTree2D, path)
    }

    /// Loads a tree from a file.
    ///
    /// Warning:
    ///     Point payloads are deserialized with Python's ``pickle`` module, which can execute
    ///     arbitrary code. Only load files from trusted sources.
    ///
    /// Args:
    ///     path (str): The path to the file.
    ///
    /// Returns:
    ///     The loaded tree.
    #[classmethod]
    fn load(_cls: &Bound<PyType>, path: &str) -> PyResult<Self> {
        let tree = load_tree(TreeKind::RStarTree2D, path)?;
        Ok(PyRStarTree2D { tree })
    }
}

#[pyclass(name = "RStarTree3D")]
pub struct PyRStarTree3D {
    tree: RStarTree<Point3D<PyData>>,
}

#[pymethods]
impl PyRStarTree3D {
    #[new]
    fn new(max_entries: usize) -> PyResult<Self> {
        let tree = RStarTree::new(max_entries).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyRStarTree3D { tree })
    }

    fn insert(&mut self, point: PyPoint3D) {
        self.tree.insert(point.into())
    }

    fn insert_bulk(&mut self, points: Vec<PyPoint3D>) {
        let rust_points: Vec<Point3D<PyData>> = points.into_iter().map(|p| p.into()).collect();
        self.tree.insert_bulk(rust_points);
    }

    fn delete(&mut self, point: PyPoint3D) -> bool {
        let p: Point3D<PyData> = point.into();
        self.tree.delete(&p)
    }

    fn range_search(&self, point: PyPoint3D, radius: f64) -> Vec<PyPoint3D> {
        let p: Point3D<PyData> = point.into();
        self.tree
            .range_search::<EuclideanDistance>(&p, radius)
            .into_iter()
            .map(|p| p.into())
            .collect()
    }

    fn knn_search(&self, point: PyPoint3D, k: usize) -> Vec<PyPoint3D> {
        let p: Point3D<PyData> = point.into();
        self.tree
            .knn_search::<EuclideanDistance>(&p, k)
            .into_iter()
            .map(|p| p.into())
            .collect()
    }

    /// Number of points held in the tree.
    fn __len__(&self) -> usize {
        self.tree.len()
    }

    /// Number of points held in the tree.
    ///
    /// Returns:
    ///     int: The number of points.
    fn len(&self) -> usize {
        self.tree.len()
    }

    /// Whether the tree holds no points.
    ///
    /// Returns:
    ///     bool: True when the tree is empty.
    fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Removes every point from the tree.
    fn clear(&mut self) {
        self.tree.clear();
    }

    /// Whether an equal point is stored in the tree.
    ///
    /// Args:
    ///     point (object): The object to look for. Non-`Point3D` values return False.
    ///
    /// Returns:
    ///     bool: True when an equal point is stored.
    fn __contains__(&self, point: &Bound<'_, PyAny>) -> bool {
        let Ok(point) = point.extract::<PyPoint3D>() else {
            return false;
        };
        let p: Point3D<PyData> = point.into();
        self.tree.contains(&p)
    }

    /// Whether an equal point is stored in the tree.
    ///
    /// Args:
    ///     point (Point3D): The point to look for.
    ///
    /// Returns:
    ///     bool: True when an equal point is stored.
    fn contains(&self, point: PyPoint3D) -> bool {
        let p: Point3D<PyData> = point.into();
        self.tree.contains(&p)
    }

    /// Finds all points inside a query box.
    ///
    /// Args:
    ///     query (CubeDict): The box to search, as a dict of x, y, z, width, height, depth.
    ///
    /// Returns:
    ///     list[Point3D]: All points inside the box.
    fn range_search_bbox(&self, query: PyCube) -> Vec<PyPoint3D> {
        self.tree
            .range_search_bbox(&query.0)
            .into_iter()
            .map(|p| p.into())
            .collect()
    }

    /// Saves the tree to a file.
    ///
    /// Args:
    ///     path (str): The path to the file.
    fn save(&self, path: &str) -> PyResult<()> {
        save_tree(&self.tree, TreeKind::RStarTree3D, path)
    }

    /// Loads a tree from a file.
    ///
    /// Warning:
    ///     Point payloads are deserialized with Python's ``pickle`` module, which can execute
    ///     arbitrary code. Only load files from trusted sources.
    ///
    /// Args:
    ///     path (str): The path to the file.
    ///
    /// Returns:
    ///     The loaded tree.
    #[classmethod]
    fn load(_cls: &Bound<PyType>, path: &str) -> PyResult<Self> {
        let tree = load_tree(TreeKind::RStarTree3D, path)?;
        Ok(PyRStarTree3D { tree })
    }
}
