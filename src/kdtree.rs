//! ## Kd‑tree Implementation
//!
//! This module provides a Kd‑tree implementation for indexing of points in 2D and 3D spaces.
//! Points must implement the `KdPoint` trait which provides access to coordinates and distance calculations.
//! The tree supports insertion, k‑nearest neighbor search (kNN), range search, and deletion.
//!
//! ### Example
//!
//! ```
//! use spart::geometry::{EuclideanDistance, Point2D, Point3D};
//! use spart::kdtree::{KdPoint, KdTree};
//!
//! // Create a 2D Kd‑tree and insert some points.
//! let mut tree2d: KdTree<Point2D<()>> = KdTree::new();
//! tree2d.insert(Point2D::new(1.0, 2.0, None)).unwrap();
//! tree2d.insert(Point2D::new(3.0, 4.0, None)).unwrap();
//! let neighbors2d = tree2d.knn_search::<EuclideanDistance>(&Point2D::new(2.0, 3.0, None), 1);
//! assert!(!neighbors2d.is_empty());
//!
//! // Create a 3D Kd‑tree and insert some points.
//! let mut tree3d: KdTree<Point3D<()>> = KdTree::new();
//! tree3d.insert(Point3D::new(1.0, 2.0, 3.0, None)).unwrap();
//! tree3d.insert(Point3D::new(4.0, 5.0, 6.0, None)).unwrap();
//! let neighbors3d = tree3d.knn_search::<EuclideanDistance>(&Point3D::new(2.0, 3.0, 4.0, None), 1);
//! assert!(!neighbors3d.is_empty());
//! ```

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize};
use tracing::info;

use crate::{errors::SpartError, geometry::DistanceMetric, knn::KnnHeap};

/// Trait representing a point that can be stored in the Kd‑tree implementation.
///
/// A type implementing `KdPoint` must provide the number of dimensions
/// and a method to access a coordinate along a given axis.
pub trait KdPoint: Clone + PartialEq + std::fmt::Debug {
    /// Returns the number of dimensions of the point.
    fn dims(&self) -> usize;
    /// Returns the coordinate along the specified axis.
    ///
    /// # Errors
    ///
    /// Returns `SpartError::InvalidDimension` if the axis is invalid.
    fn coord(&self, axis: usize) -> Result<f64, SpartError>;
}

impl<T> KdPoint for crate::geometry::Point2D<T>
where
    T: std::fmt::Debug + Clone + PartialEq,
{
    #[inline]
    fn dims(&self) -> usize {
        2
    }
    #[inline]
    fn coord(&self, axis: usize) -> Result<f64, SpartError> {
        match axis {
            0 => Ok(self.x),
            1 => Ok(self.y),
            _ => Err(SpartError::InvalidDimension {
                requested: axis,
                available: 2,
            }),
        }
    }
}

impl<T> KdPoint for crate::geometry::Point3D<T>
where
    T: std::fmt::Debug + Clone + PartialEq,
{
    #[inline]
    fn dims(&self) -> usize {
        3
    }
    #[inline]
    fn coord(&self, axis: usize) -> Result<f64, SpartError> {
        match axis {
            0 => Ok(self.x),
            1 => Ok(self.y),
            2 => Ok(self.z),
            _ => Err(SpartError::InvalidDimension {
                requested: axis,
                available: 3,
            }),
        }
    }
}

/// How lopsided a subtree may get before it is rebuilt.
///
/// A subtree is rebuilt when one of its children holds more than `REBUILD_RATIO_NUM /
/// REBUILD_RATIO_DEN` of it. Keeping every subtree within that ratio bounds the height of the tree at
/// `log(n) / log(3/2)`, which is what stops sorted input from degenerating into a linked list.
/// Inserting ascending coordinates used to build a tree of depth *n*, and every recursive walk over
/// it (search, and dropping the tree itself) overflowed the stack somewhere past 50k points.
const REBUILD_RATIO_NUM: usize = 2;
const REBUILD_RATIO_DEN: usize = 3;

/// Subtrees smaller than this are never rebuilt: they can only contribute a couple of levels, and
/// rebuilding them would cost more than it saves.
const REBUILD_MIN_SIZE: usize = 8;

/// A node in the Kd‑tree containing a point and references to its children.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
struct KdNode<P: KdPoint> {
    point: P,
    left: Option<Box<KdNode<P>>>,
    right: Option<Box<KdNode<P>>>,
    /// Number of nodes in this subtree, including this one. Maintained by every insert and delete
    /// so the balance condition can be checked without walking the subtree.
    size: usize,
}

impl<P: KdPoint> KdNode<P> {
    /// Creates a new Kd‑tree node with the given point.
    fn new(point: P) -> Self {
        KdNode {
            point,
            left: None,
            right: None,
            size: 1,
        }
    }

    fn child_size(child: &Option<Box<KdNode<P>>>) -> usize {
        child.as_ref().map_or(0, |node| node.size)
    }

    /// Recomputes `size` from the children. Call after either child changes.
    fn update_size(&mut self) {
        self.size = 1 + Self::child_size(&self.left) + Self::child_size(&self.right);
    }

    /// Whether this subtree is lopsided enough to be worth rebuilding.
    fn is_unbalanced(&self) -> bool {
        if self.size < REBUILD_MIN_SIZE {
            return false;
        }
        let heaviest = Self::child_size(&self.left).max(Self::child_size(&self.right));
        heaviest * REBUILD_RATIO_DEN > self.size * REBUILD_RATIO_NUM
    }
}

/// Kd‑tree for points implementing `KdPoint`.
///
/// The tree stores points in k‑dimensional space (where `k` is provided during creation)
/// and supports insertion, k‑nearest neighbor search, range search, and deletion.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct KdTree<P: KdPoint> {
    root: Option<Box<KdNode<P>>>,
    k: Option<usize>,
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct KdTreeRaw<P: KdPoint> {
    root: Option<Box<KdNode<P>>>,
    k: Option<usize>,
}

#[cfg(feature = "serde")]
impl<'de, P> Deserialize<'de> for KdTree<P>
where
    P: KdPoint + Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = KdTreeRaw::<P>::deserialize(deserializer)?;
        if raw.k == Some(0) {
            return Err(serde::de::Error::custom(
                "KdTree dimension must be greater than zero",
            ));
        }
        if let Some(root) = raw.root.as_deref() {
            let Some(dims) = raw.k else {
                return Err(serde::de::Error::custom(
                    "non-empty KdTree must specify a dimension",
                ));
            };
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                if node.point.dims() != dims {
                    return Err(serde::de::Error::custom(format!(
                        "KdTree point dimension {} does not match tree dimension {}",
                        node.point.dims(),
                        dims
                    )));
                }
                let expected_size = 1usize
                    .checked_add(KdNode::child_size(&node.left))
                    .and_then(|s| s.checked_add(KdNode::child_size(&node.right)));
                if expected_size != Some(node.size) {
                    return Err(serde::de::Error::custom(
                        "KdTree node subtree size is inconsistent",
                    ));
                }
                if let Some(left) = node.left.as_deref() {
                    stack.push(left);
                }
                if let Some(right) = node.right.as_deref() {
                    stack.push(right);
                }
            }
        }
        Ok(KdTree {
            root: raw.root,
            k: raw.k,
        })
    }
}

impl<P: KdPoint> Default for KdTree<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: KdPoint> KdTree<P> {
    /// Creates a new, empty Kd-tree.
    pub fn new() -> Self {
        KdTree {
            root: None,
            k: None,
        }
    }

    /// Creates a new, empty Kd-tree with the specified dimension.
    pub fn with_dimension(k: usize) -> Self {
        KdTree {
            root: None,
            k: Some(k),
        }
    }

    /// Number of points held in the tree.
    pub fn len(&self) -> usize {
        self.root.as_ref().map_or(0, |node| node.size)
    }

    /// Whether the tree holds no points.
    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// Removes every point, keeping the dimension the tree was built with.
    pub fn clear(&mut self) {
        self.root = None;
    }

    /// Collects the points inside the axis-aligned box given as per-axis `lo` and `hi` bounds.
    ///
    /// Generic over the number of axes so the 2D and 3D box queries share one traversal.
    fn bbox_search_rec<'a>(
        node: &'a Option<Box<KdNode<P>>>,
        lo: &[f64],
        hi: &[f64],
        axis: usize,
        found: &mut Vec<&'a P>,
    ) {
        let Some(n) = node else {
            return;
        };
        let axes = lo.len();
        let inside = (0..axes).all(|a| {
            let c = n.point.coord(a).unwrap_or(f64::NAN);
            lo[a] <= c && c <= hi[a]
        });
        if inside {
            found.push(&n.point);
        }

        let next_axis = if axis + 1 == axes { 0 } else { axis + 1 };
        let node_coord = n.point.coord(axis).unwrap_or(f64::NAN);
        // Left holds coordinates below the node's, right holds those at or above it.
        // If `node_coord` is NaN, finite points may sit in either subtree, so visit both.
        if node_coord.is_nan() {
            Self::bbox_search_rec(&n.left, lo, hi, next_axis, found);
            Self::bbox_search_rec(&n.right, lo, hi, next_axis, found);
        } else {
            if lo[axis] <= node_coord {
                Self::bbox_search_rec(&n.left, lo, hi, next_axis, found);
            }
            if node_coord <= hi[axis] {
                Self::bbox_search_rec(&n.right, lo, hi, next_axis, found);
            }
        }
    }

    /// Returns true if the exact point exists in the tree.
    pub fn contains(&self, point: &P) -> bool {
        let k = match self.k {
            Some(k) if k > 0 => k,
            _ => return false,
        };
        if point.dims() != k {
            return false;
        }
        Self::contains_rec(&self.root, point, 0, k)
    }

    fn contains_rec(node: &Option<Box<KdNode<P>>>, point: &P, axis: usize, k: usize) -> bool {
        match node {
            None => false,
            Some(n) => {
                if n.point == *point {
                    return true;
                }
                let next_axis = if axis + 1 == k { 0 } else { axis + 1 };
                let p_coord = point
                    .coord(axis)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                let c_coord = n
                    .point
                    .coord(axis)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                if p_coord < c_coord {
                    Self::contains_rec(&n.left, point, next_axis, k)
                } else if p_coord > c_coord {
                    Self::contains_rec(&n.right, point, next_axis, k)
                } else {
                    // Equal on this axis, could be in either subtree.
                    Self::contains_rec(&n.right, point, next_axis, k)
                        || Self::contains_rec(&n.left, point, next_axis, k)
                }
            }
        }
    }

    /// Inserts a point into the Kd‑tree.
    ///
    /// If the tree is empty, the dimension of the tree is set to the dimension of the point.
    ///
    /// # Arguments
    ///
    /// * `point` - The point to insert.
    ///
    /// # Errors
    ///
    /// Returns `SpartError::DimensionMismatch` if the point's dimension does not match
    /// the dimension of the tree, or `SpartError::InvalidDimension` if the dimension is zero.
    pub fn insert(&mut self, point: P) -> Result<(), SpartError> {
        let k = match self.k {
            Some(0) => {
                return Err(SpartError::InvalidDimension {
                    requested: 0,
                    available: 0,
                });
            }
            Some(k) => {
                if point.dims() != k {
                    return Err(SpartError::DimensionMismatch {
                        expected: k,
                        actual: point.dims(),
                    });
                }
                k
            }
            None => {
                let k = point.dims();
                if k == 0 {
                    return Err(SpartError::InvalidDimension {
                        requested: 0,
                        available: 0,
                    });
                }
                self.k = Some(k);
                k
            }
        };
        info!("Inserting point: {:?}", point);
        self.root = Some(Self::insert_rec(self.root.take(), point.clone(), 0, k));
        Self::rebalance_along_path(&mut self.root, &point, k);
        Ok(())
    }

    /// Restores the balance condition after the search path towards `point` changed.
    ///
    /// Walks down that path, finds the highest subtree whose children have become too lopsided, and
    /// rebuilds it as a perfectly balanced subtree. Rebuilding the *highest* offender is what leaves
    /// no violation behind on the path, and since only nodes on the path changed size, the condition
    /// then holds everywhere again.
    fn rebalance_along_path(root: &mut Option<Box<KdNode<P>>>, point: &P, k: usize) {
        // Locate the offender first, so the walk that rebuilds it does not need to hold a borrow.
        let mut target_depth = None;
        let mut current = &*root;
        let mut depth = 0;
        while let Some(node) = current {
            if node.is_unbalanced() {
                target_depth = Some(depth);
                break;
            }
            current = if Self::goes_left(point, &node.point, depth % k) {
                &node.left
            } else {
                &node.right
            };
            depth += 1;
        }

        let Some(target_depth) = target_depth else {
            return;
        };

        let mut current = root;
        for depth in 0..target_depth {
            let Some(node) = current.as_mut() else {
                return;
            };
            current = if Self::goes_left(point, &node.point, depth % k) {
                &mut node.left
            } else {
                &mut node.right
            };
        }

        let mut points = Vec::new();
        Self::collect_points(current, &mut points);
        *current = Self::insert_bulk_rec(&mut points, target_depth, k);
    }

    /// Restores the balance condition along an explicit root-to-leaf path recorded bottom-up
    /// (`true` for left, `false` for right).
    ///
    /// Deletions can modify a path that `goes_left(point, ...)` would not follow: deleting an
    /// interior node replaces it with a successor from a child subtree, and deleting an equal-axis
    /// point stored in a left subtree descends left rather than right. Rebalancing along the exact
    /// path modified by `delete_rec` ensures the highest unbalanced ancestor is always rebuilt.
    fn rebalance_along_directions(
        root: &mut Option<Box<KdNode<P>>>,
        path_bottom_up: &[bool],
        k: usize,
    ) {
        let mut target_depth = None;
        let mut current = &*root;
        let mut depth = 0;
        let mut dirs = path_bottom_up.iter().rev();
        while let Some(node) = current {
            if node.is_unbalanced() {
                target_depth = Some(depth);
                break;
            }
            let Some(&go_left) = dirs.next() else {
                break;
            };
            current = if go_left { &node.left } else { &node.right };
            depth += 1;
        }

        let Some(target_depth) = target_depth else {
            return;
        };

        let mut current = root;
        for &go_left in path_bottom_up.iter().rev().take(target_depth) {
            let Some(node) = current.as_mut() else {
                return;
            };
            current = if go_left {
                &mut node.left
            } else {
                &mut node.right
            };
        }

        let mut points = Vec::new();
        Self::collect_points(current, &mut points);
        *current = Self::insert_bulk_rec(&mut points, target_depth, k);
    }

    /// Whether `point` belongs in the left subtree of a node holding `pivot` split on `axis`.
    ///
    /// Mirrors the comparison used by `insert_rec`, so the two always walk the same path.
    fn goes_left(point: &P, pivot: &P, axis: usize) -> bool {
        let p = point.coord(axis).unwrap_or(f64::NAN);
        let c = pivot.coord(axis).unwrap_or(f64::NAN);
        p < c
    }

    /// Inserts a bulk of points into the Kd-tree.
    ///
    /// # Arguments
    ///
    /// * `points` - The points to insert. This method takes ownership of the vector
    ///   to avoid mutating the caller's data (e.g., reordering during bulk build).
    ///
    /// # Errors
    ///
    /// Returns `SpartError::DimensionMismatch` if the points have inconsistent dimensions
    /// or conflict with the tree's dimension, or `SpartError::InvalidDimension` if the
    /// dimension is zero.
    pub fn insert_bulk(&mut self, mut points: Vec<P>) -> Result<(), SpartError> {
        if points.is_empty() {
            return Ok(());
        }
        // Validate before touching any state, so a rejected batch leaves the tree exactly as it was.
        let k = self.k.unwrap_or_else(|| points[0].dims());
        if k == 0 {
            return Err(SpartError::InvalidDimension {
                requested: 0,
                available: 0,
            });
        }
        for p in &points {
            if p.dims() != k {
                return Err(SpartError::DimensionMismatch {
                    expected: k,
                    actual: p.dims(),
                });
            }
        }
        self.k = Some(k);

        if self.root.is_some() {
            let mut existing = Vec::new();
            Self::collect_points(&self.root, &mut existing);
            points.extend(existing);
        }

        // Pass k explicitly to avoid unwraps inside recursion
        self.root = Self::insert_bulk_rec(&mut points[..], 0, k);
        Ok(())
    }

    fn collect_points(node: &Option<Box<KdNode<P>>>, result: &mut Vec<P>) {
        if let Some(n) = node {
            result.push(n.point.clone());
            Self::collect_points(&n.left, result);
            Self::collect_points(&n.right, result);
        }
    }

    /// Builds a balanced subtree from `points` by splitting on the median of each axis in turn.
    fn insert_bulk_rec(points: &mut [P], depth: usize, k: usize) -> Option<Box<KdNode<P>>> {
        if points.is_empty() {
            return None;
        }

        let axis = depth % k;
        let median_idx = points.len() / 2;
        // Partitioning around the median is enough; a full sort at every level would make the
        // build O(n log^2 n) for no benefit.
        points.select_nth_unstable_by(median_idx, |a, b| {
            let ac = a.coord(axis).unwrap_or(f64::NAN);
            let bc = b.coord(axis).unwrap_or(f64::NAN);
            ac.total_cmp(&bc)
        });

        let mut node = KdNode::new(points[median_idx].clone());
        let (left_slice, right_slice) = points.split_at_mut(median_idx);
        let right_slice = &mut right_slice[1..];

        node.left = Self::insert_bulk_rec(left_slice, depth + 1, k);
        node.right = Self::insert_bulk_rec(right_slice, depth + 1, k);
        node.update_size();

        Some(Box::new(node))
    }

    fn insert_rec(
        node: Option<Box<KdNode<P>>>,
        point: P,
        depth: usize,
        k: usize,
    ) -> Box<KdNode<P>> {
        if let Some(mut current) = node {
            if Self::goes_left(&point, &current.point, depth % k) {
                current.left = Some(Self::insert_rec(current.left.take(), point, depth + 1, k));
            } else {
                current.right = Some(Self::insert_rec(current.right.take(), point, depth + 1, k));
            }
            current.update_size();
            current
        } else {
            Box::new(KdNode::new(point))
        }
    }

    /// Performs a k‑nearest neighbor search for the given target point.
    ///
    /// # Arguments
    ///
    /// * `target` - The point to search around.
    /// * `k_neighbors` - The number of nearest neighbors to retrieve.
    ///
    /// # Returns
    ///
    /// A vector of the nearest points, ordered from nearest to farthest.
    pub fn knn_search<'a, M: DistanceMetric<P>>(
        &'a self,
        target: &P,
        k_neighbors: usize,
    ) -> Vec<&'a P> {
        // A search for no neighbors has no work to do. `KnnHeap::worst` also fails every prune test
        // when k is zero, but the traversal still descends the near side to reach it.
        if k_neighbors == 0 {
            return Vec::new();
        }
        let k = match self.k {
            Some(k) if k > 0 => k,
            _ => return Vec::new(),
        };
        if target.dims() != k {
            return Vec::new();
        }
        info!(
            "Performing k\u{2011}NN search for target {:?} with k={}",
            target, k_neighbors
        );
        let mut heap = KnnHeap::new(k_neighbors);
        Self::knn_search_rec::<M>(&self.root, target, 0, k, &mut heap);
        heap.into_sorted_vec()
    }

    fn knn_search_rec<'a, M: DistanceMetric<P>>(
        node: &'a Option<Box<KdNode<P>>>,
        target: &P,
        axis: usize,
        k: usize,
        heap: &mut KnnHeap<&'a P>,
    ) {
        let Some(n) = node else {
            return;
        };
        heap.offer(M::distance_sq(target, &n.point), &n.point);

        let next_axis = if axis + 1 == k { 0 } else { axis + 1 };
        let target_coord = target.coord(axis).unwrap_or(f64::NAN);
        let node_coord = n.point.coord(axis).unwrap_or(f64::NAN);
        let (near, far) = if target_coord < node_coord {
            (&n.left, &n.right)
        } else {
            (&n.right, &n.left)
        };

        Self::knn_search_rec::<M>(near, target, next_axis, k, heap);
        // The far side can only help if the splitting plane itself is closer than the worst kept
        // distance. `worst` is infinite while the heap has room, so the far side is always visited
        // until k items have been found.
        let plane_distance = target_coord - node_coord;
        if !heap.is_full()
            || plane_distance.is_nan()
            || plane_distance * plane_distance < heap.worst()
        {
            Self::knn_search_rec::<M>(far, target, next_axis, k, heap);
        }
    }

    /// Performs a range search, returning all points within the specified radius of the center.
    ///
    /// # Arguments
    ///
    /// * `center` - The center of the search.
    /// * `radius` - The search radius.
    ///
    /// # Returns
    ///
    /// A vector of points within the specified radius.
    pub fn range_search<'a, M: DistanceMetric<P>>(&'a self, center: &P, radius: f64) -> Vec<&'a P> {
        info!("Finding points within radius {} of {:?}", radius, center);
        // Squaring the radius would turn a negative one into a positive threshold, and a NaN
        // radius covers no points.
        if radius.is_nan() || radius < 0.0 {
            return Vec::new();
        }
        let k = match self.k {
            Some(k) if k > 0 => k,
            _ => return Vec::new(),
        };
        if center.dims() != k {
            return Vec::new();
        }
        let mut found = Vec::new();
        let radius_sq = radius * radius;
        Self::range_search_rec::<M>(&self.root, center, radius_sq, 0, k, &mut found);
        found
    }

    fn range_search_rec<'a, M: DistanceMetric<P>>(
        node: &'a Option<Box<KdNode<P>>>,
        center: &P,
        radius_sq: f64,
        axis: usize,
        k: usize,
        found: &mut Vec<&'a P>,
    ) {
        if let Some(n) = node {
            let dist_sq = M::distance_sq(center, &n.point);
            if dist_sq <= radius_sq {
                found.push(&n.point);
            }
            let next_axis = if axis + 1 == k { 0 } else { axis + 1 };
            let center_coord = center
                .coord(axis)
                .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
            let node_coord = n
                .point
                .coord(axis)
                .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
            let diff = center_coord - node_coord;
            let diff_sq = diff * diff;
            // Prune only when the squared axis difference strictly exceeds `radius_sq`, so pruning
            // matches `EuclideanDistance::distance_sq` rounding and never drops subtrees under a
            // NaN splitting coordinate.
            let visit_left = !(center_coord > node_coord && diff_sq > radius_sq);
            let visit_right = !(center_coord < node_coord && diff_sq > radius_sq);
            if visit_left {
                Self::range_search_rec::<M>(&n.left, center, radius_sq, next_axis, k, found);
            }
            if visit_right {
                Self::range_search_rec::<M>(&n.right, center, radius_sq, next_axis, k, found);
            }
        }
    }

    /// Deletes a point from the Kd‑tree.
    ///
    /// # Arguments
    ///
    /// * `point` - The point to delete.
    ///
    /// # Returns
    ///
    /// `true` if the point was found and deleted, otherwise `false`.
    pub fn delete(&mut self, point: &P) -> bool {
        if self.root.is_none() {
            return false;
        }
        info!("Attempting to delete point: {:?}", point);
        let k = match self.k {
            Some(k) if k > 0 => k,
            _ => return false,
        };
        if point.dims() != k {
            return false;
        }
        let mut path = Vec::new();
        let (new_root, deleted) = Self::delete_rec(self.root.take(), point, 0, k, &mut path);
        self.root = new_root;
        // The dimension stays as it is. Clearing it when the tree empties would silently let the
        // next insert establish a different dimension, discarding an explicit `with_dimension`.
        if deleted {
            Self::rebalance_along_directions(&mut self.root, &path, k);
        }
        deleted
    }

    fn delete_rec(
        node: Option<Box<KdNode<P>>>,
        point: &P,
        depth: usize,
        k: usize,
        path: &mut Vec<bool>,
    ) -> (Option<Box<KdNode<P>>>, bool) {
        match node {
            None => (None, false),
            Some(mut current) => {
                let axis = depth % k;
                if current.point == *point {
                    // Delete a single instance: replace with successor from right subtree if available,
                    // otherwise promote left subtree, or remove leaf.
                    if let Some(right_subtree) = current.right.take() {
                        let successor = Self::find_min(&right_subtree, axis, depth + 1, k).clone();
                        let (new_right, _) =
                            Self::delete_rec(Some(right_subtree), &successor, depth + 1, k, path);
                        current.point = successor;
                        current.right = new_right;
                        current.update_size();
                        path.push(false);
                        (Some(current), true)
                    } else if let Some(left_subtree) = current.left.take() {
                        // Replace with min from left subtree on current axis, then delete that min
                        let successor = Self::find_min(&left_subtree, axis, depth + 1, k).clone();
                        let (mut new_left, _) =
                            Self::delete_rec(Some(left_subtree), &successor, depth + 1, k, path);
                        current.point = successor;
                        // The promoted point is the minimum of the old left subtree along this axis,
                        // so every point left over is >= it: the standard kd-tree move is to hang
                        // that subtree off the right, where the invariant now holds.
                        current.right = new_left.take();
                        current.left = None;
                        current.update_size();
                        path.push(false);
                        (Some(current), true)
                    } else {
                        (None, true)
                    }
                } else {
                    let p_coord = point
                        .coord(axis)
                        .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                    let c_coord = current
                        .point
                        .coord(axis)
                        .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));

                    if p_coord < c_coord {
                        let (new_left, deleted) =
                            Self::delete_rec(current.left.take(), point, depth + 1, k, path);
                        current.left = new_left;
                        current.update_size();
                        if deleted {
                            path.push(true);
                        }
                        (Some(current), deleted)
                    } else if p_coord > c_coord {
                        let (new_right, deleted) =
                            Self::delete_rec(current.right.take(), point, depth + 1, k, path);
                        current.right = new_right;
                        current.update_size();
                        if deleted {
                            path.push(false);
                        }
                        (Some(current), deleted)
                    } else {
                        // Equal on this axis (or NaN) but not equal overall: the point could be in
                        // either subtree. Search right first, then left if not found.
                        let (new_right, deleted_right) =
                            Self::delete_rec(current.right.take(), point, depth + 1, k, path);
                        current.right = new_right;
                        if deleted_right {
                            current.update_size();
                            path.push(false);
                            (Some(current), true)
                        } else {
                            let (new_left, deleted_left) =
                                Self::delete_rec(current.left.take(), point, depth + 1, k, path);
                            current.left = new_left;
                            current.update_size();
                            if deleted_left {
                                path.push(true);
                            }
                            (Some(current), deleted_left)
                        }
                    }
                }
            }
        }
    }

    fn find_min(node: &KdNode<P>, d: usize, depth: usize, k: usize) -> &P {
        let axis = depth % k;
        let mut min = &node.point;

        if axis == d {
            if let Some(ref left) = node.left {
                let left_min = Self::find_min(left, d, depth + 1, k);
                let left_c = left_min
                    .coord(d)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                let min_c = min
                    .coord(d)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                if left_c < min_c {
                    min = left_min;
                }
            }
        } else {
            if let Some(ref left) = node.left {
                let left_min = Self::find_min(left, d, depth + 1, k);
                let left_c = left_min
                    .coord(d)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                let min_c = min
                    .coord(d)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                if left_c < min_c {
                    min = left_min;
                }
            }
            if let Some(ref right) = node.right {
                let right_min = Self::find_min(right, d, depth + 1, k);
                let right_c = right_min
                    .coord(d)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                let min_c = min
                    .coord(d)
                    .unwrap_or_else(|_| unreachable!("axis computed from dims, must be valid"));
                if right_c < min_c {
                    min = right_min;
                }
            }
        }
        min
    }
}

impl<T: std::fmt::Debug + Clone + PartialEq> KdTree<crate::geometry::Point2D<T>> {
    /// Performs a range search over a query rectangle, returning every point inside it.
    pub fn range_search_bbox(
        &self,
        query: &crate::geometry::Rectangle,
    ) -> Vec<&crate::geometry::Point2D<T>> {
        let lo = [query.x, query.y];
        let hi = [query.x + query.width, query.y + query.height];
        // Every other query checks the tree's dimension before traversing; the box query rotates its
        // axis off `lo.len()`, so make sure the two agree.
        if self.k.is_some_and(|k| k != lo.len()) {
            return Vec::new();
        }
        if !lo.iter().zip(hi.iter()).all(|(l, h)| l <= h) {
            return Vec::new();
        }
        let mut found = Vec::new();
        Self::bbox_search_rec(&self.root, &lo, &hi, 0, &mut found);
        found
    }
}

impl<T: std::fmt::Debug + Clone + PartialEq> KdTree<crate::geometry::Point3D<T>> {
    /// Performs a range search over a query cube, returning every point inside it.
    pub fn range_search_bbox(
        &self,
        query: &crate::geometry::Cube,
    ) -> Vec<&crate::geometry::Point3D<T>> {
        let lo = [query.x, query.y, query.z];
        let hi = [
            query.x + query.width,
            query.y + query.height,
            query.z + query.depth,
        ];
        // Every other query checks the tree's dimension before traversing; the box query rotates its
        // axis off `lo.len()`, so make sure the two agree.
        if self.k.is_some_and(|k| k != lo.len()) {
            return Vec::new();
        }
        if !lo.iter().zip(hi.iter()).all(|(l, h)| l <= h) {
            return Vec::new();
        }
        let mut found = Vec::new();
        Self::bbox_search_rec(&self.root, &lo, &hi, 0, &mut found);
        found
    }
}

/// Writes the [`SpatialIndex`](crate::index::SpatialIndex) impl for one Kd-tree point dimension.
///
/// Both impls are pure delegation and differ only in the point and volume names.
macro_rules! impl_kdtree_spatial_index {
    ($point:ident, $volume:ident) => {
        impl<T: std::fmt::Debug + Clone + PartialEq> crate::index::SpatialIndex
            for KdTree<crate::geometry::$point<T>>
        {
            type Item = crate::geometry::$point<T>;
            type Volume = crate::geometry::$volume;

            fn len(&self) -> usize {
                KdTree::len(self)
            }

            fn clear(&mut self) {
                KdTree::clear(self);
            }

            fn contains(&self, item: &Self::Item) -> bool {
                KdTree::contains(self, item)
            }

            /// Always `Ok(true)` on success; the Kd-tree has no boundary to fall outside of.
            fn insert(&mut self, item: Self::Item) -> Result<bool, SpartError> {
                KdTree::insert(self, item).map(|()| true)
            }

            fn insert_bulk(&mut self, items: Vec<Self::Item>) -> Result<usize, SpartError> {
                let count = items.len();
                KdTree::insert_bulk(self, items).map(|()| count)
            }

            fn delete(&mut self, item: &Self::Item) -> bool {
                KdTree::delete(self, item)
            }

            fn knn_search<M: DistanceMetric<Self::Item>>(
                &self,
                query: &Self::Item,
                k: usize,
            ) -> Vec<&Self::Item> {
                KdTree::knn_search::<M>(self, query, k)
            }

            fn range_search<M: DistanceMetric<Self::Item>>(
                &self,
                query: &Self::Item,
                radius: f64,
            ) -> Vec<&Self::Item> {
                KdTree::range_search::<M>(self, query, radius)
            }

            fn range_search_bbox(&self, query: &Self::Volume) -> Vec<&Self::Item> {
                <KdTree<crate::geometry::$point<T>>>::range_search_bbox(self, query)
            }
        }
    };
}

impl_kdtree_spatial_index!(Point2D, Rectangle);
impl_kdtree_spatial_index!(Point3D, Cube);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{EuclideanDistance, Point2D, Point3D};

    #[test]
    fn test_insert_bulk_consecutive_preserves_points() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let first = vec![
            Point2D::new(1.0, 1.0, Some("A")),
            Point2D::new(2.0, 2.0, Some("B")),
        ];
        let second = vec![
            Point2D::new(3.0, 3.0, Some("C")),
            Point2D::new(4.0, 4.0, Some("D")),
        ];

        tree.insert_bulk(first.clone()).unwrap();
        tree.insert_bulk(second.clone()).unwrap();

        for p in first.into_iter().chain(second) {
            assert!(tree.contains(&p));
        }

        let target = Point2D::new(2.5, 2.5, None::<&str>);
        let knn = tree.knn_search::<EuclideanDistance>(&target, 4);
        assert_eq!(knn.len(), 4);
    }

    #[test]
    fn test_insert_bulk_dimension_mismatch() {
        let mut tree: KdTree<Point2D<()>> = KdTree::with_dimension(3);
        let points = vec![Point2D::new(1.0, 2.0, None)];
        let result = tree.insert_bulk(points);
        assert!(matches!(
            result,
            Err(SpartError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn test_dimension_inference() {
        let mut tree: KdTree<Point2D<()>> = KdTree::new();
        let p = Point2D::new(1.0, 2.0, None);
        tree.insert(p).unwrap();
        let p2 = Point2D::new(3.0, 4.0, None);
        assert!(tree.insert(p2).is_ok());
    }

    #[test]
    fn test_empty_tree_queries() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let target = Point2D::new(1.0, 2.0, None::<&str>);

        let knn_results = tree.knn_search::<EuclideanDistance>(&target, 5);
        assert!(knn_results.is_empty());

        let range_results = tree.range_search::<EuclideanDistance>(&target, 10.0);
        assert!(range_results.is_empty());

        assert!(!tree.delete(&target));
    }

    #[test]
    fn test_knn_edge_cases() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let points = vec![
            Point2D::new(0.0, 0.0, Some("A")),
            Point2D::new(1.0, 1.0, Some("B")),
            Point2D::new(2.0, 2.0, Some("C")),
        ];
        let num_points = points.len();
        tree.insert_bulk(points).unwrap();

        let target = Point2D::new(0.5, 0.5, None::<&str>);
        let knn_results = tree.knn_search::<EuclideanDistance>(&target, 0);
        assert!(knn_results.is_empty());

        let knn_results = tree.knn_search::<EuclideanDistance>(&target, num_points + 5);
        assert_eq!(knn_results.len(), num_points);
    }

    /// Every other tree rejects a negative radius; squaring it here used to make it behave like a
    /// positive one, so a negative radius silently returned neighbors.
    #[test]
    fn test_range_search_negative_radius_empty() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let target = Point2D::new(5.0, 5.0, Some("T"));
        tree.insert(target.clone()).unwrap();
        tree.insert(Point2D::new(5.2, 5.0, Some("N"))).unwrap();

        assert!(
            tree.range_search::<EuclideanDistance>(&target, -1.0)
                .is_empty()
        );
    }

    #[test]
    fn test_range_zero_radius_exact_match() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let target = Point2D::new(10.0, 10.0, Some("A"));
        tree.insert(target.clone()).unwrap();
        tree.insert(Point2D::new(11.0, 11.0, Some("B"))).unwrap();

        let results = tree.range_search::<EuclideanDistance>(&target, 0.0);
        assert_eq!(results.len(), 1);
        assert_eq!(*results[0], target);
    }

    #[test]
    fn test_duplicates_delete_one() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let p1 = Point2D::new(10.0, 10.0, Some("A"));
        let p2 = Point2D::new(10.0, 10.0, Some("A"));
        tree.insert(p1.clone()).unwrap();
        tree.insert(p2.clone()).unwrap();

        let target = Point2D::new(10.0, 10.0, None::<&str>);
        let results = tree.knn_search::<EuclideanDistance>(&target, 2);
        assert_eq!(results.len(), 2);

        assert!(tree.delete(&p1));

        let results_after_delete = tree.knn_search::<EuclideanDistance>(&target, 2);
        assert_eq!(results_after_delete.len(), 1);
    }

    #[test]
    fn test_delete_many() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let points = [
            Point2D::new(1.0, 2.0, Some("A")),
            Point2D::new(3.0, 4.0, Some("B")),
            Point2D::new(-1.0, -2.0, Some("C")),
            Point2D::new(1.5, 3.2, Some("D")),
            Point2D::new(0.5, 2.0, Some("E")),
            Point2D::new(0.25, 2.0, Some("F")),
            Point2D::new(0.5, 1.0, Some("G")),
        ];

        for p in points.clone() {
            tree.insert(p).unwrap();
        }

        for p in &points {
            assert!(tree.delete(p));
            let knn_after = tree.knn_search::<EuclideanDistance>(p, 2);
            for pt in &knn_after {
                assert_ne!(pt.data, p.data);
            }
        }
    }

    #[test]
    fn test_delete_same_coords_different_data() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let p1 = Point2D::new(10.0, 10.0, Some("A"));
        let p2 = Point2D::new(10.0, 10.0, Some("B"));
        let p3 = Point2D::new(10.0, 10.0, Some("C"));
        tree.insert(p1.clone()).unwrap();
        tree.insert(p2.clone()).unwrap();
        tree.insert(p3.clone()).unwrap();

        assert!(tree.delete(&p2));
        assert!(tree.contains(&p1));
        assert!(tree.contains(&p3));
        assert!(!tree.contains(&p2));

        let tgt = Point2D::new(10.0, 10.0, None::<&str>);
        let res = tree.knn_search::<EuclideanDistance>(&tgt, 3);
        assert_eq!(res.len(), 2);
        for r in res {
            assert_ne!(r.data, Some("B"));
        }
    }

    #[test]
    fn test_delete_nonexistent_with_equal_axis() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let a = Point2D::new(1.0, 0.0, Some("A"));
        let b = Point2D::new(1.0, 1.0, Some("B"));
        let c = Point2D::new(1.0, -1.0, Some("C"));
        tree.insert(a.clone()).unwrap();
        tree.insert(b.clone()).unwrap();
        tree.insert(c.clone()).unwrap();

        let not_present = Point2D::new(1.0, 2.0, Some("X"));
        assert!(!tree.delete(&not_present));
        assert!(tree.contains(&a));
        assert!(tree.contains(&b));
        assert!(tree.contains(&c));
    }

    #[test]
    fn test_delete_root_with_only_left() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let root = Point2D::new(5.0, 5.0, Some("R"));
        let l1 = Point2D::new(2.0, 2.0, Some("L1"));
        let l2 = Point2D::new(1.0, 1.0, Some("L2"));
        tree.insert(root.clone()).unwrap();
        tree.insert(l1.clone()).unwrap();
        tree.insert(l2.clone()).unwrap();

        assert!(tree.delete(&root));
        assert!(!tree.contains(&root));
        assert!(tree.contains(&l1));
        assert!(tree.contains(&l2));

        assert!(tree.delete(&l1));
        assert!(tree.contains(&l2));
    }

    #[test]
    fn test_delete_all_and_reinsert() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let pts = [
            Point2D::new(0.0, 0.0, Some("A")),
            Point2D::new(1.0, 1.0, Some("B")),
            Point2D::new(-1.0, -1.0, Some("C")),
        ];
        for p in pts.iter().cloned() {
            tree.insert(p).unwrap();
        }

        for p in &pts {
            assert!(tree.delete(p));
        }
        for p in &pts {
            assert!(!tree.delete(p));
        }

        let new_pts = [
            Point2D::new(2.0, 2.0, Some("D")),
            Point2D::new(3.0, 3.0, Some("E")),
        ];
        for p in new_pts.iter().cloned() {
            tree.insert(p).unwrap();
        }

        let tgt = Point2D::new(2.1, 2.1, None::<&str>);
        let res = tree.knn_search::<EuclideanDistance>(&tgt, 2);
        assert_eq!(res.len(), 2);
    }

    #[test]
    fn test_delete_many_equal_on_axis() {
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let pts = [
            Point2D::new(0.0, 0.0, Some("A")),
            Point2D::new(0.0, 1.0, Some("B")),
            Point2D::new(0.0, 2.0, Some("C")),
            Point2D::new(0.0, 3.0, Some("D")),
            Point2D::new(0.0, -1.0, Some("E")),
        ];
        for p in pts.iter().cloned() {
            tree.insert(p).unwrap();
        }

        for p in &pts {
            assert!(tree.delete(p));
            assert!(!tree.contains(p));
        }

        let tgt = Point2D::new(0.0, 0.0, None::<&str>);
        let res = tree.knn_search::<EuclideanDistance>(&tgt, 1);
        assert!(res.is_empty());
    }

    #[test]
    fn test_insert_bulk_3d_smoke() {
        let mut tree: KdTree<Point3D<&str>> = KdTree::new();
        let points = vec![
            Point3D::new(1.0, 2.0, 3.0, Some("A")),
            Point3D::new(4.0, 5.0, 6.0, Some("B")),
        ];
        tree.insert_bulk(points).unwrap();
        let target = Point3D::new(2.0, 3.0, 4.0, None::<&str>);
        let results = tree.knn_search::<EuclideanDistance>(&target, 1);
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn test_insert_bulk_empty_is_ok() {
        let mut tree: KdTree<Point2D<i32>> = KdTree::new();
        let result = tree.insert_bulk(Vec::new());
        assert!(result.is_ok());
    }

    #[test]
    fn test_knn_dimension_mismatch_returns_empty() {
        let tree: KdTree<Point2D<&str>> = KdTree::with_dimension(3);
        let target = Point2D::new(1.0, 2.0, None::<&str>);
        let results = tree.knn_search::<EuclideanDistance>(&target, 1);
        assert!(results.is_empty());
    }

    #[test]
    fn test_range_dimension_mismatch_returns_empty() {
        let tree: KdTree<Point2D<&str>> = KdTree::with_dimension(3);
        let target = Point2D::new(1.0, 2.0, None::<&str>);
        let results = tree.range_search::<EuclideanDistance>(&target, 1.0);
        assert!(results.is_empty());
    }

    #[derive(Debug, Clone, PartialEq)]
    struct DynPoint(Vec<f64>);

    impl KdPoint for DynPoint {
        fn dims(&self) -> usize {
            self.0.len()
        }

        fn coord(&self, axis: usize) -> Result<f64, SpartError> {
            self.0
                .get(axis)
                .copied()
                .ok_or(SpartError::InvalidDimension {
                    requested: axis,
                    available: self.0.len(),
                })
        }
    }

    struct DynEuclidean;

    impl DistanceMetric<DynPoint> for DynEuclidean {
        fn distance_sq(p1: &DynPoint, p2: &DynPoint) -> f64 {
            p1.0.iter()
                .zip(p2.0.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum()
        }
    }

    #[test]
    fn test_contains_and_delete_dimension_mismatch_do_not_panic() {
        let mut tree: KdTree<DynPoint> = KdTree::new();
        tree.insert(DynPoint(vec![1.0, 2.0])).unwrap();
        tree.insert(DynPoint(vec![3.0, 4.0])).unwrap();

        let short = DynPoint(vec![1.0]);
        let empty = DynPoint(vec![]);
        let long = DynPoint(vec![1.0, 2.0, 3.0]);

        assert!(!tree.contains(&short));
        assert!(!tree.contains(&empty));
        assert!(!tree.contains(&long));
        assert!(!tree.delete(&short));
        assert!(!tree.delete(&empty));
        assert!(!tree.delete(&long));
        assert_eq!(tree.len(), 2);
    }

    #[test]
    fn test_zero_dimension_rejected_without_panic() {
        let zero = DynPoint(vec![]);
        let two = DynPoint(vec![1.0, 2.0]);

        let mut inferred: KdTree<DynPoint> = KdTree::new();
        assert!(matches!(
            inferred.insert(zero.clone()),
            Err(SpartError::InvalidDimension { .. })
        ));
        assert!(matches!(
            inferred.insert_bulk(vec![zero.clone()]),
            Err(SpartError::InvalidDimension { .. })
        ));
        // Failed zero-dimension inserts must not lock the tree's dimension.
        assert!(inferred.insert(two.clone()).is_ok());

        let mut explicit: KdTree<DynPoint> = KdTree::with_dimension(0);
        assert!(matches!(
            explicit.insert(zero.clone()),
            Err(SpartError::InvalidDimension { .. })
        ));
        assert!(matches!(
            explicit.insert_bulk(vec![zero.clone()]),
            Err(SpartError::InvalidDimension { .. })
        ));
        assert!(!explicit.contains(&zero));
        assert!(!explicit.delete(&zero));
        assert!(explicit.knn_search::<DynEuclidean>(&zero, 1).is_empty());
        assert!(explicit.range_search::<DynEuclidean>(&zero, 1.0).is_empty());
    }

    #[test]
    fn test_nan_coordinates_do_not_panic_or_hide_finite_points() {
        let mut points = Vec::new();
        for i in 0..40 {
            if i % 3 == 0 {
                points.push(Point2D::new(f64::NAN, i as f64, Some(i)));
            } else {
                points.push(Point2D::new(i as f64, i as f64, Some(i)));
            }
        }

        let mut bulk: KdTree<Point2D<i32>> = KdTree::new();
        bulk.insert_bulk(points.clone()).unwrap();
        assert_eq!(bulk.len(), points.len());

        // Place a NaN root above finite points via sequential insert.
        let mut tree: KdTree<Point2D<&str>> = KdTree::new();
        let nan_root = Point2D::new(f64::NAN, 0.0, Some("nan"));
        let a = Point2D::new(1.0, 1.0, Some("A"));
        let b = Point2D::new(2.0, 2.0, Some("B"));
        tree.insert(nan_root).unwrap();
        tree.insert(a.clone()).unwrap();
        tree.insert(b.clone()).unwrap();

        let query_box = crate::geometry::Rectangle {
            x: 0.0,
            y: 0.0,
            width: 5.0,
            height: 5.0,
        };
        let box_res = tree.range_search_bbox(&query_box);
        assert_eq!(box_res.len(), 2);
        assert!(box_res.contains(&&a));
        assert!(box_res.contains(&&b));

        let range_res = tree.range_search::<EuclideanDistance>(&a, 5.0);
        assert_eq!(range_res.len(), 2);
        assert!(range_res.contains(&&a));
        assert!(range_res.contains(&&b));
        assert!(
            tree.range_search::<EuclideanDistance>(&a, f64::NAN)
                .is_empty()
        );

        let knn_res = tree.knn_search::<EuclideanDistance>(&a, 2);
        assert_eq!(knn_res, vec![&a, &b]);
    }

    fn assert_balanced<P: KdPoint>(node: &Option<Box<KdNode<P>>>, context: &str) {
        if let Some(n) = node {
            assert!(
                !n.is_unbalanced(),
                "unbalanced node ({context}): size={}, left={}, right={}",
                n.size,
                n.left.as_ref().map_or(0, |c| c.size),
                n.right.as_ref().map_or(0, |c| c.size)
            );
            assert_balanced(&n.left, context);
            assert_balanced(&n.right, context);
        }
    }

    #[test]
    fn test_delete_preserves_balance_invariant() {
        // Case 1: bulk-built tree with equal x-coordinates (puts equal-axis points in `left`).
        let mut equal_tree: KdTree<Point2D<i32>> = KdTree::new();
        let equal_pts: Vec<_> = (0..64)
            .map(|i| Point2D::new(0.0, i as f64, Some(i)))
            .collect();
        equal_tree.insert_bulk(equal_pts.clone()).unwrap();
        assert_balanced(&equal_tree.root, "equal-axis after bulk");
        for (i, p) in equal_pts.iter().enumerate() {
            assert!(equal_tree.delete(p));
            assert_balanced(&equal_tree.root, &format!("equal-axis delete {i}"));
        }

        // Case 2: repeatedly delete interior nodes with right subtrees (the root each time).
        let mut interior_tree: KdTree<Point2D<i32>> = KdTree::new();
        let pts: Vec<_> = (0..128)
            .map(|i| Point2D::new(i as f64, ((i * 37) % 128) as f64, Some(i)))
            .collect();
        interior_tree.insert_bulk(pts).unwrap();
        for step in 0..128 {
            let root_pt = interior_tree.root.as_ref().unwrap().point.clone();
            assert!(interior_tree.delete(&root_pt));
            assert_balanced(&interior_tree.root, &format!("root delete {step}"));
        }
        assert!(interior_tree.is_empty());
    }

    #[test]
    fn test_range_search_boundary_rounding_matches_euclidean_distance() {
        // Left-child boundary rounding: 1.0 - (-1e-16) rounds to 1.0 in f64, so dist_sq == 1.0.
        let mut left_tree: KdTree<Point2D<&str>> = KdTree::new();
        let root_l = Point2D::new(-5e-17, 0.0, Some("root"));
        let child_l = Point2D::new(-1e-16, 0.0, Some("child"));
        left_tree.insert(root_l.clone()).unwrap();
        left_tree.insert(child_l.clone()).unwrap();

        let center_l = Point2D::new(1.0, 0.0, None::<&str>);
        assert!(EuclideanDistance::distance_sq(&center_l, &child_l) <= 1.0);
        let found_l = left_tree.range_search::<EuclideanDistance>(&center_l, 1.0);
        assert!(found_l.contains(&&root_l));
        assert!(found_l.contains(&&child_l));

        // Symmetric right-child case.
        let mut right_tree: KdTree<Point2D<&str>> = KdTree::new();
        let root_r = Point2D::new(5e-17, 0.0, Some("root"));
        let child_r = Point2D::new(1e-16, 0.0, Some("child"));
        right_tree.insert(root_r.clone()).unwrap();
        right_tree.insert(child_r.clone()).unwrap();

        let center_r = Point2D::new(-1.0, 0.0, None::<&str>);
        assert!(EuclideanDistance::distance_sq(&center_r, &child_r) <= 1.0);
        let found_r = right_tree.range_search::<EuclideanDistance>(&center_r, 1.0);
        assert!(found_r.contains(&&root_r));
        assert!(found_r.contains(&&child_r));
    }
}
