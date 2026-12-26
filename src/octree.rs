//! ## Octree Implementation
//!
//! This module implements an Octree for indexing of 3D points. An octree recursively subdivides
//! a cubic region (defined by a `Cube`) into eight smaller subcubes when the number of points exceeds a specified capacity.
//! The octree provides operations for insertion, k-nearest neighbor (kNN) search, range search, and deletion.
//!
//! # Example
//!
//! ```
//! use spart::geometry::{Cube, EuclideanDistance, Point3D};
//! use spart::octree::Octree;
//!
//! // Define a cubic boundary for the octree.
//! let boundary = Cube { x: 0.0, y: 0.0, z: 0.0, width: 100.0, height: 100.0, depth: 100.0 };
//! // Create an octree with a capacity of 4 points per node.
//! let mut octree = Octree::new(&boundary, 4).unwrap();
//!
//! // Insert some points.
//! let pt1: Point3D<()> = Point3D::new(10.0, 20.0, 30.0, None);
//! let pt2: Point3D<()> = Point3D::new(50.0, 50.0, 50.0, None);
//! octree.insert(pt1);
//! octree.insert(pt2);
//!
//! // Perform a k-nearest neighbor search.
//! let neighbors = octree.knn_search::<EuclideanDistance>(&Point3D::new(12.0, 22.0, 32.0, None), 1);
//! assert!(!neighbors.is_empty());
//! ```

use crate::errors::SpartError;
use crate::geometry::{Cube, DistanceMetric, HasMinDistance, Point3D, span};
use crate::knn::KnnHeap;
#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize};
use std::cmp::Ordering;
use tracing::info;

/// Deepest level a node will subdivide to.
///
/// Without a cap, points that coincide, or very nearly do, subdivide forever: they always land in
/// the same child, so no split ever separates them. Beyond this depth a node simply keeps its
/// points, growing past `capacity` rather than recursing. A node at depth 32 covers 2^-32 of the
/// original boundary, so only genuinely (near-)coincident points ever reach it.
const MAX_DEPTH: usize = 32;

/// An octree for indexing of 3D points.
///
/// # Type Parameters
///
/// * `T`: The type of additional data stored in each point.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct Octree<T: Clone + PartialEq> {
    boundary: Cube,
    points: Vec<Point3D<T>>,
    capacity: usize,
    divided: bool,
    /// Distance from the root, used to stop subdividing at [`MAX_DEPTH`].
    depth: usize,
    /// Points held in this subtree, including those in descendants. Maintained on the insert and
    /// delete paths so that `len` is a constant-time read rather than a full walk.
    count: usize,
    front_top_left: Option<Box<Octree<T>>>,
    front_top_right: Option<Box<Octree<T>>>,
    front_bottom_left: Option<Box<Octree<T>>>,
    front_bottom_right: Option<Box<Octree<T>>>,
    back_top_left: Option<Box<Octree<T>>>,
    back_top_right: Option<Box<Octree<T>>>,
    back_bottom_left: Option<Box<Octree<T>>>,
    back_bottom_right: Option<Box<Octree<T>>>,
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct OctreeRaw<T: Clone + PartialEq> {
    boundary: Cube,
    points: Vec<Point3D<T>>,
    capacity: usize,
    divided: bool,
    depth: usize,
    count: usize,
    front_top_left: Option<Box<OctreeRaw<T>>>,
    front_top_right: Option<Box<OctreeRaw<T>>>,
    front_bottom_left: Option<Box<OctreeRaw<T>>>,
    front_bottom_right: Option<Box<OctreeRaw<T>>>,
    back_top_left: Option<Box<OctreeRaw<T>>>,
    back_top_right: Option<Box<OctreeRaw<T>>>,
    back_bottom_left: Option<Box<OctreeRaw<T>>>,
    back_bottom_right: Option<Box<OctreeRaw<T>>>,
}

#[cfg(feature = "serde")]
fn validate_octree_raw<T: Clone + PartialEq>(
    raw: OctreeRaw<T>,
    expected_depth: usize,
    expected_capacity: usize,
) -> Result<Octree<T>, String> {
    let b = &raw.boundary;
    if !(b.x.is_finite()
        && b.y.is_finite()
        && b.z.is_finite()
        && b.width.is_finite()
        && b.height.is_finite()
        && b.depth.is_finite()
        && b.width >= 0.0
        && b.height >= 0.0
        && b.depth >= 0.0
        && (b.x + b.width).is_finite()
        && (b.y + b.height).is_finite()
        && (b.z + b.depth).is_finite())
    {
        return Err("invalid Octree boundary".to_string());
    }
    if raw.capacity == 0 || raw.capacity != expected_capacity {
        return Err(format!("invalid Octree capacity: {}", raw.capacity));
    }
    if raw.depth != expected_depth || raw.depth > MAX_DEPTH {
        return Err(format!("invalid Octree depth: {}", raw.depth));
    }

    if raw.divided {
        if raw.depth >= MAX_DEPTH {
            return Err("divided Octree node at or beyond MAX_DEPTH".to_string());
        }
        if !raw.points.is_empty() {
            return Err("divided Octree node must not hold direct points".to_string());
        }
        let (
            Some(ftl),
            Some(ftr),
            Some(fbl),
            Some(fbr),
            Some(btl),
            Some(btr),
            Some(bbl),
            Some(bbr),
        ) = (
            raw.front_top_left,
            raw.front_top_right,
            raw.front_bottom_left,
            raw.front_bottom_right,
            raw.back_top_left,
            raw.back_top_right,
            raw.back_bottom_left,
            raw.back_bottom_right,
        )
        else {
            return Err("divided Octree node is missing children".to_string());
        };
        let next_depth = expected_depth + 1;
        let ftl = Box::new(validate_octree_raw(*ftl, next_depth, expected_capacity)?);
        let ftr = Box::new(validate_octree_raw(*ftr, next_depth, expected_capacity)?);
        let fbl = Box::new(validate_octree_raw(*fbl, next_depth, expected_capacity)?);
        let fbr = Box::new(validate_octree_raw(*fbr, next_depth, expected_capacity)?);
        let btl = Box::new(validate_octree_raw(*btl, next_depth, expected_capacity)?);
        let btr = Box::new(validate_octree_raw(*btr, next_depth, expected_capacity)?);
        let bbl = Box::new(validate_octree_raw(*bbl, next_depth, expected_capacity)?);
        let bbr = Box::new(validate_octree_raw(*bbr, next_depth, expected_capacity)?);
        let expected_count = [
            ftl.count, ftr.count, fbl.count, fbr.count, btl.count, btr.count, bbl.count, bbr.count,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add);
        if expected_count != Some(raw.count) {
            return Err("Octree node count does not match children".to_string());
        }
        Ok(Octree {
            boundary: raw.boundary,
            points: raw.points,
            capacity: raw.capacity,
            divided: true,
            depth: raw.depth,
            count: raw.count,
            front_top_left: Some(ftl),
            front_top_right: Some(ftr),
            front_bottom_left: Some(fbl),
            front_bottom_right: Some(fbr),
            back_top_left: Some(btl),
            back_top_right: Some(btr),
            back_bottom_left: Some(bbl),
            back_bottom_right: Some(bbr),
        })
    } else {
        if raw.front_top_left.is_some()
            || raw.front_top_right.is_some()
            || raw.front_bottom_left.is_some()
            || raw.front_bottom_right.is_some()
            || raw.back_top_left.is_some()
            || raw.back_top_right.is_some()
            || raw.back_bottom_left.is_some()
            || raw.back_bottom_right.is_some()
        {
            return Err("undivided Octree node must not have children".to_string());
        }
        if raw.count != raw.points.len() {
            return Err("Octree leaf count does not match stored points".to_string());
        }
        Ok(Octree {
            boundary: raw.boundary,
            points: raw.points,
            capacity: raw.capacity,
            divided: false,
            depth: raw.depth,
            count: raw.count,
            front_top_left: None,
            front_top_right: None,
            front_bottom_left: None,
            front_bottom_right: None,
            back_top_left: None,
            back_top_right: None,
            back_bottom_left: None,
            back_bottom_right: None,
        })
    }
}

#[cfg(feature = "serde")]
impl<'de, T> Deserialize<'de> for Octree<T>
where
    T: Clone + PartialEq + Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = OctreeRaw::<T>::deserialize(deserializer)?;
        let cap = raw.capacity;
        validate_octree_raw(raw, 0, cap).map_err(serde::de::Error::custom)
    }
}

impl<T: Clone + PartialEq + std::fmt::Debug> Octree<T> {
    /// Creates a new `Octree` with the specified boundary and capacity.
    ///
    /// # Arguments
    ///
    /// * `boundary` - The cube defining the 3D region covered by this octree.
    /// * `capacity` - The maximum number of points a node can hold before subdividing.
    ///
    /// # Errors
    ///
    /// Returns `SpartError::InvalidCapacity` if `capacity` is zero.
    pub fn new(boundary: &Cube, capacity: usize) -> Result<Self, SpartError> {
        if capacity == 0 {
            return Err(SpartError::InvalidCapacity { capacity });
        }
        info!(
            "Creating new Octree with boundary: {:?} and capacity: {}",
            boundary, capacity
        );
        Ok(Self::with_depth(boundary.clone(), capacity, 0))
    }

    /// Creates an empty node covering `boundary` at the given depth below the root.
    fn with_depth(boundary: Cube, capacity: usize, depth: usize) -> Self {
        Octree {
            boundary,
            points: Vec::new(),
            capacity,
            divided: false,
            depth,
            count: 0,
            front_top_left: None,
            front_top_right: None,
            front_bottom_left: None,
            front_bottom_right: None,
            back_top_left: None,
            back_top_right: None,
            back_bottom_left: None,
            back_bottom_right: None,
        }
    }

    /// Subdivides the current octree node into eight child octants.
    ///
    /// The children's far faces are derived from the parent's own faces rather than from halved
    /// extents, so the eight of them tile the parent exactly. A gap of even a single ULP would
    /// let a point be stored in a child whose boundary does not contain it, and search pruning
    /// would then skip right over it.
    ///
    /// After subdivision, all existing points are moved down into the appropriate children.
    fn subdivide(&mut self) {
        info!("Subdividing Octree at boundary: {:?}", self.boundary);
        let Cube {
            x,
            y,
            z,
            width,
            height,
            depth,
        } = self.boundary;
        let mid_x = x + width / 2.0;
        let mid_y = y + height / 2.0;
        let mid_z = z + depth / 2.0;
        let left = span(x, mid_x);
        let right = span(mid_x, x + width);
        let top = span(y, mid_y);
        let bottom = span(mid_y, y + height);
        let front = span(z, mid_z);
        let back = span(mid_z, z + depth);

        let octant = |ox: f64, oy: f64, oz: f64, ow: f64, oh: f64, od: f64| {
            Some(Box::new(Self::with_depth(
                Cube {
                    x: ox,
                    y: oy,
                    z: oz,
                    width: ow,
                    height: oh,
                    depth: od,
                },
                self.capacity,
                self.depth + 1,
            )))
        };
        self.front_top_left = octant(x, y, z, left, top, front);
        self.front_top_right = octant(mid_x, y, z, right, top, front);
        self.front_bottom_left = octant(x, mid_y, z, left, bottom, front);
        self.front_bottom_right = octant(mid_x, mid_y, z, right, bottom, front);
        self.back_top_left = octant(x, y, mid_z, left, top, back);
        self.back_top_right = octant(mid_x, y, mid_z, right, top, back);
        self.back_bottom_left = octant(x, mid_y, mid_z, left, bottom, back);
        self.back_bottom_right = octant(mid_x, mid_y, mid_z, right, bottom, back);
        self.divided = true;

        // Move existing points down into the children directly: they are already counted in
        // this node's `count`, so going back through `insert_within` would count them twice.
        for point in std::mem::take(&mut self.points) {
            let index = self.child_index(&point);
            match self.child_mut(index) {
                Some(child) => child.insert_within(point),
                None => self.points.push(point),
            }
        }
    }

    /// The eight child octants in [`Octree::child_index`] order, or `None` where absent.
    fn children(&self) -> [Option<&Octree<T>>; 8] {
        [
            self.front_top_left.as_deref(),
            self.front_top_right.as_deref(),
            self.front_bottom_left.as_deref(),
            self.front_bottom_right.as_deref(),
            self.back_top_left.as_deref(),
            self.back_top_right.as_deref(),
            self.back_bottom_left.as_deref(),
            self.back_bottom_right.as_deref(),
        ]
    }

    /// The child at `index` in [`Octree::child_index`] order.
    fn child_mut(&mut self, index: usize) -> Option<&mut Octree<T>> {
        match index {
            0 => self.front_top_left.as_deref_mut(),
            1 => self.front_top_right.as_deref_mut(),
            2 => self.front_bottom_left.as_deref_mut(),
            3 => self.front_bottom_right.as_deref_mut(),
            4 => self.back_top_left.as_deref_mut(),
            5 => self.back_top_right.as_deref_mut(),
            6 => self.back_bottom_left.as_deref_mut(),
            _ => self.back_bottom_right.as_deref_mut(),
        }
    }

    /// Computes the squared minimum distance from the given target point to the boundary of this node.
    ///
    /// This value is used to decide whether a subtree can be skipped during k-nearest neighbor search.
    ///
    /// # Arguments
    ///
    /// * `target` - The target 3D point.
    fn min_distance_sq(&self, target: &Point3D<T>) -> f64 {
        HasMinDistance::min_distance_sq(&self.boundary, target)
    }

    /// Index of the octant a point belongs to: bit 0 selects right over left, bit 1 bottom over
    /// top, bit 2 back over front. Matches the order of [`Octree::children`].
    fn child_index(&self, point: &Point3D<T>) -> usize {
        let right = point.x >= self.boundary.x + self.boundary.width / 2.0;
        let bottom = point.y >= self.boundary.y + self.boundary.height / 2.0;
        let back = point.z >= self.boundary.z + self.boundary.depth / 2.0;
        usize::from(right) | (usize::from(bottom) << 1) | (usize::from(back) << 2)
    }

    /// Inserts a point already known to lie inside this node's boundary.
    ///
    /// Routing compares against the node's midplanes instead of testing each child's boundary, so
    /// exactly one child is always selected. Testing boundaries meant that once floating-point
    /// rounding crept in a point could match the parent and yet match no child at all. That is how
    /// coincident points used to reach `unreachable!()` on insert and vanish silently on bulk insert.
    fn insert_within(&mut self, point: Point3D<T>) {
        self.count += 1;
        if !self.divided {
            // At the depth cap the node becomes a bucket: (near-)coincident points can never be
            // separated by another split, so subdividing further would recurse without end.
            if self.points.len() < self.capacity || self.depth >= MAX_DEPTH {
                self.points.push(point);
                return;
            }
            self.subdivide();
        }

        let index = self.child_index(&point);
        if self.child_mut(index).is_none() {
            // A subdivided node always has all eight children. If one is somehow missing, keep the
            // point here rather than dropping it.
            self.points.push(point);
            return;
        }
        if let Some(child) = self.child_mut(index) {
            child.insert_within(point);
        }
    }

    /// Number of points held in the tree.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the tree holds no points.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Removes every point, keeping the boundary and capacity.
    pub fn clear(&mut self) {
        self.points.clear();
        self.divided = false;
        self.count = 0;
        self.front_top_left = None;
        self.front_top_right = None;
        self.front_bottom_left = None;
        self.front_bottom_right = None;
        self.back_top_left = None;
        self.back_top_right = None;
        self.back_bottom_left = None;
        self.back_bottom_right = None;
    }

    /// Whether an equal point is stored in the tree.
    ///
    /// Insertion routes a point to exactly one child per level, so this follows that same single
    /// path rather than searching the whole tree.
    pub fn contains(&self, point: &Point3D<T>) -> bool {
        if !self.boundary.contains(point) {
            return false;
        }
        if self.points.iter().any(|p| p == point) {
            return true;
        }
        if !self.divided {
            return false;
        }
        self.children()[self.child_index(point)].is_some_and(|child| child.contains(point))
    }

    /// Inserts a 3D point into the octree.
    ///
    /// If the point is not within the boundary, it is ignored.
    /// If the current node is full, the node subdivides and inserts the point into the child whose
    /// octant contains it.
    ///
    /// # Arguments
    ///
    /// * `point` - The 3D point to insert.
    ///
    /// # Returns
    ///
    /// `true` if the point was successfully inserted, `false` if it lies outside the boundary.
    pub fn insert(&mut self, point: Point3D<T>) -> bool {
        if !self.boundary.contains(&point) {
            return false;
        }
        self.insert_within(point);
        true
    }

    /// Inserts many points into the octree at once.
    ///
    /// Points outside the boundary are skipped rather than reported individually, so the return
    /// value says how many of them were actually stored.
    ///
    /// # Arguments
    ///
    /// * `points` - The points to insert.
    ///
    /// # Returns
    ///
    /// The number of points that were inserted.
    pub fn insert_bulk(&mut self, points: &[Point3D<T>]) -> usize {
        let mut inserted = 0;
        for point in points {
            if self.boundary.contains(point) {
                self.insert_within(point.clone());
                inserted += 1;
            }
        }
        inserted
    }

    /// Performs a k-nearest neighbor search for the target point.
    ///
    /// # Arguments
    ///
    /// * `target` - The 3D point for which to find the k nearest neighbors.
    /// * `k` - The number of nearest neighbors to retrieve.
    ///
    /// # Returns
    ///
    /// A vector of the k nearest 3D points, ordered from nearest to farthest.
    ///
    /// # Note
    ///
    /// The pruning logic for the search is based on Euclidean distance. Custom distance metrics
    /// that are not compatible with Euclidean distance may lead to incorrect results or reduced
    /// performance.
    pub fn knn_search<M: DistanceMetric<Point3D<T>>>(
        &self,
        target: &Point3D<T>,
        k: usize,
    ) -> Vec<&Point3D<T>> {
        // A search for no neighbors has no work to do. `KnnHeap::worst` also fails every prune
        // test when k is zero, but the traversal still has to be entered to reach it.
        if k == 0 {
            return Vec::new();
        }
        let mut heap = KnnHeap::new(k);
        self.knn_search_helper::<M>(target, &mut heap);
        heap.into_sorted_vec()
    }

    /// Helper method for recursively performing the k-nearest neighbor search.
    fn knn_search_helper<'a, M: DistanceMetric<Point3D<T>>>(
        &'a self,
        target: &Point3D<T>,
        heap: &mut KnnHeap<&'a Point3D<T>>,
    ) {
        for point in &self.points {
            heap.offer(M::distance_sq(point, target), point);
        }
        if !self.divided {
            return;
        }

        // Visit children nearest first. Descending into the closest one tightens `worst` before the
        // others are considered, which is what lets the prune test below reject them. Walking the
        // children in fixed spatial order instead leaves the bound loose while the far children are
        // tested, so almost nothing is pruned and the search degrades into a scan: over 5000 points a
        // single-neighbor query used to compute 4794 distances rather than a handful.
        let worst = heap.worst();
        let mut ordered: [(f64, Option<&'a Octree<T>>); 8] = [(f64::INFINITY, None); 8];
        let mut count = 0;
        for child in self.children().into_iter().flatten() {
            let distance = child.min_distance_sq(target);
            if distance <= worst || distance.is_nan() {
                ordered[count] = (distance, Some(child));
                count += 1;
            }
        }
        for i in 1..count {
            let key = ordered[i];
            let mut j = i;
            while j > 0 && ordered[j - 1].0.total_cmp(&key.0) == Ordering::Greater {
                ordered[j] = ordered[j - 1];
                j -= 1;
            }
            ordered[j] = key;
        }

        for &(distance, child) in &ordered[..count] {
            if distance > heap.worst() {
                // Sorted by distance, so every child left is at least this far away, and `worst`
                // only ever shrinks from here.
                break;
            }
            if let Some(child) = child {
                child.knn_search_helper::<M>(target, heap);
            }
        }
    }

    /// Performs a range search, returning all points within the specified radius of the center point.
    ///
    /// # Arguments
    ///
    /// * `center` - The center of the search range.
    /// * `radius` - The search radius.
    ///
    /// # Returns
    ///
    /// A vector of 3D points within the specified range.
    ///
    /// # Note
    ///
    /// The pruning logic for the search is based on Euclidean distance. Custom distance metrics
    /// that are not compatible with Euclidean distance may lead to incorrect results or reduced
    /// performance.
    pub fn range_search<'a, M: DistanceMetric<Point3D<T>>>(
        &'a self,
        center: &Point3D<T>,
        radius: f64,
    ) -> Vec<&'a Point3D<T>> {
        if radius.is_nan() || radius < 0.0 {
            return Vec::new();
        }
        let mut found = Vec::new();
        self.collect_in_radius::<M>(center, radius * radius, &mut found);
        found
    }

    /// Helper collecting the points within `radius_sq` of `center` into `found`.
    ///
    /// One shared buffer rather than a fresh `Vec` per visited node, which a radius query over a
    /// deep tree would otherwise allocate and drop thousands of times.
    fn collect_in_radius<'a, M: DistanceMetric<Point3D<T>>>(
        &'a self,
        center: &Point3D<T>,
        radius_sq: f64,
        found: &mut Vec<&'a Point3D<T>>,
    ) {
        if self.min_distance_sq(center) > radius_sq {
            return;
        }
        for point in &self.points {
            if M::distance_sq(point, center) <= radius_sq {
                found.push(point);
            }
        }
        if !self.divided {
            return;
        }
        for child in self.children().into_iter().flatten() {
            child.collect_in_radius::<M>(center, radius_sq, found);
        }
    }

    /// Deletes a point from the octree.
    ///
    /// Returns `true` if the point was found and deleted.
    ///
    /// # Arguments
    ///
    /// * `point` - The 3D point to delete.
    pub fn delete(&mut self, point: &Point3D<T>) -> bool {
        if !self.boundary.contains(point) {
            return false;
        }
        if let Some(pos) = self.points.iter().position(|p| p == point) {
            self.points.remove(pos);
            // Saturating: the count is part of the deserialized state, so a hand-written or
            // truncated payload must not underflow it.
            self.count = self.count.saturating_sub(1);
            info!("Deleting point {:?} from Octree", point);
            return true;
        }
        if !self.divided {
            return false;
        }
        // Insertion routes a point to exactly one octant, so only that octant can hold it; there is
        // no need to search the other seven.
        let index = self.child_index(point);
        let deleted = self
            .child_mut(index)
            .is_some_and(|child| child.delete(point));
        if deleted {
            // Saturating: the count is part of the deserialized state, so a hand-written or
            // truncated payload must not underflow it.
            self.count = self.count.saturating_sub(1);
            self.try_merge();
        }
        deleted
    }

    /// Performs a range search over a query cube, returning every point inside it.
    ///
    /// # Arguments
    ///
    /// * `query` - The cube to search.
    pub fn range_search_bbox(&self, query: &Cube) -> Vec<&Point3D<T>> {
        let mut found = Vec::new();
        self.collect_in_bbox(query, &mut found);
        found
    }

    /// Helper collecting the points inside `query` into `found`.
    fn collect_in_bbox<'a>(&'a self, query: &Cube, found: &mut Vec<&'a Point3D<T>>) {
        if !self.boundary.intersects(query) {
            return;
        }
        for point in &self.points {
            if query.contains(point) {
                found.push(point);
            }
        }
        if !self.divided {
            return;
        }
        for child in self.children().into_iter().flatten() {
            child.collect_in_bbox(query, found);
        }
    }

    /// Attempts to merge child nodes back into the parent node if possible.
    ///
    /// Only this node is considered. `delete` calls this at every level on its way back up, so the
    /// path that actually changed is already merged bottom-up; recursing over the whole subtree here
    /// made every delete cost time proportional to the size of the tree.
    fn try_merge(&mut self) {
        if !self.divided {
            return;
        }
        let children = self.children();
        if !children.iter().flatten().all(|child| !child.divided) {
            return;
        }
        let total_points: usize = children.iter().flatten().map(|c| c.points.len()).sum();
        if total_points + self.points.len() > self.capacity {
            return;
        }

        let mut merged_points = std::mem::take(&mut self.points);
        merged_points.reserve(total_points);
        for child in [
            self.front_top_left.take(),
            self.front_top_right.take(),
            self.front_bottom_left.take(),
            self.front_bottom_right.take(),
            self.back_top_left.take(),
            self.back_top_right.take(),
            self.back_bottom_left.take(),
            self.back_bottom_right.take(),
        ]
        .into_iter()
        .flatten()
        {
            merged_points.extend(child.points);
        }
        info!(
            "Merging children into parent node at boundary {:?} with {} points",
            self.boundary,
            merged_points.len()
        );
        self.points = merged_points;
        self.divided = false;
    }
}

crate::rtree_common::impl_bounded_spatial_index!(Octree, Point3D, Cube);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::EuclideanDistance;

    #[test]
    fn test_insert_rejects_outside_boundary() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 10.0,
            depth: 10.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 2).unwrap();
        let outside = Point3D::new(20.0, 20.0, 20.0, Some("O"));
        assert!(!tree.insert(outside));
    }

    #[test]
    fn test_insert_accepts_boundary_points() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 10.0,
            depth: 10.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 1).unwrap();
        let edge = Point3D::new(10.0, 10.0, 10.0, Some("E"));
        assert!(tree.insert(edge));
    }

    #[test]
    fn test_range_search_zero_radius_returns_exact_match() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 2).unwrap();
        let target = Point3D::new(25.0, 25.0, 25.0, Some("T"));
        tree.insert(target.clone());
        tree.insert(Point3D::new(25.0, 25.0, 26.0, Some("N")));

        let results = tree.range_search::<EuclideanDistance>(&target, 0.0);
        assert_eq!(results.len(), 1);
        assert_eq!(*results[0], target);
    }

    #[test]
    fn test_delete_existing_point() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 2).unwrap();
        let p1 = Point3D::new(10.0, 10.0, 10.0, Some("A"));
        let p2 = Point3D::new(20.0, 20.0, 20.0, Some("B"));
        tree.insert(p1.clone());
        tree.insert(p2);

        assert!(tree.delete(&p1));
        let results = tree.knn_search::<EuclideanDistance>(&p1, 1);
        assert_ne!(*results[0], p1);
        assert!(!tree.delete(&p1));
    }

    #[test]
    fn test_empty_tree_queries() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 2).unwrap();
        let target = Point3D::new(5.0, 5.0, 5.0, None::<&str>);

        let knn_results = tree.knn_search::<EuclideanDistance>(&target, 5);
        assert!(knn_results.is_empty());

        let range_results = tree.range_search::<EuclideanDistance>(&target, 10.0);
        assert!(range_results.is_empty());

        assert!(!tree.delete(&target));
    }

    #[test]
    fn test_knn_edge_cases() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 4).unwrap();
        let points = vec![
            Point3D::new(10.0, 10.0, 10.0, Some("A")),
            Point3D::new(20.0, 20.0, 20.0, Some("B")),
            Point3D::new(30.0, 30.0, 30.0, Some("C")),
        ];
        let num_points = points.len();
        tree.insert_bulk(&points);

        let target = Point3D::new(15.0, 15.0, 15.0, None::<&str>);
        let knn_results = tree.knn_search::<EuclideanDistance>(&target, 0);
        assert!(knn_results.is_empty());

        let knn_results = tree.knn_search::<EuclideanDistance>(&target, num_points + 5);
        assert_eq!(knn_results.len(), num_points);
    }

    #[test]
    fn test_duplicates_delete_one() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 4).unwrap();
        let p1 = Point3D::new(10.0, 10.0, 10.0, Some("A"));
        let p2 = p1.clone();
        tree.insert(p1.clone());
        tree.insert(p2.clone());

        let results = tree.knn_search::<EuclideanDistance>(&p1, 2);
        assert_eq!(results.len(), 2);

        assert!(tree.delete(&p1));
        let results_after_delete = tree.knn_search::<EuclideanDistance>(&p1, 2);
        assert_eq!(results_after_delete.len(), 1);
    }

    #[test]
    fn test_range_search_includes_boundary_point() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 4).unwrap();
        let center = Point3D::new(50.0, 50.0, 50.0, Some("C"));
        let boundary_point = Point3D::new(60.0, 50.0, 50.0, Some("B"));
        tree.insert(center.clone());
        tree.insert(boundary_point.clone());

        let results = tree.range_search::<EuclideanDistance>(&center, 10.0);
        assert!(results.contains(&&boundary_point));
        assert!(results.contains(&&center));
    }

    #[test]
    fn test_bulk_insert_empty_noop() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<i32> = Octree::new(&boundary, 4).unwrap();
        let empty: Vec<Point3D<i32>> = Vec::new();
        tree.insert_bulk(&empty);
        let target = Point3D::new(10.0, 10.0, 10.0, None::<i32>);
        let results = tree.knn_search::<EuclideanDistance>(&target, 1);
        assert!(results.is_empty());
    }

    #[test]
    fn test_zero_capacity_rejected() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let result = Octree::<i32>::new(&boundary, 0);
        assert!(result.is_err());
    }

    #[test]
    fn test_range_search_negative_radius_empty() {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut tree: Octree<&str> = Octree::new(&boundary, 2).unwrap();
        let target = Point3D::new(10.0, 10.0, 10.0, Some("T"));
        tree.insert(target.clone());

        let results = tree.range_search::<EuclideanDistance>(&target, -1.0);
        assert!(results.is_empty());
        assert!(
            tree.range_search::<EuclideanDistance>(&target, f64::NAN)
                .is_empty()
        );
    }
}
