//! ## Geometric Primitives and Operations for 2D and 3D Spaces
//!
//! This module provides geometric primitives and operations for both 2D and 3D spaces.
//! It defines types such as `Point2D`, `Rectangle`, `Point3D`, and `Cube` along with their associated
//! operations. These types form the basis for indexing and query algorithms in Spart.
//!
//! In addition to the basic types, the module defines several traits for operations such as
//! bounding volume calculations and minimum distance computations.

use ordered_float::OrderedFloat;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use tracing::debug;

// Import custom errors.
use crate::errors::SpartError;

/// Returns the smallest extent `len` for which `lo + len >= hi` holds.
///
/// Bounding volumes here are stored as an origin plus an extent, and containment tests compare
/// against `origin + extent`. Computing the extent as a plain `hi - lo` can round *down*, so that
/// `lo + (hi - lo) < hi` and the volume fails to contain the very corner it was built from.
/// Nudging the extent up by the minimum number of ULPs keeps the volume tight. That in turn keeps
/// `union` idempotent, so `enlargement` is exactly zero for an already-contained volume.
#[inline]
pub(crate) fn span(lo: f64, hi: f64) -> f64 {
    let mut len = hi - lo;
    // `!is_finite()` also covers NaN, which no comparison would catch.
    if len <= 0.0 || !len.is_finite() {
        // Degenerate (zero or inverted) or non-finite: there is nothing to correct.
        return len;
    }
    // One step is normally enough; the bound is a safety net against pathological inputs.
    for _ in 0..4 {
        if lo + len >= hi {
            break;
        }
        len = f64::from_bits(len.to_bits() + 1);
    }
    len
}

/// Distance from `v` to the closest point of the interval `[lo, lo + len]`.
#[inline]
fn axis_distance(v: f64, lo: f64, len: f64) -> f64 {
    if v < lo {
        lo - v
    } else if v > lo + len {
        v - (lo + len)
    } else {
        0.0
    }
}

/// Represents a 2D point with an optional payload.
///
/// ### Example
///
/// ```
/// use spart::geometry::Point2D;
/// // Use an explicit type parameter (here, `()`) so that the type can be inferred.
/// let pt: Point2D<()> = Point2D::new(1.0, 2.0, None);
/// ```
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Point2D<T> {
    /// The x-coordinate of the point.
    pub x: f64,
    /// The y-coordinate of the point.
    pub y: f64,
    /// Optional associated data.
    pub data: Option<T>,
}

impl<T: PartialEq> PartialEq for Point2D<T> {
    fn eq(&self, other: &Self) -> bool {
        OrderedFloat(self.x) == OrderedFloat(other.x)
            && OrderedFloat(self.y) == OrderedFloat(other.y)
            && self.data == other.data
    }
}

impl<T: Eq> Eq for Point2D<T> {}

impl<T: PartialOrd> PartialOrd for Point2D<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (OrderedFloat(self.x), OrderedFloat(self.y))
            .partial_cmp(&(OrderedFloat(other.x), OrderedFloat(other.y)))
        {
            Some(Ordering::Equal) => self.data.partial_cmp(&other.data),
            other => other,
        }
    }
}

/// A trait for defining distance metrics.
pub trait DistanceMetric<P> {
    /// Computes the squared distance between two points.
    fn distance_sq(p1: &P, p2: &P) -> f64;
}

/// A struct for Euclidean distance calculations.
pub struct EuclideanDistance;

impl<T> DistanceMetric<Point2D<T>> for EuclideanDistance {
    #[inline]
    fn distance_sq(p1: &Point2D<T>, p2: &Point2D<T>) -> f64 {
        let dx = p1.x - p2.x;
        let dy = p1.y - p2.y;
        dx * dx + dy * dy
    }
}

impl<T> DistanceMetric<Point3D<T>> for EuclideanDistance {
    #[inline]
    fn distance_sq(p1: &Point3D<T>, p2: &Point3D<T>) -> f64 {
        let dx = p1.x - p2.x;
        let dy = p1.y - p2.y;
        let dz = p1.z - p2.z;
        dx * dx + dy * dy + dz * dz
    }
}

impl<T: Ord> Ord for Point2D<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (OrderedFloat(self.x), OrderedFloat(self.y))
            .cmp(&(OrderedFloat(other.x), OrderedFloat(other.y)))
        {
            Ordering::Equal => self.data.cmp(&other.data),
            other => other,
        }
    }
}

impl<T> Point2D<T> {
    /// Creates a new `Point2D` with the given coordinates and optional data.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinate.
    /// * `y` - The y-coordinate.
    /// * `data` - Optional data associated with the point.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Point2D;
    /// let pt: Point2D<()> = Point2D::new(1.0, 2.0, None);
    /// ```
    pub fn new(x: f64, y: f64, data: Option<T>) -> Self {
        let pt = Self { x, y, data };
        debug!("Point2D::new() -> x: {}, y: {}", pt.x, pt.y);
        pt
    }

    /// Computes the squared Euclidean distance between this point and another.
    ///
    /// # Arguments
    ///
    /// * `other` - The other point.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Point2D;
    /// let a: Point2D<()> = Point2D::new(0.0, 0.0, None);
    /// let b: Point2D<()> = Point2D::new(3.0, 4.0, None);
    /// assert_eq!(a.distance_sq(&b), 25.0);
    /// ```
    #[inline]
    pub fn distance_sq(&self, other: &Point2D<T>) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dist = dx * dx + dy * dy;
        debug!(
            "Point2D::distance_sq(): self: (x: {}, y: {}), other: (x: {}, y: {}), result: {}",
            self.x, self.y, other.x, other.y, dist
        );
        dist
    }
}

/// Represents a rectangle in 2D space.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rectangle {
    /// The x-coordinate of the rectangle's top-left corner.
    pub x: f64,
    /// The y-coordinate of the rectangle's top-left corner.
    pub y: f64,
    /// The width of the rectangle.
    pub width: f64,
    /// The height of the rectangle.
    pub height: f64,
}

impl Rectangle {
    /// Determines if the rectangle contains the given point.
    ///
    /// # Arguments
    ///
    /// * `point` - The point to test.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::{Rectangle, Point2D};
    /// let rect = Rectangle { x: 0.0, y: 0.0, width: 10.0, height: 10.0 };
    /// let pt: Point2D<()> = Point2D::new(5.0, 5.0, None);
    /// assert!(rect.contains(&pt));
    /// ```
    pub fn contains<T>(&self, point: &Point2D<T>) -> bool {
        let res = point.x >= self.x
            && point.x <= self.x + self.width
            && point.y >= self.y
            && point.y <= self.y + self.height;
        debug!(
            "Rectangle::contains(): self: (x: {}, y: {}, w: {}, h: {}), point: (x: {}, y: {}), result: {}",
            self.x, self.y, self.width, self.height, point.x, point.y, res
        );
        res
    }

    /// Determines whether this rectangle intersects with another.
    ///
    /// # Arguments
    ///
    /// * `other` - The other rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Rectangle;
    /// let a = Rectangle { x: 0.0, y: 0.0, width: 10.0, height: 10.0 };
    /// let b = Rectangle { x: 5.0, y: 5.0, width: 10.0, height: 10.0 };
    /// assert!(a.intersects(&b));
    /// ```
    pub fn intersects(&self, other: &Rectangle) -> bool {
        let res = other.x <= self.x + self.width
            && other.x + other.width >= self.x
            && other.y <= self.y + self.height
            && other.y + other.height >= self.y;
        debug!(
            "Rectangle::intersects(): self: (x: {}, y: {}, w: {}, h: {}), other: (x: {}, y: {}, w: {}, h: {}), result: {}",
            self.x,
            self.y,
            self.width,
            self.height,
            other.x,
            other.y,
            other.width,
            other.height,
            res
        );
        res
    }

    /// Computes the area of the rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Rectangle;
    /// let rect = Rectangle { x: 0.0, y: 0.0, width: 4.0, height: 5.0 };
    /// assert_eq!(rect.area(), 20.0);
    /// ```
    pub fn area(&self) -> f64 {
        let area = self.width * self.height;
        debug!(
            "Rectangle::area(): (w: {}, h: {}) -> {}",
            self.width, self.height, area
        );
        area
    }

    /// Computes the union of this rectangle with another.
    ///
    /// The union is defined as the smallest rectangle that completely contains both rectangles.
    ///
    /// # Arguments
    ///
    /// * `other` - The other rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Rectangle;
    /// let a = Rectangle { x: 0.0, y: 0.0, width: 5.0, height: 5.0 };
    /// let b = Rectangle { x: 3.0, y: 3.0, width: 5.0, height: 5.0 };
    /// let union_rect = a.union(&b);
    /// assert_eq!(union_rect.x, 0.0);
    /// ```
    pub fn union(&self, other: &Rectangle) -> Rectangle {
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let x2 = (self.x + self.width).max(other.x + other.width);
        let y2 = (self.y + self.height).max(other.y + other.height);

        let union_rect = Rectangle {
            x: x1,
            y: y1,
            width: span(x1, x2),
            height: span(y1, y2),
        };
        debug!(
            "Rectangle::union(): self: (x: {}, y: {}, w: {}, h: {}), other: (x: {}, y: {}, w: {}, h: {}), result: (x: {}, y: {}, w: {}, h: {})",
            self.x,
            self.y,
            self.width,
            self.height,
            other.x,
            other.y,
            other.width,
            other.height,
            union_rect.x,
            union_rect.y,
            union_rect.width,
            union_rect.height
        );
        union_rect
    }

    /// Computes the enlargement needed to include another rectangle.
    ///
    /// The enlargement is defined as the difference between the area of the union and the area of this rectangle.
    ///
    /// # Arguments
    ///
    /// * `other` - The other rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Rectangle;
    /// let a = Rectangle { x: 0.0, y: 0.0, width: 4.0, height: 4.0 };
    /// let b = Rectangle { x: 2.0, y: 2.0, width: 4.0, height: 4.0 };
    /// let enlargement = a.enlargement(&b);
    /// assert!(enlargement >= 0.0);
    /// ```
    pub fn enlargement(&self, other: &Rectangle) -> f64 {
        let union_rect = self.union(other);
        let self_area = self.area();
        let union_area = union_rect.area();
        let extra = union_area - self_area;
        debug!(
            "Rectangle::enlargement(): self area: {}, union area: {}, enlargement: {}",
            self_area, union_area, extra
        );
        extra
    }
}

/// Represents a 3D point with an optional payload.
///
/// # Examples
///
/// ```
/// use spart::geometry::Point3D;
/// let pt: Point3D<()> = Point3D::new(1.0, 2.0, 3.0, None);
/// ```
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Point3D<T> {
    /// The x-coordinate of the point.
    pub x: f64,
    /// The y-coordinate of the point.
    pub y: f64,
    /// The z-coordinate of the point.
    pub z: f64,
    /// Optional associated data.
    pub data: Option<T>,
}

impl<T: PartialEq> PartialEq for Point3D<T> {
    fn eq(&self, other: &Self) -> bool {
        OrderedFloat(self.x) == OrderedFloat(other.x)
            && OrderedFloat(self.y) == OrderedFloat(other.y)
            && OrderedFloat(self.z) == OrderedFloat(other.z)
            && self.data == other.data
    }
}

impl<T: Eq> Eq for Point3D<T> {}

impl<T: PartialOrd> PartialOrd for Point3D<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (
            OrderedFloat(self.x),
            OrderedFloat(self.y),
            OrderedFloat(self.z),
        )
            .partial_cmp(&(
                OrderedFloat(other.x),
                OrderedFloat(other.y),
                OrderedFloat(other.z),
            )) {
            Some(Ordering::Equal) => self.data.partial_cmp(&other.data),
            other => other,
        }
    }
}

impl<T: Ord> Ord for Point3D<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (
            OrderedFloat(self.x),
            OrderedFloat(self.y),
            OrderedFloat(self.z),
        )
            .cmp(&(
                OrderedFloat(other.x),
                OrderedFloat(other.y),
                OrderedFloat(other.z),
            )) {
            Ordering::Equal => self.data.cmp(&other.data),
            other => other,
        }
    }
}

impl<T> Point3D<T> {
    /// Creates a new `Point3D` with the given coordinates and optional data.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinate.
    /// * `y` - The y-coordinate.
    /// * `z` - The z-coordinate.
    /// * `data` - Optional data associated with the point.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Point3D;
    /// let pt: Point3D<()> = Point3D::new(1.0, 2.0, 3.0, None);
    /// ```
    pub fn new(x: f64, y: f64, z: f64, data: Option<T>) -> Self {
        let pt = Self { x, y, z, data };
        debug!("Point3D::new() -> x: {}, y: {}, z: {}", pt.x, pt.y, pt.z);
        pt
    }

    /// Computes the squared Euclidean distance between this point and another.
    ///
    /// # Arguments
    ///
    /// * `other` - The other 3D point.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Point3D;
    /// let a: Point3D<()> = Point3D::new(0.0, 0.0, 0.0, None);
    /// let b: Point3D<()> = Point3D::new(1.0, 2.0, 2.0, None);
    /// assert_eq!(a.distance_sq(&b), 9.0);
    /// ```
    #[inline]
    pub fn distance_sq(&self, other: &Point3D<T>) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        let dist = dx * dx + dy * dy + dz * dz;
        debug!(
            "Point3D::distance_sq(): self: (x: {}, y: {}, z: {}), other: (x: {}, y: {}, z: {}), result: {}",
            self.x, self.y, self.z, other.x, other.y, other.z, dist
        );
        dist
    }
}

/// Represents a cube (or cuboid) in 3D space.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Cube {
    /// The x-coordinate of the cube's top-left-front corner.
    pub x: f64,
    /// The y-coordinate of the cube's top-left-front corner.
    pub y: f64,
    /// The z-coordinate of the cube's top-left-front corner.
    pub z: f64,
    /// The width of the cube.
    pub width: f64,
    /// The height of the cube.
    pub height: f64,
    /// The depth of the cube.
    pub depth: f64,
}

impl Cube {
    /// Determines if the cube contains the given 3D point.
    ///
    /// # Arguments
    ///
    /// * `point` - The 3D point to test.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::{Cube, Point3D};
    /// let cube = Cube { x: 0.0, y: 0.0, z: 0.0, width: 10.0, height: 10.0, depth: 10.0 };
    /// let pt: Point3D<()> = Point3D::new(5.0, 5.0, 5.0, None);
    /// assert!(cube.contains(&pt));
    /// ```
    pub fn contains<T>(&self, point: &Point3D<T>) -> bool {
        let res = point.x >= self.x
            && point.x <= self.x + self.width
            && point.y >= self.y
            && point.y <= self.y + self.height
            && point.z >= self.z
            && point.z <= self.z + self.depth;
        debug!(
            "Cube::contains(): self: (x: {}, y: {}, z: {}, w: {}, h: {}, d: {}), point: (x: {}, y: {}, z: {}), result: {}",
            self.x,
            self.y,
            self.z,
            self.width,
            self.height,
            self.depth,
            point.x,
            point.y,
            point.z,
            res
        );
        res
    }

    /// Determines whether this cube intersects with another cube.
    ///
    /// # Arguments
    ///
    /// * `other` - The other cube.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Cube;
    /// let a = Cube { x: 0.0, y: 0.0, z: 0.0, width: 5.0, height: 5.0, depth: 5.0 };
    /// let b = Cube { x: 3.0, y: 3.0, z: 3.0, width: 5.0, height: 5.0, depth: 5.0 };
    /// assert!(a.intersects(&b));
    /// ```
    pub fn intersects(&self, other: &Cube) -> bool {
        let res = other.x <= self.x + self.width
            && other.x + other.width >= self.x
            && other.y <= self.y + self.height
            && other.y + other.height >= self.y
            && other.z <= self.z + self.depth
            && other.z + other.depth >= self.z;
        debug!(
            "Cube::intersects(): self: (x: {}, y: {}, z: {}, w: {}, h: {}, d: {}), other: (x: {}, y: {}, z: {}, w: {}, h: {}, d: {}), result: {}",
            self.x,
            self.y,
            self.z,
            self.width,
            self.height,
            self.depth,
            other.x,
            other.y,
            other.z,
            other.width,
            other.height,
            other.depth,
            res
        );
        res
    }

    /// Computes the volume of the cube.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Cube;
    /// let cube = Cube { x: 0.0, y: 0.0, z: 0.0, width: 2.0, height: 3.0, depth: 4.0 };
    /// assert_eq!(cube.area(), 24.0);
    /// ```
    pub fn area(&self) -> f64 {
        let vol = self.width * self.height * self.depth;
        debug!(
            "Cube::area(): (w: {}, h: {}, d: {}) -> {}",
            self.width, self.height, self.depth, vol
        );
        vol
    }

    /// Computes the union of this cube with another.
    ///
    /// The union is defined as the smallest cube that completely contains both cubes.
    ///
    /// # Arguments
    ///
    /// * `other` - The other cube.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Cube;
    /// let a = Cube { x: 0.0, y: 0.0, z: 0.0, width: 3.0, height: 3.0, depth: 3.0 };
    /// let b = Cube { x: 2.0, y: 2.0, z: 2.0, width: 3.0, height: 3.0, depth: 3.0 };
    /// let union_cube = a.union(&b);
    /// assert_eq!(union_cube.x, 0.0);
    /// ```
    pub fn union(&self, other: &Cube) -> Cube {
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let z1 = self.z.min(other.z);
        let x2 = (self.x + self.width).max(other.x + other.width);
        let y2 = (self.y + self.height).max(other.y + other.height);
        let z2 = (self.z + self.depth).max(other.z + other.depth);

        let union_cube = Cube {
            x: x1,
            y: y1,
            z: z1,
            width: span(x1, x2),
            height: span(y1, y2),
            depth: span(z1, z2),
        };
        debug!(
            "Cube::union(): self: (x: {}, y: {}, z: {}, w: {}, h: {}, d: {}), other: (x: {}, y: {}, z: {}, w: {}, h: {}, d: {}), result: (x: {}, y: {}, z: {}, w: {}, h: {}, d: {})",
            self.x,
            self.y,
            self.z,
            self.width,
            self.height,
            self.depth,
            other.x,
            other.y,
            other.z,
            other.width,
            other.height,
            other.depth,
            union_cube.x,
            union_cube.y,
            union_cube.z,
            union_cube.width,
            union_cube.height,
            union_cube.depth
        );
        union_cube
    }

    /// Computes the enlargement needed to include another cube.
    ///
    /// The enlargement is defined as the difference between the volume of the union and the volume of this cube.
    ///
    /// # Arguments
    ///
    /// * `other` - The other cube.
    ///
    /// # Examples
    ///
    /// ```
    /// use spart::geometry::Cube;
    /// let a = Cube { x: 0.0, y: 0.0, z: 0.0, width: 2.0, height: 2.0, depth: 2.0 };
    /// let b = Cube { x: 1.0, y: 1.0, z: 1.0, width: 2.0, height: 2.0, depth: 2.0 };
    /// let enlargement = a.enlargement(&b);
    /// assert!(enlargement >= 0.0);
    /// ```
    pub fn enlargement(&self, other: &Cube) -> f64 {
        let union_cube = self.union(other);
        let self_area = self.area();
        let union_area = union_cube.area();
        let extra = union_area - self_area;
        debug!(
            "Cube::enlargement(): self volume: {}, union volume: {}, enlargement: {}",
            self_area, union_area, extra
        );
        extra
    }
}

/// Trait for types that can provide the center and extent along a specified dimension.
pub trait BSPBounds {
    /// The number of dimensions supported.
    const DIM: usize;
    /// Returns the center coordinate along the specified dimension.
    ///
    /// # Arguments
    ///
    /// * `dim` - The dimension index.
    ///
    /// # Errors
    ///
    /// Returns `SpartError::InvalidDimension` if `dim` is not within the valid range.
    fn center(&self, dim: usize) -> Result<f64, SpartError>;
    /// Returns the extent (width, height, or depth) along the specified dimension.
    ///
    /// # Arguments
    ///
    /// * `dim` - The dimension index.
    ///
    /// # Errors
    ///
    /// Returns `SpartError::InvalidDimension` if `dim` is not within the valid range.
    fn extent(&self, dim: usize) -> Result<f64, SpartError>;
}

impl BSPBounds for Rectangle {
    const DIM: usize = 2;
    fn center(&self, dim: usize) -> Result<f64, SpartError> {
        match dim {
            0 => Ok(self.x + self.width / 2.0),
            1 => Ok(self.y + self.height / 2.0),
            _ => Err(SpartError::InvalidDimension {
                requested: dim,
                available: 2,
            }),
        }
    }
    fn extent(&self, dim: usize) -> Result<f64, SpartError> {
        match dim {
            0 => Ok(self.width),
            1 => Ok(self.height),
            _ => Err(SpartError::InvalidDimension {
                requested: dim,
                available: 2,
            }),
        }
    }
}

impl BSPBounds for Cube {
    const DIM: usize = 3;
    fn center(&self, dim: usize) -> Result<f64, SpartError> {
        match dim {
            0 => Ok(self.x + self.width / 2.0),
            1 => Ok(self.y + self.height / 2.0),
            2 => Ok(self.z + self.depth / 2.0),
            _ => Err(SpartError::InvalidDimension {
                requested: dim,
                available: 3,
            }),
        }
    }
    fn extent(&self, dim: usize) -> Result<f64, SpartError> {
        match dim {
            0 => Ok(self.width),
            1 => Ok(self.height),
            2 => Ok(self.depth),
            _ => Err(SpartError::InvalidDimension {
                requested: dim,
                available: 3,
            }),
        }
    }
}

/// Trait representing a bounding volume, such as a rectangle or cube.
///
/// This trait abstracts common operations for geometric volumes used in indexing.
pub trait BoundingVolume: Clone {
    /// Returns the area (or volume for 3D objects) of the bounding volume.
    fn area(&self) -> f64;
    /// Returns the smallest bounding volume that contains both `self` and `other`.
    fn union(&self, other: &Self) -> Self;
    /// Computes the enlargement required to include `other` in the bounding volume.
    ///
    /// By default, this is calculated as `union(other).area() - self.area()`.
    fn enlargement(&self, other: &Self) -> f64 {
        self.union(other).area() - self.area()
    }
    /// Determines whether the bounding volume intersects with another.
    fn intersects(&self, other: &Self) -> bool;

    /// Computes the overlap between two bounding volumes
    fn overlap(&self, other: &Self) -> f64;

    /// Computes the margin of a bounding box
    fn margin(&self) -> f64;
}

impl BoundingVolume for Rectangle {
    fn area(&self) -> f64 {
        let a = Rectangle::area(self);
        debug!("BoundingVolume (Rectangle)::area() -> {}", a);
        a
    }
    fn union(&self, other: &Self) -> Self {
        let u = Rectangle::union(self, other);
        debug!("BoundingVolume (Rectangle)::union() computed.");
        u
    }
    fn intersects(&self, other: &Self) -> bool {
        let i = Rectangle::intersects(self, other);
        debug!("BoundingVolume (Rectangle)::intersects() -> {}", i);
        i
    }
    fn overlap(&self, other: &Self) -> f64 {
        let overlap_x = (self.x + self.width).min(other.x + other.width) - self.x.max(other.x);
        let overlap_y = (self.y + self.height).min(other.y + other.height) - self.y.max(other.y);
        if overlap_x > 0.0 && overlap_y > 0.0 {
            overlap_x * overlap_y
        } else {
            0.0
        }
    }

    fn margin(&self) -> f64 {
        2.0 * (self.width + self.height)
    }
}

impl BoundingVolume for Cube {
    fn area(&self) -> f64 {
        let a = Cube::area(self);
        debug!("BoundingVolume (Cube)::area() -> {}", a);
        a
    }
    fn union(&self, other: &Self) -> Self {
        let u = Cube::union(self, other);
        debug!("BoundingVolume (Cube)::union() computed.");
        u
    }
    fn intersects(&self, other: &Self) -> bool {
        let i = Cube::intersects(self, other);
        debug!("BoundingVolume (Cube)::intersects() -> {}", i);
        i
    }
    fn overlap(&self, other: &Self) -> f64 {
        let overlap_x = (self.x + self.width).min(other.x + other.width) - self.x.max(other.x);
        let overlap_y = (self.y + self.height).min(other.y + other.height) - self.y.max(other.y);
        let overlap_z = (self.z + self.depth).min(other.z + other.depth) - self.z.max(other.z);
        if overlap_x > 0.0 && overlap_y > 0.0 && overlap_z > 0.0 {
            overlap_x * overlap_y * overlap_z
        } else {
            0.0
        }
    }

    fn margin(&self) -> f64 {
        2.0 * (self.width + self.height + self.depth)
    }
}

/// Extent given to the bounding volume of a single point.
///
/// Exactly zero, so that a box query over points means containment rather than "within an epsilon
/// of". An inflated extent used to make `RTree::range_search_bbox` report points just outside the
/// query, which the point-exact trees never did. The split heuristics are unaffected: they compare
/// the volumes of *groups* of points, which have real extent, and never the volume of one point.
const POINT_EXTENT: f64 = 0.0;

/// What a bounding volume has to satisfy to be usable by the R-tree family.
///
/// This exists only so that [`BoundedObject`] can be declared once instead of twice under a `cfg`,
/// with the serde requirements folded in when that feature is on. It is blanket-implemented, so you
/// never write an impl for it yourself.
#[cfg(feature = "serde")]
pub trait VolumeBound:
    BoundingVolume + std::fmt::Debug + Clone + serde::Serialize + for<'de> serde::Deserialize<'de>
{
}

#[cfg(feature = "serde")]
impl<V> VolumeBound for V where
    V: BoundingVolume
        + std::fmt::Debug
        + Clone
        + serde::Serialize
        + for<'de> serde::Deserialize<'de>
{
}

/// What a bounding volume has to satisfy to be usable by the R-tree family.
///
/// This exists only so that [`BoundedObject`] can be declared once instead of twice under a `cfg`.
/// It is blanket-implemented, so you never write an impl for it yourself.
#[cfg(not(feature = "serde"))]
pub trait VolumeBound: BoundingVolume + std::fmt::Debug + Clone {}

#[cfg(not(feature = "serde"))]
impl<V> VolumeBound for V where V: BoundingVolume + std::fmt::Debug + Clone {}

/// An object that can be indexed by its bounding volume.
///
/// Implemented for [`Point2D`] and [`Point3D`], and by anything else you want to put in an
/// [`RTree`](crate::rtree::RTree) or [`RStarTree`](crate::rstar_tree::RStarTree).
pub trait BoundedObject: std::fmt::Debug + Clone {
    /// The bounding volume this object reports, such as [`Rectangle`] for 2D or [`Cube`] for 3D.
    type Volume: VolumeBound;

    /// Returns the minimum bounding volume of the object.
    fn mbr(&self) -> Self::Volume;
}

impl<T: std::fmt::Debug + Clone> BoundedObject for Point2D<T> {
    type Volume = Rectangle;

    fn mbr(&self) -> Self::Volume {
        Rectangle {
            x: self.x,
            y: self.y,
            width: POINT_EXTENT,
            height: POINT_EXTENT,
        }
    }
}

impl<T: std::fmt::Debug + Clone> BoundedObject for Point3D<T> {
    type Volume = Cube;

    fn mbr(&self) -> Self::Volume {
        Cube {
            x: self.x,
            y: self.y,
            z: self.z,
            width: POINT_EXTENT,
            height: POINT_EXTENT,
            depth: POINT_EXTENT,
        }
    }
}

/// Trait for types that can compute the minimum distance to a given query.
pub trait HasMinDistance<Q> {
    /// Computes the minimum distance from the bounding volume to the given query.
    fn min_distance(&self, query: &Q) -> f64;

    /// Computes the *squared* minimum distance from the bounding volume to the given query.
    ///
    /// Search pruning compares against squared distances, so implementors should override this
    /// to avoid a `sqrt` that the caller only squares again.
    fn min_distance_sq(&self, query: &Q) -> f64 {
        let d = self.min_distance(query);
        d * d
    }
}

/// Trait for constructing a bounding volume from a point and a radius.
pub trait BoundingVolumeFromPoint<Q>: BoundingVolume {
    /// Creates a bounding volume that encapsulates a point with the specified radius.
    fn from_point_radius(query: &Q, radius: f64) -> Self;
}

impl<T> HasMinDistance<Point2D<T>> for Rectangle {
    fn min_distance(&self, point: &Point2D<T>) -> f64 {
        self.min_distance_sq(point).sqrt()
    }

    fn min_distance_sq(&self, point: &Point2D<T>) -> f64 {
        let dx = axis_distance(point.x, self.x, self.width);
        let dy = axis_distance(point.y, self.y, self.height);
        dx * dx + dy * dy
    }
}

impl<T> BoundingVolumeFromPoint<Point2D<T>> for Rectangle {
    fn from_point_radius(query: &Point2D<T>, radius: f64) -> Self {
        let x_lo = query.x - radius;
        let x_hi = query.x + radius;
        let y_lo = query.y - radius;
        let y_hi = query.y + radius;
        Rectangle {
            x: x_lo,
            y: y_lo,
            width: span(x_lo, x_hi),
            height: span(y_lo, y_hi),
        }
    }
}

impl<T> HasMinDistance<Point3D<T>> for Cube {
    fn min_distance(&self, point: &Point3D<T>) -> f64 {
        self.min_distance_sq(point).sqrt()
    }

    fn min_distance_sq(&self, point: &Point3D<T>) -> f64 {
        let dx = axis_distance(point.x, self.x, self.width);
        let dy = axis_distance(point.y, self.y, self.height);
        let dz = axis_distance(point.z, self.z, self.depth);
        dx * dx + dy * dy + dz * dz
    }
}

impl<T> BoundingVolumeFromPoint<Point3D<T>> for Cube {
    fn from_point_radius(query: &Point3D<T>, radius: f64) -> Self {
        let x_lo = query.x - radius;
        let x_hi = query.x + radius;
        let y_lo = query.y - radius;
        let y_hi = query.y + radius;
        let z_lo = query.z - radius;
        let z_hi = query.z + radius;
        Cube {
            x: x_lo,
            y: y_lo,
            z: z_lo,
            width: span(x_lo, x_hi),
            height: span(y_lo, y_hi),
            depth: span(z_lo, z_hi),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rectangle_contains_edges() {
        let rect = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        let corners = [
            Point2D::new(0.0, 0.0, None::<()>),
            Point2D::new(10.0, 0.0, None::<()>),
            Point2D::new(0.0, 10.0, None::<()>),
            Point2D::new(10.0, 10.0, None::<()>),
        ];
        for corner in corners {
            assert!(rect.contains(&corner));
        }
    }

    #[test]
    fn test_rectangle_intersects_touching_edges() {
        let rect = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        let touching = Rectangle {
            x: 10.0,
            y: 2.0,
            width: 5.0,
            height: 5.0,
        };
        let separate = Rectangle {
            x: 10.01,
            y: 0.0,
            width: 5.0,
            height: 5.0,
        };
        assert!(rect.intersects(&touching));
        assert!(!rect.intersects(&separate));
    }

    #[test]
    fn test_cube_contains_edges() {
        let cube = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 10.0,
            depth: 10.0,
        };
        let corners = [
            Point3D::new(0.0, 0.0, 0.0, None::<()>),
            Point3D::new(10.0, 0.0, 0.0, None::<()>),
            Point3D::new(0.0, 10.0, 0.0, None::<()>),
            Point3D::new(0.0, 0.0, 10.0, None::<()>),
            Point3D::new(10.0, 10.0, 10.0, None::<()>),
        ];
        for corner in corners {
            assert!(cube.contains(&corner));
        }
    }

    #[test]
    fn test_min_distance_inside_is_zero() {
        let rect = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        let inside = Point2D::new(5.0, 5.0, None::<()>);
        assert_eq!(rect.min_distance(&inside), 0.0);
    }

    #[test]
    fn test_bounding_volume_from_point_radius() {
        let query = Point2D::new(1.0, 2.0, None::<()>);
        let rect = Rectangle::from_point_radius(&query, 3.0);
        assert_eq!(rect.x, -2.0);
        assert_eq!(rect.y, -1.0);
        assert_eq!(rect.width, 6.0);
        assert_eq!(rect.height, 6.0);

        let query3 = Point3D::new(1.0, 2.0, 3.0, None::<()>);
        let cube = Cube::from_point_radius(&query3, 2.0);
        assert_eq!(cube.x, -1.0);
        assert_eq!(cube.y, 0.0);
        assert_eq!(cube.z, 1.0);
        assert_eq!(cube.width, 4.0);
        assert_eq!(cube.height, 4.0);
        assert_eq!(cube.depth, 4.0);
    }

    #[test]
    fn test_cube_intersects_touching_edges() {
        let c1 = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 10.0,
            depth: 10.0,
        };
        let c2 = Cube {
            x: 10.0,
            y: 0.0,
            z: 0.0,
            width: 5.0,
            height: 5.0,
            depth: 5.0,
        };
        assert!(c1.intersects(&c2));
    }

    #[test]
    fn test_triangle_inequality_distance() {
        let p1 = Point2D::new(0.0, 0.0, Some(1));
        let p2 = Point2D::new(3.0, 0.0, Some(2));
        let p3 = Point2D::new(3.0, 4.0, Some(3));

        let d12 = p1.distance_sq(&p2).sqrt();
        let d23 = p2.distance_sq(&p3).sqrt();
        let d13 = p1.distance_sq(&p3).sqrt();

        assert!(d13 <= d12 + d23 + 1e-9);
    }

    /// `union` must be tight: unioning with an already-contained volume has to be a no-op, or
    /// `enlargement` never reaches zero and every recomputed MBR creeps outwards.
    #[test]
    fn test_union_is_idempotent_and_enlargement_is_zero_when_contained() {
        let outer = Rectangle {
            x: -191.20362538993982,
            y: 3.5,
            width: 302.29038972380923,
            height: 17.25,
        };
        let inner = Rectangle {
            x: -100.5,
            y: 4.0,
            width: 1.0,
            height: 1.0,
        };

        let u = outer.union(&outer);
        assert_eq!(u.x, outer.x);
        assert_eq!(u.y, outer.y);
        assert_eq!(u.width, outer.width);
        assert_eq!(u.height, outer.height);
        assert_eq!(outer.enlargement(&outer), 0.0);
        assert_eq!(outer.enlargement(&inner), 0.0);

        let cube = Cube {
            x: -191.20362538993982,
            y: 3.5,
            z: -0.125,
            width: 302.29038972380923,
            height: 17.25,
            depth: 9.75,
        };
        let u3 = cube.union(&cube);
        assert_eq!(u3.width, cube.width);
        assert_eq!(u3.height, cube.height);
        assert_eq!(u3.depth, cube.depth);
        assert_eq!(cube.enlargement(&cube), 0.0);
    }

    /// Repeatedly folding volumes together must not grow the result without bound.
    #[test]
    fn test_repeated_union_does_not_drift() {
        let a = Rectangle {
            x: -191.20362538993982,
            y: 0.0,
            width: 302.29038972380923,
            height: 1.0,
        };
        let b = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 111.08676433386941,
            height: 1.0,
        };
        let once = a.union(&b);
        let mut acc = once.clone();
        for _ in 0..1000 {
            acc = acc.union(&b).union(&a);
        }
        assert_eq!(acc.width, once.width);
        assert_eq!(acc.height, once.height);
    }

    #[test]
    fn test_min_distance_sq_matches_min_distance() {
        let rect = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        for (x, y) in [(-3.0, -4.0), (5.0, 5.0), (15.0, 5.0), (12.0, 14.0)] {
            let p = Point2D::new(x, y, None::<()>);
            let d = rect.min_distance(&p);
            assert!((rect.min_distance_sq(&p) - d * d).abs() < 1e-12);
        }

        let cube = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 10.0,
            depth: 10.0,
        };
        for (x, y, z) in [(-1.0, -2.0, -2.0), (5.0, 5.0, 5.0), (11.0, 12.0, 13.0)] {
            let p = Point3D::new(x, y, z, None::<()>);
            let d = cube.min_distance(&p);
            assert!((cube.min_distance_sq(&p) - d * d).abs() < 1e-12);
        }
    }

    #[test]
    fn test_rectangle_union_negative_coords_contains_corners() {
        let r1 = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 111.08676433386941,
            height: 1.0,
        };
        let r2 = Rectangle {
            x: -191.20362538993982,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        };

        let union = r1.union(&r2);

        let r1_min: Point2D<()> = Point2D::new(r1.x, r1.y, None);
        let r1_max: Point2D<()> = Point2D::new(r1.x + r1.width, r1.y + r1.height, None);
        assert!(union.contains(&r1_min));
        assert!(union.contains(&r1_max));

        let r2_min: Point2D<()> = Point2D::new(r2.x, r2.y, None);
        let r2_max: Point2D<()> = Point2D::new(r2.x + r2.width, r2.y + r2.height, None);
        assert!(union.contains(&r2_min));
        assert!(union.contains(&r2_max));
    }

    #[test]
    fn test_span_exact_subtraction_stays_tight() {
        // `hi - lo` is representable here, so the extent must come back unwidened. A wider extent
        // would make `union` non-idempotent and `enlargement` non-zero for a contained volume.
        assert_eq!(span(0.0, 1.0), 1.0);
        assert_eq!(span(-5.0, 5.0), 10.0);
        assert_eq!(span(2.5, 7.5), 5.0);
    }

    #[test]
    fn test_span_widens_when_subtraction_rounds_down() {
        // Magnitudes far enough apart that the subtraction rounds down: `lo + (hi - lo) < hi`.
        let (lo, hi) = (-1e17, 0.1);
        let naive = hi - lo;
        assert!(
            lo + naive < hi,
            "input no longer exercises the widening path"
        );

        let len = span(lo, hi);
        assert!(lo + len >= hi, "span must reach hi");
        // One ULP is both necessary and sufficient; anything more would not be the smallest extent.
        assert_eq!(len, f64::from_bits(naive.to_bits() + 1));
    }

    #[test]
    fn test_span_degenerate_and_non_finite_inputs() {
        assert_eq!(span(1.0, 1.0), 0.0);
        assert_eq!(span(5.0, 1.0), -4.0);
        assert!(span(f64::NAN, 1.0).is_nan());
        assert_eq!(span(f64::NEG_INFINITY, f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn test_rectangle_bsp_bounds_reject_out_of_range_dimension() {
        let rect = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 20.0,
        };
        assert_eq!(rect.center(0), Ok(5.0));
        assert_eq!(rect.center(1), Ok(10.0));
        assert_eq!(rect.extent(0), Ok(10.0));
        assert_eq!(rect.extent(1), Ok(20.0));

        let expected = Err(SpartError::InvalidDimension {
            requested: 2,
            available: 2,
        });
        assert_eq!(rect.center(2), expected);
        assert_eq!(rect.extent(2), expected);
    }

    #[test]
    fn test_cube_bsp_bounds_reject_out_of_range_dimension() {
        let cube = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 20.0,
            depth: 30.0,
        };
        assert_eq!(cube.center(0), Ok(5.0));
        assert_eq!(cube.center(1), Ok(10.0));
        assert_eq!(cube.center(2), Ok(15.0));
        assert_eq!(cube.extent(0), Ok(10.0));
        assert_eq!(cube.extent(1), Ok(20.0));
        assert_eq!(cube.extent(2), Ok(30.0));

        let expected = Err(SpartError::InvalidDimension {
            requested: 3,
            available: 3,
        });
        assert_eq!(cube.center(3), expected);
        assert_eq!(cube.extent(3), expected);
    }

    #[test]
    fn test_point2d_ordering_breaks_coordinate_ties_with_data() {
        let a = Point2D::new(1.0, 2.0, Some(1));
        let same_coords = Point2D::new(1.0, 2.0, Some(2));
        let greater_y = Point2D::new(1.0, 3.0, Some(0));
        let greater_x = Point2D::new(2.0, 0.0, Some(0));

        // Coordinates decide first, x before y, and the payload only breaks a full tie.
        assert_eq!(a.cmp(&greater_x), Ordering::Less);
        assert_eq!(a.cmp(&greater_y), Ordering::Less);
        assert_eq!(greater_y.cmp(&a), Ordering::Greater);
        assert_eq!(a.cmp(&same_coords), Ordering::Less);
        assert_eq!(a.cmp(&Point2D::new(1.0, 2.0, Some(1))), Ordering::Equal);

        assert_eq!(a.partial_cmp(&same_coords), Some(Ordering::Less));
        assert_eq!(a.partial_cmp(&greater_y), Some(Ordering::Less));
    }

    #[test]
    fn test_point3d_ordering_breaks_coordinate_ties_with_data() {
        let a = Point3D::new(1.0, 2.0, 3.0, Some(1));
        let same_coords = Point3D::new(1.0, 2.0, 3.0, Some(2));
        let greater_z = Point3D::new(1.0, 2.0, 4.0, Some(0));
        let greater_y = Point3D::new(1.0, 3.0, 0.0, Some(0));

        assert_eq!(a.cmp(&greater_z), Ordering::Less);
        assert_eq!(a.cmp(&greater_y), Ordering::Less);
        assert_eq!(greater_z.cmp(&a), Ordering::Greater);
        assert_eq!(a.cmp(&same_coords), Ordering::Less);
        assert_eq!(
            a.cmp(&Point3D::new(1.0, 2.0, 3.0, Some(1))),
            Ordering::Equal
        );

        assert_eq!(a.partial_cmp(&same_coords), Some(Ordering::Less));
        assert_eq!(a.partial_cmp(&greater_z), Some(Ordering::Less));
    }

    #[test]
    fn test_point_ordering_is_total_over_nan_coordinates() {
        // The coordinates are wrapped in `OrderedFloat`, so a NaN coordinate still yields an
        // ordering rather than `None`. Sorting a set of points must not depend on NaN luck.
        let nan: Point2D<i32> = Point2D::new(f64::NAN, 0.0, Some(0));
        let finite: Point2D<i32> = Point2D::new(1.0, 0.0, Some(0));
        assert!(nan.partial_cmp(&finite).is_some());
        assert!(finite.partial_cmp(&nan).is_some());
        assert_eq!(
            nan.cmp(&Point2D::new(f64::NAN, 0.0, Some(0))),
            Ordering::Equal
        );
    }

    #[test]
    fn test_has_min_distance_default_squares_min_distance() {
        // Every implementor in the crate overrides `min_distance_sq`, so the default body is only
        // reachable through a type that does not. It still has to agree with `min_distance`.
        struct OnlyMinDistance(f64);
        impl HasMinDistance<f64> for OnlyMinDistance {
            fn min_distance(&self, query: &f64) -> f64 {
                (self.0 - query).abs()
            }
        }

        let volume = OnlyMinDistance(7.0);
        assert_eq!(volume.min_distance(&3.0), 4.0);
        assert_eq!(volume.min_distance_sq(&3.0), 16.0);
    }

    #[test]
    fn test_from_point_radius_covers_rounding_boundary() {
        let radius = 1.0 + 3.0 * f64::EPSILON;

        let q2 = Point2D::new(-1.0, -1.0, None::<()>);
        let rect = Rectangle::from_point_radius(&q2, radius);
        let p2_x = Point2D::new(2.5 * f64::EPSILON, -1.0, None::<()>);
        let p2_y = Point2D::new(-1.0, 2.5 * f64::EPSILON, None::<()>);
        assert!(EuclideanDistance::distance_sq(&q2, &p2_x) < radius * radius);
        assert!(EuclideanDistance::distance_sq(&q2, &p2_y) < radius * radius);
        assert!(rect.x + rect.width >= q2.x + radius);
        assert!(rect.y + rect.height >= q2.y + radius);
        assert!(rect.contains(&p2_x));
        assert!(rect.contains(&p2_y));

        let q3 = Point3D::new(-1.0, -1.0, -1.0, None::<()>);
        let cube = Cube::from_point_radius(&q3, radius);
        let p3_x = Point3D::new(2.5 * f64::EPSILON, -1.0, -1.0, None::<()>);
        let p3_y = Point3D::new(-1.0, 2.5 * f64::EPSILON, -1.0, None::<()>);
        let p3_z = Point3D::new(-1.0, -1.0, 2.5 * f64::EPSILON, None::<()>);
        assert!(EuclideanDistance::distance_sq(&q3, &p3_x) < radius * radius);
        assert!(EuclideanDistance::distance_sq(&q3, &p3_y) < radius * radius);
        assert!(EuclideanDistance::distance_sq(&q3, &p3_z) < radius * radius);
        assert!(cube.x + cube.width >= q3.x + radius);
        assert!(cube.y + cube.height >= q3.y + radius);
        assert!(cube.z + cube.depth >= q3.z + radius);
        assert!(cube.contains(&p3_x));
        assert!(cube.contains(&p3_y));
        assert!(cube.contains(&p3_z));
    }

    #[test]
    fn test_intersects_nan_is_false() {
        let finite_rect = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        let nan_rects = [
            Rectangle {
                x: f64::NAN,
                ..finite_rect
            },
            Rectangle {
                y: f64::NAN,
                ..finite_rect
            },
            Rectangle {
                width: f64::NAN,
                ..finite_rect
            },
            Rectangle {
                height: f64::NAN,
                ..finite_rect
            },
        ];
        for nan_rect in &nan_rects {
            assert!(!finite_rect.intersects(nan_rect));
            assert!(!nan_rect.intersects(&finite_rect));
            assert!(!nan_rect.intersects(nan_rect));
        }

        let finite_cube = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 10.0,
            height: 10.0,
            depth: 10.0,
        };
        let nan_cubes = [
            Cube {
                x: f64::NAN,
                ..finite_cube
            },
            Cube {
                y: f64::NAN,
                ..finite_cube
            },
            Cube {
                z: f64::NAN,
                ..finite_cube
            },
            Cube {
                width: f64::NAN,
                ..finite_cube
            },
            Cube {
                height: f64::NAN,
                ..finite_cube
            },
            Cube {
                depth: f64::NAN,
                ..finite_cube
            },
        ];
        for nan_cube in &nan_cubes {
            assert!(!finite_cube.intersects(nan_cube));
            assert!(!nan_cube.intersects(&finite_cube));
            assert!(!nan_cube.intersects(nan_cube));
        }
    }
}
