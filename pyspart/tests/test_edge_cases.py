"""
Test edge cases and error handling for PySpart
"""
import pytest

from pyspart import (
    Point2D, Point3D,
    Quadtree, Octree,
    KdTree2D, KdTree3D,
    RTree2D, RTree3D,
    RStarTree2D, RStarTree3D
)


class TestEdgeCases:
    """Test edge cases and boundary conditions"""

    def test_quadtree_zero_capacity_error(self):
        """Test that zero capacity raises an error"""
        boundary = {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}
        with pytest.raises(ValueError):
            Quadtree(boundary, 0)

    def test_octree_zero_capacity_error(self):
        """Test that zero capacity raises an error"""
        boundary = {"x": 0.0, "y": 0.0, "z": 0.0, "width": 100.0, "height": 100.0, "depth": 100.0}
        with pytest.raises(ValueError):
            Octree(boundary, 0)

    def test_rtree_zero_capacity_error(self):
        """Test that zero capacity raises an error"""
        with pytest.raises(ValueError):
            RTree2D(0)
        with pytest.raises(ValueError):
            RTree3D(0)

    def test_rstar_tree_zero_capacity_error(self):
        """Test that zero capacity raises an error"""
        with pytest.raises(ValueError):
            RStarTree2D(0)
        with pytest.raises(ValueError):
            RStarTree3D(0)

    def test_knn_search_k_zero(self):
        """Test kNN search with k=0 returns empty list"""
        kd = KdTree2D()
        kd.insert(Point2D(1.0, 2.0, "data"))
        results = kd.knn_search(Point2D(0.0, 0.0, None), 0)
        assert len(results) == 0

    def test_knn_search_empty_tree(self):
        """Test kNN search on empty tree returns empty list"""
        kd = KdTree2D()
        results = kd.knn_search(Point2D(0.0, 0.0, None), 5)
        assert len(results) == 0

    def test_range_search_zero_radius(self):
        """Test range search with radius=0 finds exact matches"""
        kd = KdTree2D()
        exact_point = Point2D(5.0, 5.0, "exact")
        nearby_point = Point2D(5.1, 5.0, "nearby")

        kd.insert(exact_point)
        kd.insert(nearby_point)

        results = kd.range_search(Point2D(5.0, 5.0, None), 0.0)
        assert len(results) == 1
        assert results[0].data == "exact"

    def test_range_search_empty_tree(self):
        """Test range search on empty tree returns empty list"""
        kd = KdTree2D()
        results = kd.range_search(Point2D(0.0, 0.0, None), 10.0)
        assert len(results) == 0

    def test_delete_nonexistent_point(self):
        """Test deleting a point that doesn't exist returns False"""
        kd = KdTree2D()
        kd.insert(Point2D(1.0, 1.0, "exists"))

        result = kd.delete(Point2D(99.0, 99.0, "nonexistent"))
        assert result == False

    def test_delete_from_empty_tree(self):
        """Test deleting from empty tree returns False"""
        kd = KdTree2D()
        result = kd.delete(Point2D(1.0, 1.0, "data"))
        assert result == False

    def test_quadtree_out_of_bounds_insert(self):
        """Test inserting point outside quadtree boundary"""
        boundary = {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}
        qt = Quadtree(boundary, 4)

        # Point outside boundary should not be inserted
        result = qt.insert(Point2D(150.0, 150.0, "outside"))
        assert result == False

        # Verify it wasn't inserted
        results = qt.knn_search(Point2D(150.0, 150.0, None), 1)
        assert len(results) == 0

    def test_octree_out_of_bounds_insert(self):
        """Test inserting point outside octree boundary"""
        boundary = {"x": 0.0, "y": 0.0, "z": 0.0, "width": 100.0, "height": 100.0, "depth": 100.0}
        ot = Octree(boundary, 4)

        # Point outside boundary should not be inserted
        result = ot.insert(Point3D(150.0, 150.0, 150.0, "outside"))
        assert result == False

    def test_bulk_insert_empty_list(self):
        """Test bulk insert with empty list doesn't crash"""
        kd = KdTree2D()
        kd.insert_bulk([])

        # Tree should still be empty
        results = kd.knn_search(Point2D(0.0, 0.0, None), 1)
        assert len(results) == 0

    def test_duplicate_points(self):
        """Test handling of duplicate points"""
        kd = KdTree2D()
        p1 = Point2D(5.0, 5.0, "first")
        p2 = Point2D(5.0, 5.0, "second")
        p3 = Point2D(5.0, 5.0, "third")

        kd.insert(p1)
        kd.insert(p2)
        kd.insert(p3)

        # All duplicates should be stored
        results = kd.knn_search(Point2D(5.0, 5.0, None), 3)
        assert len(results) == 3

    def test_point_on_boundary(self):
        """Test points exactly on quadtree boundary"""
        boundary = {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}
        qt = Quadtree(boundary, 4)

        # Points on boundary should be included
        corner_points = [
            Point2D(0.0, 0.0, "corner1"),
            Point2D(100.0, 100.0, "corner2"),
            Point2D(0.0, 100.0, "corner3"),
            Point2D(100.0, 0.0, "corner4"),
        ]

        for p in corner_points:
            result = qt.insert(p)
            assert result == True

    def test_large_k_value(self):
        """Test kNN search with k larger than number of points"""
        kd = KdTree2D()
        kd.insert(Point2D(1.0, 1.0, "p1"))
        kd.insert(Point2D(2.0, 2.0, "p2"))

        # Request more neighbors than available
        results = kd.knn_search(Point2D(0.0, 0.0, None), 100)
        assert len(results) == 2  # Should return all available points

    def test_negative_coordinates(self):
        """Test handling of negative coordinates"""
        kd = KdTree2D()
        kd.insert(Point2D(-10.0, -20.0, "negative"))
        kd.insert(Point2D(10.0, 20.0, "positive"))

        results = kd.knn_search(Point2D(-10.0, -20.0, None), 1)
        assert len(results) == 1
        assert results[0].data == "negative"

    def test_very_large_coordinates(self):
        """Test handling of very large coordinate values"""
        kd = KdTree2D()
        kd.insert(Point2D(1e10, 1e10, "huge"))
        kd.insert(Point2D(1e10 + 1, 1e10 + 1, "huge2"))

        results = kd.knn_search(Point2D(1e10, 1e10, None), 1)
        assert len(results) == 1
        assert results[0].data == "huge"

    def test_mixed_data_types(self):
        """Test that points can store different types of data"""
        kd = KdTree2D()
        kd.insert(Point2D(1.0, 1.0, "string"))
        kd.insert(Point2D(2.0, 2.0, 123))
        kd.insert(Point2D(3.0, 3.0, {"key": "value"}))
        kd.insert(Point2D(4.0, 4.0, [1, 2, 3]))
        kd.insert(Point2D(5.0, 5.0, None))

        results = kd.knn_search(Point2D(3.0, 3.0, None), 1)
        assert results[0].data == {"key": "value"}


class TestDataIntegrity:
    """Test data integrity across operations"""

    def test_data_preserved_after_operations(self):
        """Test that point data is preserved through various operations"""
        data = {"id": 123, "name": "test_point", "metadata": {"type": "sensor"}}
        point = Point2D(10.0, 20.0, data)

        kd = KdTree2D()
        kd.insert(point)

        # Retrieve and verify data
        results = kd.knn_search(Point2D(10.0, 20.0, None), 1)
        assert results[0].data == data

    def test_coordinates_preserved(self):
        """Test that coordinates are exactly preserved"""
        x, y = 12.3456789, 98.7654321
        point = Point2D(x, y, "data")

        kd = KdTree2D()
        kd.insert(point)

        results = kd.knn_search(Point2D(x, y, None), 1)
        assert results[0].x == x
        assert results[0].y == y

    def test_knn_returns_correct_distances(self):
        """Test that kNN search returns points in correct distance order"""
        kd = KdTree2D()
        kd.insert(Point2D(0.0, 0.0, "origin"))
        kd.insert(Point2D(1.0, 0.0, "close"))
        kd.insert(Point2D(10.0, 0.0, "far"))

        target = Point2D(0.0, 0.0, None)
        results = kd.knn_search(target, 3)

        # Calculate distances
        distances = []
        for p in results:
            dist = ((p.x - target.x) ** 2 + (p.y - target.y) ** 2) ** 0.5
            distances.append(dist)

        # Verify sorted by distance
        assert distances == sorted(distances)

    def test_range_search_radius_boundary(self):
        """Test that range search correctly handles points on radius boundary"""
        kd = KdTree2D()
        kd.insert(Point2D(0.0, 0.0, "center"))
        kd.insert(Point2D(10.0, 0.0, "on_boundary"))  # Exactly 10 units away
        kd.insert(Point2D(10.1, 0.0, "outside"))  # Just outside

        results = kd.range_search(Point2D(0.0, 0.0, None), 10.0)

        # Should include center and boundary point
        data_list = [p.data for p in results]
        assert "center" in data_list
        assert "on_boundary" in data_list
        assert "outside" not in data_list


class TestBoundaryExtraction:
    """Test the dict-to-Rectangle and dict-to-Cube conversions.

    These paths are the FromPyObject impls in the Rust bindings, so they are invisible to both
    coverage.py (the module is compiled) and tarpaulin (no Rust test drives them).

    The assertions deliberately check the exception *type* for errors PyO3 generates, and the
    message only for the ones the bindings raise themselves. PyO3's own wording is not a stable
    contract: it changed from "cannot be converted to 'PyDict'" to "is not an instance of 'dict'"
    between 0.25 and 0.29.
    """

    RECT = {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}
    CUBE = {"x": 0.0, "y": 0.0, "z": 0.0, "width": 100.0, "height": 100.0, "depth": 100.0}

    @pytest.mark.parametrize("boundary", ["not a dict", 42, [0, 0, 100, 100], None, (0, 0, 100, 100)])
    def test_quadtree_rejects_non_dict_boundary(self, boundary):
        with pytest.raises(TypeError):
            Quadtree(boundary, 4)

    @pytest.mark.parametrize("missing", ["x", "y", "width", "height"])
    def test_quadtree_reports_the_missing_boundary_key(self, missing):
        boundary = {k: v for k, v in self.RECT.items() if k != missing}
        with pytest.raises(ValueError, match=f"missing '{missing}'"):
            Quadtree(boundary, 4)

    @pytest.mark.parametrize("missing", ["x", "y", "z", "width", "height", "depth"])
    def test_octree_reports_the_missing_boundary_key(self, missing):
        boundary = {k: v for k, v in self.CUBE.items() if k != missing}
        with pytest.raises(ValueError, match=f"missing '{missing}'"):
            Octree(boundary, 4)

    @pytest.mark.parametrize("bad", ["nope", None, [1.0], {}])
    def test_quadtree_rejects_non_numeric_boundary_value(self, bad):
        boundary = dict(self.RECT, x=bad)
        with pytest.raises(TypeError):
            Quadtree(boundary, 4)

    def test_octree_rejects_non_dict_boundary(self):
        with pytest.raises(TypeError):
            Octree("not a dict", 4)

    def test_boundary_accepts_integer_coordinates(self):
        """Python ints are valid f64 sources, so an int-valued boundary must be accepted."""
        tree = Quadtree({"x": 0, "y": 0, "width": 100, "height": 100}, 4)
        assert tree.insert(Point2D(10.0, 10.0, "a"))
        assert len(tree) == 1

    def test_range_search_bbox_rejects_non_dict_query(self):
        tree = Quadtree(self.RECT, 4)
        tree.insert(Point2D(10.0, 10.0, "a"))
        with pytest.raises(TypeError):
            tree.range_search_bbox(42)

    def test_range_search_bbox_reports_the_missing_query_key(self):
        tree = Quadtree(self.RECT, 4)
        tree.insert(Point2D(10.0, 10.0, "a"))
        with pytest.raises(ValueError, match="missing 'width'"):
            tree.range_search_bbox({"x": 0.0, "y": 0.0, "height": 100.0})

    def test_octree_range_search_bbox_reports_the_missing_query_key(self):
        tree = Octree(self.CUBE, 4)
        tree.insert(Point3D(10.0, 10.0, 10.0, "a"))
        with pytest.raises(ValueError, match="missing 'depth'"):
            tree.range_search_bbox({k: v for k, v in self.CUBE.items() if k != "depth"})

    def test_extra_boundary_keys_are_ignored(self):
        """Only the named keys are read, so an unrelated extra key must not be an error."""
        tree = Quadtree(dict(self.RECT, unrelated="ignored"), 4)
        assert tree.insert(Point2D(10.0, 10.0, "a"))
        assert len(tree) == 1

    @pytest.mark.parametrize(
        "bad_rect",
        [
            {"x": 0.0, "y": 0.0, "width": -1.0, "height": 10.0},
            {"x": 0.0, "y": 0.0, "width": 10.0, "height": -1.0},
            {"x": 0.0, "y": 0.0, "width": float("nan"), "height": 10.0},
            {"x": 0.0, "y": 0.0, "width": 10.0, "height": float("inf")},
            {"x": float("nan"), "y": 0.0, "width": 10.0, "height": 10.0},
            {"x": float("-inf"), "y": 0.0, "width": 10.0, "height": 10.0},
            {"x": 1e308, "y": 0.0, "width": 1e308, "height": 10.0},
        ],
    )
    def test_quadtree_rejects_invalid_boundary_extents(self, bad_rect):
        with pytest.raises(ValueError):
            Quadtree(bad_rect, 4)

    @pytest.mark.parametrize(
        "bad_cube",
        [
            {"x": 0.0, "y": 0.0, "z": 0.0, "width": -1.0, "height": 10.0, "depth": 10.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "width": 10.0, "height": -1.0, "depth": 10.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "width": 10.0, "height": 10.0, "depth": -1.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "width": float("inf"), "height": 10.0, "depth": 10.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "width": 10.0, "height": float("nan"), "depth": 10.0},
            {"x": 0.0, "y": 0.0, "z": float("inf"), "width": 10.0, "height": 10.0, "depth": 10.0},
            {"x": 0.0, "y": 0.0, "z": 1e308, "width": 10.0, "height": 10.0, "depth": 1e308},
        ],
    )
    def test_octree_rejects_invalid_boundary_extents(self, bad_cube):
        with pytest.raises(ValueError):
            Octree(bad_cube, 4)

    def test_zero_extent_boundary_is_accepted(self):
        qt = Quadtree({"x": 5.0, "y": 5.0, "width": 0.0, "height": 0.0}, 4)
        assert qt.insert(Point2D(5.0, 5.0, "exact"))
        ot = Octree({"x": 5.0, "y": 5.0, "z": 5.0, "width": 0.0, "height": 0.0, "depth": 0.0}, 4)
        assert ot.insert(Point3D(5.0, 5.0, 5.0, "exact"))

    def test_range_search_bbox_rejects_invalid_query_extents(self):
        qt = Quadtree(self.RECT, 4)
        qt.insert(Point2D(10.0, 10.0, "a"))
        with pytest.raises(ValueError):
            qt.range_search_bbox({"x": 0.0, "y": 0.0, "width": -5.0, "height": 10.0})
        with pytest.raises(ValueError):
            qt.range_search_bbox({"x": 0.0, "y": 0.0, "width": float("nan"), "height": 10.0})

        ot = Octree(self.CUBE, 4)
        ot.insert(Point3D(10.0, 10.0, 10.0, "a"))
        with pytest.raises(ValueError):
            ot.range_search_bbox(
                {"x": 0.0, "y": 0.0, "z": 0.0, "width": 10.0, "height": 10.0, "depth": float("inf")}
            )


class _AmbiguousEq:
    """Mimics payloads such as NumPy arrays whose __eq__ cannot be coerced to bool."""

    def __eq__(self, other):
        raise ValueError("The truth value of an array with more than one element is ambiguous")


class TestPythonProtocolCompliance:
    """Test Python data model compliance for Point2D, Point3D, and tree containers."""

    def test_point2d_equality_with_other_types(self):
        p = Point2D(1.0, 2.0, "a")
        assert (p == p) is True
        assert (p != p) is False
        assert (p == None) is False  # noqa: E711
        assert (p != None) is True  # noqa: E711
        assert (p == "not a point") is False
        assert (p != "not a point") is True
        assert (p == Point3D(1.0, 2.0, 0.0, "a")) is False
        assert (p != Point3D(1.0, 2.0, 0.0, "a")) is True
        assert p in [None, "other", p]
        with pytest.raises(TypeError):
            _ = p < p

    def test_point3d_equality_with_other_types(self):
        p = Point3D(1.0, 2.0, 3.0, "a")
        assert (p == p) is True
        assert (p != p) is False
        assert (p == None) is False  # noqa: E711
        assert (p != None) is True  # noqa: E711
        assert (p == "not a point") is False
        assert (p != "not a point") is True
        assert (p == Point2D(1.0, 2.0, "a")) is False
        assert (p != Point2D(1.0, 2.0, "a")) is True
        assert p in [None, "other", p]
        with pytest.raises(TypeError):
            _ = p < p

    def test_points_are_not_hashable(self):
        from collections.abc import Hashable

        assert Point2D.__hash__ is None
        assert Point3D.__hash__ is None
        assert not issubclass(Point2D, Hashable)
        assert not issubclass(Point3D, Hashable)
        p2 = Point2D(1.0, 2.0, "a")
        p3 = Point3D(1.0, 2.0, 3.0, "a")
        assert not isinstance(p2, Hashable)
        assert not isinstance(p3, Hashable)
        with pytest.raises(TypeError):
            hash(p2)
        with pytest.raises(TypeError):
            hash(p3)

    @pytest.mark.parametrize(
        "tree_factory,wrong_point",
        [
            (
                lambda: Quadtree({"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}, 4),
                Point3D(1.0, 2.0, 3.0, "a"),
            ),
            (
                lambda: Octree(
                    {"x": 0.0, "y": 0.0, "z": 0.0, "width": 100.0, "height": 100.0, "depth": 100.0},
                    4,
                ),
                Point2D(1.0, 2.0, "a"),
            ),
            (KdTree2D, Point3D(1.0, 2.0, 3.0, "a")),
            (KdTree3D, Point2D(1.0, 2.0, "a")),
            (lambda: RTree2D(4), Point3D(1.0, 2.0, 3.0, "a")),
            (lambda: RTree3D(4), Point2D(1.0, 2.0, "a")),
            (lambda: RStarTree2D(4), Point3D(1.0, 2.0, 3.0, "a")),
            (lambda: RStarTree3D(4), Point2D(1.0, 2.0, "a")),
        ],
    )
    def test_tree_contains_mismatched_types_returns_false(self, tree_factory, wrong_point):
        tree = tree_factory()
        assert (None in tree) is False
        assert ("not a point" in tree) is False
        assert (42 in tree) is False
        assert (wrong_point in tree) is False

    def test_point_equality_reflexive_for_non_reflexive_payloads(self):
        nan = float("nan")
        ambiguous = _AmbiguousEq()
        for payload in (nan, ambiguous):
            p2 = Point2D(1.0, 2.0, payload)
            assert p2 == p2
            assert not (p2 != p2)
            p3 = Point3D(1.0, 2.0, 3.0, payload)
            assert p3 == p3
            assert not (p3 != p3)

    @pytest.mark.parametrize(
        "tree_factory,make_point",
        [
            (
                lambda: Quadtree({"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}, 4),
                lambda x, d: Point2D(x, x, d),
            ),
            (
                lambda: Octree(
                    {"x": 0.0, "y": 0.0, "z": 0.0, "width": 100.0, "height": 100.0, "depth": 100.0},
                    4,
                ),
                lambda x, d: Point3D(x, x, x, d),
            ),
            (KdTree2D, lambda x, d: Point2D(x, x, d)),
            (KdTree3D, lambda x, d: Point3D(x, x, x, d)),
            (lambda: RTree2D(4), lambda x, d: Point2D(x, x, d)),
            (lambda: RTree3D(4), lambda x, d: Point3D(x, x, x, d)),
            (lambda: RStarTree2D(4), lambda x, d: Point2D(x, x, d)),
            (lambda: RStarTree3D(4), lambda x, d: Point3D(x, x, x, d)),
        ],
    )
    def test_all_trees_contains_and_delete_non_reflexive_payload(self, tree_factory, make_point):
        tree = tree_factory()
        p_nan = make_point(10.0, float("nan"))
        p_amb = make_point(20.0, _AmbiguousEq())
        tree.insert(p_nan)
        tree.insert(p_amb)

        assert p_nan in tree
        assert tree.contains(p_nan)
        assert p_amb in tree
        assert tree.contains(p_amb)

        assert tree.delete(p_nan) is True
        assert tree.delete(p_amb) is True
        assert len(tree) == 0

    def test_kdtree2d_delete_interior_with_non_reflexive_successor(self):
        tree = KdTree2D()
        root = Point2D(10.0, 10.0, "root")
        left = Point2D(5.0, 5.0, "left")
        succ_nan = Point2D(15.0, 15.0, float("nan"))
        succ_amb = Point2D(20.0, 20.0, _AmbiguousEq())

        for pt in (root, left, succ_nan, succ_amb):
            tree.insert(pt)

        # Deleting the root promotes succ_nan and deletes it from the right subtree.
        assert tree.delete(root) is True
        assert len(tree) == 3
        assert root not in tree
        assert len(tree.knn_search(Point2D(0.0, 0.0, None), 10)) == 3

        # Deleting the new root promotes succ_amb.
        assert tree.delete(succ_nan) is True
        assert len(tree) == 2
        assert succ_nan not in tree
        assert succ_amb in tree
        assert len(tree.knn_search(Point2D(0.0, 0.0, None), 10)) == 2

    def test_kdtree3d_delete_interior_with_non_reflexive_successor(self):
        tree = KdTree3D()
        root = Point3D(10.0, 10.0, 10.0, "root")
        left = Point3D(5.0, 5.0, 5.0, "left")
        succ = Point3D(15.0, 15.0, 15.0, _AmbiguousEq())

        for pt in (root, left, succ):
            tree.insert(pt)

        assert tree.delete(root) is True
        assert len(tree) == 2
        assert root not in tree
        assert succ in tree
        assert len(tree.knn_search(Point3D(0.0, 0.0, 0.0, None), 10)) == 2
