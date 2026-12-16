import os
import struct
import pytest

from pyspart import (
    Quadtree,
    Octree,
    KdTree2D,
    KdTree3D,
    RTree2D,
    RTree3D,
    RStarTree2D,
    RStarTree3D,
    Point2D,
    Point3D,
)


@pytest.fixture
def temp_path(request):
    """A pytest fixture to create a temporary file path and clean it up after the test."""
    path = f"test_{request.node.name}.spart"
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_quadtree_serialization(temp_path):
    boundary = {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}
    qt = Quadtree(boundary, 4)
    qt.insert(Point2D(10.0, 20.0, {"data": "point1"}))
    qt.insert(Point2D(50.0, 50.0, {"data": "point2"}))

    qt.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_qt = Quadtree.load(temp_path)

    original_neighbors = qt.knn_search(Point2D(12.0, 22.0, None), 1)
    loaded_neighbors = loaded_qt.knn_search(Point2D(12.0, 22.0, None), 1)

    assert len(original_neighbors) == len(loaded_neighbors)
    assert original_neighbors[0].x == loaded_neighbors[0].x
    assert original_neighbors[0].y == loaded_neighbors[0].y
    assert original_neighbors[0].data == loaded_neighbors[0].data


def test_octree_serialization(temp_path):
    boundary = {"x": 0.0, "y": 0.0, "z": 0.0, "width": 100.0, "height": 100.0, "depth": 100.0}
    octree = Octree(boundary, 4)
    octree.insert(Point3D(10.0, 20.0, 30.0, {"data": "point1"}))
    octree.insert(Point3D(50.0, 50.0, 50.0, {"data": "point2"}))

    octree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_octree = Octree.load(temp_path)

    original_neighbors = octree.knn_search(Point3D(12.0, 22.0, 32.0, None), 1)
    loaded_neighbors = loaded_octree.knn_search(Point3D(12.0, 22.0, 32.0, None), 1)

    assert len(original_neighbors) == len(loaded_neighbors)
    assert original_neighbors[0].x == loaded_neighbors[0].x
    assert original_neighbors[0].y == loaded_neighbors[0].y
    assert original_neighbors[0].z == loaded_neighbors[0].z
    assert original_neighbors[0].data == loaded_neighbors[0].data


def test_kdtree2d_serialization(temp_path):
    tree = KdTree2D()
    tree.insert(Point2D(1.0, 2.0, {"data": "point1"}))
    tree.insert(Point2D(3.0, 4.0, {"data": "point2"}))

    tree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_tree = KdTree2D.load(temp_path)

    original_neighbors = tree.knn_search(Point2D(2.0, 3.0, None), 1)
    loaded_neighbors = loaded_tree.knn_search(Point2D(2.0, 3.0, None), 1)

    assert len(original_neighbors) == len(loaded_neighbors)
    assert original_neighbors[0].x == loaded_neighbors[0].x
    assert original_neighbors[0].y == loaded_neighbors[0].y
    assert original_neighbors[0].data == loaded_neighbors[0].data


def test_kdtree3d_serialization(temp_path):
    tree = KdTree3D()
    tree.insert(Point3D(1.0, 2.0, 3.0, {"data": "point1"}))
    tree.insert(Point3D(4.0, 5.0, 6.0, {"data": "point2"}))

    tree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_tree = KdTree3D.load(temp_path)

    original_neighbors = tree.knn_search(Point3D(2.0, 3.0, 4.0, None), 1)
    loaded_neighbors = loaded_tree.knn_search(Point3D(2.0, 3.0, 4.0, None), 1)

    assert len(original_neighbors) == len(loaded_neighbors)
    assert original_neighbors[0].x == loaded_neighbors[0].x
    assert original_neighbors[0].y == loaded_neighbors[0].y
    assert original_neighbors[0].z == loaded_neighbors[0].z
    assert original_neighbors[0].data == loaded_neighbors[0].data


def test_rtree2d_serialization(temp_path):
    tree = RTree2D(4)
    tree.insert(Point2D(10.0, 20.0, {"data": "point1"}))
    tree.insert(Point2D(50.0, 50.0, {"data": "point2"}))

    tree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_tree = RTree2D.load(temp_path)

    original_results = tree.range_search(Point2D(12.0, 22.0, None), 10.0)
    loaded_results = loaded_tree.range_search(Point2D(12.0, 22.0, None), 10.0)

    assert len(original_results) == len(loaded_results)
    assert original_results[0].x == loaded_results[0].x
    assert original_results[0].y == loaded_results[0].y
    assert original_results[0].data == loaded_results[0].data


def test_rtree3d_serialization(temp_path):
    tree = RTree3D(4)
    tree.insert(Point3D(10.0, 20.0, 30.0, {"data": "point1"}))
    tree.insert(Point3D(50.0, 50.0, 50.0, {"data": "point2"}))

    tree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_tree = RTree3D.load(temp_path)

    original_results = tree.range_search(Point3D(12.0, 22.0, 32.0, None), 10.0)
    loaded_results = loaded_tree.range_search(Point3D(12.0, 22.0, 32.0, None), 10.0)

    assert len(original_results) == len(loaded_results)
    assert original_results[0].x == loaded_results[0].x
    assert original_results[0].y == loaded_results[0].y
    assert original_results[0].z == loaded_results[0].z
    assert original_results[0].data == loaded_results[0].data


def test_rstartree2d_serialization(temp_path):
    tree = RStarTree2D(4)
    tree.insert(Point2D(10.0, 20.0, {"data": "point1"}))
    tree.insert(Point2D(50.0, 50.0, {"data": "point2"}))

    tree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_tree = RStarTree2D.load(temp_path)

    original_neighbors = tree.knn_search(Point2D(12.0, 22.0, None), 1)
    loaded_neighbors = loaded_tree.knn_search(Point2D(12.0, 22.0, None), 1)

    assert len(original_neighbors) == len(loaded_neighbors)
    assert original_neighbors[0].x == loaded_neighbors[0].x
    assert original_neighbors[0].y == loaded_neighbors[0].y
    assert original_neighbors[0].data == loaded_neighbors[0].data


def test_rstartree3d_serialization(temp_path):
    tree = RStarTree3D(4)
    tree.insert(Point3D(10.0, 20.0, 30.0, {"data": "point1"}))
    tree.insert(Point3D(50.0, 50.0, 50.0, {"data": "point2"}))

    tree.save(temp_path)
    assert os.path.exists(temp_path)

    loaded_tree = RStarTree3D.load(temp_path)

    original_neighbors = tree.knn_search(Point3D(12.0, 22.0, 32.0, None), 1)
    loaded_neighbors = loaded_tree.knn_search(Point3D(12.0, 22.0, 32.0, None), 1)

    assert len(original_neighbors) == len(loaded_neighbors)
    assert original_neighbors[0].x == loaded_neighbors[0].x
    assert original_neighbors[0].y == loaded_neighbors[0].y
    assert original_neighbors[0].z == loaded_neighbors[0].z
    assert original_neighbors[0].data == loaded_neighbors[0].data


_MAGIC = b"SPARTPY\x01"
_KIND_QUADTREE = 1
_KIND_OCTREE = 2
_KIND_KDTREE2D = 3
_KIND_KDTREE3D = 4
_KIND_RTREE2D = 5
_KIND_RSTARTREE2D = 7


def _write_bytes(path, payload):
    with open(path, "wb") as f:
        f.write(payload)


def test_load_point2d_with_rust_none_payload_maps_to_python_none(temp_path):
    # KdTree2D with one node whose Point2D has Rust data = None (0u8), k = Some(2).
    body = (
        struct.pack("<B", 1)  # root: Some
        + struct.pack("<ddB", 10.0, 20.0, 0)  # Point2D { x, y, data: None }
        + struct.pack("<BBQ", 0, 0, 1)  # left: None, right: None, size: 1
        + struct.pack("<BQ", 1, 2)  # k: Some(2)
    )
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_KDTREE2D) + body)

    loaded = KdTree2D.load(temp_path)
    results = loaded.knn_search(Point2D(10.0, 20.0, None), 1)
    assert len(results) == 1
    assert results[0].x == 10.0
    assert results[0].y == 20.0
    assert results[0].data is None


def test_load_point3d_with_rust_none_payload_maps_to_python_none(temp_path):
    # KdTree3D with one node whose Point3D has Rust data = None (0u8), k = Some(3).
    body = (
        struct.pack("<B", 1)  # root: Some
        + struct.pack("<dddB", 1.0, 2.0, 3.0, 0)  # Point3D { x, y, z, data: None }
        + struct.pack("<BBQ", 0, 0, 1)  # left: None, right: None, size: 1
        + struct.pack("<BQ", 1, 3)  # k: Some(3)
    )
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_KDTREE3D) + body)

    loaded = KdTree3D.load(temp_path)
    results = loaded.knn_search(Point3D(1.0, 2.0, 3.0, None), 1)
    assert len(results) == 1
    assert results[0].x == 1.0
    assert results[0].y == 2.0
    assert results[0].z == 3.0
    assert results[0].data is None


def test_load_rejects_cross_tree_files(temp_path):
    qt = Quadtree({"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}, 4)
    qt.insert(Point2D(10.0, 20.0, "a"))
    qt.save(temp_path)

    for loader in (Octree, KdTree2D, KdTree3D, RTree2D, RTree3D, RStarTree2D, RStarTree3D):
        with pytest.raises(ValueError):
            loader.load(temp_path)

    kd3 = KdTree3D()
    kd3.insert(Point3D(1.0, 2.0, 3.0, "a"))
    kd3.save(temp_path)
    with pytest.raises(ValueError):
        KdTree2D.load(temp_path)


def test_load_rejects_invalid_header_and_trailing_bytes(temp_path):
    _write_bytes(temp_path, b"")
    with pytest.raises(ValueError):
        Quadtree.load(temp_path)

    _write_bytes(temp_path, b"not a valid spart file")
    with pytest.raises(ValueError):
        KdTree2D.load(temp_path)

    tree = KdTree2D()
    tree.insert(Point2D(1.0, 2.0, "ok"))
    tree.save(temp_path)
    with open(temp_path, "ab") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError):
        KdTree2D.load(temp_path)


def test_load_rejects_oversized_bincode_length_without_oom(temp_path):
    # Tiny file claiming a Vec length of u64::MAX must fail cleanly instead of OOM-aborting.
    body = struct.pack("<ddddQ", 0.0, 0.0, 100.0, 100.0, (1 << 64) - 1)
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_QUADTREE) + body)
    with pytest.raises(ValueError):
        Quadtree.load(temp_path)


def test_load_rejects_corrupted_tree_invariants(temp_path):
    # Quadtree with capacity = 0.
    qt_zero_cap = (
        struct.pack("<dddd", 0.0, 0.0, 100.0, 100.0)
        + struct.pack("<Q", 0)  # points len = 0
        + struct.pack("<Q", 0)  # capacity = 0 (invalid)
        + struct.pack("<BQQ", 0, 0, 0)  # divided=false, depth=0, count=0
        + struct.pack("<BBBB", 0, 0, 0, 0)  # children: None
    )
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_QUADTREE) + qt_zero_cap)
    with pytest.raises(ValueError):
        Quadtree.load(temp_path)

    # Octree with capacity = 0.
    ot_zero_cap = (
        struct.pack("<dddddd", 0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
        + struct.pack("<Q", 0)  # points len = 0
        + struct.pack("<Q", 0)  # capacity = 0 (invalid)
        + struct.pack("<BQQ", 0, 0, 0)  # divided=false, depth=0, count=0
        + struct.pack("<BBBBBBBB", 0, 0, 0, 0, 0, 0, 0, 0)  # children: None
    )
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_OCTREE) + ot_zero_cap)
    with pytest.raises(ValueError):
        Octree.load(temp_path)

    # KdTree2D with k = Some(0).
    kd_zero_dim = struct.pack("<BB", 0, 1) + struct.pack("<Q", 0)
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_KDTREE2D) + kd_zero_dim)
    with pytest.raises(ValueError):
        KdTree2D.load(temp_path)

    # KdTree2D with a 2D root node but k = Some(3).
    kd_bad_dim = (
        struct.pack("<B", 1)
        + struct.pack("<ddB", 1.0, 2.0, 0)
        + struct.pack("<BBQ", 0, 0, 1)
        + struct.pack("<BQ", 1, 3)
    )
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_KDTREE2D) + kd_bad_dim)
    with pytest.raises(ValueError):
        KdTree2D.load(temp_path)

    # RTree2D with max_entries = 1.
    rt_bad_max = struct.pack("<QBQQQ", 0, 1, 1, 1, 0)
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_RTREE2D) + rt_bad_max)
    with pytest.raises(ValueError):
        RTree2D.load(temp_path)

    # RStarTree2D with min_entries > max_entries.
    rst_bad_min = struct.pack("<QBQQQ", 0, 1, 4, 5, 0)
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_RSTARTREE2D) + rst_bad_min)
    with pytest.raises(ValueError):
        RStarTree2D.load(temp_path)


def test_kdtree_insert_bulk_raises_on_dimension_mismatch(temp_path):
    # Empty KdTree2D with k = Some(3) triggers DimensionMismatch on insert_bulk.
    empty_kd_k3 = struct.pack("<BB", 0, 1) + struct.pack("<Q", 3)
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_KDTREE2D) + empty_kd_k3)
    kd2 = KdTree2D.load(temp_path)
    with pytest.raises(ValueError):
        kd2.insert_bulk([Point2D(1.0, 2.0, "a")])

    # Empty KdTree3D with k = Some(2) triggers DimensionMismatch on insert_bulk.
    empty_kd_k2 = struct.pack("<BB", 0, 1) + struct.pack("<Q", 2)
    _write_bytes(temp_path, _MAGIC + struct.pack("<B", _KIND_KDTREE3D) + empty_kd_k2)
    kd3 = KdTree3D.load(temp_path)
    with pytest.raises(ValueError):
        kd3.insert_bulk([Point3D(1.0, 2.0, 3.0, "a")])


def test_save_unpicklable_preserves_existing_file(temp_path):
    sentinel = b"existing-valid-content"
    _write_bytes(temp_path, sentinel)

    qt = Quadtree({"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}, 4)
    qt.insert(Point2D(10.0, 20.0, lambda x: x))
    with pytest.raises(ValueError):
        qt.save(temp_path)

    with open(temp_path, "rb") as f:
        assert f.read() == sentinel

    kd = KdTree2D()
    kd.insert(Point2D(1.0, 2.0, lambda x: x))
    with pytest.raises(ValueError):
        kd.save(temp_path)

    with open(temp_path, "rb") as f:
        assert f.read() == sentinel


def test_save_unpicklable_does_not_create_partial_file(temp_path):
    assert not os.path.exists(temp_path)
    tree = RTree2D(4)
    tree.insert(Point2D(1.0, 2.0, lambda x: x))
    with pytest.raises(ValueError):
        tree.save(temp_path)
    assert not os.path.exists(temp_path)
