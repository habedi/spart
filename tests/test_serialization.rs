#[path = "common.rs"]
mod common;

#[cfg(test)]
mod tests {
    use crate::common::Anyhow;
    use spart::geometry::{Cube, Point2D, Point3D, Rectangle};
    use spart::kdtree::KdTree;
    use spart::octree::Octree;
    use spart::quadtree::Quadtree;
    use spart::rstar_tree::RStarTree;
    use spart::rtree::RTree;

    #[test]
    fn test_quadtree_serialization() -> Anyhow {
        let boundary = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
        };
        let mut qt = Quadtree::new(&boundary, 4).unwrap();
        qt.insert(Point2D::new(10.0, 20.0, Some("point1".to_string())));
        qt.insert(Point2D::new(50.0, 50.0, Some("point2".to_string())));

        let encoded: Vec<u8> = bincode::serialize(&qt)?;
        let decoded: Quadtree<String> = bincode::deserialize(&encoded[..])?;

        assert_eq!(
            qt.knn_search::<spart::geometry::EuclideanDistance>(&Point2D::new(12.0, 22.0, None), 1),
            decoded.knn_search::<spart::geometry::EuclideanDistance>(
                &Point2D::new(12.0, 22.0, None),
                1
            )
        );
        Ok(())
    }

    #[test]
    fn test_octree_serialization() -> Anyhow {
        let boundary = Cube {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            width: 100.0,
            height: 100.0,
            depth: 100.0,
        };
        let mut octree = Octree::new(&boundary, 4).unwrap();
        octree.insert(Point3D::new(10.0, 20.0, 30.0, Some("point1".to_string())));
        octree.insert(Point3D::new(50.0, 50.0, 50.0, Some("point2".to_string())));

        let encoded: Vec<u8> = bincode::serialize(&octree)?;
        let decoded: Octree<String> = bincode::deserialize(&encoded[..])?;

        assert_eq!(
            octree.knn_search::<spart::geometry::EuclideanDistance>(
                &Point3D::new(12.0, 22.0, 32.0, None),
                1
            ),
            decoded.knn_search::<spart::geometry::EuclideanDistance>(
                &Point3D::new(12.0, 22.0, 32.0, None),
                1
            )
        );
        Ok(())
    }

    #[test]
    fn test_kdtree_serialization() -> Anyhow {
        let mut tree: KdTree<Point2D<String>> = KdTree::new();
        tree.insert(Point2D::new(1.0, 2.0, Some("A".to_string())))
            .unwrap();
        tree.insert(Point2D::new(3.0, 4.0, Some("B".to_string())))
            .unwrap();

        let encoded: Vec<u8> = bincode::serialize(&tree)?;
        let decoded: KdTree<Point2D<String>> = bincode::deserialize(&encoded[..])?;

        assert_eq!(
            tree.knn_search::<spart::geometry::EuclideanDistance>(&Point2D::new(2.0, 3.0, None), 1),
            decoded
                .knn_search::<spart::geometry::EuclideanDistance>(&Point2D::new(2.0, 3.0, None), 1)
        );
        Ok(())
    }

    #[test]
    fn test_rtree_serialization() -> Anyhow {
        let mut tree: RTree<Point2D<String>> = RTree::new(4).unwrap();
        tree.insert(Point2D::new(10.0, 20.0, Some("point1".to_string())));
        tree.insert(Point2D::new(50.0, 50.0, Some("point2".to_string())));

        let encoded: Vec<u8> = bincode::serialize(&tree)?;
        let decoded: RTree<Point2D<String>> = bincode::deserialize(&encoded[..])?;

        let query_rect = Rectangle {
            x: 5.0,
            y: 15.0,
            width: 10.0,
            height: 10.0,
        };
        assert_eq!(
            tree.range_search_bbox(&query_rect).len(),
            decoded.range_search_bbox(&query_rect).len()
        );
        Ok(())
    }

    #[test]
    fn test_rstartree_serialization() -> Anyhow {
        let mut tree: RStarTree<Point2D<String>> = RStarTree::new(4).unwrap();
        tree.insert(Point2D::new(10.0, 20.0, Some("point1".to_string())));
        tree.insert(Point2D::new(50.0, 50.0, Some("point2".to_string())));

        let encoded: Vec<u8> = bincode::serialize(&tree)?;
        let decoded: RStarTree<Point2D<String>> = bincode::deserialize(&encoded[..])?;

        let query_rect = Rectangle {
            x: 5.0,
            y: 15.0,
            width: 10.0,
            height: 10.0,
        };
        assert_eq!(
            tree.range_search_bbox(&query_rect).len(),
            decoded.range_search_bbox(&query_rect).len()
        );
        Ok(())
    }

    #[test]
    fn test_deserialize_rejects_invalid_invariants() {
        // Quadtree with capacity = 0.
        let mut qt_bytes = Vec::new();
        for v in [0.0_f64, 0.0, 100.0, 100.0] {
            qt_bytes.extend_from_slice(&v.to_le_bytes());
        }
        qt_bytes.extend_from_slice(&0_u64.to_le_bytes()); // points len
        qt_bytes.extend_from_slice(&0_u64.to_le_bytes()); // capacity = 0
        qt_bytes.push(0); // divided = false
        qt_bytes.extend_from_slice(&0_u64.to_le_bytes()); // depth = 0
        qt_bytes.extend_from_slice(&0_u64.to_le_bytes()); // count = 0
        qt_bytes.extend_from_slice(&[0, 0, 0, 0]); // children = None
        assert!(bincode::deserialize::<Quadtree<String>>(&qt_bytes).is_err());

        // Octree with capacity = 0.
        let mut ot_bytes = Vec::new();
        for v in [0.0_f64, 0.0, 0.0, 100.0, 100.0, 100.0] {
            ot_bytes.extend_from_slice(&v.to_le_bytes());
        }
        ot_bytes.extend_from_slice(&0_u64.to_le_bytes()); // points len
        ot_bytes.extend_from_slice(&0_u64.to_le_bytes()); // capacity = 0
        ot_bytes.push(0); // divided = false
        ot_bytes.extend_from_slice(&0_u64.to_le_bytes()); // depth = 0
        ot_bytes.extend_from_slice(&0_u64.to_le_bytes()); // count = 0
        ot_bytes.extend_from_slice(&[0; 8]); // children = None
        assert!(bincode::deserialize::<Octree<String>>(&ot_bytes).is_err());

        // KdTree with k = Some(0).
        let mut kd_zero = vec![0u8, 1u8]; // root = None, k = Some(...)
        kd_zero.extend_from_slice(&0_u64.to_le_bytes());
        assert!(bincode::deserialize::<KdTree<Point2D<String>>>(&kd_zero).is_err());

        // KdTree<Point2D> with non-empty root and k = Some(3).
        let mut kd_bad_k = vec![1u8]; // root = Some
        kd_bad_k.extend_from_slice(&1.0_f64.to_le_bytes());
        kd_bad_k.extend_from_slice(&2.0_f64.to_le_bytes());
        kd_bad_k.push(0); // data = None
        kd_bad_k.extend_from_slice(&[0, 0]); // left = None, right = None
        kd_bad_k.extend_from_slice(&1_u64.to_le_bytes()); // size = 1
        kd_bad_k.push(1); // k = Some
        kd_bad_k.extend_from_slice(&3_u64.to_le_bytes()); // k = 3
        assert!(bincode::deserialize::<KdTree<Point2D<String>>>(&kd_bad_k).is_err());

        // RTree with max_entries = 1.
        let mut rt_bad_max = Vec::new();
        rt_bad_max.extend_from_slice(&0_u64.to_le_bytes()); // root.entries len
        rt_bad_max.push(1); // root.is_leaf = true
        rt_bad_max.extend_from_slice(&1_u64.to_le_bytes()); // max_entries = 1
        rt_bad_max.extend_from_slice(&1_u64.to_le_bytes()); // min_entries = 1
        rt_bad_max.extend_from_slice(&0_u64.to_le_bytes()); // len = 0
        assert!(bincode::deserialize::<RTree<Point2D<String>>>(&rt_bad_max).is_err());

        // RStarTree with min_entries > max_entries.
        let mut rst_bad_min = Vec::new();
        rst_bad_min.extend_from_slice(&0_u64.to_le_bytes()); // root.entries len
        rst_bad_min.push(1); // root.is_leaf = true
        rst_bad_min.extend_from_slice(&4_u64.to_le_bytes()); // max_entries = 4
        rst_bad_min.extend_from_slice(&5_u64.to_le_bytes()); // min_entries = 5
        rst_bad_min.extend_from_slice(&0_u64.to_le_bytes()); // len = 0
        assert!(bincode::deserialize::<RStarTree<Point2D<String>>>(&rst_bad_min).is_err());
    }
}
