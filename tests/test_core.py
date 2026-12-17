# -*- coding: utf-8 -*-
"""
test_core.py —— K-Means 核心逻辑的单元测试（仅用标准库 unittest）。
运行：python tests/test_core.py
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import core  # noqa: E402


class TestPointAndDataset(unittest.TestCase):

    def test_distance(self):
        p = core.Point(3, 4)
        self.assertAlmostEqual(p.distance_to(0, 0), 5.0)

    def test_dataset_reproducible(self):
        a = core.make_dataset(k=3, seed=7)
        b = core.make_dataset(k=3, seed=7)
        self.assertEqual([(p.x, p.y) for p in a], [(p.x, p.y) for p in b])

    def test_dataset_size(self):
        pts = core.make_dataset(k=3, per_cluster=10)
        self.assertEqual(len(pts), 30)


class TestAssignment(unittest.TestCase):

    def test_assign_to_nearest(self):
        # 两个质心分别在 (0,0) 和 (10,0)，点 (9,0) 应归入 1 号簇
        pts = [core.Point(9, 0), core.Point(1, 0), core.Point(8, 1)]
        model = core.KMeansModel(pts, k=2, init_centroids=[(0, 0), (10, 0)], strategy="random")
        model.step_assign()
        self.assertEqual([p.cluster for p in pts], [1, 0, 1])

    def test_changed_count(self):
        pts = [core.Point(9, 0), core.Point(1, 0)]
        model = core.KMeansModel(pts, k=2, init_centroids=[(0, 0), (10, 0)], strategy="random")
        snap = model.step_assign()      # 初始都未分配 -> 两处变更
        self.assertEqual(snap.changed, 2)
        snap2 = model.step_assign()     # 再分配一次 -> 无变更
        self.assertEqual(snap2.changed, 0)


class TestUpdate(unittest.TestCase):

    def test_centroid_is_mean(self):
        # 让 1 号簇恰好包含 (8,0) 与 (10,2)：质心设在 (8,1)，(9,0) 归 0 号簇
        pts = [core.Point(9, 0), core.Point(8, 0), core.Point(10, 2)]
        model = core.KMeansModel(pts, k=2, init_centroids=[(0, 0), (8, 1)], strategy="random")
        model.step_assign()
        # 确认分配结果：点 (9,0) 到 (0,0)=9, 到 (8,1)=1.41 -> 归簇1
        self.assertEqual([p.cluster for p in pts], [1, 1, 1])
        model.step_update()
        c = model.centroids[1]             # 三个点均值 = (9, 2/3)
        self.assertAlmostEqual(c.x, 9.0)
        self.assertAlmostEqual(c.y, 2.0 / 3.0)

    def test_centroid_is_mean_simple(self):
        # 更直观的两点均值：(1,1) 与 (3,3) 的质心应为 (2,2)
        pts = [core.Point(1, 1), core.Point(3, 3)]
        model = core.KMeansModel(pts, k=2, init_centroids=[(0, 0), (5, 5)], strategy="random")
        model.step_assign()
        self.assertEqual([p.cluster for p in pts], [0, 1])
        model.step_update()
        c = model.centroids[1]             # (3,3) 归 1 号簇，均值仍是 (3,3)
        self.assertAlmostEqual(c.x, 3.0)
        self.assertAlmostEqual(c.y, 3.0)

    def test_empty_cluster_stays(self):
        # 3 个样本、3 个质心，其中一个质心 (100,100) 远离所有点 -> 该簇为空，更新时保持原位
        pts = [core.Point(1, 1), core.Point(2, 2), core.Point(3, 3)]
        model = core.KMeansModel(pts, k=3,
                                 init_centroids=[(1, 1), (3, 3), (100, 100)],
                                 strategy="random")
        model.step_assign()
        model.step_update()
        counts = model.cluster_counts()
        self.assertEqual(counts[2], 0)          # 确认第 2 簇确实为空
        self.assertAlmostEqual(model.centroids[2].x, 100.0)
        self.assertAlmostEqual(model.centroids[2].y, 100.0)

    def test_trail_recorded(self):
        pts = core.make_dataset(k=3, seed=1)
        model = core.KMeansModel(pts, k=3)
        model.step_assign()
        model.step_update()
        self.assertTrue(all(len(c.trail) >= 1 for c in model.centroids))


class TestConvergence(unittest.TestCase):

    def test_runs_to_convergence(self):
        pts = core.make_dataset(k=3, per_cluster=10, seed=7)
        model = core.KMeansModel(pts, k=3)
        snap = model.run_to_end()
        self.assertTrue(snap.converged)
        self.assertLess(model.iteration, model.max_iter)
        self.assertLess(snap.max_move, model.tol)

    def test_sse_monotonic_nonincreasing(self):
        """每一轮结束时的 SSE 必须单调不增（K-Means 的核心性质）。"""
        pts = core.make_dataset(k=3, per_cluster=10, seed=7)
        model = core.KMeansModel(pts, k=3)
        # 初始时所有点 cluster=-1（未分配），SSE=0 没有比较意义；
        # 先做一次分配建立基准，之后每一轮「更新+再分配」的 SSE 单调不增。
        model.step_assign()
        sse_series = [model.compute_sse()]
        for _ in range(30):
            if model.converged:
                break
            model.step_update()               # 更新质心 -> SSE 下降
            sse_series.append(model.compute_sse())
            if model.converged:
                break
            model.step_assign()               # 重新分配 -> SSE 继续下降或持平
            sse_series.append(model.compute_sse())
        for prev, cur in zip(sse_series, sse_series[1:]):
            self.assertLessEqual(cur, prev + 1e-6, msg="SSE 出现上升: {} -> {}".format(prev, cur))

    def test_all_points_assigned(self):
        pts = core.make_dataset(k=4, per_cluster=8, seed=3)
        model = core.KMeansModel(pts, k=4)
        model.run_to_end()
        self.assertTrue(all(0 <= p.cluster < 4 for p in pts))

    def test_history_snapshots(self):
        pts = core.make_dataset(k=2, seed=2)
        model = core.KMeansModel(pts, k=2)
        model.run_to_end()
        self.assertGreater(len(model.history), 2)
        self.assertEqual(model.history[0].phase, "init")
        self.assertEqual(model.history[-1].phase, "done")


class TestKMeansPlusPlus(unittest.TestCase):

    def test_distinct_initial_centroids(self):
        pts = core.make_dataset(k=3, seed=5)
        cs = core.kmeans_plus_plus(pts, 3, seed=42)
        self.assertEqual(len(cs), 3)
        # K-Means++ 选出的初始质心应互不相同
        pairs = [(cs[i].x, cs[i].y) for i in range(3)]
        self.assertEqual(len(set(pairs)), 3)

    def test_manual_init(self):
        pts = core.make_dataset(k=2, seed=1)
        model = core.KMeansModel(pts, k=2, init_centroids=[(10, 10), (90, 90)])
        self.assertAlmostEqual(model.centroids[0].x, 10)
        self.assertAlmostEqual(model.centroids[1].y, 90)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            core.KMeansModel([core.Point(0, 0)], k=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
