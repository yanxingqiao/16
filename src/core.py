# -*- coding: utf-8 -*-
"""
core.py —— K-Means 聚类算法的底层计算逻辑（与界面完全解耦）

本模块只做纯数值计算，不依赖任何 GUI 或第三方库，便于单元测试与复用。
对外主要接口：
    - Point          数据点（二维坐标 + 当前所属簇）
    - KMeansModel    K-Means 模型，支持单步迭代与快照记录
        - step_assign()   分配步：把每个点分配到最近质心
        - step_update()   更新步：把质心移动到所属点的均值
        - run_to_end()     一直迭代到收敛
        - snapshot()       返回当前状态快照（供界面绘制与教学展示）
    - make_dataset()  生成可复现的示例数据集

算法要点（对应课程讲义中的基础机器学习算法）：
    1. 初始化 k 个质心（支持 K-Means++ 与手动指定）
    2. 重复：
       a) 分配：每个样本归入距离最近的质心所属簇（欧氏距离）
       b) 更新：每个质心更新为其簇内所有样本的坐标均值
       c) 判断收敛：质心移动距离小于阈值，或簇分配不再变化
    3. 目标函数 SSE（簇内平方误差和）单调不增。

约定：二维平面点 (x, y)，坐标范围建议在 [0, 100]，便于界面映射。
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Point:
    """一个二维样本点。cluster 为当前分配的簇编号（0..k-1），-1 表示未分配。"""
    x: float
    y: float
    cluster: int = -1

    def distance_to(self, cx: float, cy: float) -> float:
        """到某个质心的欧氏距离。"""
        return math.hypot(self.x - cx, self.y - cy)


@dataclass
class Centroid:
    """一个质心，记录位置、编号以及移动轨迹（用于可视化质心迁移路径）。"""
    x: float
    y: float
    index: int
    trail: List[Tuple[float, float]] = field(default_factory=list)

    def move_to(self, nx: float, ny: float) -> float:
        """把质心移动到新位置，并把旧位置记入轨迹；返回本次移动距离。"""
        moved = math.hypot(nx - self.x, ny - self.y)
        self.trail.append((self.x, self.y))
        self.x, self.y = nx, ny
        return moved


@dataclass
class Snapshot:
    """某一时刻的完整状态快照，界面据此绘制。"""
    iteration: int                            # 已完成轮次
    phase: str                                # 'init'/'assign'/'update'/'done'
    centroids: List[Tuple[float, float]]      # 各质心当前坐标
    trails: List[List[Tuple[float, float]]]   # 各质心移动轨迹
    assignments: List[int]                    # 每个点的簇编号
    sse: float                                # 簇内平方误差和
    max_move: float = 0.0                     # 本轮质心最大移动距离
    changed: int = 0                          # 本轮发生簇变更的点数
    converged: bool = False                   # 是否已收敛


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def euclidean(a: Point, b: Point) -> float:
    """两点间欧氏距离。"""
    return math.hypot(a.x - b.x, a.y - b.y)


def make_dataset(k: int = 3, per_cluster: int = 12, seed: int = 7,
                 spread: float = 9.0) -> List[Point]:
    """
    生成可复现的示例数据集：k 个高斯分布的簇，分布在画布不同区域。
    固定 seed 保证每次运行结果一致，便于课堂演示与结果核对。
    """
    rng = random.Random(seed)
    centers = [(25.0, 25.0), (75.0, 25.0), (50.0, 75.0),
               (20.0, 70.0), (80.0, 70.0)]
    points = []
    for c in range(k):
        cx, cy = centers[c % len(centers)]
        for _ in range(per_cluster):
            x = min(100.0, max(0.0, rng.gauss(cx, spread)))
            y = min(100.0, max(0.0, rng.gauss(cy, spread)))
            points.append(Point(x, y))
    rng.shuffle(points)
    return points


def kmeans_plus_plus(points: List[Point], k: int, seed: int = 42) -> List[Centroid]:
    """
    K-Means++ 初始化：让初始质心尽量分散，提升收敛质量与速度。
    步骤：随机选第一个质心；之后按到最近质心距离的平方作为权重概率选下一个。
    """
    rng = random.Random(seed)
    chosen = [rng.choice(points)]
    while len(chosen) < k:
        dist_sq = [min(euclidean(p, c) ** 2 for c in chosen) for p in points]
        total = sum(dist_sq)
        if total <= 0:                       # 所有点重合，退化为随机选
            chosen.append(rng.choice(points))
            continue
        r = rng.random() * total
        acc = 0.0
        for p, d2 in zip(points, dist_sq):
            acc += d2
            if acc >= r:
                chosen.append(p)
                break
        else:                              # 浮点累积误差导致未命中，兜底随机选
            chosen.append(rng.choice(points))
    return [Centroid(p.x, p.y, i) for i, p in enumerate(chosen)]


# ---------------------------------------------------------------------------
# K-Means 模型
# ---------------------------------------------------------------------------

class KMeansModel:
    """
    K-Means 迭代模型。

    使用方式（单步演示）：
        model = KMeansModel(points, k=3)
        model.step_assign()   # 分配步
        model.step_update()   # 更新步
        ...
    或一次性运行：
        model.run_to_end()
    """

    def __init__(self, points: List[Point], k: int = 3,
                 init_centroids: Optional[List[Tuple[float, float]]] = None,
                 seed: int = 42, max_iter: int = 100, tol: float = 1e-3,
                 strategy: str = "kmeans++"):
        if not 1 <= k <= len(points):
            raise ValueError("k 必须满足 1 <= k <= 样本数")
        self.points = points
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

        if init_centroids is not None:
            if len(init_centroids) != k:
                raise ValueError("手动指定的质心数量必须等于 k")
            self.centroids = [Centroid(x, y, i) for i, (x, y) in enumerate(init_centroids)]
        elif strategy == "kmeans++":
            self.centroids = kmeans_plus_plus(points, k, seed)
        elif strategy == "random":
            rng = random.Random(seed)
            chosen = rng.sample(points, k)
            self.centroids = [Centroid(p.x, p.y, i) for i, p in enumerate(chosen)]
        else:
            raise ValueError("strategy 只能是 'kmeans++' 或 'random'")

        self.iteration = 0
        self.phase = "init"           # init / assign / update / done
        self.converged = False
        self.max_move = float("inf")
        self.changed = 0
        self.history: List[Snapshot] = []    # 快照序列，供动画回放
        self._record()                # 记录初始状态

    # -------- 核心步骤 --------

    def step_assign(self) -> Snapshot:
        """分配步：把每个点归入到最近质心的簇，统计变更点数与当前 SSE。"""
        if self.converged:
            self.phase = "done"
            return self.snapshot()
        changed = 0
        for p in self.points:
            nearest = min(range(self.k),
                          key=lambda i: p.distance_to(self.centroids[i].x, self.centroids[i].y))
            if p.cluster != nearest:
                changed += 1
            p.cluster = nearest
        self.changed = changed
        self.phase = "assign"
        return self._record()

    def step_update(self) -> Snapshot:
        """更新步：质心移动到所属簇内所有点的均值；空簇保持原位置不变。"""
        if self.converged:
            self.phase = "done"
            return self.snapshot()
        sums = [[0.0, 0.0, 0] for _ in range(self.k)]    # [x之和, y之和, 计数]
        for p in self.points:
            if 0 <= p.cluster < self.k:
                sums[p.cluster][0] += p.x
                sums[p.cluster][1] += p.y
                sums[p.cluster][2] += 1

        max_move = 0.0
        for i, c in enumerate(self.centroids):
            sx, sy, cnt = sums[i]
            if cnt > 0:                         # 非空簇：取均值
                move = c.move_to(sx / cnt, sy / cnt)
                max_move = max(max_move, move)
            else:                               # 空簇：保持不动，轨迹留标记
                c.trail.append((c.x, c.y))

        self.max_move = max_move
        self.iteration += 1
        self.phase = "update"
        if max_move < self.tol:                 # 质心几乎不再移动 -> 收敛
            self.converged = True
            self.phase = "done"
        return self._record()

    def run_to_end(self) -> Snapshot:
        """连续执行分配/更新步直到收敛或达到最大迭代次数。"""
        while not self.converged and self.iteration < self.max_iter:
            self.step_assign()
            self.step_update()
        if self.iteration >= self.max_iter and not self.converged:
            self.phase = "done"                # 达到迭代上限也停止
        return self.snapshot()

    # -------- 状态查询 --------

    def compute_sse(self) -> float:
        """计算簇内平方误差和 SSE = Σ dist(point, centroid)^2。"""
        total = 0.0
        for p in self.points:
            if 0 <= p.cluster < self.k:
                c = self.centroids[p.cluster]
                total += (p.x - c.x) ** 2 + (p.y - c.y) ** 2
        return total

    def cluster_counts(self) -> List[int]:
        """返回各簇的点数。"""
        counts = [0] * self.k
        for p in self.points:
            if 0 <= p.cluster < self.k:
                counts[p.cluster] += 1
        return counts

    def snapshot(self) -> Snapshot:
        """返回当前状态的快照对象。"""
        return Snapshot(
            iteration=self.iteration,
            phase=self.phase,
            centroids=[(c.x, c.y) for c in self.centroids],
            trails=[list(c.trail) for c in self.centroids],
            assignments=[p.cluster for p in self.points],
            sse=self.compute_sse(),
            max_move=self.max_move,
            changed=self.changed,
            converged=self.converged,
        )

    def _record(self) -> Snapshot:
        """记录快照到历史序列并返回。"""
        snap = self.snapshot()
        self.history.append(snap)
        return snap

    def summary(self) -> str:
        """返回适合文本展示的一轮摘要。"""
        counts = self.cluster_counts()
        return ("迭代 {:>2} | 阶段 {:>6} | SSE {:>10.2f} | "
                "最大移动 {:>8.4f} | 变更点 {:>2} | 各簇大小 {}".format(
                    self.iteration, self.phase, self.compute_sse(),
                    self.max_move, self.changed, counts))
