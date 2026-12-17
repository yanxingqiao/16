# -*- coding: utf-8 -*-
"""
demo.py —— 命令行版迭代演示（无 GUI 环境下也能运行，便于课堂展示与结果核对）

运行：python src/demo.py
"""

import core


def bar(value, maximum, width=40):
    """用字符画一个简单的进度条。"""
    if maximum <= 0:
        return ""
    filled = int(width * value / maximum)
    return "█" * filled + "░" * (width - filled)


def main():
    k = 3
    points = core.make_dataset(k=k, per_cluster=12, seed=7)
    model = core.KMeansModel(points, k=k, seed=42, strategy="kmeans++")

    print("=" * 72)
    print("K-Means 聚类迭代过程演示（{} 个样本, K={}, 初始化=kmeans++）".format(len(points), k))
    print("=" * 72)
    print("初始质心：")
    for c in model.centroids:
        print("  C{} = ({:6.2f}, {:6.2f})".format(c.index, c.x, c.y))
    print()

    first_sse = None
    while not model.converged and model.iteration < model.max_iter:
        a = model.step_assign()
        print("第 {:>2} 轮 · 分配步 | 变更 {:>2} 点 | SSE = {:>9.2f} | 各簇 {}".format(
            model.iteration + 1, a.changed, a.sse, model.cluster_counts()))
        u = model.step_update()
        if first_sse is None:
            first_sse = a.sse
        print("第 {:>2} 轮 · 更新步 | 最大移动 {:>7.4f} | SSE = {:>9.2f} | {}".format(
            model.iteration, u.max_move, u.sse,
            "已收敛" if u.converged else "继续迭代"))
        print("    SSE: " + bar(u.sse, first_sse))
        print()

    snap = model.snapshot()
    print("=" * 72)
    print("收敛完成：共 {} 轮，最终 SSE = {:.2f}".format(model.iteration, snap.sse))
    print("最终质心：")
    for i, (x, y) in enumerate(snap.centroids):
        print("  C{} = ({:6.2f}, {:6.2f})  样本数 = {}".format(
            i, x, y, model.cluster_counts()[i]))
    print("=" * 72)


if __name__ == "__main__":
    main()
