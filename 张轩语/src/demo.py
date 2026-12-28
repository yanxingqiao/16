# -*- coding: utf-8 -*-
"""
demo.py —— 命令行版 K-Means 迭代演示（无 GUI 环境下也能运行）

功能：
    1. 逐轮打印「分配步 / 更新步」、SSE、最大质心移动距离与各簇样本数；
    2. 用纯 ASCII 字符绘制 SSE 进度条，兼容 Windows 默认的 GBK 控制台；
    3. 支持调整 K、初始化策略、数据种子、初始化种子及迭代上限等参数。

运行：
    python src/demo.py
    python src/demo.py --k 4 --strategy random --delay 0.3
    python src/main.py --cli
    python src/demo.py --help
"""

import argparse
import math
import sys
import time
from typing import Optional, Sequence

import core

BAR_WIDTH = 32


def _int_in_range(name, minimum, maximum=None):
    """生成 argparse 使用的整数范围校验函数。"""
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("{} 必须是整数".format(name))
        if value < minimum or (maximum is not None and value > maximum):
            if maximum is None:
                message = "{} 必须大于等于 {}".format(name, minimum)
            else:
                message = "{} 必须在 {}~{} 之间".format(name, minimum, maximum)
            raise argparse.ArgumentTypeError(message)
        return value
    return parse


def _finite_float(name, minimum, allow_equal):
    """生成 argparse 使用的有限浮点数校验函数。"""
    def parse(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError("{} 必须是数字".format(name))
        too_small = value < minimum if allow_equal else value <= minimum
        if not math.isfinite(value) or too_small:
            relation = "大于等于" if allow_equal else "大于"
            raise argparse.ArgumentTypeError(
                "{} 必须是{} {} 的有限数字".format(name, relation, minimum))
        return value
    return parse


def build_parser():
    """创建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="demo.py",
        description="K-Means 聚类算法命令行演示：逐步展示簇分配、质心更新与 SSE 变化。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="示例：python src/demo.py --k 4 --strategy random --delay 0.3",
    )
    parser.add_argument(
        "--k", type=_int_in_range("K", 1, 5), default=3, metavar="K",
        help="簇数，范围为 1~5")
    parser.add_argument(
        "--strategy", choices=("kmeans++", "random"), default="kmeans++",
        help="初始化策略：kmeans++ 或 random")
    parser.add_argument(
        "--data-seed", type=int, default=7, metavar="SEED",
        help="示例数据集的随机种子，用于复现散点")
    parser.add_argument(
        "--init-seed", type=int, default=42, metavar="SEED",
        help="初始质心的随机种子，用于复现初始位置")
    parser.add_argument(
        "--per-cluster", type=_int_in_range("每簇样本数", 1, 200), default=12,
        metavar="N", help="生成数据时每个簇的样本数")
    parser.add_argument(
        "--spread", type=_finite_float("簇标准差", 0.0, True), default=9.0,
        metavar="SIGMA", help="生成数据时高斯分布的标准差")
    parser.add_argument(
        "--max-iter", type=_int_in_range("最大迭代轮数", 1, 10000), default=100,
        metavar="N", help="安全迭代上限")
    parser.add_argument(
        "--tol", type=_finite_float("收敛阈值", 0.0, False), default=1e-3,
        metavar="EPS", help="质心最大移动距离小于该值时判定收敛")
    parser.add_argument(
        "--delay", type=_finite_float("停顿时间", 0.0, True), default=0.0,
        metavar="SECONDS", help="每一步之后的停顿秒数，便于课堂逐步观察")
    return parser


def bar(value, maximum, width=BAR_WIDTH):
    """返回纯 ASCII 的进度条。

    只使用 ``[``、``#``、``-``、``]`` 四种 ASCII 字符，避免 Windows 默认
    GBK 控制台无法编码 ``█``、``░`` 等字符而抛出 UnicodeEncodeError。
    """
    if width <= 0:
        return ""
    if maximum <= 0:
        ratio = 0.0
    else:
        ratio = max(0.0, min(1.0, value / maximum))
    filled = int(round(width * ratio))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _pause(seconds):
    """按需短暂停顿，方便在课堂上逐步讲解。"""
    if seconds > 0:
        time.sleep(seconds)


def run(args):
    """执行一次完整的命令行演示。"""
    points = core.make_dataset(
        k=args.k, per_cluster=args.per_cluster,
        seed=args.data_seed, spread=args.spread)
    model = core.KMeansModel(
        points, k=args.k, seed=args.init_seed, strategy=args.strategy,
        max_iter=args.max_iter, tol=args.tol)

    print("=" * 72)
    print("K-Means 聚类迭代过程演示（{} 个样本, K={}, 初始化={}）".format(
        len(points), args.k, args.strategy))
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
        _pause(args.delay)

        u = model.step_update()
        if first_sse is None:
            first_sse = a.sse
        print("第 {:>2} 轮 · 更新步 | 最大移动 {:>7.4f} | SSE = {:>9.2f} | {}".format(
            model.iteration, u.max_move, u.sse,
            "已收敛" if u.converged else "继续迭代"))
        print("    SSE: " + bar(u.sse, first_sse))
        print()
        _pause(args.delay)

    snap = model.snapshot()
    print("=" * 72)
    if snap.converged:
        print("收敛完成：共 {} 轮，最终 SSE = {:.2f}".format(
            model.iteration, snap.sse))
    else:
        print("达到最大迭代次数：共 {} 轮，最终 SSE = {:.2f}（未满足收敛阈值）".format(
            model.iteration, snap.sse))
    print("最终质心：")
    counts = model.cluster_counts()
    for i, (x, y) in enumerate(snap.centroids):
        print("  C{} = ({:6.2f}, {:6.2f})  样本数 = {}".format(
            i, x, y, counts[i]))
    print("=" * 72)


def main(argv: Optional[Sequence[str]] = None):
    """命令行入口；可传入参数列表，便于测试与 main.py --cli 复用。"""
    if argv is None:
        # main.py 通过 ``main.py --cli`` 进入这里，过滤掉入口层自己的开关。
        argv = [arg for arg in sys.argv[1:] if arg != "--cli"]
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        print("\n演示已中断。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
