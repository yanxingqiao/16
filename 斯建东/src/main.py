# -*- coding: utf-8 -*-
"""
main.py —— 程序入口

运行方式：
    python src/main.py              # 启动 Tkinter 图形界面
    python src/main.py --cli        # 无图形界面时，在终端演示迭代过程

若本机缺少 tkinter，可改用 --cli 模式，或直接运行 tests/test_core.py 验证算法。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    if "--cli" in sys.argv:
        import demo
        demo.main()
        return
    try:
        import ui
    except ImportError as exc:
        print("无法加载图形界面（可能缺少 tkinter）：{}".format(exc))
        print("请改用命令行演示：python src/main.py --cli")
        sys.exit(1)
    ui.main()


if __name__ == "__main__":
    main()
