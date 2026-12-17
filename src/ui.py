# -*- coding: utf-8 -*-
"""
ui.py —— 基于 Tkinter 的 K-Means 可视化界面层（只负责展示与交互，计算全部委托给 core）

界面分区：
    ① 顶部控制区：K 值、初始化策略、随机种子、单步/自动/重置按钮
    ② 左侧画布区：散点按簇着色，质心用大号标记并绘制移动轨迹
    ③ 右侧信息区：迭代状态、各簇样本数、SSE 收敛曲线、迭代日志
    ④ 底部状态栏

颜色敏感提示：不同簇使用高对比度配色，色盲友好。
"""

import tkinter as tk
from tkinter import ttk, messagebox
import random

import core

# ---------------- 配色与字体（浅色主题）----------------
BG = "#F5F7FA"
CARD = "#FFFFFF"
INK = "#1F2D3D"
SUB = "#5A6B7B"
ACCENT = "#2563EB"
GRID = "#D7DEE8"
CANVAS_BG = "#FFFFFF"
# 各簇配色（最多 5 簇）：高对比度
CLUSTER_COLORS = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4"]
CENTROID_COLORS = ["#A00D2E", "#1E7A2E", "#1E3FA8", "#A34E12", "#5E137A"]
MONO = ("Consolas", 10)
TITLE_FONT = ("Microsoft YaHei UI", 16, "bold")
H2_FONT = ("Microsoft YaHei UI", 11, "bold")
BODY_FONT = ("Microsoft YaHei UI", 10)

CANVAS_SIZE = 560        # 画布边长（像素）
PAD = 34                 # 画布内边距
COORD_MAX = 100.0        # 数据坐标上限


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("K-Means 聚类迭代过程模拟器  ·  机器学习可视化")
        self.geometry("1120x720")
        self.minsize(1040, 660)
        self.configure(bg=BG)

        self.model = None               # core.KMeansModel
        self.points = []
        self.auto_job = None            # 自动播放的 after 任务 id
        self.auto_delay = 700           # 自动播放间隔（毫秒）
        self.log_lines = []

        self.var_k = tk.StringVar(value="3")
        self.var_seed = tk.StringVar(value="7")
        self.var_strategy = tk.StringVar(value="kmeans++")
        self.var_status = tk.StringVar(value="尚未开始，点击「初始化」创建数据集。")

        self._build_widgets()
        self._draw_empty_canvas()

    # ------------------------------------------------------------------
    # 界面搭建
    # ------------------------------------------------------------------
    def _build_widgets(self):
        header = tk.Frame(self, bg=ACCENT, height=64)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="K-Means 聚类迭代过程模拟器", bg=ACCENT, fg="white",
                 font=TITLE_FONT).pack(side="left", padx=22)
        tk.Label(header, text="质心更新 · 簇分配 · SSE 收敛", bg=ACCENT,
                 fg="#DBEAFE", font=BODY_FONT).pack(side="left", padx=8)

        # 控制区
        ctr = tk.Frame(self, bg=CARD, highlightthickness=1, highlightbackground=GRID)
        ctr.pack(fill="x", padx=14, pady=(12, 8))
        row1 = tk.Frame(ctr, bg=CARD)
        row1.pack(fill="x", pady=6)
        self._label_entry(row1, " K = ", self.var_k, 4)
        self._label_entry(row1, " 随机种子 = ", self.var_seed, 6)
        tk.Label(row1, text="  初始化：", bg=CARD, fg=INK, font=BODY_FONT).pack(side="left")
        ttk.Combobox(row1, textvariable=self.var_strategy,
                     values=["kmeans++", "random"], state="readonly", width=10).pack(side="left")
        tk.Label(row1, text="  播放速度：", bg=CARD, fg=INK, font=BODY_FONT).pack(side="left")
        self.speed = tk.Scale(row1, from_=200, to=1500, orient="horizontal",
                              resolution=100, showvalue=False, length=140,
                              bg=CARD, command=self._on_speed)
        self.speed.set(700)
        self.speed.pack(side="left")

        row2 = tk.Frame(ctr, bg=CARD)
        row2.pack(fill="x", pady=(0, 6))
        ttk.Button(row2, text="① 初始化数据", command=self._on_init).pack(side="left", padx=3)
        self.btn_assign = ttk.Button(row2, text="② 分配步", command=self._on_assign, state="disabled")
        self.btn_assign.pack(side="left", padx=3)
        self.btn_update = ttk.Button(row2, text="③ 更新步", command=self._on_update, state="disabled")
        self.btn_update.pack(side="left", padx=3)
        self.btn_auto = ttk.Button(row2, text="▶ 自动播放", command=self._on_auto)
        self.btn_auto.pack(side="left", padx=3)
        ttk.Button(row2, text="⏸ 暂停", command=self._on_pause).pack(side="left", padx=3)
        ttk.Button(row2, text="↺ 重置", command=self._on_init).pack(side="left", padx=3)
        ttk.Button(row2, text="一步到底", command=self._on_finish).pack(side="left", padx=3)

        # 主体：左画布 + 右信息
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(4, 8))
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        canvas_card = self._card(body, "聚类可视化（圆点=样本，✚=质心，虚线=质心轨迹）")
        canvas_card.grid(row=0, column=0, sticky="nsew")
        self.canvas = tk.Canvas(canvas_card, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg=CANVAS_BG, highlightthickness=1, highlightbackground=GRID)
        self.canvas.pack(padx=8, pady=(0, 8))

        info = tk.Frame(body, bg=BG)
        info.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        info.columnconfigure(0, weight=1)
        info.rowconfigure(1, weight=1)
        info.rowconfigure(2, weight=1)

        stat = self._card(info, "迭代状态")
        stat.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.txt_stat = self._textbox(stat, height=7)

        plot = self._card(info, "SSE 收敛曲线")
        plot.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        self.plot_canvas = tk.Canvas(plot, height=180, bg="#FBFCFE",
                                     highlightthickness=1, highlightbackground=GRID)
        self.plot_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        logcard = self._card(info, "迭代日志")
        logcard.grid(row=2, column=0, sticky="nsew")
        self.txt_log = self._textbox(logcard, height=8, mono=True)

        # 状态栏
        status = tk.Frame(self, bg="#E8EDF3", height=26)
        status.pack(fill="x", side="bottom")
        tk.Label(status, textvariable=self.var_status, bg="#E8EDF3", fg=SUB,
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=12)

    def _card(self, parent, title):
        frame = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=GRID)
        tk.Label(frame, text=title, bg=CARD, fg=ACCENT, font=H2_FONT).pack(
            anchor="w", padx=12, pady=(10, 2))
        return frame

    def _label_entry(self, parent, label, var, width=8):
        tk.Label(parent, text=label, bg=CARD, fg=INK, font=BODY_FONT).pack(side="left")
        tk.Entry(parent, textvariable=var, width=width, font=MONO,
                 justify="center").pack(side="left", padx=(2, 6))

    def _textbox(self, parent, height, mono=False):
        box = tk.Text(parent, height=height, wrap="none",
                      font=MONO if mono else BODY_FONT, bg="#FBFCFE",
                      fg=INK, relief="flat", padx=10, pady=6)
        box.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        box.configure(state="disabled")
        box.tag_configure("ok", foreground="#0F9D58")
        box.tag_configure("head", foreground=ACCENT, font=H2_FONT)
        box.tag_configure("muted", foreground=SUB)
        return box

    def _write(self, box, lines):
        box.configure(state="normal")
        box.delete("1.0", "end")
        for item in lines:
            text, tag = (item if isinstance(item, tuple) else (item, None))
            box.insert("end", text + "\n", tag or ())
        box.configure(state="disabled")

    def _on_speed(self, _value):
        self.auto_delay = int(self.speed.get())

    # ------------------------------------------------------------------
    # 事件处理
    # ------------------------------------------------------------------
    def _on_init(self):
        self._stop_auto()
        try:
            k = int(self.var_k.get())
            seed = int(self.var_seed.get())
        except ValueError:
            messagebox.showerror("输入错误", "K 值和随机种子必须是整数。")
            return
        n = k * 12
        if not 1 <= k <= 5:
            messagebox.showerror("输入错误", "本演示支持 K 在 1~5 之间。")
            return
        self.points = core.make_dataset(k=k, per_cluster=12, seed=seed)
        strategy = self.var_strategy.get()
        self.model = core.KMeansModel(self.points, k=k, seed=seed, strategy=strategy)
        self.log_lines = ["初始化完成：{} 个样本，K={}，策略={}，种子={}".format(
            len(self.points), k, strategy, seed)]
        self._set_buttons(True)
        self.var_status.set("已初始化。接下来交替执行「分配步」与「更新步」，或点击自动播放。")
        self._refresh()

    def _on_assign(self):
        if self.model is None:
            return
        if self.model.converged:
            messagebox.showinfo("已收敛", "模型已收敛，无需继续。可点击「初始化」重新开始。")
            return
        self.model.step_assign()
        self.log_lines.append("分配步：{} 个点改变归属，SSE={:.2f}".format(
            self.model.changed, self.model.compute_sse()))
        self._refresh()

    def _on_update(self):
        if self.model is None:
            return
        if self.model.converged:
            return
        self.model.step_update()
        status = "已收敛" if self.model.converged else "更新完成"
        self.log_lines.append("更新步（第 {} 轮）：最大移动 {:.4f}，{}，SSE={:.2f}".format(
            self.model.iteration, self.model.max_move, status, self.model.compute_sse()))
        if self.model.converged:
            self._stop_auto()
            self.var_status.set("收敛完成，共迭代 {} 轮。".format(self.model.iteration))
        else:
            self.var_status.set("第 {} 轮更新完成。".format(self.model.iteration))
        self._refresh()

    def _on_auto(self):
        if self.model is None:
            messagebox.showwarning("尚未初始化", "请先点击「初始化数据」。")
            return
        if self.auto_job is not None:
            return
        self.btn_auto.configure(state="disabled")
        self._auto_tick()

    def _auto_tick(self):
        if self.model is None or self.model.converged:
            self._stop_auto()
            return
        if self.model.phase in ("init", "update"):
            self._on_assign()
        else:
            self._on_update()
        if not self.model.converged:
            self.auto_job = self.after(self.auto_delay, self._auto_tick)
        else:
            self._stop_auto()

    def _on_pause(self):
        self._stop_auto()
        self.var_status.set("已暂停。" if self.model else "尚未开始。")

    def _stop_auto(self):
        if self.auto_job is not None:
            try:
                self.after_cancel(self.auto_job)
            except Exception:
                pass
            self.auto_job = None
        self.btn_auto.configure(state="normal")

    def _on_finish(self):
        if self.model is None:
            return
        self._stop_auto()
        while not self.model.converged:
            self.model.step_assign()
            self.model.step_update()
        self.log_lines.append("运行结束：共 {} 轮，最终 SSE={:.2f}".format(
            self.model.iteration, self.model.compute_sse()))
        self.var_status.set("一步到底完成，共迭代 {} 轮。".format(self.model.iteration))
        self._refresh()

    def _set_buttons(self, enabled):
        state = "normal" if enabled else "disabled"
        self.btn_assign.configure(state=state)
        self.btn_update.configure(state=state)

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def _to_pixel(self, x, y):
        """把数据坐标 [0,100] 映射到画布像素坐标。"""
        usable = CANVAS_SIZE - 2 * PAD
        px = PAD + (x / COORD_MAX) * usable
        py = CANVAS_SIZE - PAD - (y / COORD_MAX) * usable   # y 轴向上
        return px, py

    def _draw_empty_canvas(self):
        self._draw_grid()
        self.canvas.create_text(CANVAS_SIZE / 2, CANVAS_SIZE / 2,
                                text="点击「初始化数据」开始演示", fill=SUB,
                                font=("Microsoft YaHei UI", 13))
        self.plot_canvas.delete("all")

    def _draw_grid(self):
        self.canvas.delete("all")
        # 网格与坐标刻度
        for i in range(0, 101, 20):
            px, py = self._to_pixel(i, 0)
            self.canvas.create_line(px, PAD, px, CANVAS_SIZE - PAD, fill="#EEF2F7")
            px2, py2 = self._to_pixel(0, i)
            self.canvas.create_line(PAD, py2, CANVAS_SIZE - PAD, py2, fill="#EEF2F7")
            self.canvas.create_text(px, CANVAS_SIZE - PAD + 14, text=str(i), fill=SUB,
                                    font=("Consolas", 8))
            self.canvas.create_text(PAD - 16, py2, text=str(i), fill=SUB,
                                    font=("Consolas", 8))
        # 坐标轴
        self.canvas.create_line(PAD, CANVAS_SIZE - PAD, CANVAS_SIZE - PAD, CANVAS_SIZE - PAD,
                                fill=INK, width=1)
        self.canvas.create_line(PAD, PAD, PAD, CANVAS_SIZE - PAD, fill=INK, width=1)

    def _refresh(self):
        if self.model is None:
            return
        self._draw_scatter()
        self._render_stat()
        self._render_log()
        self._draw_sse_curve()

    def _draw_scatter(self):
        self._draw_grid()
        snap = self.model.snapshot()
        k = self.model.k
        # 质心移动轨迹（虚线）
        for i, trail in enumerate(snap.trails):
            for a, b in zip(trail, trail[1:]):
                x1, y1 = self._to_pixel(*a)
                x2, y2 = self._to_pixel(*b)
                self.canvas.create_line(x1, y1, x2, y2,
                                        fill=CENTROID_COLORS[i % len(CENTROID_COLORS)],
                                        dash=(3, 3), width=1)
        # 样本点
        for p, cidx in zip(self.model.points, snap.assignments):
            px, py = self._to_pixel(p.x, p.y)
            color = CLUSTER_COLORS[cidx % len(CLUSTER_COLORS)] if cidx >= 0 else "#9AA5B1"
            self.canvas.create_oval(px - 4, py - 4, px + 4, py + 4,
                                    fill=color, outline="white", width=1)
        # 质心（✚ 用两条粗线绘制）
        for i, (cx, cy) in enumerate(snap.centroids):
            px, py = self._to_pixel(cx, cy)
            color = CENTROID_COLORS[i % len(CENTROID_COLORS)]
            self.canvas.create_line(px - 9, py, px + 9, py, fill=color, width=3)
            self.canvas.create_line(px, py - 9, px, py + 9, fill=color, width=3)
            self.canvas.create_text(px + 12, py - 10, text="C{}".format(i),
                                    fill=color, font=("Consolas", 9, "bold"))

    def _render_stat(self):
        m = self.model
        counts = m.cluster_counts()
        phase_cn = {"init": "初始化", "assign": "分配步", "update": "更新步", "done": "已收敛"}
        lines = [
            ("迭代轮次：{}".format(m.iteration), "head"),
            ("当前阶段：{}".format(phase_cn.get(m.phase, m.phase)), None),
            ("SSE（簇内平方和）：{:.2f}".format(m.compute_sse()), None),
            ("本轮最大质心移动：{:.4f}".format(m.max_move), None),
            ("本轮变更点数：{}".format(m.changed), None),
            ("收敛状态：{}".format("已收敛 ✔" if m.converged else "未收敛"),
             "ok" if m.converged else "muted"),
            ("", None),
            ("各簇样本数：", "head"),
        ]
        for i, cnt in enumerate(counts):
            lines.append(("  簇 {} : {:>3} 个样本".format(i, cnt), None))
        self._write(self.txt_stat, lines)

    def _render_log(self):
        tail = self.log_lines[-9:]
        self._write(self.txt_log, [(line, None) for line in tail])

    def _draw_sse_curve(self):
        c = self.plot_canvas
        c.delete("all")
        sse_values = [s.sse for s in self.model.history if s.phase in ("assign", "update", "done")]
        if not sse_values:
            c.create_text(20, 20, text="等待迭代…", fill=SUB, anchor="nw",
                          font=("Microsoft YaHei UI", 10))
            return
        w = c.winfo_width() or 500
        h = c.winfo_height() or 180
        left, right, top, bottom = 46, w - 14, 16, h - 28
        lo, hi = min(sse_values), max(sse_values)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        # 网格与 y 轴刻度
        for frac in (0.0, 0.5, 1.0):
            y = bottom - frac * (bottom - top)
            c.create_line(left, y, right, y, fill="#EEF2F7")
            c.create_text(left - 6, y, text="{:.0f}".format(lo + frac * (hi - lo)),
                          fill=SUB, anchor="e", font=("Consolas", 8))
        # 折线
        n = len(sse_values)
        pts = []
        for i, v in enumerate(sse_values):
            x = left + (i / max(1, n - 1)) * (right - left)
            y = bottom - ((v - lo) / (hi - lo)) * (bottom - top)
            pts.append((x, y))
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            c.create_line(x1, y1, x2, y2, fill=ACCENT, width=2)
        for (x, y) in pts:
            c.create_oval(x - 2.5, y - 2.5, x + 2.5, y + 2.5, fill=ACCENT)
        c.create_text(right, h - 10, text="迭代步骤 →", fill=SUB, anchor="e",
                      font=("Consolas", 8))


def main():
    """启动图形界面。"""
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
