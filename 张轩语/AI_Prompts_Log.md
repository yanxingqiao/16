# AI_Prompts_Log —— AI 结对编程与 Vibe Coding 过程记录

> 本项目采用 Vibe Coding（氛围编程）范式，通过高质量提示词引导 AI 辅助完成代码生成、架构设计与调试。
> 本文档记录 3 次**最具代表性**的提示词、AI 原始输出，以及**人工介入微调/修复**的部分，
> 体现「借助 AI 提效，同时识别并修正其幻觉与低级错误」的工程实践能力。
> 文末另附交付前的**实测自检补记**（不计入上述 3 次核心提示词），记录命令行演示在 Windows 实际环境中的修复过程。

---

## 记录一：核心算法模块的代码生成

### 1. 提示词（Prompt）

> **角色设定**：你是一位资深 Python 工程师，精通机器学习算法的原理与教学可视化。
>
> **具体需求**：请用 Python 编写一个 K-Means 聚类算法的底层计算模块 `core.py`，要求：
> 1. 不依赖 numpy 等第三方库，仅用标准库实现；
> 2. 定义 `Point`（样本点）、`Centroid`（质心）、`KMeansModel`（模型）三个数据结构；
> 3. 实现分配步 `step_assign()`：每个样本归入欧氏距离最近的质心；
> 4. 实现更新步 `step_update()`：质心移动到簇内样本均值；
> 5. 实现收敛判断与 SSE（簇内平方误差和）计算；
> 6. 每次迭代记录快照 `Snapshot`，供界面单步演示使用。
>
> **约束条件**：代码需包含详细的中文注释；结构要模块化；算法逻辑与界面解耦。

### 2. AI 原始输出（节选）

AI 给出了基本完整的代码框架，包含 `Point`、`Centroid`、`KMeansModel` 与 `step_assign`、`step_update`、`run_to_end`、`compute_sse` 等方法，并加入了 K-Means++ 初始化。整体结构可用，但其中**收敛判断逻辑**如下：

```python
# AI 原始输出：收敛判断
self.iteration += 1
if self.changed == 0:          # ← AI 用「无点改变归属」判断收敛
    self.converged = True
```

### 3. 人工介入与修复

**发现问题**：code review 时发现用「本轮无点改变归属」作为收敛判据并不严谨——质心可能仍在缓慢移动，此时簇分配暂时不变但尚未真正收敛。更重要的是，AI 输出的初始代码中**缺少对「求补/空簇」等边界情况的处理**，也未考虑 SSE 的单调性验证。

**修复措施**：

1. 将收敛判据改为**质心最大移动距离小于阈值**：

```python
# 人工修正：以质心移动距离作为收敛判据（更严谨）
max_move = 0.0
for i, c in enumerate(self.centroids):
    if cnt > 0:
        move = c.move_to(sx / cnt, sy / cnt)
        max_move = max(max_move, move)
self.max_move = max_move
if max_move < self.tol:        # tol = 1e-3
    self.converged = True
```

2. 补充**空簇处理**：AI 原代码直接 `centroid = sum / count`，当某簇为空时会除零崩溃。人工加入 `if cnt > 0` 判断，空簇保持原位。

3. 为质心增加 `trail` 轨迹字段，使可视化能绘制质心迁移虚线——这是 AI 初稿完全没有考虑的教学展示需求。

**反思**：AI 生成的代码「看起来对」，但算法细节（收敛判据、边界处理）需要人工以专业判断复核。这说明**不能盲目复制粘贴**。

---

## 记录二：调试 SSE 单调性测试失败

### 1. 提示词（Prompt）

> **背景**：我编写了单元测试验证「K-Means 每轮迭代后 SSE（簇内平方误差和）应单调不增」这一核心性质，但测试失败了，报错：
> `AssertionError: SSE 出现上升: 0.0 -> 5813.50`
>
> **AI 任务**：请分析失败原因。相关代码如下：
> ```python
> model = KMeansModel(points, k=3)
> sse_series = [model.compute_sse()]   # 初始 SSE
> for _ in range(30):
>     model.step_assign()
>     model.step_update()
>     sse_series.append(model.compute_sse())
> ```
>
> **要求**：给出根因分析与修复建议，不要直接改写整个文件。

### 2. AI 原始输出（节选）

AI 回答：「SSE 上升说明你的 K-Means 实现有 bug，建议检查 `step_update()` 中质心更新公式，可能是距离度量用错了，建议改用曼哈顿距离……」

### 3. 人工介入与修复

**识别 AI 幻觉**：AI 给出了一个**听起来合理但实际错误**的诊断——它臆断算法实现有误，并建议改用曼哈顿距离。实际上算法实现完全正确，问题出在**测试基准**上。

**根因分析**（人工判断）：

- 初始化后所有样本的 `cluster = -1`（未分配），此时 `compute_sse()` 只统计 `0 <= cluster < k` 的点，返回 **0.0**；
- 第一次分配后 SSE 跃升到 5813.50，这是**从「未分配」到「已分配」的正常跳变**，并非算法错误；
- 真正的单调性应针对「已分配之后」的序列验证。

**修复措施**：调整测试，先做一次分配建立基准，再验证后续每轮单调不增：

```python
# 人工修正：先分配建立基准，再验证单调性
model.step_assign()
sse_series = [model.compute_sse()]
for _ in range(30):
    if model.converged:
        break
    model.step_update()        # 更新质心 -> SSE 下降
    sse_series.append(model.compute_sse())
    if model.converged:
        break
    model.step_assign()        # 重新分配 -> SSE 继续下降或持平
    sse_series.append(model.compute_sse())
```

修复后 16 个测试全部通过。**这次经历是"识别 AI 幻觉"的典型案例**：AI 会自信地给出错误诊断，必须以第一性原理独立验证。

---

## 记录三：GUI 界面与播放控制的提示词工程

### 1. 提示词（Prompt）

> **角色设定**：你是一位熟练的 Tkinter GUI 开发者，擅长教学可视化工具的设计。
>
> **具体需求**：基于已有的 `core.py`（提供 `KMeansModel` 与 `snapshot()`），编写 `src/ui.py`：
> 1. 用 `tk.Canvas` 绘制散点（按簇着色）、质心（✚ 标记）与质心移动轨迹（虚线）；
> 2. 提供「分配步 / 更新步 / 自动播放 / 暂停 / 重置 / 一步到底」按钮；
> 3. 右侧展示迭代状态、各簇样本数、SSE 收敛曲线与迭代日志；
> 4. 支持调节播放速度。
>
> **约束条件**：采用浅色主题，配色高对比度；界面层不得直接修改算法内部状态，只通过 `core` 的公开接口操作；中文注释。

### 2. AI 原始输出（节选）

AI 生成的界面框架完整，包含控制区、画布区、信息区与状态栏，配色与按钮齐全。但存在一处交互逻辑缺陷：

```python
# AI 原始输出：自动播放
def _auto_tick(self):
    if self.model is None or self.model.converged:
        return
    self.model.step_update()      # ← AI 只调用更新步，遗漏了分配步
    self.auto_job = self.after(self.auto_delay, self._auto_tick)
```

自动播放时只执行更新步、不执行分配步，导致算法无法正确迭代（分配与更新必须交替）。

### 3. 人工介入与修复

**发现问题**：人工检查自动播放逻辑时，发现分配步被遗漏——这会导致质心一直基于旧的簇归属更新，算法行为错误。

**修复措施**：改为按阶段交替调用分配步与更新步，并在收敛时停止播放、恢复按钮状态：

```python
# 人工修正：交替执行分配与更新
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
```

同时补充 `_stop_auto()` 方法用 `after_cancel` 正确取消定时任务，避免暂停后仍在后台执行。

---

## 4. 交付自检补记：命令行演示与配图的实测修正

> **性质说明**：以上三节是三次核心 AI 结对提示词记录。本节是张轩语在交付前亲自运行 `src/demo.py`、界面程序和测试后补充的实测记录，不新增提示词条目。

### 4.1 实测发现的问题

1. **Windows 默认 GBK 控制台下命令行演示直接崩溃。** 初版 `demo.py` 的进度条使用 `█`、`░` 等块字符：

   ```python
   return "█" * filled + "░" * (width - filled)
   ```

   直接执行 `python src/demo.py` 时，输出到第 1 轮更新步的进度条 `░` 时触发：

   ```text
   UnicodeEncodeError: 'gbk' codec can't encode character '\u2591' in position 32: illegal multibyte sequence
   ```

   程序以退出码 1 结束，**只输出到第 1 轮更新步就中断**，无法得到 README 中的收敛结果或最终质心。

2. **初版脚本只能使用写死的默认参数。** `K=3`、数据种子、初始化策略均为常量，虽然核心模块已经支持 `KMeansModel` 的公开参数，但课堂演示无法切换随机初始化与 K-Means++ 做对比，也无法调整停顿时间。

3. **原界面配图不是实机截图。** 原图是视觉示意，显示的 SSE 为 4416.90；实际启动 Tkinter 程序并使用默认参数时，界面采用同一随机种子 7 初始化和运行模型，实测收敛于 **17986.28**。示意图容易让读者误以为它就是程序默认运行结果。

### 4.2 人工修复

1. **改用纯 ASCII 进度条**，不再依赖控制台对块字符的编码能力：

   ```python
   return "[" + "#" * filled + "-" * (width - filled) + "]"
   ```

2. **用 `argparse` 增加参数与输入校验**：`--k`（1~5）、`--strategy`（`kmeans++`/`random`）、`--data-seed`、`--init-seed`、`--per-cluster`、`--spread`、`--max-iter`、`--tol`、`--delay`；非法范围给出可读错误并以参数错误码退出。

3. **修正演示语义**：默认数据与初始化种子保持为 7 和 42，以复现原 README 的 4416.90；当迭代轮数达到上限但尚未收敛时，明确打印「达到最大迭代次数（未满足收敛阈值）」，不再误报「收敛完成」。

4. **替换为真实运行截图**。截图由实际 Tkinter 界面运行至收敛后获取（Windows、K=3、种子=7、3 轮、SSE=17986.28），不是手绘模拟图。界面默认种子与命令行默认初始化种子不同，因此两处 SSE 数值不同；执行 `python src/demo.py --init-seed 7` 可复现界面默认结果。

### 4.3 回归验证

- `python tests/test_core.py`：16 个测试全部通过（`Ran 16 tests ... OK`）。
- 在强制 `PYTHONIOENCODING=gbk`、`PYTHONUTF8=0` 的子进程中运行默认演示：退出码 0，标准输出可用 GBK 严格解码，标准错误为空，三轮后输出「收敛完成：共 3 轮，最终 SSE = 4416.90」。
- `python src/main.py --cli`、`python src/demo.py --help` 以及 `--strategy random`、不同 K 值均可运行。
- 两张 PNG 均已重新生成并人工核对：流程图与最终代码的终止条件、空簇处理一致；界面图为真实窗口截图。

**教训**：AI 生成的示例输出看起来再合理，也不能替代在**目标运行环境**中的实测。尤其是中文 Windows 控制台、路径分隔符、GUI 截图与默认随机种子等细节，只有实际运行才能暴露问题。

---

## 5. Vibe Coding 心得体会

1. **提示词质量决定起点高度**：把「角色设定 + 具体需求 + 约束条件」写清楚，AI 一次生成的可用率明显更高。
2. **AI 擅长搭骨架，人负责抠细节**：界面布局、数据结构这类样板代码 AI 生成很快；但收敛判据、边界处理、测试基准等需要专业判断的部分，必须人工把关。
3. **警惕"自信的错误"**：记录二中 AI 面对测试失败，自信地给出了错误诊断。遇到报错要回到第一性原理分析，而不是照单全收 AI 的建议。
4. **测试是最好的护栏**：本项目为核心逻辑写了 16 个单元测试，正是测试帮我们发现了 AI 代码的边界缺陷，也让后续修复有据可依。
5. **在目标环境中验证**：能通过示例代码或单一平台运行不等于可交付。Windows GBK 控制台、真实 GUI 窗口与配图一致性都需要亲自运行核对，发现偏差后回到代码和文档中修正。
