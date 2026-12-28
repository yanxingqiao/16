# K-Means 聚类算法迭代过程模拟器 · 提交说明与交付清单

> 计算机科学基础综合实验 · 机器学习算法可视化 · Vibe Coding 实践项目
> 小组：闫星桥、李尚融、王喻鑫、斯建东、张轩语（5 人）
> 提交日期：2026-12-28

---

## 一、代码托管仓库

| 项目 | 内容 |
| :--- | :--- |
| 仓库地址 | <https://github.com/yanxingqiao/16> |
| 默认分支 | `main`（历史节点：`afb81db` 初始化 → 5 次成员分支合并 → `033ece6`/`17115ab` PR #1 合并 → `dfed4d5` 提交说明；最新提交见仓库首页 `Commits`） |
| 分支（6 个） | `main`、`docs/feature-proposal`、`feature/core-algorithm`、`feature/ui`、`docs/readme`、`docs/ai-log` |
| Pull Request | PR #1「fix: 修复命令行演示并完善 AI 记录与演示材料」（`tale19935/docs/ai-log` → `main`）**已 Merged**，合并提交 `17115ab`；PR #2「补 LICENSE、README 记录与归档副本同步」（`docs/submission-polish` → `main`）**已 Merged** |
| 协作记录 | 成员分支隔离开发 + `--no-ff` 合并提交 + 一次人为制造并手动解决的 `README.md` 合并冲突，完整保留在提交历史中 |

查看完整历史：`git log --graph --oneline --all --decorate`

---

## 二、任务书第 7 节必交文件对照表

| 序号 | 任务书要求的交付物 | 对应文件 / 位置 | 负责人 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| ① | 代码托管仓库链接（含 commit / 分支 / PR 记录） | <https://github.com/yanxingqiao/16> | **闫星桥**（组长统筹，全员产生记录） | ✅ 已完成 |
| ② | 需求与设计文档（体现审核修改） | `Project_Requirements_and_Design.md`（含选题审核 v1.0 → v1.2 修订记录） | **李尚融** | ✅ 已完成 |
| ③ | AI 结对编程过程记录 | `AI_Prompts_Log.md`（3 次核心提示词 + 原始输出 + 人工修复 + 交付自检补记） | **张轩语**（全员提供提示词素材） | ✅ 已完成 |
| ④ | 完整程序源代码（界面 + 底层逻辑） | `src/core.py`、`src/ui.py`、`src/main.py`、`src/demo.py`、`tests/test_core.py` | **王喻鑫**（底层）、**斯建东**（界面）、**张轩语**（演示） | ✅ 已完成 |
| ⑤ | README（图文运行指南 + 团队分工） | `README.md`、`docs/images/*.png`、`docs/课堂演示提纲.md` | **闫星桥**（文档）、**张轩语**（配图与提纲） | ✅ 已完成 |

> 全组统筹表《组员任务与所需文件对应关系.xlsx》由组长维护，各成员文件夹内为本人负责交付物的归档副本（保持与原项目一致的相对路径）。
>
> 另附课程要求的《项目组内评分表.xlsx》（组号 16，组长：闫星桥；5 名成员按「工程项目能力 / 工具使用熟练度 / 协调能力 / 积极性」四项互评，分数精确到个位），随本提交包一并提交。

---

## 三、团队分工与对应 Git 分支

| 成员 | 角色 | 负责模块 / 任务 | 负责的交付文件 | Git 分支 |
| :--- | :--- | :--- | :--- | :--- |
| **闫星桥** | 组长 | 仓库搭建、README 整合、Code Review 与合并、统筹进度、课堂演示 | `README.md`、`.gitignore`、`SUBMISSION.md`、仓库链接 | `main` / `docs/readme` |
| **李尚融** | 成员 | 需求分析与设计文档撰写 | `Project_Requirements_and_Design.md` | `docs/feature-proposal` |
| **王喻鑫** | 成员 | 底层计算逻辑与单元测试 | `src/core.py`、`tests/test_core.py` | `feature/core-algorithm` |
| **斯建东** | 成员 | 界面构建与交互逻辑 | `src/ui.py`、`src/main.py` | `feature/ui` |
| **张轩语** | 成员 | AI 过程记录、命令行演示、演示材料 | `AI_Prompts_Log.md`、`src/demo.py`、`docs/images/*.png`、`docs/课堂演示提纲.md` | `docs/ai-log` |

---

## 四、文件清单与项目结构

```text
kmeans-visualizer/
├── SUBMISSION.md                       # 本文件：提交说明与交付清单
├── README.md                           # 项目主页：安装运行、截图、团队分工、开源协议与 Git 工作流
├── Project_Requirements_and_Design.md  # 需求与设计文档（含审核修改记录）
├── AI_Prompts_Log.md                   # AI 结对编程与 Vibe Coding 过程记录
├── .gitignore                          # Git 忽略规则
├── LICENSE                             # MIT 开源协议全文
├── 组员任务与所需文件对应关系.xlsx      # 全组统筹映射表（组长维护）
├── 项目组内评分表.xlsx                  # 组内互评评分表（组号 16，5 人各项得分，组长汇总）
├── src/
│   ├── core.py                         # 核心计算逻辑（算法层，与界面解耦）
│   ├── ui.py                           # Tkinter 图形界面（界面层）
│   ├── main.py                         # 程序入口（GUI / --cli）
│   └── demo.py                         # 命令行演示脚本（支持参数校验、ASCII 进度条）
├── tests/
│   └── test_core.py                    # 核心逻辑单元测试（16 个用例）
├── docs/
│   ├── 课堂演示提纲.md                 # 演示流程、参数对比、常见提问与应急处理
│   └── images/
│       ├── kmeans_flowchart.png        # K-Means 算法流程图
│       └── app_screenshot.png          # 程序实际运行截图
├── 闫星桥/  ·  李尚融/  ·  王喻鑫/  ·  斯建东/  ·  张轩语/   # 各成员归档副本与个人任务说明
```

---

## 五、运行与验收

### 环境要求
- Python 3.8 及以上；图形界面模式需要标准库 `tkinter`。

### 运行步骤
```bash
cd kmeans-visualizer

# 图形界面
python src/main.py

# 命令行演示（无 GUI 环境）
python src/demo.py
# 或
python src/main.py --cli
# 查看全部演示参数
python src/demo.py --help

# 单元测试
python tests/test_core.py
```

### 验收结果
| 检查项 | 结果 |
| :--- | :--- |
| 单元测试 `python tests/test_core.py` | `Ran 16 tests ... OK`（16/16 通过） |
| 命令行演示 `python src/demo.py` | 默认 3 轮收敛，最终 SSE = 4416.90 |
| Windows GBK 控制台兼容（`PYTHONIOENCODING=gbk`） | 运行正常，无 `UnicodeEncodeError`（ASCII 进度条） |
| 图形界面 `python src/main.py` | 单步演示 / 自动播放 / 一步到底 / SSE 收敛曲线正常 |
| 核心性质 | 每轮迭代后 SSE 单调不增，算法必然收敛 |

---

## 六、开源协议

本项目采用 **MIT License** 开源协议，允许自由使用、复制、修改与分发，需保留版权声明。
Copyright (c) 2026 K-Means Visualization Team（闫星桥、李尚融、王喻鑫、斯建东、张轩语）
