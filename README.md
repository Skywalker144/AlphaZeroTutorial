# AlphaZeroTutorial

用纯 Python、NumPy 和 PyTorch 从零理解和实现 **AlphaZero**、**KataGo** 与 **MuZero**。

三条路线都采用展平的目录结构，支持**井字棋（3×3）**和**自由规则五子棋（默认 9×9）**，涵盖自我对弈、训练、自动存档续训、训练面板绘图与命令行人机对弈，无需编译 C++/CUDA 扩展。

## 三条路线

每条路线配两份文档：`docs/` 下讲算法原理，路线目录内的 `README.md` 讲代码阅读顺序与运行方式。

| 路线 | 核心内容 | 原理文档 | 运行与代码说明 |
| --- | --- | --- | --- |
| AlphaZero | 策略价值网络、PUCT MCTS、自我对弈与训练闭环 | [AlphaZero.md](docs/AlphaZero.md) | [README](AlphaZero/README.md) |
| KataGo | 在 AlphaZero 基础上逐项加入 11 项核心搜索与训练技巧 | [KataGo.md](docs/KataGo.md) | [README](KataGo/README.md) |
| MuZero | Representation / Dynamics / Prediction 三网络、隐状态搜索与 K 步展开训练 | [MuZero.md](docs/MuZero.md) | [README](MuZero/README.md) |

建议先完成 **AlphaZero**（从井字棋入手），再按兴趣进入 **KataGo** 或 **MuZero**；学习 MuZero 不需要先看 KataGo。

## 快速开始

需要 Python 3.10+。以 AlphaZero 井字棋为例：

```bash
cd AlphaZero
python -m pip install -r requirements.txt
python train_tictactoe.py   # 开始训练（Ctrl+C 自动保存，再次运行自动续训）
python play_tictactoe.py    # 加载最新模型进行命令行对弈
```

## 项目设计特点

- **学习看串行，训练跑并行**：核心算法平铺在各路线根目录，串行自我对弈与训练逻辑尽量精简；并行批量推理、绘图、日志、存档等工程细节收敛在 `extras/`。训练默认启用并行加速，加 `--no-parallel` 即可逐局串行运行，方便对照教程调试。
- **三路线结构对齐**：`AlphaZero/`、`KataGo/`、`MuZero/` 共享一致的文件命名（`tictactoe.py`、`gomoku.py`、`net.py`、`mcts.py`、`replay_buffer.py`、`utils.py` 等），方便直接对比不同算法间的改动。
- **开箱即用**：自动选择 CUDA / MPS / CPU；每轮训练自动更新 `training.png` 并导出 CSV；附带单元测试守护核心逻辑与串/并行一致性。
