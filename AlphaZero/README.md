# AlphaZero

用 Python、NumPy 和 PyTorch 实现策略价值网络、MCTS、自我对弈与训练，支持井字棋和自由规则五子棋，无需编译 C++。算法原理见 [AlphaZero](../docs/AlphaZero.md)。

## 环境与运行

需要 Python 3.10 或更高版本。进入 `AlphaZero/` 目录后执行：

```bash
cd AlphaZero
python -m pip install -r requirements.txt

# 井字棋
python train_tictactoe.py
python train_tictactoe.py --no-parallel   # 逐局串行运行，便于对照教程调试
python play_tictactoe.py
python play_tictactoe.py -n 0             # 纯网络，不做 MCTS 搜索
python play_tictactoe.py -n 1000          # 搜索 1000 次

# 五子棋
python train_gomoku.py
python play_gomoku.py

# 测试
python -m pip install pytest
pytest tests/ -q
```

设备选择由 [auto_device](utils.py) 自动决定：优先 CUDA，其次 MPS，最后 CPU。

## 代码阅读顺序

| 模块 | 内容 |
| --- | --- |
| [tictactoe.py](tictactoe.py)、[gomoku.py](gomoku.py) | 棋盘状态、合法动作、落子、胜负与网络输入编码 |
| [net.py](net.py) | ResNet 主干、策略 logits 和标量价值输出 |
| [mcts.py](mcts.py) | PUCT 选择、扩展、视角转换与价值回传 |
| [replay_buffer.py](replay_buffer.py) | 回放窗口、样本保留与随机采样 |
| [alphazero.py](alphazero.py) | 串行自我对弈（`selfplay`）、策略与价值损失（`train_step`）与训练循环（初读可直接跳到这两个方法） |
| [utils.py](utils.py) | 根节点 Dirichlet 噪声、棋盘对称增强、设备选择与棋盘显示 |
| [extras/](extras/) | 并行自我对弈、采样调度、日志、绘图、存档与对弈界面 |
| [tests/](tests/) | 游戏规则、搜索、训练与存档恢复测试 |

两个游戏均为交替行动的双人零和棋盘游戏。五子棋默认使用 9×9 棋盘，连续五子及以上获胜，不含禁手。

## 配置与训练产物

训练配置位于 [train_tictactoe.py](train_tictactoe.py) 和 [train_gomoku.py](train_gomoku.py) 的 `train_args` 中；对弈入口支持 `-n/--num-simulations` 覆盖搜索次数（`0` 表示纯网络），并自动切为 `eval` 模式以关闭 Dirichlet 噪声。

训练产物按游戏写入 `data/tictactoe/` 和 `data/gomoku/`（不纳入 Git）：

- **持续训练与续训**：默认持续训练（设置 `num_iterations` 可指定总轮数）。`Ctrl+C` 或正常结束都会保存完整状态到 `checkpoints/checkpoint.pth`，下次启动自动接着续训；开启独立实验时修改 `data_dir` 即可。
- **权重快照与可视化**：每 `save_interval` 轮另存一份权重到 `models/model_<iter>.pth`；每轮结束后更新训练面板图 `training.png`，并导出 `losses.csv` 与 `games.csv`。
- **命令行对弈**：自动加载 `checkpoints/` 或 `models/` 中最新的可读权重（无权重时使用随机网络），AI 落子时同步打印 MCTS 访问分布与根节点价值估计；落子输入为从 `0` 开始的 `行 列` 坐标。
- **快速冒烟测试**：默认配置面向持续训练（回放缓冲区默认攒够 `min_rows = 30000` 条样本才开始训练）。如果只想在几秒内把整个流程跑通，可以在 `train_args` 中临时加上：

```python
train_args.update({
    "num_iterations": 3,
    "bootstrap_games": 20,
    "min_rows": 64,
    "batch_size": 32,
    "train_steps": 10,
})
```

## 使用说明

- 训练默认开启并行自我对弈（跨对局合并网络推理）。跟着教程读串行逻辑时，使用 `--no-parallel` 运行。
- 自我对弈在前 `half_life` 步（默认等于棋盘边长）按访问次数分布采样，之后贪心选择访问次数最多的动作；人机对弈关闭根节点噪声并贪心落子。
- 动态回放窗口与自适应采样调度用于稳定长程训练，不属于最简 AlphaZero 必需部分，阅读核心算法时可先忽略。

原始算法参考：[AlphaZero 论文](https://arxiv.org/abs/1712.01815)。
