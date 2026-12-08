# MuZero

用 Python、NumPy 和 PyTorch 实现棋类 MuZero：搜索树里的节点保存**学习的隐状态**，状态转移由**动力学网络（Dynamics）**计算，而不再调用真实棋规推演下一棋盘。支持井字棋和自由规则五子棋，提供串行与并行批量推理两种自我对弈后端。

三个网络的分工、隐状态 MCTS 流程与 K 步展开训练见 [MuZero 原理](../docs/MuZero.md)。

## 环境与运行

需要 Python 3.10 或更高版本。进入 `MuZero/` 目录后执行：

```bash
cd MuZero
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
| [net.py](net.py) | 三个网络模块：Representation `h`、Dynamics `g`、Prediction `f` |
| [mcts.py](mcts.py) | 隐状态 MCTS：根用 `h` + `f` 并按真实棋盘屏蔽非法动作，树内用 `g` + `f` 按完整动作空间展开 |
| [replay_buffer.py](replay_buffer.py) | 整局历史存储、窗口裁剪与 K 步展开样本构造 |
| [muzero.py](muzero.py) | 串行自我对弈（`selfplay`）、K 步展开损失（`train_step`）与训练循环 |
| [utils.py](utils.py) | Dirichlet 噪声、含动作重映射的棋盘对称增强、设备选择与棋盘显示 |
| [extras/](extras/) | 并行自我对弈（两段式批量推理）、采样调度、日志、绘图、存档与对弈界面 |
| [tests/](tests/) | 游戏规则、隐状态搜索、三网络训练、存档恢复与串/并行一致性测试 |

两个游戏均为交替行动的双人零和棋盘游戏。五子棋默认使用 9×9 棋盘，连续五子及以上获胜，不含禁手。

## 配置与训练产物

训练配置位于 [train_tictactoe.py](train_tictactoe.py) 和 [train_gomoku.py](train_gomoku.py) 的 `train_args` 中；对弈时自动切为 `eval` 模式并支持 `-n/--num-simulations` 覆盖搜索次数。MuZero 特有的核心参数是 `unroll_steps`（展开步数 $K$，默认 `5`）。

训练产物按游戏写入 `data/tictactoe/` 和 `data/gomoku/`，续训、快照、绘图与冒烟测试方式与 AlphaZero 路线一致，详见 [AlphaZero README](../AlphaZero/README.md#配置与训练产物)。

## 使用说明

- 训练默认开启并行自我对弈（`num_parallel_games` 默认 `32`），对照教程读串行流程时加 `--no-parallel`；串/并行一致性由 [tests/test_parallel.py](tests/test_parallel.py) 守护。
- 隐状态搜索只在根节点向真实环境查询合法动作；树内按完整动作空间展开、不判断终局，真实棋规仅用于推进实际对局和判定胜负。
- 面向无中间奖励的棋类省略了 reward 分支，由 value 直接学习最终胜负；PUCT 缩放、吸收态构造、隐状态归一化与梯度缩放等实现细节见 [MuZero 原理 · 本仓库实现细节](../docs/MuZero.md#本仓库实现细节)。

原始算法参考：[MuZero 论文](https://arxiv.org/abs/1911.08265)。
