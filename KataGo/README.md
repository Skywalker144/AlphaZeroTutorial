# KataGo

在 [AlphaZero](../AlphaZero/README.md) 路线的基础上，逐项加入 KataGo 的核心搜索与训练技巧。纯 Python、NumPy 与 PyTorch 实现，支持井字棋和自由规则五子棋，无需编译 C++，也不依赖原生 KataGo 引擎。

各技巧的原理、公式与实现细节见 [KataGo 技巧](../docs/KataGo.md)。

## 环境与运行

需要 Python 3.10 或更高版本。进入 `KataGo/` 目录后执行：

```bash
cd KataGo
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
| [net.py](net.py) | ResNet 主干、4 个 policy 平面（policy / opponent / soft policy / soft opponent）与胜/平/负三分类 value head |
| [mcts.py](mcts.py) | 串行搜索：PUCT + FPU 选择、扩展、WDL 回传、树复用、根温度与 shaped 噪声 |
| [replay_buffer.py](replay_buffer.py) | 回放窗口、样本保留与随机采样 |
| [katago.py](katago.py) | 串行自我对弈（`selfplay`）、PlayoutCapRandomization、辅助策略损失（`train_step`）与训练循环 |
| [utils.py](utils.py) | 访问次数调度、温度、Shaped Dirichlet 噪声、LCB、SoftResign、Surprise 权重、soft/opponent 策略目标、对称增强与棋盘显示 |
| [extras/](extras/) | 并行自我对弈（与串行版算法等价）、采样调度、日志、绘图、存档与对弈界面 |
| [tests/](tests/) | 游戏规则、搜索、训练、存档恢复与串/并行等价性测试 |

两个游戏均为交替行动的双人零和棋盘游戏。五子棋默认使用 9×9 棋盘，连续五子及以上获胜，不含禁手。

## 已实现的技巧

- [PlayoutCapRandomization](../docs/KataGo.md#playoutcaprandomization)
- [TreeReuse](../docs/KataGo.md#treereuse)
- [WDLValueHead](../docs/KataGo.md#wdlvaluehead)
- [FPU](../docs/KataGo.md#fpu)
- [LCB](../docs/KataGo.md#lcb)
- [RootTemperature / ChosenMoveTemperature](../docs/KataGo.md#roottemperature--chosenmovetemperature)
- [ShapedDirichletNoise](../docs/KataGo.md#shapeddirichletnoise)
- [SoftResign](../docs/KataGo.md#softresign)
- [Policy(Value)SurpriseWeighting](../docs/KataGo.md#policyvaluesurpriseweighting)
- [SoftPolicyTarget](../docs/KataGo.md#softpolicytarget)
- [OpponentPolicyHead](../docs/KataGo.md#opponentpolicyhead)

## 配置与训练产物

训练配置位于 [train_tictactoe.py](train_tictactoe.py) 和 [train_gomoku.py](train_gomoku.py) 的 `train_args` 中；对弈时自动切为 `eval` 模式（关闭根噪声与温度），支持 `-n/--num-simulations` 覆盖搜索次数。各项技巧的超参数都带默认值，写入 `train_args` 即可覆盖，具体参数名与默认值见 [KataGo 技巧](../docs/KataGo.md)。

训练产物按游戏写入 `data/tictactoe/` 和 `data/gomoku/`，续训、快照、绘图与冒烟测试方式与 AlphaZero 路线一致，详见 [AlphaZero README](../AlphaZero/README.md#配置与训练产物)。

## 使用说明

- 训练默认开启并行自我对弈，对照教程读串行流程时加 `--no-parallel`；串/并行一致性由 [tests/test_parallel.py](tests/test_parallel.py) 守护。
- 每局结束按重分配后的样本权重决定写入份数（`floor(weight)` 份再以小数部分概率多写一份）；cheap 搜索步初始 `weight = 0`，仅在策略意外度超过阈值时才会被写入。
- 本路线聚焦于上述 11 项通用的搜索与训练技巧，未包含围棋专用目标及少量进阶特性，详见 [未实现 / 后续](../docs/KataGo.md#未实现--后续)。
