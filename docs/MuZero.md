# MuZero（适用于棋类）

**MuZero** 和 AlphaZero 一样，通过**自对弈 + MCTS + 神经网络训练**学习下棋。理解它时，可以先从 AlphaZero 中替换掉一行代码：

```python
# AlphaZero：按照真实规则，算出走完这一步后的棋盘
next_state = game.get_next_state(state, action, to_play)

# MuZero：用神经网络，算出走完这一步后的内部特征
next_hidden_state = model.dynamics(hidden_state, action)
```

AlphaZero 搜索树里的节点保存**真实棋盘**，MuZero 搜索树里的节点保存**隐状态（hidden state）**。这个隐状态就是一个特征张量，后面所有模拟都在这些特征上继续计算。

本文讨论双人轮流落子、零和、没有中间得分的棋类：`to_play = 1` 表示先手（黑方），`-1` 表示后手（白方），value 始终从**当前节点轮到走棋的一方**来看，赢为 `+1`，输为 `-1`，和棋为 `0`。

因为棋类没有中间得分，这里省略 reward 分支，把最终胜负交给 value 学习（通用 MuZero 的 reward 分支在后文单独说明）。这样可以先看清楚核心机制：**即使没有 reward loss，dynamics 也能训练。** 使用与运行方式见 [MuZero README](../MuZero/README.md)。

## MuZero 的三个神经网络模块

### 先看 hidden state 的形状

在原论文的棋类实现中，hidden state 保留了棋盘的长宽（例如围棋是 `[256, 19, 19]`），当然这只是网络架构选择，MuZero 算法本身并不要求隐状态一定与棋盘同尺寸。

为了把维度写具体，下面统一用[五子棋训练入口](../MuZero/train_gomoku.py)的配置（**9×9 棋盘、32 个隐状态通道**）演示，张量按 PyTorch 的 `[B, C, H, W]` 顺序书写：

| 符号 | 含义 | 本文示例 |
| --- | --- | --- |
| `B` | batch 大小 | 搜索时为 `1` |
| `H, W` | 棋盘长宽 | `9, 9` |
| `C_in` | 输入棋局编码的通道数 | `3` |
| `C` | hidden state 的通道数 | `32` |
| `A` | 固定动作空间的大小 | `81` |

### 三个模块怎样连接

真实棋局先由 Representation $h$ 编码成隐状态；Dynamics $g$ 接收隐状态和动作，生成下一隐状态；Prediction $f$ 在每个隐状态上预测策略和价值。

```mermaid
flowchart LR
    O["棋局编码 oₜ<br/>[B,3,9,9]"] --> H["Representation · h"]
    H --> S0["隐状态 s⁰<br/>[B,32,9,9]"]
    S0 --> F0["Prediction · f"]
    F0 --> P0["策略 logits [B,81]<br/>价值 [B]"]
    S0 --> G["Dynamics · g"]
    A["动作 aₜ [B]<br/>编码为 [B,1,9,9]"] --> G
    G --> S1["隐状态 s¹<br/>[B,32,9,9]"]
    S1 --> F1["Prediction · f"]
    F1 --> P1["策略 logits [B,81]<br/>价值 [B]"]

    classDef representation fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef dynamics fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef prediction fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    class H representation
    class G dynamics
    class F0,F1 prediction
```

图中两个 $f$ **共享同一套参数**。继续往后模拟时，把 $s^1$ 和下一个动作交给同一个 $g$，无需重新调用 $h$。

可以把 `[32, 9, 9]` 理解成 **32 张叠在一起的 9×9 特征图**，它们是网络自己学出的浮点数表示，不是预先规定的棋子层——经过多层卷积后，每个空间位置都能携带周围乃至全盘信息，不能把某个数值直接当成"这个格子放了什么棋子"。实现中 $h$ 和 $g$ 输出的隐状态都会归一化到 `[0, 1]` 以稳定数值（详见[本仓库实现细节](#本仓库实现细节)）。

### 1、Representation：真实棋局 → 隐状态

Representation 记作 $h$，负责把当前真实棋局转换成初始隐状态：

$$
s^0 = h(o_t)
$$

上标 $0$ 表示"从这个真实棋局出发，还没有在模型里模拟任何一步"。示例中真实棋盘编码为 3 个通道：

```python
observation[:, 0] = 当前玩家的棋子位置    # 有棋子为 1，否则为 0
observation[:, 1] = 对手的棋子位置        # 有棋子为 1，否则为 0
observation[:, 2] = 当前玩家身份          # 先手时整层为 1，后手时整层为 0

# observation.shape == [B, 3, 9, 9]
hidden_state = model.representation(observation)
# hidden_state.shape == [B, 32, 9, 9]
```

这里的"表示"不一定非要把张量变小，它的职责是**把原始棋盘编码转换成适合后续推演与评估的特征**。

### 2、Dynamics：隐状态 + 动作 → 下一隐状态

Dynamics 记作 $g$，负责在隐状态空间里"走一步"：

$$
s^{k+1} = g(s^k, a_{t+k})
$$

动作先被编码成一张和棋盘同尺寸的 one-hot 特征图（落子位置为 `1`，其余为 `0`），再和隐状态沿通道维拼接后送入卷积网络：

```python
action_plane = zeros(B, 1, 9, 9)
action_plane[:, 0, 4, 7] = 1        # 假设在第 4 行第 7 列落子

# 沿通道维拼接：[B, 32, 9, 9] + [B, 1, 9, 9] → [B, 33, 9, 9]
x = cat([hidden_state, action_plane], dim=1)
next_hidden_state = dynamics_body(x)  # [B, 32, 9, 9]
```

```mermaid
flowchart LR
    S["隐状态 sᵏ<br/>[B,32,9,9]"] --> C["沿通道拼接<br/>[B,33,9,9]"]
    A["动作平面<br/>[B,1,9,9]"] --> C
    C --> G["Dynamics 网络"]
    G --> N["下一隐状态 sᵏ⁺¹<br/>[B,32,9,9]"]
```

因为输入和输出的隐状态形状完全一致，可以连续调用**同一个 dynamics 网络**往前推演任意多步：

```python
s0 = model.representation(observation_t)
s1 = model.dynamics(s0, action_t)
s2 = model.dynamics(s1, action_t_plus_1)
s3 = model.dynamics(s2, action_t_plus_2)
```

`s1`、`s2`、`s3` 形状都是 `[B, 32, 9, 9]`，分别表示模拟 1、2、3 步后的内部状态，**全程没有还原成棋盘，也没有重新调用 representation**。

### 3、Prediction：隐状态 → 策略和价值

Prediction 记作 $f$，作用和 AlphaZero 的策略价值头一样，只是输入换成了 hidden state：

$$
p^k, v^k = f(s^k)
$$

```python
policy_logits, value = model.prediction(hidden_state)

# hidden_state.shape  == [B, 32, 9, 9]
# policy_logits.shape == [B, 81]
# value.shape         == [B]
```

```mermaid
flowchart TB
    S["隐状态<br/>[B,32,9,9]"] --> P["PolicyHead"]
    S --> V["ValueHead"]
    P --> L["策略 logits<br/>[B,81]"]
    V --> T["价值<br/>[B]"]
```

- **Policy**：输出全部 81 个动作的 logits（网络本身不在 hidden state 上做合法动作过滤）。
- **Value**：输出一个标量，表示当前行棋方的预期胜负，范围为 `[-1, 1]`。

三个模块的输入输出汇总：

| 模块 | 输入 | 输出 |
| --- | --- | --- |
| Representation $h$ | 棋局编码 `[B, 3, 9, 9]` | 隐状态 `[B, 32, 9, 9]` |
| Dynamics $g$ | 隐状态与动作编码拼接 `[B, 33, 9, 9]` | 下一隐状态 `[B, 32, 9, 9]` |
| Prediction $f$ | 隐状态 `[B, 32, 9, 9]` | 策略 logits `[B, 81]`、价值 `[B]` |

## MuZero 搜索算法流程

和 AlphaZero 一样，走一步棋之前做多次 MCTS 模拟，每次包含**选择、扩展、反向传播**，区别在于根节点和后续节点的隐状态来源不同：

```python
# 根节点：手里有真实棋局，调用 h
root.hidden_state = representation(observation)

# 后续节点：模拟走一步动作，调用 g
child.hidden_state = dynamics(parent.hidden_state, action)

# 两种节点都用 f 预测策略和价值
policy_logits, value = prediction(node.hidden_state)
```

下面用突出主流程的伪代码展示搜索三步（`representation()`、`dynamics()`、`prediction()` 是 MCTS 中带张量与 batch 维度处理的推理封装）。

### 1、选择

从根节点出发，不断选择 PUCT 最大的子节点，直到到达未展开的叶节点：

```python
while node.children:
    node = select(node)


def select(node):
    return max(node.children, key=get_puct)


def get_puct(node, pb_c_base=19652, pb_c_init=1.25):
    # node.value_sum / node.visits 是子节点视角；对父节点要取反
    q = -node.value_sum / node.visits if node.visits > 0 else 0
    # 将 [-1, 1] 缩放到 [0, 1]，与论文棋类配置一致；未访问节点价值项为 0
    value_score = (q + 1) / 2 if node.visits > 0 else 0
    pb_c = log((node.parent.visits + pb_c_base + 1) / pb_c_base) + pb_c_init
    u = pb_c * sqrt(node.parent.visits) * node.prior / (1 + node.visits)
    return value_score + u
```

到达未展开的叶节点时，手里没有真实棋盘，下一步由 `dynamics` 计算出它的隐状态。

### 2、扩展

对于树内节点，先用 `dynamics` 算出当前隐状态，再用 `prediction` 预测策略和价值，并**按完整动作空间创建子节点**（不调用真实棋规检查合法性，也不判断终局）：

```python
# 先得到当前节点的隐状态
node.hidden_state = dynamics(
    node.parent.hidden_state,
    node.action_taken
)

# 再预测策略与价值，按完整动作空间展开子节点
policy_logits, value = prediction(node.hidden_state)
expand(node, softmax(policy_logits))


def expand(node, policy):
    for action in range(game.board_size ** 2):
        child = Node(  # 真正走到这里时才调用 dynamics
            to_play=-node.to_play,
            prior=policy[action],
            parent=node,
            action_taken=action
        )
        node.children.append(child)
```

**为什么只在根节点屏蔽非法动作？**

- 树内节点只有抽象的 `hidden_state`，算法刻意不依赖真实游戏规则引擎去查合法着法或判定终局；内部 policy 会通过训练自然学会给合理动作分配高先验。
- **根节点是例外**：此时手里本来就有外部环境给的真实棋盘，用合法动作掩码屏蔽非法位置，保证最终实际执行的动作一定合法。

### 3、反向传播

这里的"反向传播"指 **MCTS 的价值回传**（更新树节点统计，不是神经网络的 `loss.backward()`）。在无中间奖励、折扣为 `1` 的棋类里，与 AlphaZero 完全一致，每向上一层就翻转一次视角：

```python
def backpropagate(node, value):
    while node is not None:
        node.value_sum += value
        node.visits += 1
        value = -value
        node = node.parent
```

### 完整搜索与最终策略

把根节点初始化单独写成 `expand_root()`（唯一查询真实棋盘合法动作的地方），串起完整 `search()`：

```python
def expand_root(root, real_state, add_dirichlet=False):
    policy_logits, value = prediction(root.hidden_state)

    legal_actions_mask = game.get_legal_action_mask(real_state, root.to_play)
    policy_logits = game.mask_illegal_actions(real_state, root.to_play, policy_logits)
    policy = softmax(policy_logits)

    if add_dirichlet:
        policy = add_dirichlet_noise(
            policy,
            total_concentration=0.03 * game.board_size ** 2,
            legal_actions_mask=legal_actions_mask,
            noise_weight=0.25
        )

    for action in np.flatnonzero(legal_actions_mask):
        child = Node(
            to_play=-root.to_play,
            prior=policy[action],
            parent=root,
            action_taken=int(action)
        )
        root.children.append(child)

    return value


@torch.inference_mode()
def search(state, to_play, num_simulations):
    observation = game.encode_state(state, to_play)

    root = Node(to_play)
    root.hidden_state = representation(observation)

    value = expand_root(
        root,
        real_state=state,
        add_dirichlet=(args.get("mode", "train") == "train")
    )
    backpropagate(root, value)  # 让 root.visits = 1，使首次选择能按先验区分动作

    for _ in range(num_simulations):
        node = root

        # 1. 选择
        while node.children:
            node = select(node)

        # 2. 扩展：只算 hidden state，不查真实规则
        node.hidden_state = dynamics(
            node.parent.hidden_state,
            node.action_taken
        )
        policy_logits, value = prediction(node.hidden_state)
        expand(node, softmax(policy_logits))

        # 3. 价值回传
        backpropagate(node, value)

    mcts_policy = np.zeros(game.board_size ** 2)
    for child in root.children:
        mcts_policy[child.action_taken] = child.visits
    mcts_policy /= sum(mcts_policy)

    return mcts_policy, root.q_value()
```

评估对弈时，直接取访问次数最多的动作 `action = int(np.argmax(mcts_policy))`。

## 自对弈数据：训练目标从哪里来？

自对弈和 AlphaZero 非常相似：每一步运行 `search()` 得到访问分布，开局前 `half_life` 步按分布采样、之后贪心落子，并用**真实棋规**推进棋盘；区别是这里还需要把实际走过的 `action` 也一起存入整局轨迹 `memory`（供训练时喂给 `dynamics` 展开）：

```python
mcts_policy, _ = search(state, to_play, num_simulations)
if len(memory) + 1 < half_life:
    action = int(np.random.choice(len(mcts_policy), p=mcts_policy))
else:
    action = int(np.argmax(mcts_policy))

memory.append({
    "observation": game.encode_state(state, to_play),
    "player": to_play,
    "action": action,
    "mcts_policy": mcts_policy
})

state = game.get_next_state(state, action, to_play)
to_play = -to_play
```

整局结束后，把最终胜负 `winner` 换算成每一步行棋方的相对价值目标 `winner * step["player"]`，把整局轨迹存进 `replay_buffer`：

```python
winner = game.get_winner(state, to_play)     # 先手胜 +1，后手胜 -1，和棋 0
for step in memory:
    step["value_target"] = winner * step["player"]

replay_buffer.add_game(memory)
```

每个真实时刻 $j$ 因此都有两个固定监督目标：该时刻 MCTS 算出的访问分布 $\pi_j$，以及该时刻视角下的最终胜负 $z_j$。实际执行的 `action` 是给 dynamics 推演用的输入，**不是**拿来替代完整分布 $\pi_j$ 的分类标签。

## Dynamics 到底怎么训练？

### 1、先把网络沿真实动作展开

假设一局棋里有下面这段真实经历，且黑方最终获胜：

```text
真实棋局：   o_t  ── a_t ──>  o_{t+1}  ── a_{t+1} ──>  o_{t+2}
轮到谁下：   黑方              白方                     黑方
策略目标：   π_t               π_{t+1}                  π_{t+2}
价值目标：   +1                -1                       +1
```

训练时只把起点观测 `o_t` 交给 $h$，然后把实际走过的动作依次交给 $g$ 展开 $K$ 步，每一步都用 $f$ 预测并与真实轨迹上对应时刻的目标比对：

```python
s0 = model.representation(observation_t)
p0, v0 = model.prediction(s0)

s1 = model.dynamics(s0, action_t)
p1, v1 = model.prediction(s1)

s2 = model.dynamics(s1, action_t_plus_1)
p2, v2 = model.prediction(s2)
```

```mermaid
flowchart LR
    O["起点观测 oₜ"] --> H["h"] --> S0["s⁰"]
    S0 --> G1["g"] --> S1["s¹"]
    S1 --> G2["g"] --> S2["s²"]
    A0["实际动作 aₜ"] --> G1
    A1["实际动作 aₜ₊₁"] --> G2
    S0 --> F0["f"] --> P0["p⁰, v⁰"]
    S1 --> F1["f"] --> P1["p¹, v¹"]
    S2 --> F2["f"] --> P2["p², v²"]
    P0 -. 对照目标 .-> T0["πₜ, +1"]
    P1 -. 对照目标 .-> T1["πₜ₊₁, −1"]
    P2 -. 对照目标 .-> T2["πₜ₊₂, +1"]

    classDef representation fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef dynamics fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef prediction fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    class H representation
    class G1,G2 dynamics
    class F0,F1,F2 prediction
```

注意：`p1` 对照的是**下一真实棋局 $o_{t+1}$ 单独跑 MCTS 得到的 $\pi_{t+1}$**，而不是起点搜索树里的某个内部节点。而且必须让 $s^1$ 由 $g(s^0, a_t)$ 算出（不能偷懒写成 $h(o_{t+1})$），否则损失会绕过 $g$。

### 2、hidden state 没有直接标签，后续预测有标签

最常见的问题是：**数据里只有棋盘，哪来的"正确 hidden state"让 dynamics 拟合？**

答案是：MuZero **不给 hidden state 本身设直接标签**，只要求从 `s1`、`s2` 读出来的策略和价值预测准确：

```python
# 用来训练的是后续的预测误差
loss1 = policy_loss(p1, target_policy_t_plus_1) + value_loss(v1, target_value_t_plus_1)

# 基础 MuZero 不需要这样的对齐损失：
# mse(s1, model.representation(observation_t_plus_1))
```

因此 `g(h(o_t), a_t)` 和 `h(o_{t+1})` 形状相同，但数值不必逐元素相等；隐状态也不需要能还原出真实棋盘，只要能支撑后续"怎么走、能不能赢"的预测就够了。

### 3、policy / value 的损失经由 prediction 传回 dynamics

看 `loss1` 的计算链：

```text
正向计算：o_t → h → s0 → g(·, a_t) → s1 → f → p1, v1 → loss1

梯度回传：loss1 → f 的参数
               → s1 → g 的参数
                    → s0 → h 的参数
```

虽然损失写在 `p1`、`v1` 上，但它们由 `s1` 算出，`s1` 又由 `g` 算出。执行 `loss.backward()` 时，梯度沿整条链回传，**同时更新 `f`、`g`、`h` 三个模块的参数**。继续往后看第二步：

```text
loss2 → f → s2 → 第 2 次调用 g → s1 → 第 1 次调用 g → s0 → h
```

第二步的误差也会反向推动第一步的 `g`，逼着 `s1` 既能给当前 `f` 看懂，又保留了足够信息让下一轮 `g` 接着推演。这就是沿时间展开的反向传播（BPTT）：

| 损失来自哪里 | 会更新哪些模块 |
| --- | --- |
| 第 0 步的 policy / value | $f$、$h$（尚未经过 $g$） |
| 第 1 步的 policy / value | $f$、$g$、$h$ |
| 第 2 步及之后的 policy / value | $f$、前面各次调用的 $g$、$h$ |

### 4、完整的训练更新

策略损失用交叉熵，价值损失用均方误差：

$$
L_{\text{policy}}^{k} = -\sum_a \pi_{t+k}(a)\log p^k(a), \qquad
L_{\text{value}}^{k} = (v^k - z_{t+k})^2
$$

从一个起点展开 $K$ 个动作，共产生 $K + 1$ 组预测（权重衰减交给带动量的 SGD 处理）：

$$
L = \sum_{k=0}^{K}\left(L_{\text{policy}}^{k} + L_{\text{value}}^{k}\right)
$$

PyTorch 风格的一次训练更新如下（见 [MuZero/muzero.py](../MuZero/muzero.py)）：

```python
from net import scale_gradient  # 前向保持数值，反向把梯度乘以指定系数

optimizer.zero_grad()  # 包含 h、g、f 三个模块的参数

# sample.observation:    [B, C_in, H, W]，只有起点的真实棋局
# sample.actions:        [B, K]，实际动作（越过终局后随机补齐）
# sample.policy_targets: [B, K+1, A]，各步 MCTS 分布（终局后为均匀分布）
# sample.value_targets:  [B, K+1]，各步视角下的最终胜负

hidden_state = model.representation(sample.observation)
loss = 0.0

for k in range(K + 1):
    policy_logits, value = model.prediction(hidden_state)

    policy_loss = -(
        sample.policy_targets[:, k] * log_softmax(policy_logits, dim=-1)
    ).sum(dim=-1).mean()
    value_loss = (value - sample.value_targets[:, k]).square().mean()

    gradient_scale = 1.0 if k == 0 else 1.0 / K
    loss += scale_gradient(policy_loss + value_loss, gradient_scale)

    if k < K:
        if k > 0:
            hidden_state = scale_gradient(hidden_state, 0.5)
        hidden_state = model.dynamics(hidden_state, sample.actions[:, k])

loss.backward()
optimizer.step()
```

理解梯度路径时抓住三条底线：

- **不要在展开循环里把 `hidden_state` 截断（直接 `detach()`）**，否则后续损失传不回 `g` 和 `h`；
- **`h`、`g`、`f` 三个模块必须一起交给优化器联合训练**；
- **不需要对 MCTS 本身求导**——MCTS 离线产出监督目标，训练时只对可微分的 `h → g → f` 展开链求导。

### 5、展开到终局怎么办？

如果起点靠近终局，往后展开 $K$ 步会跨过棋局结束时刻。MuZero 的做法是把终局之后视为**吸收状态**：棋局结果不再改变，模型继续展开时只需保持一致的胜负预测。

在本仓库中（见 [MuZero/replay_buffer.py](../MuZero/replay_buffer.py)）：

- 终局前的步使用真实动作、真实 MCTS 策略和最终胜负；
- 越过终局后的补齐步：动作在整个动作空间均匀随机采样，策略目标取均匀分布（因此吸收态预测完美时 policy loss 也不会降到 0，下限为 $\log A$），价值目标仍沿用最终胜负并按每步交替视角翻转（`+1, -1, +1, ...`）。

## 通用 MuZero 中的 reward 分支

如果环境存在中间得分（如 Atari 游戏），dynamics 除了输出下一隐状态，还要多预测一个即时奖励 $r^{k+1}$：

$$
r^{k+1}, s^{k+1} = g(s^k, a_{t+k})
$$

训练时自对弈额外记录每步环境返回的真实奖励 $u_{t+1}$，总损失从 $k = 1$ 开始多加一项奖励损失（起点还没执行动作，没有第 0 步奖励）：

$$
L = \sum_{k=0}^{K}\left(L_{\text{policy}}^{k} + L_{\text{value}}^{k}\right)
    + \sum_{k=1}^{K}L_{\text{reward}}^{k}
$$

搜索回传也要加上即时奖励与折扣因子 $\gamma$（双人零和交替行动下，`parent_value = child.reward - discount * child_value`）。即使有了 reward loss，**后续 policy / value loss 经隐状态回传给 dynamics 的训练路径依然不可或缺**——光靠拟合即时奖励不足以让隐状态记住长远决策所需的信息。

## 本仓库实现细节

下面集中列出本仓库代码与 [MuZero 原论文](https://arxiv.org/html/1911.08265v2) / [官方伪代码](https://arxiv.org/src/1911.08265v2/anc/pseudocode.py) 对齐的具体工程约定，阅读源码时可按需对照：

- **隐状态归一化（[net.py](../MuZero/net.py)）**：`h` 和每次 `g` 输出后，都会按样本在整个 `C × H × W` 上做 min-max 归一化到 `[0, 1]`（常量张量映射为全零避免除零），使隐状态与 `[0, 1]` 的动作平面尺度一致，该操作保留梯度。
- **Dynamics 不输入 `to_play` 平面（[net.py](../MuZero/net.py)）**：`g` 只接收隐状态和动作平面；玩家身份在根观测里由 `h` 编入隐状态，`g` 自行学会随步更新，搜索节点则保留 `to_play` 元数据用于交替视角回传。
- **PUCT 缩放（[mcts.py](../MuZero/mcts.py)）**：采用官方公式 `pb_c_init = 1.25`、`pb_c_base = 19652`；选择时将已访问子节点的父视角 Q 按 `(Q + 1) / 2` 映射到 `[0, 1]`，未访问动作价值项取 `0`（不映射到 `0.5`）。网络输出、回传与节点统计本身仍维持 `[-1, 1]`。
- **梯度缩放与日志数值（[muzero.py](../MuZero/muzero.py)）**：根预测梯度权重为 `1`，后续 $K$ 步预测各为 `1 / K`；循环隐状态在完成当前预测后传给下一次 `g` 的梯度乘 `0.5`（$s^0$ 进入首次 `g` 不缩放）。`scale_gradient` 用 `tensor * scale + tensor.detach() * (1 - scale)` 实现，保持前向值不变、只缩放反向梯度，因此日志记录的 loss 是 $K + 1$ 步损失之和的 batch 均值。
- **吸收态与对称增强（[replay_buffer.py](../MuZero/replay_buffer.py)、[utils.py](../MuZero/utils.py)）**：吸收态动作从全棋盘均匀随机采样（含已占位置），对称增强时会连同 `observation`、`actions` 和每步 `policy_targets` 同步旋转/翻转重映射。

## AlphaZero 和 MuZero 的区别

| 问题 | AlphaZero | 棋类 MuZero |
| --- | --- | --- |
| 搜索节点保存什么？ | 真实棋盘 | hidden state 特征张量 |
| 怎样得到下一节点？ | 规则引擎计算下一棋盘 | dynamics 计算下一隐状态 |
| 网络怎样评估节点？ | 从真实棋局预测 policy / value | 从隐状态预测 policy / value |
| policy 跟谁学？ | MCTS 访问次数分布 | 各真实时刻的 MCTS 分布 |
| value 跟谁学？ | 最终胜负 | 各展开步视角下的最终胜负 |
| dynamics 跟谁学？ | 无此模块 | 后续预测误差沿展开链回传（BPTT） |

把整条链路连起来看：

```text
真实自对弈提供：起点棋局 + 实际动作序列 + 各时刻 MCTS 策略 + 最终胜负
                                  │
                                  ▼
                h 编码起点，g 沿动作连续展开，f 在每步预测
                                  │
                                  ▼
                     各步预测与真实轨迹中的目标比较
                                  │
                                  ▼
                    梯度沿整条计算链更新 h、g、f
```

**Representation 学会怎样表示棋局，Dynamics 学会怎样随动作更新特征，Prediction 学会从特征判断怎么走、能不能赢——三者通过同一条预测链联合训练。**
