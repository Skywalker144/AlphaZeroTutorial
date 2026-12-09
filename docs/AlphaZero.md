# AlphaZero

**AlphaZero**是 DeepMind 开发的人工智能棋类算法，它能在**不需要人类数据**（例如棋谱）的情况下**从零开始**，通过**自对弈**学习在**任意双人零和棋类游戏**中达到**超越人类**的表现。

使用与运行方式见 [AlphaZero README](../AlphaZero/README.md)。

## AlphaZero 搜索算法流程

AlphaZero 在走一步棋之前会进行大量模拟。首先将当前棋局作为根节点，每次模拟都会执行 **选择**、**扩展**、**反向传播** 三个步骤：

```python
# 将当前棋局作为根节点。to_play 代表轮到谁走子：1 代表先手，-1 代表后手
root = Node(
    state,
    to_play
)
for _ in range(num_simulations):
    # 1. 选择
    # 2. 扩展
    # 3. 反向传播
```

接下来具体介绍每个步骤的内容。

---

### 1、选择

从根节点开始，不断选择 **PUCT** 值最大的子节点，直到到达一个**未被扩展的**叶节点：

```python
# ------- 1、选择 ---------
while node.is_expanded():
    node = select(node)
# -------------------------

def select(node):  # 按照 PUCT 公式选择 PUCT 值最大的子节点
    max_puct = -inf
    best_child = None
    for child in node.children:
        if get_puct(child) > max_puct:
            max_puct = get_puct(child)
            best_child = child
    return best_child

def get_puct(node, c_puct=1.5):
    q = -node.v / node.n if node.n > 0 else 0
    # 对于父节点来说，当前节点的收益需要取反；因为子节点的胜利即是父节点的失败
    u = c_puct * node.prior * sqrt(node.parent.n) / (1 + node.n)
    return q + u
```

**PUCT**（Predictor + Upper Confidence Bounds applied to Trees）公式如下：

$$
PUCT(i) = Q_i + C_{puct} \cdot Prior_i \cdot \frac{\sqrt{N}}{1 + n_i}, \qquad
Q_i = \begin{cases} -\dfrac{v_i}{n_i} & n_i > 0 \\ 0 & n_i = 0 \end{cases}
$$

- $v_i$：子节点 $i$ 的累计价值（以子节点自身 `to_play` 为视角；胜利 $+1$、失败 $-1$，或累加神经网络给出的 value），因此站在父节点视角计算 $Q_i$ 时要取负号
- $n_i$：子节点 $i$ 的访问次数
- $Prior_i$：神经网络给出的先验概率 $Prior_i = NN_{\text{policy}}[action_i]$
- $C_{puct}$：探索系数
- $N$：父节点的访问次数

> PUCT 最核心的改进在于引入了**先验知识（Prior Probability）**，即神经网络输出的策略中对应动作的概率值。即使某个节点还没被访问过，算法也会根据"直觉"给予它不同的初始关注度。
>
> **PUCT 的动态平衡过程：**
>
> 1. **初期（高权重先验）：** 在搜索初始阶段，由于每个节点的访问次数 $n_i$ 都很小，**先验概率 $Prior$ 占据主导地位**。算法会优先搜索神经网络认为"最有希望"的路径，而不是盲目地在所有子节点中平摊搜索次数。这极大提高了搜索效率。
> 2. **中期：** 如果神经网络看好的路径在实际模拟中表现不佳（$Q_i$ 下降），或者原本不被看好的路径通过少量尝试展现了极高的潜力，**探索项**和**利用项**的合力会引导算法转向。
> 3. **后期：** 随着访问次数 $n_i$ 变得非常大，先验概率 $Prior$ 的影响会逐渐减弱。如果搜索次数趋于无穷大，算法最终会摆脱神经网络的偏见，收敛到**实际的最优解**。

### 2、扩展

如果当前节点为终局节点，直接获取真实胜负并转换到当前节点的相对视角；否则使用神经网络展开当前节点的所有合法子节点，并获得神经网络对该局面的价值估计：

```python
# ------- 2、扩展 ---------
if game.is_terminal(node.state):
    value = game.get_winner(node.state) * node.to_play  # 转换成当前节点玩家的视角
else:
    value = expand(node)
# -------------------------

def expand(node, add_dirichlet=False):
    encoded_state = game.encode_state(node.state, node.to_play)  # 将棋局编码
    nn_logits, nn_value = NN(encoded_state)  # 神经网络输出策略 logits 和相对价值

    nn_logits = game.mask_illegal_actions(node.state, node.to_play, nn_logits)  # 非法位置置为 -inf
    nn_policy = softmax(nn_logits)

    if add_dirichlet:
        nn_policy = add_dirichlet_noise(nn_policy)  # 训练时在根节点混入噪声鼓励探索

    for action in game.get_legal_actions(node.state, node.to_play):
        child = Node(
            state=game.get_next_state(node.state, action, node.to_play),
            to_play=-node.to_play,
            prior=nn_policy[action],
            parent=node,
            action_taken=action
        )
        node.children.append(child)
    return nn_value
```

### 3、反向传播

将价值沿路径从当前叶节点一路传回根节点，每向上一层就翻转一次正负号：

```python
# ----- 3、反向传播 -------
backpropagate(node, value)
# -------------------------

def backpropagate(node, value):
    while node is not None:
        node.v += value
        node.n += 1
        value *= -1  # 转换视角：当前节点和父节点的 to_play 相反，相对价值也相反
        node = node.parent
```

### 完整搜索与最终策略

把上面的步骤串起来，就得到完整的 `search` 函数。搜索结束后，根节点各子节点的**访问次数分布**即为强化后的策略 $\pi$；评估对弈时直接选取访问次数最高的动作：

```python
def search(state, to_play, num_simulations):
    root = Node(state, to_play)
    value = expand(root, add_dirichlet=(mode == "train"))
    backpropagate(root, value)  # 让 root.n = 1，避免第 1 次模拟时 sqrt(root.n) = 0

    for _ in range(num_simulations):
        node = root

        # 1、选择
        while node.is_expanded():
            node = select(node)

        # 2、扩展
        if game.is_terminal(node.state):
            value = game.get_winner(node.state) * node.to_play
        else:
            value = expand(node)

        # 3、反向传播
        backpropagate(node, value)

    # 根节点访问次数分布作为策略训练目标
    mcts_policy = np.zeros(action_size)
    for child in root.children:
        mcts_policy[child.action_taken] = child.n
    mcts_policy /= np.sum(mcts_policy)

    return mcts_policy, root.v / root.n
```

> 为什么要先对 `root` 调用一次 `backpropagate(root, value)`？如果不做这一步，第 1 次模拟进入 `select(root)` 时 `root.n == 0`，探索项里的 $\sqrt{N} = 0$，所有子节点的 PUCT 分数全是 0，算法会直接退化成无视先验选第一个子节点。

---

## 自对弈与训练样本

有了 MCTS 之后，AI 就可以自己跟自己下棋来制造训练数据。每一手做三件事：

1. 用当前网络 + MCTS 搜索，拿到访问次数分布 `mcts_policy`；
2. 记录当前局面、行棋方和 `mcts_policy`；
3. 实际落子：开局前 `half_life` 步（本仓库默认等于棋盘边长）按 `mcts_policy` 概率随机采样，保证对局多样性；之后直接选访问次数最多的动作。

等整盘棋下完、规则给出真实胜负 `winner`（先手胜 `+1`，后手胜 `-1`，和棋 `0`）后，再回头给每一步填上**当时行棋方视角**的价值标签 `winner * to_play`：

```python
def selfplay():
    memory = []
    state = game.get_initial_state()
    to_play = 1

    while not game.is_terminal(state, to_play):
        mcts_policy, _ = mcts.search(state, to_play, num_simulations)
        memory.append({
            "state": state,
            "to_play": to_play,
            "mcts_policy": mcts_policy,
        })

        # 开局按分布采样增加变化，中后期贪心落子
        if len(memory) < half_life:
            action = np.random.choice(len(mcts_policy), p=mcts_policy)
        else:
            action = int(np.argmax(mcts_policy))

        state = game.get_next_state(state, action, to_play)
        to_play = -to_play

    winner = game.get_winner(state, to_play)
    samples = [
        {
            "encoded_state": game.encode_state(s["state"], s["to_play"]),
            "policy_target": s["mcts_policy"],
            "value_target": float(winner) * s["to_play"],
        }
        for s in memory
    ]
    return samples
```

这样每一步都会产出一条三元组训练样本 `(encoded_state, policy_target, value_target)`。

> 关于棋盘编码 `encode_state`：本仓库将棋盘编码为 3 个特征平面——**己方棋子位置、对方棋子位置、当前是否先手**。这样神经网络永远站在"当前轮到走棋的一方"看棋盘，和上面 MCTS 里的视角约定完全统一。

---

## 神经网络训练与损失函数

自对弈产生的样本存入回放缓冲区（`ReplayBuffer`）。每次训练从中随机抽取一个 batch，先对棋盘和策略目标一起做**随机对称增强**（正方形棋盘共有 4 种旋转 × 2 种镜像 = 8 种等价盘面），再送入神经网络计算两个损失：

1. **策略损失（交叉熵）**：让网络输出的策略分布 $p = \text{softmax}(\text{logits})$ 尽量贴近 MCTS 搜索出的访问分布 $\pi$：

$$
L_{\text{policy}} = -\sum_a \pi_a \log p_a
$$

2. **价值损失（均方误差 MSE）**：让网络输出的局面估值 $v \in [-1, 1]$ 尽量贴近这盘棋的真实胜负 $z \in \{-1, 0, +1\}$：

$$
L_{\text{value}} = (v - z)^2
$$

3. **总损失**：两者直接相加（权重衰减 / L2 正则化交给带动量的 `SGD` 优化器处理）：

$$
L = L_{\text{policy}} + L_{\text{value}}
$$

对应的单步训练代码如下（见 [AlphaZero/alphazero.py](../AlphaZero/alphazero.py)）：

```python
def train_step():
    batch = replay_buffer.sample(batch_size)
    batch = random_augment_batch(batch, game.board_size)  # 随机旋转/翻转增强

    # states: [B, 3, H, W], policy_targets: [B, H*W], value_targets: [B]
    policy_logits, value = model(states)

    policy_loss = -torch.mean(
        torch.sum(policy_targets * F.log_softmax(policy_logits, dim=1), dim=1)
    )
    value_loss = F.mse_loss(value.squeeze(1), value_targets)
    total_loss = policy_loss + value_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
```

最外层的训练循环就是不断重复这个闭环：

```text
当前网络 + MCTS 自对弈 ──> 样本写入 ReplayBuffer ──> 抽 batch 更新网络 ──> 下一轮用更强网络自对弈
```

---

## AlphaZero 学习理论

- **原始策略（$p$）**：神经网络看一眼盘面给出的初始"直觉"
- **提升策略（$\pi$）**：通过 MCTS 往后推演多次得到的访问次数分布
- **结论**：经过搜索后的访问次数分布 $\pi$ 代表了一个**比原始 $p$ 更强大、更明智的决策**。让神经网络不断去拟合 $\pi$ 和真实终局胜负 $z$，本质上是把"搜索算出来的智慧"蒸馏回直觉里；直觉变强后，下一轮搜索又会站在更高起点上推演得更准，如此螺旋上升。
