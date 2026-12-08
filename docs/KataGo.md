# KataGo 技巧

本路线在 [AlphaZero](AlphaZero.md) 的完整流程之上，逐项加入 [KataGo](https://github.com/lightvector/KataGo) 的 11 项核心搜索与训练技巧。每条技巧按「解决什么问题 → 做法 → 本仓库实现」展开，方便对照代码逐个读懂。

本仓库是纯 Python 教学实现：不包含围棋专用的目数、归属等目标；并行自我对弈与批量推理仅用于加速训练，教学以串行实现为准（串/并行等价性由单元测试守护）。使用与运行方式见 [KataGo README](../KataGo/README.md)。

## 目录

- [与 AlphaZero 的差异总览](#与-alphazero-的差异总览)
- [PlayoutCapRandomization](#playoutcaprandomization)
- [TreeReuse](#treereuse)
- [WDLValueHead](#wdlvaluehead)
- [FPU](#fpu)
- [LCB](#lcb)
- [RootTemperature / ChosenMoveTemperature](#roottemperature--chosenmovetemperature)
- [ShapedDirichletNoise](#shapeddirichletnoise)
- [SoftResign](#softresign)
- [Policy(Value)SurpriseWeighting](#policyvaluesurpriseweighting)
- [SoftPolicyTarget](#softpolicytarget)
- [OpponentPolicyHead](#opponentpolicyhead)
- [未实现 / 后续](#未实现--后续)

## 与 AlphaZero 的差异总览

| 技巧 | 一句话总结 | 与原版 KataGo 的差异 |
| --- | --- | --- |
| PlayoutCapRandomization | 按概率混用 cheap / full search，化解 policy 需要深搜索与 value 需要更多独立对局的矛盾 | 一致 |
| TreeReuse | 落子后保留被选分支的子树，供下一步复用 | 一致 |
| WDLValueHead | value 输出胜/平/负三分类，交叉熵训练，搜索用 `P(胜) − P(负)` | 一致 |
| FPU | 未访问子节点价值 = 父节点混合价值 − 缩减量 | 未实现 `fpuLossProp` |
| LCB | 用「均值 − k·标准误」修正根节点策略目标，避免选中虚高着法 | 未实现 forced-playout pruning |
| RootTemperature / ChosenMoveTemperature | 根策略温度 + 落子温度，随对局进度指数衰减 | 一致 |
| ShapedDirichletNoise | 噪声浓度一半均匀、一半偏向高先验着法 | 先验封顶按棋盘面积缩放 |
| SoftResign | 局势一边倒时降低 full search 访问数与样本权重，仍下到真实终局 | 最低访问数默认取 cheap 访问数 |
| Policy(Value)SurpriseWeighting | 按策略/价值意外度重分配每局样本权重，按权重决定写入份数 | value surprise 使用平滑前瞻版 |
| SoftPolicyTarget | 增加辅助 head 拟合 $p^{1/T}$ 软化策略目标，迫使网络区分低概率着法 | soft 目标不带 epsilon 底 |
| OpponentPolicyHead | 增加 opponent / soft-opponent 两个 head，预测对手下一步的策略分布 | 一致 |

---

## PlayoutCapRandomization

### 解决什么问题

AlphaZero 每一步都用相同的次数做全量搜索，并把每一步都存为训练样本。但两个训练目标对搜索预算的需求其实是**矛盾**的：

- **policy target** 是 MCTS 的访问分布，需要**足够深的搜索**才准确；
- **value target** 是整局棋的最终胜负，与这一步搜得多深无关，真正需要的是**更多、相互独立的完整对局**。

在固定算力下，把每一步都搜得很深，能下完的对局数就会很少，value 网络拿到的独立终局样本偏少。

### 做法

Playout Cap Randomization（PCR）把每一步随机分成两种预算：

- 以一定概率（如 25%）做 **full search**：施加根温度与噪声，深搜并正常产出 policy target；
- 其余步（如 75%）做访问数很少的 **cheap search**：不加根噪声与根温度，**只用来把棋走下去，默认不产出训练样本**（权重记为 `0`）。

于是同样的算力可以下完**多得多的完整对局**（同时保证每局仍走到真实终局），而用于训练 policy 的每一步依然保持深搜索的高质量。

### 本仓库实现

- 参数 `cheap_search_prob` 默认 `0.75`（即 25% 概率做 full search）。
- [utils.py](../KataGo/utils.py) 中的 `search_visit_counts` 计算两种预算：

  $$
  \text{full} = \max(\text{full\_floor},\ \text{num\_simulations}), \qquad
  \text{cheap} = \min(\text{full},\ \max(\text{cheap\_floor},\ \text{cheap\_visits}))
  $$

  默认 `num_simulations = 1.66 · board_size²`、`cheap_search_visits = 0.28 · board_size²`，下限 `full_search_visits_floor = 50`、`cheap_search_visits_floor = 20`；`train_tictactoe.py` 设为 `50`，`train_gomoku.py` 设为 `100`。
- cheap 步在 `memory` 里以 `weight = 0` 记录，对局结束后只有「策略意外度」特别高时才可能被重新分配权重（见 [Policy(Value)SurpriseWeighting](#policyvaluesurpriseweighting)）。

---

## TreeReuse

### 解决什么问题

每落一步都从零重建搜索树，会白白丢掉上一步已经展开的子树。实际上，实际落子对应的那棵子树对下一手依然有效。

### 做法

落子时把被选中的子节点提升为新根，断开父指针释放其余分支；下一步搜索直接复用这棵子树，只补足到目标访问次数即可。

### 本仓库实现

- [mcts.py](../KataGo/mcts.py) 提供 `MCTS.advance(root, action)`（并行版在 [extras/parallel.py](../KataGo/extras/parallel.py)），提升选中子节点为新根。
- **是否复用取决于「本步」的搜索模式**：
  - **cheap search 复用**上一步留下的子树，只补跑剩余模拟次数：

    $$
    \text{remaining} = \max(0,\ \text{num\_simulations} + 1 - \text{root.visits})
    $$

    其中 `+1` 是因为新根创建时的那次评估本身占 1 次访问、不计入 `num_simulations`。
  - **full search 必须先清树、从新根重搜**。

### 为什么 full search 必须清树

full search 产出的是 **policy target（访问分布）**，必须来自一次干净、独立的完整搜索：

1. **根先验与噪声只能施加一次**：full search 需要在当前局面用网络重新算先验，并恰好施加一次根温度与 Dirichlet 噪声。复用旧树会混入上一步搜索留下的旧先验与旧访问，使目标分布有偏。
2. **预算必须完整**：复用会把上一步（可能是 cheap search）已有的 visits 算进根节点，导致本步实际新跑的模拟变少，进一步产生偏差。
3. **cheap search 才最适合复用**：cheap search 只用来选落子、默认不写训练目标，复用旧树既省算力，又不会污染训练标签。

---

## WDLValueHead

### 解决什么问题

AlphaZero 用单个 `tanh` 标量输出局面价值，只能给出一个期望值，无法区分「势均力敌的 50/50 胜负」和「几乎必和的和棋」。KataGo 让网络直接预测胜、平、负三个类别的概率。

### 做法

value head 输出 3 维 logits，经 softmax 得到 $(P(\text{胜}), P(\text{和}), P(\text{负}))$。搜索回传和 PUCT 计算时把三元概率折算成标量期望：

$$
v = P(\text{胜}) - P(\text{负}) \in [-1, 1]
$$

训练时用交叉熵拟合最终胜负的 one-hot 标签（未训练网络初始交叉熵约为 $\log 3 \approx 1.099$）。

### 本仓库实现

- [net.py](../KataGo/net.py)：value head 最后一层输出 3 维 logits，不再经过 `tanh`。
- [utils.py](../KataGo/utils.py) 中的 `value_target(winner, to_play)` 生成行棋方视角的 one-hot 目标：胜 `[1, 0, 0]`、和 `[0, 1, 0]`、负 `[0, 0, 1]`。
- [mcts.py](../KataGo/mcts.py)：`Node` 累加 3 维向量 `wdl_sum`，$q = (\text{wdl\_sum}[0] - \text{wdl\_sum}[2]) / \text{visits}$；反向传播每上一层翻转视角，等价于把 `[w, d, l]` 反转为 `[l, d, w]`（`wdl[::-1]`）。
- [katago.py](../KataGo/katago.py)：价值损失为 `value_loss_scale * CE`，默认 `value_loss_scale = 1.2`。

---

## FPU

（First Play Urgency）

### 解决什么问题

子节点尚未被访问时没有平均价值。AlphaZero 直接把未访问子节点的 $Q$ 当成 `0`（和棋）。当父节点明显处于劣势（已探索着法的价值都是负的）时，未访问着法的 `0` 比已探索着法都高，搜索会被迫给每个合法着法发一次「免费」访问，白白浪费预算；而在明显优势时，把未访问着法当 `0` 又会过度压抑其它其实不差的候选。

### 做法

FPU 不再把未访问子节点写死为 `0`，而是以**父节点当前的估值**作为基准，再减去一个随「已探索先验质量」增大的惩罚项（缩减量）：

$$
\text{mass} = \sum_{\text{已访问子节点}} \text{prior}, \qquad
\text{mix} = \min(1,\ \text{mass}^2)
$$

$$
\text{base} = \text{mix} \cdot Q_{\text{parent}} + (1 - \text{mix}) \cdot v_{\text{parent}}^{\text{NN}}
$$

$$
\text{fpu} = \text{base} - \text{reduction\_max} \cdot \sqrt{\text{mass}}
$$

以上均在父节点行棋方视角下计算。直觉上：父节点刚展开、还没搜过多少好着法时，基准更相信网络的原始估值 $v^{\text{NN}}$；搜过的大概率着法越多，基准越向搜索平均值 $Q_{\text{parent}}$ 靠拢，同时对剩下还没试过的冷门着法施加越大的扣分。

### 本仓库实现

- 见 [mcts.py](../KataGo/mcts.py) 的 `MCTS.select`；每个被扩展的节点都会保存自身的 `nn_wdl` 和 `prior_policy`。
- 缩减上限 `reduction_max`：
  - full search 的**根节点**使用 `root_fpu_reduction_max`（默认 `0.0`，鼓励根节点多探索）；
  - 其余节点（所有非根节点，以及 cheap search 的根节点）使用 `fpu_reduction_max`（默认 `0.2`）。
- 未实现原版 KataGo 的 `fpuLossProp` / `rootFpuLossProp`。

---

## LCB

（Lower Confidence Bound）

### 解决什么问题

假设根节点下有两个候选着法：

- 着法 A 只被访问了 2 次，碰巧两次都赢，平均价值 `+1.0`；
- 着法 B 被访问了 100 次，平均价值 `+0.70`。

只看平均值会觉得 A 更好，但 A 样本太少、方差极大，很可能是偶然刷出来的虚高分。LCB 改为按**保守置信下界**「均值 − $k$ · 标准误」来排序——访问次数越少，标准误越大、扣分越多，从而偏好被稳定验证过的好着法。

### 做法

1. **估计每个子节点的 LCB**：每个子节点在存平均价值的同时，额外累计每一步回传价值 $u = w - l$ 的平方和，用来估方差。为避免只访问一两次时样本方差算成 0，先给每个节点混入一点先验方差平滑，再算标准误与父节点视角下的 LCB：

$$
\text{ess} = \frac{(\sum w)^2}{\sum w^2}, \qquad
\text{priorWeight} = \frac{\sum w}{\text{ess}^3}
$$

$$
\overline{u^2} \leftarrow \frac{\overline{u^2}\,\sum w + (\overline{u^2} + R^2)\,\text{priorWeight}}{\sum w + \text{priorWeight}}
$$

$$
\text{stderr} = \sqrt{\frac{\overline{u^2} - \bar u^2}{\text{ess}}}, \qquad
\text{radius} = k\,\text{stderr}, \qquad
\text{lcb} = (-u_{\text{child}}) - \text{radius}
$$

（本仓库中每次访问权重都为 1，因此加先验前 $\text{ess}$ 就是访问次数；$R = 1$ 为价值的最大半径。）

2. **筛选并提权**：先找出原始访问里最稳健的主候选（`nonLCBBest`），只在访问次数不低于 `min_visit_prop_for_lcb` 倍主候选的动作中取 `lcb` 最大者（防止只试过一两步的冷门动作劫持分布），然后把它的权重放大到足以压过其他候选：

$$
\text{radiusFactor} = \frac{\text{radius}_i + \text{excess}}{\text{radius}_i + 0.20\,\text{excess}}, \qquad
\text{excess} = \text{bestLcb} - \text{lcb}_i
$$

取 $\max(\text{weight}_{\text{best}},\ \max_i \text{radiusFactor}^2 \cdot \text{weight}_i)$ 作为它的新权重，最后归一化成分布。

3. **训练与对弈的分工**：
   - **人机对弈 / 评估**：直接用 LCB 修正后的分布选落子；
   - **自我对弈训练**：**实际落子仍用原始访问分布**（保持探索），**policy target 使用 LCB 修正后的分布**（给网络更干净的学习目标）。

### 本仓库实现

- 核心函数在 [utils.py](../KataGo/utils.py) 的 `lcb_play_selection(root, action_size, args)`；`Node` 新增 `utility_sq_sum` 记录精确平方和。
- [katago.py](../KataGo/katago.py) 的 `KataGo.selfplay`（以及并行版 [extras/parallel.py](../KataGo/extras/parallel.py)）按上述分工：原始分布采样落子，LCB 分布作为 `mcts_policy` 和 `policy_surprise` 的目标；[extras/play.py](../KataGo/extras/play.py) 用 LCB 分布落子。
- 默认参数：`use_lcb_for_selection = True`、`lcb_stdevs = 5.0`、`min_visit_prop_for_lcb = 0.15`。

---

## RootTemperature / ChosenMoveTemperature

### 解决什么问题

- 在 PUCT 公式中，即使多个着法实际差不多好，访问分布也往往比网络先验更尖锐，容易让开局过早固化在少数变化上。
- 落子采样时，开局需要较高随机性来覆盖不同棋形，中后期则应逐渐趋近贪心。AlphaZero 只在前 `half_life` 步按访问分布采样、之后硬切为 `argmax`，没有连续衰减的温度调度，也没有根策略温度。

### 做法

- **RootTemperature（根策略温度）**：搜索前把根节点先验按 $p_i \propto p_i^{1/T}$（$T > 1$ 更平缓）软化，**只在训练的 full search 根节点施加**。这样搜索必须靠实际推演去"对抗"软化，近似等价的着法不容易被初始先验过早埋没。
- **ChosenMoveTemperature（落子温度）**：选实际落子时对访问分布施加温度，前期偏高（鼓励多走变化），随手数指数衰减到接近贪心。
- 两个温度共用同一个半衰期，并按棋盘边长缩放。

### 本仓库实现

- [utils.py](../KataGo/utils.py) 中的 `interpolate_early`、`root_policy_temperature`、`chosen_move_temperature`、`apply_temperature`：

  $$
  \text{halflives} = \frac{\text{turn}}{\text{halflife}} \cdot \frac{19}{\text{board\_size}}, \qquad
  T = T_{\text{late}} + (T_{\text{early}} - T_{\text{late}}) \cdot 0.5^{\text{halflives}}
  $$

  默认 `chosen_move_temperature_halflife = 19`，实际半衰期约等于棋盘边长。
- 默认值：`root_policy_temperature` 从 `1.3` 衰减到 `1.1`；`chosen_move_temperature` 从 `0.75` 衰减到 `0.15`。

---

## ShapedDirichletNoise

### 解决什么问题

AlphaZero 根节点混入的 Dirichlet 噪声给每个合法着法分配相同的 $\alpha$。但在较大的棋盘上，大多数空位都是明显无意义的废棋，真正可能被网络看漏的"盲点好手"虽然先验偏低，通常也还是比满盘废棋高得多。均匀撒噪声会把大量探索预算浪费在废棋上。

KataGo 让 $\alpha$ 的一半均匀分配给所有合法着法，另一半集中到「先验明显高于平均水平」的候选子集上。

### 做法

对每个合法着法：

$$
p_i = \log(\min(\text{cap},\ \text{prior}_i) + 10^{-20}), \qquad
\text{shaped}_i = \max(0,\ p_i - \overline{p})
$$

$$
\text{proportion}_i = \frac{1}{2}\cdot\frac{\text{shaped}_i}{\sum \text{shaped}} + \frac{1}{2}\cdot\frac{1}{\text{legalCount}}
$$

然后 $\alpha_i = \text{proportion}_i \cdot \text{totalConcentration}$，采样 Dirichlet 噪声并与先验混合：

$$
\text{policy} = (1 - w)\cdot\text{prior} + w\cdot\text{noise}
$$

### 本仓库实现

- 见 [utils.py](../KataGo/utils.py) 的 `add_dirichlet_noise`。
- 先验封顶按棋盘面积缩放：`cap = 0.01 · (19 / board_size)²`。在 19×19 上等于原版的 `0.01`；在 3×3 / 9×9 等小棋盘上相应放大，防止所有合法着法都超过 0.01 被压平而退化成均匀噪声。
- `dirichlet_total_concentration` 默认 `0.03 · board_size²`，`dirichlet_noise_weight` 默认 `0.25`；当所有先验近似相等（$\sum\text{shaped} = 0$）时自动退化为均匀噪声。

---

## SoftResign

### 解决什么问题

自对弈后期一方已经必胜/必败时：继续全量搜索很浪费算力；直接认输（hard resign）又会引入偏差——模型既没学过劣势下怎么收官抵抗、优势下怎么稳妥转化，而且一旦认输误判，还会污染 value target。KataGo 的折中方案是：**不认输、下到真实终局**，但在局势持续一边倒时平滑降低 full search 的访问数和样本权重。

### 做法

维护每一步根节点的胜负估值历史（转成先手固定视角）。每步开始前检查最近 `lookback` 步：

$$
\text{extreme} = \min\Big(1,\ \max\big(\min(\text{recent}),\ -\max(\text{recent})\big)\Big)
$$

只要最近几步持续向某一方倾斜、使 `extreme` 超过阈值 `threshold`：

$$
\text{prop} = \left(\frac{\text{extreme} - \text{threshold}}{1 - \text{threshold}}\right)^2
$$

$$
\text{visits} = \max\Big(\text{minVisits},\ \text{round}\big(\text{full} + \text{prop}\cdot(\text{minVisits} - \text{full})\big)\Big)
$$

$$
\text{weight} = 1 + \text{prop}\cdot(\text{reducedWeight} - 1)
$$

### 本仓库实现

- 见 [utils.py](../KataGo/utils.py) 的 `reduced_search_limit`。
- 默认参数：`reduce_visits = True`、`reduce_visits_threshold = 0.9`、`reduce_visits_threshold_lookback = 3`、`reduced_visits_min` 默认取 cheap 访问数、`reduced_visits_weight = 0.1`。
- 历史估值必须以**固定（先手）视角** `root_value * to_play` 记录：否则随双方交替正负翻转，`max(min, -max)` 恒为负、永远不会触发。
- 仅作用于 full search；历史不足 `lookback` 步时不生效。

---

## Policy(Value)SurpriseWeighting

### 解决什么问题

一盘棋里，很多局面网络本来就看得很准，再多练收益不大；最有价值的反而是「让网络大吃一惊」的局面——搜索找出了网络没想到的好手，或者局势估值和网络直觉差得很远。如果每步权重都一样，网络会把大量梯度花在平淡局面上。

### 做法

先定义两种「意外度」（均用 KL 散度衡量搜索与网络的意见分歧）：

- **PolicySurprise**：搜索得到的策略目标相对加噪根先验的 KL 散度：

  $$
  \text{ps} = \sum_{a} \text{target}_a \cdot (\log \text{target}_a - \log \text{prior}_a) \ge 0
  $$

- **ValueSurprise**：从真实终局 one-hot 出发，沿各步搜索 WDL 反向做 TD 平滑得到平滑前瞻价值 `future`，再算它相对原始网络 WDL 的 KL（clamp 到 `[0, 1]`）：

  $$
  \text{future} \leftarrow \text{future} + \text{nowFactor}\cdot(\text{searchValue}_i - \text{future}), \qquad
  \text{nowFactor} = \frac{1}{1 + \text{area}\cdot 0.016}
  $$

一局结束后，总权重 $\sum w$ 保持不变，只是把一部分权重从平淡局面挪到意外度高的局面；同时给原本权重为 `0` 的 cheap 步（或被 SoftResign 降权的步）留一扇后门——只要它的 policy surprise 超过本局均值的 1.5 倍，也能重新分到权重：

$$
\text{policyProp}_i = w_i\cdot\text{ps}_i + (1 - w_i)\cdot\max(0,\ \text{ps}_i - 1.5\,\overline{\text{ps}}), \qquad
\text{valueProp}_i = w_i\cdot\text{vs}_i
$$

$$
w_i \leftarrow (1 - p_w - v_w)\cdot w_i + p_w\cdot\frac{\text{policyProp}_i}{\sum\text{policyProp}}\cdot\sum w + v_w\cdot\frac{\text{valueProp}_i}{\sum\text{valueProp}}\cdot\sum w
$$

最后用**写入份数**来体现权重：写 $\lfloor w_i \rfloor$ 份，再以小数部分 $w_i - \lfloor w_i \rfloor$ 的概率多写 1 份。这样训练时 `train_step` 照旧做普通均值即可，不需要额外加权 loss。

### 本仓库实现

- 见 [utils.py](../KataGo/utils.py) 的 `policy_surprise`、`value_surprise`、`redistribute_surprise_weights` 和 `finish_game_samples`。
- 默认 `policy_surprise_data_weight = 0.5`、`value_surprise_data_weight = 0.1`；当加权平均 value surprise 低于 `0.010` 时按比例衰减 value 权重，避免接近 0 除法放大噪声。
- PolicySurprise 使用的先验是搜索里实际施加过**温度 + 噪声**后的根先验 `root.prior_policy`。

---

## SoftPolicyTarget

### 解决什么问题

主策略目标通常把绝大部分概率集中在最好的 1～2 个着法上，交叉熵几乎不会去区分其余低概率着法谁更好、差多少。这让网络缺少学习次优着法排序的监督信号。

### 做法

增加一个辅助策略 head，去拟合原策略目标的**软化版本** $p^{1/T}$（归一化，$T = 4$）：

```text
主目标:    p           = [0.60, 0.36, 0.03, 0.01, ...]
soft 目标: p^(1/4) 归一化 ≈ [0.37, 0.32, 0.18, 0.13, ...]
```

软化后低概率着法之间的差距被拉开，迫使网络学出更细腻的棋盘特征，反过来也能带动主策略和价值 head 变强。

### 本仓库实现

- [net.py](../KataGo/net.py) 的 `policy_head` 输出 4 个平面：`0 policy`、`1 opponent`、`2 soft policy`、`3 soft opponent`。
- [utils.py](../KataGo/utils.py) 中的 `soft_policy_target(policy, temperature)` 只在 `policy > 0` 的合法支撑上计算 $p^{1/T}$ 并归一化（不额外加 `+1e-7` 底，避免在小棋盘上把分布压得过平）。
- [katago.py](../KataGo/katago.py) 中 soft 交叉熵损失乘以权重 `soft_policy_weight_scale = 8.0`（用来补偿分布变平后梯度幅值变小）。

---

## OpponentPolicyHead

### 解决什么问题

判断一个局面的好坏，很大程度取决于"我走完之后，对手会怎么应对"。让网络显式预测对手下一步的策略分布，能迫使骨干网络建立对对手意图的内部表征，进而帮助主策略和价值判断。

### 做法

在局面 $s_t$ 上，除了拟合当前步的策略目标 $\pi_t$，还额外拟合**下一步局面** $s_{t+1}$ 的策略目标 $\pi_{t+1}$（即对手回应的访问分布），同样配有主 head 和 soft head；整盘最后一步没有下一步，对手策略损失权重置为 `0`。

### 本仓库实现

- `finish_game_samples` 为第 $i$ 步填入 `opponent_policy = memory[i + 1]["mcts_policy"]` 及对应的 `opponent_policy_soft`，最后一步 `opponent_weight = 0`。
- [katago.py](../KataGo/katago.py) 中损失权重：`opponent_policy_loss_scale = 0.15`，soft opponent 再乘 `soft_policy_weight_scale = 8.0`（合 `1.2`）。
- 数据增强 `random_augment_batch` 对全部 4 个 policy 平面同步做同一旋转/翻转变换。

---

## 未实现 / 后续

本仓库聚焦上述 11 项通用的搜索与训练技巧，以下特性暂未实现（也不包含系统的棋力消融对照实验）：

- **搜索 / 训练**：强制探索（forced playouts）与策略目标剪枝（policy target pruning）、cheap 位置重新搜索（reanalyze）、subtree value bias、dynamic variance cPUCT、optimistic policy、辅助短程价值目标、FPU 的 `fpuLossProp`。
- **自对弈数据生成**：PDA（PlayoutDoublingAdvantage，非对称搜索预算）与 SidePosition（额外叉出旁支局面增加覆盖）。
- **围棋专用 / 其它**：目数、归属、全局池化、graph search、自动化固定对手棋力评估。

参考：[KataGo 论文](https://arxiv.org/abs/1902.10565)、[KataGo 官方方法说明](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)、[原始 KataGo 仓库](https://github.com/lightvector/KataGo)。
