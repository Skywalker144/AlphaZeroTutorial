import math

import numpy as np
import torch

from utils import add_dirichlet_noise, softmax


class Node:
    def __init__(self, state, to_play, prior=0.0, parent=None, action_taken=None):
        self.state = state
        self.to_play = to_play
        self.prior = prior
        self.parent = parent
        self.action_taken = action_taken
        self.children = []
        self.value_sum = 0.0
        self.visits = 0

    def update(self, value):
        self.value_sum += value
        self.visits += 1

    def q_value(self):
        if self.visits == 0:
            return 0
        return self.value_sum / self.visits


class MCTS:
    def __init__(self, game, args, model, device):
        self.game = game
        self.args = args
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def nn_inference(self, state, to_play):
        # state, to_play -> encoded_state ---NeuralNetwork---> policy, value
        encoded = self.game.encode_state(state, to_play)
        tensor = torch.tensor(encoded, dtype=torch.float32, device=self.device).unsqueeze(0)
        policy_logits, value = self.model(tensor)
        policy_logits = policy_logits.flatten().cpu().numpy()

        policy_logits = self.game.mask_illegal_actions(state, to_play, policy_logits)
        return softmax(policy_logits), float(value.item())

    def select(self, node):
        # 选择 PUCT值 最大的节点
        c_puct = self.args.get("c_puct", 1.5)
        best_score = -float("inf")
        best_child = None
        for child in node.children:
            score = -child.q_value() + c_puct * child.prior * math.sqrt(node.visits) / (1 + child.visits)
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def expand(self, node, policy):
        # 扩展所有合法动作，即使某个动作的先验概率极小甚至下溢为0
        legal_mask = self.game.get_legal_action_mask(node.state, node.to_play)
        for action in np.flatnonzero(legal_mask):
            next_state = self.game.get_next_state(node.state, action, node.to_play)
            child = Node(
                state=next_state,
                to_play=-node.to_play,
                prior=float(policy[action]),
                parent=node,
                action_taken=action
            )
            node.children.append(child)

    def backpropagate(self, node, value):
        # 沿路径回传 Value 并更新统计信息
        while node is not None:
            node.update(value)
            value = -value
            node = node.parent

    def apply_root_noise(self, state, to_play, policy):
        if self.args.get("mode", "train") != "train":
            return policy
        return add_dirichlet_noise(
            policy,
            self.args.get("dirichlet_total_concentration", 0.03 * self.game.board_size ** 2),
            legal_actions_mask=self.game.get_legal_action_mask(state, to_play),
            noise_weight=self.args.get("dirichlet_noise_weight", 0.25),
        )

    @torch.inference_mode()
    def search(self, state, to_play, num_simulations):
        policy, value = self.nn_inference(state, to_play)
        policy = self.apply_root_noise(state, to_play, policy)

        root = Node(state, to_play)
        self.expand(root, policy)
        self.backpropagate(root, value)

        for _ in range(num_simulations):
            node = root
            while node.children:
                node = self.select(node)

            if self.game.is_terminal(node.state, node.to_play):
                value = self.game.get_winner(node.state, node.to_play) * node.to_play
            else:
                policy, value = self.nn_inference(node.state, node.to_play)
                self.expand(node, policy)

            self.backpropagate(node, value)

        mcts_policy = np.zeros(self.game.board_size ** 2)
        for child in root.children:
            mcts_policy[child.action_taken] = child.visits
        mcts_policy /= np.sum(mcts_policy)
        return mcts_policy, root.q_value()
