import numpy as np
import torch
import torch.nn.functional as F

from extras.checkpoint import load_checkpoint, save_checkpoint, save_model
from extras.metrics import MetricsTracker
from extras.parallel import ParallelSelfPlayer
from extras.reporter import Reporter
from extras.scheduler import SelfPlayScheduler
from mcts import MCTS
from net import ResNet
from replay_buffer import ReplayBuffer
from utils import (
    apply_temperature,
    auto_device,
    chosen_move_temperature,
    finish_game_samples,
    lcb_play_selection,
    policy_surprise,
    random_augment_batch,
    reduced_search_limit,
    search_visit_counts,
)


class KataGo:
    def __init__(self, game, args):
        self.game = game
        self.args = args
        self.data_dir = args.get("data_dir", "data")
        self.device = auto_device()
        self.model = ResNet(
            game.board_size,
            game.num_planes,
            num_blocks=args.get("num_blocks", 1),
            num_channels=args.get("num_channels", 32),
        ).to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=args.get("lr", 2e-2),
            momentum=args.get("momentum", 0.9),
            weight_decay=args.get("weight_decay", 1e-4),
        )
        self.mcts = MCTS(game, args, self.model, self.device)
        self.parallel_player = (
            ParallelSelfPlayer(game, args, self.model, self.device)
            if args.get("parallel", True)
            else None
        )
        self.replay_buffer = ReplayBuffer(
            min_rows=args.get("min_rows", 30000),
            taper_window_exponent=args.get("taper_window_exponent", 0.675),
            expand_window_per_row=args.get("expand_window_per_row", 0.4),
            max_rows=args.get("max_rows", None),
        )
        self.replay_ratio = args.get("replay_ratio", 8)
        rows_needed_per_iteration = (
            args.get("train_steps", 200) * args.get("batch_size", 128)
        ) / self.replay_ratio
        self.scheduler = SelfPlayScheduler(
            bootstrap_games=args.get("bootstrap_games", 200),
            min_rows=args.get("min_rows", 30000),
            rows_needed_per_iteration=rows_needed_per_iteration,
            fallback_rows_per_game=float(game.board_size ** 2),
        )
        self.game_count = 0
        self.iteration = 0
        self.metrics = MetricsTracker()
        self.reporter = Reporter(
            verbose=args.get("verbose", True),
            log_every=args.get("log_every", 0),
            show_progress=args.get("show_progress", True),
        )

    def selfplay(self):
        memory = []
        state = self.game.get_initial_state()
        to_play = 1
        turn_number = 0
        full_simulations, cheap_simulations = search_visit_counts(
            self.args, self.game.board_size
        )
        cheap_search_prob = self.args.get("cheap_search_prob", 0.75)
        win_loss_history = []
        root = None
        while not self.game.is_terminal(state, to_play):

            cheap = np.random.random() < cheap_search_prob
            if cheap:
                num_simulations = cheap_simulations
                weight = 0.0
            else:
                num_simulations, weight = reduced_search_limit(
                    self.args, win_loss_history, full_simulations, cheap_simulations
                )
            raw_policy, root_value, root = self.mcts.search(
                state, to_play,
                num_simulations=num_simulations,
                turn_number=turn_number,
                cheap=cheap,
                root=root if cheap else None,
            )
            win_loss_history.append(root_value * to_play)
            target_policy = lcb_play_selection(root, self.game.board_size ** 2, self.args)

            memory.append({
                "state": state,
                "to_play": to_play,
                "mcts_policy": target_policy,
                "weight": weight,
                "policy_surprise": policy_surprise(root.prior_policy, target_policy),
                "search_wdl": (root.wdl_sum / root.visits).copy(),
                "nn_wdl": root.nn_wdl.copy(),
            })

            temperature = chosen_move_temperature(
                self.args, turn_number, self.game.board_size
            )
            action = np.random.choice(
                len(raw_policy), p=apply_temperature(raw_policy, temperature)
            )

            root = self.mcts.advance(root, action)

            state = self.game.get_next_state(state, action, to_play)
            to_play = -to_play
            turn_number += 1

        winner = self.game.get_winner(state, to_play)
        samples = finish_game_samples(memory, winner, self.game, self.args)
        return samples, winner, turn_number

    def train_step(self):
        batch = self.replay_buffer.sample(self.args.get("batch_size", 128))
        if not batch:
            return None

        batch = random_augment_batch(batch, self.game.board_size)
        states = torch.tensor(
            np.array([s["encoded_state"] for s in batch]), dtype=torch.float32, device=self.device
        )
        policy_targets = torch.tensor(
            np.array([s["policy_target"] for s in batch]), dtype=torch.float32, device=self.device
        )
        opponent_targets = torch.tensor(
            np.array([s["opponent_policy"] for s in batch]), dtype=torch.float32, device=self.device
        )
        policy_targets_soft = torch.tensor(
            np.array([s["policy_target_soft"] for s in batch]), dtype=torch.float32, device=self.device
        )
        opponent_targets_soft = torch.tensor(
            np.array([s["opponent_policy_soft"] for s in batch]), dtype=torch.float32, device=self.device
        )
        opponent_weight = torch.tensor(
            np.array([s["opponent_weight"] for s in batch]), dtype=torch.float32, device=self.device
        )
        value_targets = torch.tensor(
            np.array([s["value_target"] for s in batch]), dtype=torch.float32, device=self.device
        )
        self.model.train()
        self.optimizer.zero_grad()
        policy_logits, value_logits = self.model(states)

        opponent_scale = self.args.get("opponent_policy_loss_scale", 0.15)
        soft_scale = self.args.get("soft_policy_weight_scale", 8.0)

        policy_player = self._policy_cross_entropy(policy_logits[:, 0], policy_targets)
        policy_opponent = self._policy_cross_entropy(
            policy_logits[:, 1], opponent_targets, opponent_weight
        )
        policy_soft = self._policy_cross_entropy(policy_logits[:, 2], policy_targets_soft)
        policy_opponent_soft = self._policy_cross_entropy(
            policy_logits[:, 3], opponent_targets_soft, opponent_weight
        )

        value_losses = -torch.sum(value_targets * F.log_softmax(value_logits, dim=1), dim=1)
        value_loss = value_losses.mean()

        weighted_player = policy_player
        weighted_opponent = opponent_scale * policy_opponent
        weighted_soft = soft_scale * policy_soft
        weighted_opponent_soft = opponent_scale * soft_scale * policy_opponent_soft
        policy_loss = weighted_player + weighted_opponent + weighted_soft + weighted_opponent_soft
        total_loss = policy_loss + self.args.get("value_loss_scale", 1.2) * value_loss

        total_loss.backward()
        self.optimizer.step()
        self.model.eval()
        return {
            "total": total_loss.item(),
            "policy": policy_loss.item(),
            "value": value_loss.item(),
            "policy_player": weighted_player.item(),
            "policy_opponent": weighted_opponent.item(),
            "policy_soft": weighted_soft.item(),
            "policy_opponent_soft": weighted_opponent_soft.item(),
        }

    @staticmethod
    def _policy_cross_entropy(policy_logits, target, weight=None):
        losses = -torch.sum(target * F.log_softmax(policy_logits, dim=1), dim=1)
        if weight is not None:
            losses = losses * weight
        return losses.mean()

    # -- learn loop -------------------------------------------------------

    def learn(self):
        num_iterations = self.args.get("num_iterations", None)
        save_interval = self.args.get("save_interval", 5)
        load_checkpoint(self)
        try:
            while num_iterations is None or self.iteration < num_iterations:
                i = self.iteration
                self._run_iteration(i)
                self.iteration = i + 1
                if i % save_interval == 0:
                    save_model(self, i)
                    save_checkpoint(self)
                self.metrics.plot(self.data_dir)
        except KeyboardInterrupt:
            self.reporter.interrupted()
            save_checkpoint(self)
            self.metrics.plot(self.data_dir)
            raise
        else:
            save_checkpoint(self)
            self.metrics.plot(self.data_dir)

    def _run_iteration(self, i):
        games = self.scheduler.games_to_order(
            self.replay_buffer.total_samples_added
        )
        self.reporter.iteration_started(
            i,
            games,
            game_count=self.game_count,
            total_samples=self.replay_buffer.total_samples_added,
            window_size=self.replay_buffer.window_size(),
        )
        rows = self._collect_games(i, games)
        self.scheduler.record_iteration(games, rows)
        self._train_iteration(i)

    def _collect_games(self, i, games):
        rows = 0
        for done, (game_data, winner, game_len) in enumerate(self._selfplay_games(games), 1):
            self.replay_buffer.add_game(game_data)
            self.game_count += 1
            self.metrics.record_game(self.game_count, winner, game_len, i)
            sample_len = len(game_data)
            rows += sample_len
            self.reporter.selfplay_progress(i, done, games, game_len, sample_len, winner)
        return rows

    def _selfplay_games(self, games):
        """Yield (samples, winner, game_len) per game, 串行或并行后端二选一。"""
        if self.parallel_player is not None:
            yield from self.parallel_player.run(games)
            return
        for _ in range(games):
            yield self.selfplay()

    def _train_iteration(self, i):
        if not self.replay_buffer.is_ready():
            self.reporter.train_skipped(
                i,
                self.replay_buffer.total_samples_added,
                self.replay_buffer.min_rows,
            )
            return

        train_steps = self.args.get("train_steps", 200)
        results = []
        try:
            for _ in self.reporter.train_progress(i, train_steps):
                result = self.train_step()
                if result is not None:
                    results.append(result)
                    self.reporter.train_step_done(result["total"])
        finally:
            self.reporter.train_progress_finished()

        if results:
            losses = self.metrics.record_training(results)
            self.reporter.train_done(i, len(results), *losses)
