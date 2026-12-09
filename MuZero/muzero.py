import numpy as np
import torch
import torch.nn.functional as F

from extras.checkpoint import load_checkpoint, save_checkpoint, save_model
from extras.metrics import MetricsTracker, module_grad_norm
from extras.parallel import ParallelSelfPlayer
from extras.reporter import Reporter
from extras.scheduler import SelfPlayScheduler
from mcts import MCTS
from net import MuZeroNet, scale_gradient
from replay_buffer import ReplayBuffer
from utils import auto_device, random_augment_batch


class MuZero:
    def __init__(self, game, args):
        self.game = game
        self.args = args
        self.data_dir = args.get("data_dir", "data")
        self.device = auto_device()
        self.model = MuZeroNet(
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
        half_life = self.args.get("half_life", self.game.board_size)
        while not self.game.is_terminal(state, to_play):

            mcts_policy, _ = self.mcts.search(
                state, to_play,
                num_simulations=int(self.args.get("num_simulations", 1.7 * self.game.board_size ** 2))
            )

            if len(memory) + 1 < half_life:
                action = np.random.choice(len(mcts_policy), p=mcts_policy)
            else:
                action = int(np.argmax(mcts_policy))

            memory.append({
                "observation": self.game.encode_state(state, to_play),
                "player": to_play,
                "action": int(action),
                "mcts_policy": mcts_policy,
            })

            state = self.game.get_next_state(state, action, to_play)
            to_play = -to_play

        winner = self.game.get_winner(state, to_play)
        for step in memory:
            step["value_target"] = float(winner) * step["player"]
        return memory, winner, len(memory)

    def train_step(self):
        unroll_steps = self.args.get("unroll_steps", 5)
        batch = self.replay_buffer.sample(
            self.args.get("batch_size", 128),
            unroll_steps,
            self.game.board_size ** 2,
        )
        if not batch:
            return None

        batch = random_augment_batch(batch, self.game.board_size)
        observations = torch.tensor(
            np.array([s["observation"] for s in batch]), dtype=torch.float32, device=self.device
        )
        actions = torch.tensor(
            np.array([s["actions"] for s in batch]), dtype=torch.long, device=self.device
        )
        policy_targets = torch.tensor(
            np.array([s["policy_targets"] for s in batch]), dtype=torch.float32, device=self.device
        )
        value_targets = torch.tensor(
            np.array([s["value_targets"] for s in batch]), dtype=torch.float32, device=self.device
        )
        batch_size = observations.shape[0]
        self.model.train()
        self.optimizer.zero_grad()

        hidden_state = self.model.representation(observations)
        policy_loss = 0.0
        value_loss = 0.0
        step_losses = []
        for k in range(unroll_steps + 1):
            policy_logits, value = self.model.prediction(hidden_state)
            step_policy = -torch.sum(
                policy_targets[:, k] * F.log_softmax(policy_logits, dim=1), dim=1
            )
            policy_term = step_policy.sum()
            value_term = F.mse_loss(value, value_targets[:, k], reduction="sum")
            # 遵循官方伪代码：根预测权重为 1，K 个循环预测各为 1/K。
            gradient_scale = 1.0 if k == 0 else 1.0 / unroll_steps
            policy_loss = policy_loss + scale_gradient(policy_term, gradient_scale)
            value_loss = value_loss + scale_gradient(value_term, gradient_scale)
            step_losses.append(((policy_term + value_term) / batch_size).item())
            if k < unroll_steps:
                # 当前预测使用未缩放的梯度；只有后续循环跨过此边界时乘 0.5。
                # s^0 到首次 dynamics 的连接保持不变，与官方 update_weights 一致。
                if k > 0:
                    hidden_state = scale_gradient(hidden_state, 0.5)
                hidden_state = self.model.dynamics(hidden_state, actions[:, k])

        policy_loss = policy_loss / batch_size
        value_loss = value_loss / batch_size
        total_loss = policy_loss + self.args.get("value_loss_scale", 1.0) * value_loss

        total_loss.backward()
        grad_norms = {
            "representation": module_grad_norm(self.model.representation),
            "dynamics": module_grad_norm(self.model.dynamics),
            "prediction": module_grad_norm(self.model.prediction),
        }
        self.optimizer.step()
        self.model.eval()
        return {
            "total": total_loss.item(),
            "policy": policy_loss.item(),
            "value": value_loss.item(),
            "step_losses": step_losses,
            "grad_norms": grad_norms,
        }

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
        """Yield (game, winner, game_len) per game, 串行或并行后端二选一。"""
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
