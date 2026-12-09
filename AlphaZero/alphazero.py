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
from utils import auto_device, random_augment_batch


class AlphaZero:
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
        self.train_steps = args.get("train_steps", 200)
        self.replay_ratio = args.get("replay_ratio", 8)
        rows_needed_per_iteration = (
            self.train_steps * args.get("batch_size", 128)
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
        self.learn = self._with_checkpointing(self.learn)

    def selfplay(self):
        memory = []
        state = self.game.get_initial_state()
        to_play = 1
        while not self.game.is_terminal(state, to_play):

            mcts_policy, _ = self.mcts.search(
                state, to_play,
                num_simulations=int(self.args.get("num_simulations", 1.7 * self.game.board_size ** 2))
            )

            memory.append({
                "state": state,
                "to_play": to_play,
                "mcts_policy": mcts_policy,
            })

            half_life = self.args.get("half_life", self.game.board_size)
            if len(memory) < half_life:
                action = np.random.choice(len(mcts_policy), p=mcts_policy)
            else:
                action = int(np.argmax(mcts_policy))

            state = self.game.get_next_state(state, action, to_play)
            to_play = -to_play

        winner = self.game.get_winner(state, to_play)
        samples = [
            {
                "encoded_state": self.game.encode_state(sample["state"], sample["to_play"]),
                "policy_target": sample["mcts_policy"],
                "value_target": float(winner) * sample["to_play"],
            }
            for sample in memory
        ]
        return samples, winner, len(memory)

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
        value_targets = torch.tensor(
            np.array([s["value_target"] for s in batch]), dtype=torch.float32, device=self.device
        )

        self.model.train()
        self.optimizer.zero_grad()
        policy_logits, value = self.model(states)

        policy_loss = -torch.mean(torch.sum(policy_targets * F.log_softmax(policy_logits, dim=1), dim=1))
        value_loss = F.mse_loss(value.squeeze(1), value_targets)
        total_loss = policy_loss + value_loss

        total_loss.backward()
        self.optimizer.step()
        self.model.eval()
        return total_loss.item(), policy_loss.item(), value_loss.item()

    # -- learn loop -------------------------------------------------------

    def learn(self):
        for _ in self.iterations():
            num_games = self.calc_num_games()
            for samples in self.play_games(num_games):
                self.replay_buffer.add_game(samples)

            if self.replay_buffer.is_ready():
                for _ in range(self.train_steps):
                    self.train_step()

    # -- scheduling, reporting & checkpoint helpers -----------------------

    def calc_num_games(self):
        games = self.scheduler.games_to_order(self.replay_buffer.total_samples_added)
        self.reporter.iteration_started(
            self.iteration,
            games,
            game_count=self.game_count,
            total_samples=self.replay_buffer.total_samples_added,
            window_size=self.replay_buffer.window_size(),
        )
        return games

    def play_games(self, num_games):
        rows = 0
        for done, (game_data, winner, game_len) in enumerate(self._selfplay_games(num_games), 1):
            yield game_data
            self.game_count += 1
            self.metrics.record_game(self.game_count, winner, game_len, self.iteration)
            sample_len = len(game_data)
            rows += sample_len
            self.reporter.selfplay_progress(self.iteration, done, num_games, game_len, sample_len, winner)
        self.scheduler.record_iteration(num_games, rows)

    def _selfplay_games(self, games):
        """Yield (samples, winner, game_len) per game, 串行或并行后端二选一。"""
        if self.parallel_player is not None:
            yield from self.parallel_player.run(games)
            return
        for _ in range(games):
            yield self.selfplay()

    def _run_iteration(self, i):
        self.iteration = i
        num_games = self.calc_num_games()
        for samples in self.play_games(num_games):
            self.replay_buffer.add_game(samples)
        if not self.replay_buffer.is_ready():
            self.reporter.train_skipped(
                i,
                self.replay_buffer.total_samples_added,
                self.replay_buffer.min_rows,
            )
            return
        results = []
        try:
            for _ in self.reporter.train_progress(i, self.train_steps):
                result = self.train_step()
                if result is not None:
                    results.append(result)
                    self.reporter.train_step_done(result[0])
        finally:
            self.reporter.train_progress_finished()
        if results:
            losses = self.metrics.record_training(results)
            self.reporter.train_done(i, len(results), *losses)

    def _with_checkpointing(self, fn):
        def wrapped():
            load_checkpoint(self)
            try:
                return fn()
            except KeyboardInterrupt:
                self.reporter.interrupted()
                save_checkpoint(self)
                self.metrics.plot(self.data_dir)
                raise
            else:
                save_checkpoint(self)
                self.metrics.plot(self.data_dir)

        return wrapped

    def iterations(self):
        num_iterations = self.args.get("num_iterations", None)
        save_interval = self.args.get("save_interval", 5)
        orig_train_step = self.train_step
        while num_iterations is None or self.iteration < num_iterations:
            i = self.iteration
            step_results = []
            progress_iter = None

            def tracked_train_step():
                nonlocal progress_iter
                if progress_iter is None:
                    progress_iter = iter(self.reporter.train_progress(i, self.train_steps))
                next(progress_iter, None)
                res = orig_train_step()
                if res is not None:
                    step_results.append(res)
                    self.reporter.train_step_done(res[0])
                return res

            self.train_step = tracked_train_step
            try:
                yield i
            finally:
                self.train_step = orig_train_step
                if progress_iter is not None:
                    for _ in progress_iter:
                        pass
                    self.reporter.train_progress_finished()

            if not self.replay_buffer.is_ready():
                self.reporter.train_skipped(
                    i,
                    self.replay_buffer.total_samples_added,
                    self.replay_buffer.min_rows,
                )
            elif step_results:
                losses = self.metrics.record_training(step_results)
                self.reporter.train_done(i, len(step_results), *losses)

            self.iteration = i + 1
            if i % save_interval == 0:
                save_model(self, i)
                save_checkpoint(self)
            self.metrics.plot(self.data_dir)
