import time
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from .metrics import MetricsTracker


@dataclass
class CollectStats:
    """Aggregates for the games collected inside a single iteration."""

    game_lens: list = field(default_factory=list)
    sample_lens: list = field(default_factory=list)
    winners: list = field(default_factory=list)

    def add(self, game_len, sample_len, winner):
        self.game_lens.append(game_len)
        self.sample_lens.append(sample_len)
        self.winners.append(winner)

    @property
    def rows(self):
        return sum(self.sample_lens)


class Reporter:
    """Every console message emitted during training lives here.

    Configuration (all optional, read from `args`):

    verbose
        Full output when True. When False only two lines per iteration are
        kept: the `=== Iter ... ===` header and the final `[Train]` result.
        Per-game selfplay progress, the `[Stats]` line, buffer/skip notices
        and checkpoint paths are suppressed.
    log_every
        Print a selfplay progress line every `log_every` games. 0 (default)
        keeps the old cadence of `games // 5`.
    show_progress
        Whether to render the tqdm bar for the training loop.
    """

    def __init__(self, verbose=True, log_every=0, show_progress=True):
        self.verbose = verbose
        self.log_every = max(0, int(log_every))
        self.show_progress = show_progress
        self._pbar = None
        self._game_stats = CollectStats()
        self._selfplay_started = None
        self._training_started = None
        self._steps_done = 0
        self._total_loss = 0.0

    # -- iteration header -------------------------------------------------

    def iteration_started(self, i, games, game_count, total_samples, window_size):
        self._game_stats = CollectStats()
        self._selfplay_started = time.time()
        print(f"\n=== Iter {i} | collect {games} games ===", flush=True)
        if self.verbose:
            print(
                f"[Stats] total_games={game_count} "
                f"total_samples={total_samples} window={window_size}",
                flush=True,
            )

    # -- selfplay ---------------------------------------------------------

    def selfplay_progress(self, i, done, total, game_len, sample_len, winner):
        if not self.verbose:
            return
        stats = self._game_stats
        stats.add(game_len, sample_len, winner)
        every = self.log_every or max(1, total // 5)
        if done % every and done != total:
            return
        dt = max(1e-9, time.time() - self._selfplay_started)
        rows_per_s = stats.rows / dt
        gw = max(2, len(str(total)))
        head = f"[SelfPlay] Iter={i} Games={done:0{gw}d}/{total} Rows/s={rows_per_s:.1f}"
        if stats.game_lens:
            arr = np.asarray(stats.game_lens, dtype=np.float64)
            black, draw, white = MetricsTracker.winrate_summary(stats.winners)
            head += (
                f" GameLen:Avg={arr.mean():.1f} Min={int(arr.min())} "
                f"Max={int(arr.max())} Std={int(round(arr.std()))} "
                f"Rows={stats.rows} "
                f"BDW={int(round(black * 100)):02d}/"
                f"{int(round(draw * 100)):02d}/"
                f"{int(round(white * 100)):02d}"
            )
        else:
            head += " GameLen=N/A BDW=N/A"
        print(head, flush=True)

    # -- training ---------------------------------------------------------

    def train_skipped(self, i, total_samples, min_rows):
        if not self.verbose:
            return
        print(
            f"[Train] iter={i} skipped (buffer not ready: "
            f"{total_samples} < {min_rows})",
            flush=True,
        )

    def train_progress(self, i, train_steps):
        self._training_started = time.time()
        self._steps_done = 0
        self._total_loss = 0.0
        if not self.show_progress:
            return range(train_steps)
        self._pbar = tqdm(range(train_steps), desc=f"Train Iter={i}")
        return self._pbar

    def train_step_done(self, loss):
        if self._pbar is not None:
            self._steps_done += 1
            self._total_loss += loss
            self._pbar.set_postfix(loss=f"{self._total_loss / self._steps_done:.4f}")

    def train_progress_finished(self):
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None

    def train_done(self, i, steps, total, policy, value):
        elapsed = time.time() - self._training_started
        print(
            f"[Train] iter={i} steps={steps} t={elapsed:.1f}s | "
            f"total={total:.4f} policy={policy:.4f} value={value:.4f}",
            flush=True,
        )

    # -- lifecycle --------------------------------------------------------

    def checkpoint_saved(self, path):
        if self.verbose:
            print(f"Checkpoint saved to {path}")

    def model_saved(self, path):
        if self.verbose:
            print(f"Model saved to {path}")

    def checkpoint_loaded(self, path):
        if self.verbose:
            print(f"Checkpoint loaded from {path}")

    def no_checkpoint(self):
        if self.verbose:
            print("No checkpoint found, starting from scratch.")

    def interrupted(self):
        print("\nStopping... saving final checkpoint and plots", flush=True)
