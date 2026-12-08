import argparse
import os

from muzero import MuZero
from tictactoe import TicTacToe

train_args = {
    "mode": "train",
    "num_blocks": 1,
    "num_channels": 16,
    "num_simulations": 20,
    "data_dir": os.path.join(os.path.dirname(__file__), "data", "tictactoe"),
}


def main():
    parser = argparse.ArgumentParser(description="MuZero 自我对弈训练")
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=train_args.get("parallel", True),
        help="默认并行自我对弈与批量推理。使用 --no-parallel 逐局串行运行。",
    )
    args = {**train_args, "parallel": parser.parse_args().parallel}
    game = TicTacToe()
    trainer = MuZero(game, args)
    trainer.learn()


if __name__ == "__main__":
    main()
