import argparse
import os

from alphazero import AlphaZero
from gomoku import Gomoku

board_size = 9

train_args = {
    "mode": "train",
    "num_blocks": 1,
    "num_channels": 32,
    "num_simulations": 100,
    "data_dir": os.path.join(os.path.dirname(__file__), "data", "gomoku"),
}


def main():
    parser = argparse.ArgumentParser(description="AlphaZero 自我对弈训练")
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=train_args.get("parallel", True),
        help="默认并行自我对弈与批量推理。使用 --no-parallel 逐局串行运行。",
    )
    args = {**train_args, "parallel": parser.parse_args().parallel}
    game = Gomoku(board_size=board_size)
    trainer = AlphaZero(game, args)
    trainer.learn()


if __name__ == "__main__":
    main()
