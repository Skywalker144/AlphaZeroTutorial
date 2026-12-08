from extras.play import play
from tictactoe import TicTacToe
from train_tictactoe import train_args


def main():
    play(TicTacToe(), train_args, side_names=("X", "O"))


if __name__ == "__main__":
    main()
