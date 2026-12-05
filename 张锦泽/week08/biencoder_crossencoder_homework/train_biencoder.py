"""训练共享权重 Bi-Encoder，使用 MSE 拟合标签 0/1。"""

from common import training_parser, run_training


if __name__ == "__main__":
    run_training("biencoder", training_parser("biencoder").parse_args())
