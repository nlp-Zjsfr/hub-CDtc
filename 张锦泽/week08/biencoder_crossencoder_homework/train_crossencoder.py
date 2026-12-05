"""训练 Cross-Encoder：句对共同编码，使用两类交叉熵。"""

from common import training_parser, run_training


if __name__ == "__main__":
    run_training("crossencoder", training_parser("crossencoder").parse_args())
