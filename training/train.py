"""Train one of the seven paper models on explicit train/validation directories."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.models import MODELS


def train(model, argv):
    if model == "random_forest_pixel":
        from training.common.random_forest_training import train_main

        return train_main(argv)
    from training.common.torch_training import train_main

    return train_main(MODELS[model], argv)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", choices=(*MODELS, "random_forest_pixel"), required=True)
    options, arguments = parser.parse_known_args()
    return train(options.model, arguments)


if __name__ == "__main__":
    raise SystemExit(main())
