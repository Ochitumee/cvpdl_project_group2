"""BIGUS entry point: train or evaluate from the CLI.

All runtime knobs live on :class:`arguments.GeneralParams`. Pick the mode
with ``--mode train`` (default) or ``--mode eval``.
"""

import os
import sys
from argparse import ArgumentParser
from datetime import datetime

from arguments import GeneralParams
from trainer.trainer import GaussianTrainer


def main(argv=None):
    parser = ArgumentParser(
        description="BIGUS: Beam Integrated Gaussian Scattering for "
                    "Continuous Ultrasound View Synthesis."
    )
    gp = GeneralParams(parser)

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    cfg = gp.extract(args)

    if not cfg.data_dir or not os.path.isdir(cfg.data_dir):
        parser.error(
            f"--data_dir must point to a dataset directory containing "
            f"images/ (and poses.txt / mask.png if applicable). "
            f"Got: {cfg.data_dir!r}"
        )

    if cfg.mode == "eval" and not cfg.eval_model_path:
        parser.error(
            "--mode eval also requires --eval_model_path <model_epoch_NNN.pth>."
        )

    start = datetime.now()

    trainer = GaussianTrainer(cfg)
    if cfg.mode == "train":
        trainer.train()
    elif cfg.mode == "eval":
        trainer.evaluate()
    else:
        raise ValueError(f"Unknown mode '{cfg.mode}'. Expected 'train' or 'eval'.")

    print(f"Duration: {datetime.now() - start} (h:mm:ss)")


if __name__ == "__main__":
    main()
