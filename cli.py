from __future__ import annotations

import argparse
import json
from pathlib import Path

from .collect import collect_results
from .config import apply_overrides, load_config
from .evaluate import evaluate_one
from .preprocess import preprocess
from .train import train_one
from .extended_backbones import EXTENDED_BACKBONES


TRAINABLE = ["gru", "gcn_gru", "stid", "staeformer", "adformer",
             *EXTENDED_BACKBONES, "tailor"]


def _config(args) -> dict:
    return apply_overrides(load_config(args.dataset, args.config_dir), args.set or [])


def main() -> None:
    parser = argparse.ArgumentParser(prog="tailor")
    parser.add_argument("--config-dir", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("preprocess")
    prep.add_argument("--dataset", required=True)
    prep.add_argument("--output", default=None)
    prep.add_argument("--set", action="append", default=[])

    train = sub.add_parser("train")
    train.add_argument("--dataset", required=True)
    train.add_argument("--model", choices=TRAINABLE, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--processed", default=None)
    train.add_argument("--set", action="append", default=[])

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--dataset", required=True)
    evaluate.add_argument("--model", choices=["historical_average", *TRAINABLE], required=True)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--checkpoint", default=None)
    evaluate.add_argument("--processed", default=None)
    evaluate.add_argument("--set", action="append", default=[])

    run = sub.add_parser("run")
    run.add_argument("--dataset", required=True)
    run.add_argument("--skip-preprocess", action="store_true")
    run.add_argument("--set", action="append", default=[])

    collect = sub.add_parser("collect")
    collect.add_argument("--output-root", default="outputs")
    collect.add_argument("--destination", default=None)

    args = parser.parse_args()
    if args.command == "collect":
        print(collect_results(args.output_root, args.destination))
        return
    config = _config(args)
    if args.command == "preprocess":
        print(preprocess(config, args.output))
    elif args.command == "train":
        print(train_one(config, args.model, args.seed, args.processed))
    elif args.command == "evaluate":
        print(json.dumps(evaluate_one(config, args.model, args.seed, args.checkpoint, args.processed), indent=2))
    elif args.command == "run":
        processed = Path(config["data"]["processed_root"]) / f"{config['dataset']['name']}.npz"
        if not args.skip_preprocess or not processed.exists():
            preprocess(config, processed)
        evaluate_one(config, "historical_average", 0, processed_path=processed)
        for model in TRAINABLE:
            for seed in config["experiment"]["seeds"]:
                checkpoint = train_one(config, model, int(seed), processed)
                evaluate_one(config, model, int(seed), checkpoint, processed)


if __name__ == "__main__":
    main()
