from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agedti.config import load_config
from agedti.engine import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AGE-DTI.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--data_format", type=str, default=None, choices=["standard", "esp"])
    parser.add_argument("--split", type=str, default=None, choices=["random", "cold_drug", "cold_target", "cold_both", "cold", "cluster"])
    parser.add_argument("--esp_split", type=str, default=None, choices=["random", "cold", "cluster"])
    parser.add_argument("--target_feature_type", type=str, default=None, choices=["handcrafted", "esm2", "concat"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--num_hops", type=int, default=None)
    parser.add_argument("--state_type", type=str, default=None, choices=["identity", "gru", "transformer", "mamba", "pure_mamba", "mamba_lite"])
    parser.add_argument("--lambda_align", type=float, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.data_dir is not None:
        overrides.setdefault("data", {})["data_dir"] = args.data_dir
    if args.data_format is not None:
        overrides.setdefault("data", {})["format"] = args.data_format
    if args.split is not None:
        overrides.setdefault("split", {})["type"] = args.split
        if args.split in {"random", "cold", "cluster"}:
            overrides.setdefault("data", {})["esp_split"] = args.split
    if args.esp_split is not None:
        overrides.setdefault("data", {})["esp_split"] = args.esp_split
        overrides.setdefault("split", {})["type"] = args.esp_split
    if args.target_feature_type is not None:
        overrides.setdefault("features", {})["target_feature_type"] = args.target_feature_type
    if args.output_dir is not None:
        overrides.setdefault("train", {})["output_dir"] = args.output_dir
    if args.epochs is not None:
        overrides.setdefault("train", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides.setdefault("train", {})["batch_size"] = args.batch_size
    if args.hidden_dim is not None:
        overrides.setdefault("model", {})["hidden_dim"] = args.hidden_dim
    if args.num_hops is not None:
        overrides.setdefault("model", {})["num_hops"] = args.num_hops
    if args.state_type is not None:
        overrides.setdefault("model", {})["state_type"] = args.state_type
    if args.lambda_align is not None:
        overrides.setdefault("loss", {})["lambda_align"] = args.lambda_align

    cfg = load_config(args.config, overrides)
    train(cfg)


if __name__ == "__main__":
    main()
