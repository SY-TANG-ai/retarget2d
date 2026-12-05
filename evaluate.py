#!/usr/bin/env python
"""Evaluate reconstruction MSE on the validation or test split."""

import argparse
import json
import os
from types import SimpleNamespace

# Keep the same Windows/OpenMP workaround as train.py.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from tqdm import tqdm

from agent import get_training_agent
from common import config
from dataset import get_dataloader
from model import get_autoencoder


def load_checkpoint(net, path, device):
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    net.load_state_dict(state_dict)


def main():
    parser = argparse.ArgumentParser(description="Evaluate reconstruction MSE.")
    parser.add_argument("-n", "--name", choices=["skeleton", "view", "full"], default="full")
    parser.add_argument("--model-structure", choices=["cnn"], default="cnn")
    parser.add_argument("-c", "--checkpoint", required=True, help="Path to a model state_dict.")
    parser.add_argument("--phase", choices=["val", "test"], default="val")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--split-path", default=None)
    parser.add_argument("--meanpose", default=None)
    parser.add_argument("--stdpose", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=0, help="0 means all batches.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("-g", "--gpu-ids", type=int, default=0)
    parser.add_argument("--output", default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    # config.initialize expects the same small argument interface as train.py.
    config.initialize(
        SimpleNamespace(
            name=args.name,
            model_structure=args.model_structure,
            gpu_ids=args.gpu_ids,
            disable_triplet=True,
            use_footvel_loss=False,
        )
    )
    if args.data_dir is not None:
        config.data_dir = os.path.abspath(args.data_dir)
    if args.split_path is not None:
        config.split_path = os.path.abspath(args.split_path)
    if args.meanpose is not None:
        config.meanpose_path = os.path.abspath(args.meanpose)
    if args.stdpose is not None:
        config.stdpose_path = os.path.abspath(args.stdpose)
    config.batch_size = args.batch_size
    config.num_workers = args.num_workers

    net = get_autoencoder(config).to(config.device)
    load_checkpoint(net, args.checkpoint, config.device)
    agent = get_training_agent(config, net)

    loader = get_dataloader(
        args.phase, config, batch_size=args.batch_size, num_workers=args.num_workers
    )

    # Each reconstruction loss is already averaged over its output tensor.
    # Weight by batch size so a short final batch does not dominate the result.
    reconstruction_keys = ["rec" + name[6:] for name in agent.targets_name]
    totals = {key: 0.0 for key in reconstruction_keys}
    total_weight = 0

    net.eval()
    with torch.no_grad():
        for batch_index, data in enumerate(tqdm(loader, desc=args.phase)):
            _, losses = agent.val_func(data)
            batch_size = data["input1"].shape[0]
            for key in reconstruction_keys:
                totals[key] += float(losses[key].item()) * batch_size
            total_weight += batch_size
            if args.max_batches and batch_index + 1 >= args.max_batches:
                break

    if total_weight == 0:
        raise RuntimeError("No samples were evaluated.")

    mse_by_output = {
        key: value / total_weight for key, value in totals.items()
    }
    report = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "phase": args.phase,
        "mode": args.name,
        "model_structure": args.model_structure,
        "samples": total_weight,
        "batches": min(len(loader), args.max_batches) if args.max_batches else len(loader),
        "mse_by_output": mse_by_output,
        "reconstruction_mse": sum(mse_by_output.values()) / len(mse_by_output),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        output_path = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print("saved:", output_path)


if __name__ == "__main__":
    main()
