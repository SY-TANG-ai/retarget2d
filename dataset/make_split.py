#!/usr/bin/env python
"""Create a reproducible train/val/test split from successful downloads."""

import argparse
import json
import os
import random
import re


def safe(value):
    return re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("_")


def load_successful_manifest(path):
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status") == "ok":
                records.append(record)
    return records


def scan_motion_root(path):
    combos = {}
    for combo_dir in sorted(os.listdir(path)):
        full_dir = os.path.join(path, combo_dir)
        if not os.path.isdir(full_dir) or "__" not in combo_dir:
            continue
        char, action = combo_dir.split("__", 1)
        windows = sorted(
            name for name in os.listdir(full_dir)
            if name.endswith(".npy")
        )
        if windows:
            combos[(char, action)] = windows
    return combos


def split_names(names, counts, rng):
    names = sorted(names)
    rng.shuffle(names)
    train_count, val_count, test_count = counts
    return {
        "train": sorted(names[:train_count]),
        "val": sorted(names[train_count:train_count + val_count]),
        "test": sorted(names[train_count + val_count:train_count + val_count + test_count]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="../data/download_manifest.jsonl")
    parser.add_argument("--motion-root", default="data/motion")
    parser.add_argument("--out", default="data/motion_split.json")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    records = load_successful_manifest(args.manifest)
    combos = scan_motion_root(args.motion_root)
    manifest_combos = {
        (safe(record["char"]),
         "{}_{}".format(safe(record["motion"]), record["motion_id"][:8]))
        for record in records
    }

    characters = sorted({char for char, _ in combos})
    actions = sorted({action for _, action in combos})
    if len(characters) < 10 or len(actions) < 10:
        raise RuntimeError("Too few usable characters/actions in {}".format(args.motion_root))

    rng = random.Random(args.seed)
    char_train = int(len(characters) * 0.8)
    char_val = (len(characters) - char_train) // 2
    action_train = int(len(actions) * 0.8)
    action_val = (len(actions) - action_train) // 2
    split = {
        "seed": args.seed,
        "source": os.path.abspath(args.manifest),
        "counts": {"characters": {}, "actions": {}},
        "characters": split_names(
            characters, (char_train, char_val, len(characters) - char_train - char_val), rng),
        "actions": split_names(
            actions, (action_train, action_val, len(actions) - action_train - action_val), rng),
    }
    split["counts"]["characters"] = {
        phase: len(names) for phase, names in split["characters"].items()
    }
    split["counts"]["actions"] = {
        phase: len(names) for phase, names in split["actions"].items()
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(split, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("successful records: {}".format(len(records)))
    print("manifest combinations: {}".format(len(manifest_combos)))
    print("usable combinations: {}".format(len(combos)))
    print("characters: {}".format(len(characters)))
    print("actions: {}".format(len(actions)))
    print("wrote: {}".format(os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
