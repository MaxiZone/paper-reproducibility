"""Reproducible, tool-grouped model selection. This module never evaluates test.

Only the standard library is needed to prepare/verify/summarize a package.
Fold validation is used for selection, not an unbiased nested-CV score.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

MODELS = (
    "unet_simple",
    "resunet_resnet50",
    "unetpp_resnet50",
    "deeplabv3plus_resnet34",
    "deeplabv3plus_resnet50",
    "segformer_b2",
    "random_forest_pixel",
)
SEEDS = (1000, 1001, 1002, 1003, 1004)
GROUPS = ("T1", "T2", "T3", "T4")
EXPERIMENTS = ("bce_tversky",)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
VERSION = 2
# Explicit dependency set for the CV training path, not every shipped file.
# Update this set if training starts importing another local module.
TRAINING_CODE_FILES = frozenset(
    f"training/{relative}"
    for relative in (
        "__init__.py",
        "comparison.py",
        "requirements_publication.txt",
        "common/__init__.py",
        "common/data.py",
        "common/metrics.py",
        "common/random_forest_training.py",
        "common/simple_unet.py",
        "common/torch_models.py",
        "common/torch_training.py",
        "models.py",
        "train.py",
    )
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tool_group(stem):
    match = re.fullmatch(r"(T[1-4])\s+\(\d+\)", stem)
    if match is None:
        raise ValueError(f"Unknown tool identity: {stem!r}; do not guess grouping.")
    return match[1]


def inventory(data_root, split):
    folders = [Path(data_root) / split / kind for kind in ("Imagenes", "Mascaras")]
    mappings = []
    for folder in folders:
        mapping = {}
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                raise ValueError(f"Unexpected dataset entry: {path}")
            if path.stem in mapping:
                raise ValueError(f"Duplicate stem in {folder}: {path.stem}")
            mapping[path.stem] = path
        mappings.append(mapping)
    if not mappings[0] or mappings[0].keys() != mappings[1].keys():
        raise ValueError(f"Image/mask identities do not match in {split}")
    return [
        {
            "id": stem,
            "tool": tool_group(stem),
            "image": mappings[0][stem].relative_to(data_root).as_posix(),
            "mask": mappings[1][stem].relative_to(data_root).as_posix(),
            "image_sha256": sha256(mappings[0][stem]),
            "mask_sha256": sha256(mappings[1][stem]),
        }
        for stem in sorted(mappings[0])
    ]


def make_folds(records):
    if {r["tool"] for r in records} != set(GROUPS):
        raise ValueError("Expected four distinct tools T1, T2, T3, T4.")
    return [
        {
            "tool": tool,
            "train_ids": [r["id"] for r in records if r["tool"] != tool],
            "val_ids": [r["id"] for r in records if r["tool"] == tool],
        }
        for tool in GROUPS
    ]


def tasks(experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    models = MODELS
    return [
        {"experiment": experiment, "model": model, "fold": tool, "seed": seed}
        for model in models
        for tool in GROUPS
        for seed in SEEDS
    ]


def task_at(experiment, index):
    plan = tasks(experiment)
    if not 0 <= index < len(plan):
        raise ValueError(f"Task index {index} outside 0..{len(plan)-1}")
    return plan[index]


def training_args(task):
    args = ["--seed", str(task["seed"]), "--threshold", "0.5", "--tune-threshold"]
    if task["model"] == "random_forest_pixel":
        return args + ["--save-val-masks"]
    args += [
        "--batch-size",
        "2",
        "--epochs",
        "200",
        "--frozen-epochs",
        "0" if task["model"] == "unet_simple" else "10",
        "--lr",
        "0.0001",
        "--weight-decay",
        "0.01",
        "--encoder-lr-factor",
        "1.0",
        "--bce-weight",
        "0.5",
        "--tversky-weight",
        "0.5",
        "--tversky-alpha",
        "0.2",
        "--tversky-beta",
        "0.8",
        "--tversky-gamma",
        "1.0",
        "--augment",
        "--early-stopping-monitor",
        "val_f2_tuned",
        "--early-stopping-patience",
        "20",
        "--early-stopping-min-delta",
        "0.0001",
        "--min-epochs-before-stop",
        "20",
    ]
    if task["model"] == "segformer_b2":
        args += ["--decoder-segmentation-channels", "256"]
    return args


def prepare(data_root, destination):
    data_root, destination = Path(data_root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Use a new package directory: {destination}")
    records = inventory(data_root, "train")
    # Hash and seal holdout identities; do not inspect labels, compute metrics or copy test.
    test_records = inventory(data_root, "test")
    if len(records) != 130 or len(test_records) != 33:
        raise ValueError("Expected Recortadas: 130 train and 33 test images.")
    if {r["id"] for r in records} & {r["id"] for r in test_records}:
        raise ValueError("Train/test identities overlap.")
    hashes = [r["image_sha256"] for r in records + test_records]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate image content; inspect before splitting.")
    folds = make_folds(records)
    destination.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    code_files = []
    for relative in sorted(TRAINING_CODE_FILES):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source.parent / relative, target)
        code_files.append({"path": relative, "sha256": sha256(target)})
    for record in records:
        for kind in ("image", "mask"):
            target = destination / record[kind]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(data_root / record[kind], target)
    protocol = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "grouped_cv_model_selection_not_unbiased_nested_cv",
        "group_identity": "distinct_physical_tool_confirmed_by_user",
        "groups": list(GROUPS),
        "seeds": list(SEEDS),
        "models": list(MODELS),
        "selection": "mean_of_tool_means_of_seed_F2; equal tool weight; max wins; model name breaks exact ties",
        "checkpoint_and_threshold": "best validation F2 per fold, thresholds 0.00..1.00 step 0.01",
        "primary_experiment": "bce_tversky",
        "test_policy": "No test in CV package, checkpoint/threshold selection or early stopping.",
        "historical_test_exposure": True,
        "limitations": [
            "The 33 test images were used for selection in historical experiments.",
            "Test shares physical tools with train; not an unseen-tool test.",
            "Four tools, not 130 independent experimental units; seeds are repeated fits.",
            "CV validation chooses epochs and thresholds; its scores are selection scores.",
        ],
        "preprocessing": "unchanged grayscale 1-channel, float01; no resizing; padding excluded from loss/metrics",
        "segformer_variant": "SMP mit_b2 ImageNet, 1 input channel, decoder 256 (not canonical decoder 768)",
        "files": records,
        "folds": folds,
        "code_files": code_files,
        "tasks": {
            exp: [dict(task, argv=training_args(task)) for task in tasks(exp)]
            for exp in EXPERIMENTS
        },
    }
    write_json(destination / "publication_protocol.json", protocol)
    write_json(
        destination / "test_seal.json",
        {
            "role": "test_only_from_now_on; previously exposed; not a pristine confirmatory test",
            "files": test_records,
            "shares_tools_with_train": True,
        },
    )
    verify(destination)
    return protocol


def safe_path(root, relative):
    parts = PurePosixPath(relative)
    path = (root / relative).resolve()
    if parts.is_absolute() or ".." in parts.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe manifest path: {relative}")
    return path


def verify(root):
    root = Path(root).resolve()
    protocol = read_json(root / "publication_protocol.json")
    if protocol["version"] != VERSION:
        raise ValueError("Unsupported protocol version")
    if (root / "test").exists():
        raise ValueError("CV package must not contain test/.")
    records = protocol["files"]
    if len(records) != len({r["id"] for r in records}):
        raise ValueError("Duplicate identities in manifest")
    expected = set()
    for record in records:
        if tool_group(record["id"]) != record["tool"]:
            raise ValueError("Tool identity mismatch")
        for kind, folder in (("image", "Imagenes"), ("mask", "Mascaras")):
            relative = record[kind]
            path = safe_path(root, relative)
            if PurePosixPath(relative).parts[:2] != ("train", folder) or path.stem != record["id"]:
                raise ValueError("Only original train pairs may enter CV.")
            if sha256(path) != record[kind + "_sha256"]:
                raise ValueError(f"Dataset hash mismatch: {relative}")
            expected.add(relative)
    actual = {p.relative_to(root).as_posix() for p in (root / "train").rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Unexpected/missing training files")
    if protocol["folds"] != make_folds(records):
        raise ValueError("Fold definitions changed or overlap")
    # Old manifests listed tests, grid searches and other unused helpers.
    # Ignore those, but never silently omit a required training dependency.
    required_items = [
        item for item in protocol["code_files"] if item["path"] in TRAINING_CODE_FILES
    ]
    listed_paths = [item["path"] for item in required_items]
    missing = TRAINING_CODE_FILES - set(listed_paths)
    if missing or len(listed_paths) != len(set(listed_paths)):
        raise ValueError(f"Missing/duplicate training code entries in manifest: {sorted(missing)}")
    for item in required_items:
        if sha256(safe_path(root, item["path"])) != item["sha256"]:
            raise ValueError(f"Code changed after package preparation: {item['path']}")
    for experiment in EXPERIMENTS:
        if protocol["tasks"][experiment] != [
            dict(t, argv=training_args(t)) for t in tasks(experiment)
        ]:
            raise ValueError("Task definitions differ from the frozen protocol")
    return protocol


def materialize_fold(root, protocol, tool, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    fold = next(f for f in protocol["folds"] if f["tool"] == tool)
    index = {r["id"]: r for r in protocol["files"]}
    for split, key in (("train", "train_ids"), ("val", "val_ids")):
        for identity in fold[key]:
            for kind, folder in (("image", "Imagenes"), ("mask", "Mascaras")):
                source = root / index[identity][kind]
                target = destination / split / folder / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    return fold


def run(root, experiment, task_id, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    protocol = verify(root)
    task = task_at(experiment, task_id)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to mix results with a previous run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    # Fold copies live in the operating system's temporary directory.
    with tempfile.TemporaryDirectory(prefix="fausto-cv-fold-") as temporary:
        split_root = Path(temporary) / "fold_data"
        return _run_with_temporary_fold(root, protocol, task, task_id, output, split_root)


def _run_with_temporary_fold(root, protocol, task, task_id, output, split_root):
    fold = materialize_fold(root, protocol, task["fold"], split_root)
    args = training_args(task)
    for split in ("train", "val"):
        args += [
            f"--{split}-image-dir",
            str(split_root / split / "Imagenes"),
            f"--{split}-mask-dir",
            str(split_root / split / "Mascaras"),
        ]
    args += ["--output-dir", str(output / "model_output")]
    command = [sys.executable, str(root / "training/train.py"), "--model", task["model"], *args]
    write_json(
        output / "cv_run.json",
        {
            **task,
            "task_id": task_id,
            "fold_partition": fold,
            "protocol_sha256": sha256(root / "publication_protocol.json"),
            "scope": protocol["purpose"],
            "command": command,
            "fold_data_storage": "temporary_only_not_saved_in_results",
        },
    )
    shutil.copy2(root / "publication_protocol.json", output / "publication_protocol.json")
    with (output / "environment_requirements.txt").open("x", encoding="utf-8") as handle:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
    result = subprocess.run(command, cwd=root, check=False)
    write_json(output / "completion.json", {"exit_code": result.returncode})
    return result.returncode


def leaf(results, task):
    return (
        Path(results)
        / task["experiment"]
        / task["model"]
        / f"fold_{task['fold']}"
        / f"seed_{task['seed']}"
        / "cv"
    )


def summarize(root, results, destination, experiment):
    protocol = verify(root)
    digest = sha256(Path(root) / "publication_protocol.json")
    rows, missing = [], []
    for task in tasks(experiment):
        directory = leaf(results, task)
        needed = [
            directory / "completion.json",
            directory / "cv_run.json",
            directory / "model_output/selection_f2.json",
        ]
        if not all(p.is_file() for p in needed):
            missing.append(task)
            continue
        completion, metadata, selected = [read_json(p) for p in needed]
        if completion["exit_code"] != 0:
            missing.append(task)
            continue
        if metadata["protocol_sha256"] != digest or any(metadata[k] != v for k, v in task.items()):
            raise ValueError(f"Mixed protocol or misrouted result: {directory}")
        if not all(math.isfinite(float(selected[k])) for k in ("f2", "threshold")):
            raise ValueError(f"Nonfinite selection: {directory}")
        if not all(0 <= float(selected[k]) <= 1 for k in ("f2", "threshold")):
            raise ValueError(f"Selection outside [0, 1]: {directory}")
        checkpoint = safe_path(directory / "model_output", selected["checkpoint"])
        if not checkpoint.is_file():
            missing.append(task)
            continue
        metrics = selected["metrics"]
        rows.append(
            {
                **task,
                "f2": selected["f2"],
                "threshold": selected["threshold"],
                "epoch": selected.get("epoch"),
                "checkpoint": selected["checkpoint"],
                "metrics": metrics,
            }
        )
    summaries = []
    for model in dict.fromkeys(t["model"] for t in tasks(experiment)):
        model_rows = [r for r in rows if r["model"] == model]
        if len(model_rows) != len(GROUPS) * len(SEEDS):
            continue  # Never rank an incomplete model on easier folds/seeds.
        per_tool = {
            g: statistics.mean(r["f2"] for r in model_rows if r["fold"] == g) for g in GROUPS
        }
        per_seed = {
            str(s): statistics.mean(r["f2"] for r in model_rows if r["seed"] == s) for s in SEEDS
        }
        names = (
            "val_iou",
            "val_dice",
            "val_recall",
            "val_precision",
            "val_fnr",
            "val_fpr",
            "val_f2",
            "val_tuned_iou",
            "val_tuned_dice",
            "val_tuned_recall",
            "val_tuned_precision",
            "val_tuned_fnr",
            "val_tuned_fpr",
        )
        aggregates = {}
        for name in names:
            if all(name in r["metrics"] for r in model_rows):
                by_tool = {
                    g: statistics.mean(r["metrics"][name] for r in model_rows if r["fold"] == g)
                    for g in GROUPS
                }
                aggregates[name] = {
                    "mean_tool_means": statistics.mean(by_tool.values()),
                    "by_tool_mean_seeds": by_tool,
                }
        summaries.append(
            {
                "model": model,
                "mean_tool_f2": statistics.mean(per_tool.values()),
                "f2_by_tool_mean_seeds": per_tool,
                "f2_by_seed_mean_tools": per_seed,
                "sd_between_tool_means": statistics.stdev(per_tool.values()),
                "sd_between_seed_means": statistics.stdev(per_seed.values()),
                "secondary_metrics": aggregates,
            }
        )
    summaries.sort(key=lambda row: (-row["mean_tool_f2"], row["model"]))
    report = {
        "scope": protocol["purpose"],
        "experiment": experiment,
        "protocol_sha256": digest,
        "complete": not missing,
        "missing_or_failed": missing,
        "runs": rows,
        "ranking": summaries,
        "limitations": protocol["limitations"],
    }
    write_json(destination, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--data-root", required=True, type=Path)
    prepare_parser.add_argument("--destination", required=True, type=Path)
    for action in ("verify", "run", "summarize"):
        child = commands.add_parser(action)
        child.add_argument("--root", type=Path, default=Path.cwd())
        if action == "run":
            child.add_argument("--task-id", type=int, required=True)
            child.add_argument("--output", type=Path, required=True)
        if action == "summarize":
            child.add_argument("--results", type=Path, required=True)
            child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        protocol = prepare(args.data_root, args.destination)
        print(
            json.dumps(
                {
                    "package": str(args.destination),
                    "folds": [
                        {"tool": f["tool"], "train": len(f["train_ids"]), "val": len(f["val_ids"])}
                        for f in protocol["folds"]
                    ],
                    "primary_tasks": 140,
                },
                indent=2,
            )
        )
    elif args.action == "verify":
        verify(args.root)
        print("Verified: train-only grouped CV, unchanged code/data/protocol.")
    elif args.action == "run":
        return run(args.root, "bce_tversky", args.task_id, args.output)
    elif args.action == "summarize":
        report = summarize(args.root, args.results, args.output, "bce_tversky")
        print(f"Completed {len(report['runs'])}; missing/failed {len(report['missing_or_failed'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
