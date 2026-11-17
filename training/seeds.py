"""Train DeepLab and SegFormer across 150 seeds using T1 for validation."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import comparison as cv

MODELS = ("segformer_b2", "deeplabv3plus_resnet34")
SEEDS = tuple(range(2000, 2150))
VALIDATION_TOOL = "T1"
PROTOCOL = "final_seeds_protocol.json"
VERSION = 2
REQUIRED = tuple(
    (
        "training/" + name
        for name in (
            "__init__.py",
            "seeds.py",
            "comparison.py",
            "models.py",
            "train.py",
            "requirements_publication.txt",
            "common/__init__.py",
            "common/data.py",
            "common/metrics.py",
            "common/simple_unet.py",
            "common/torch_models.py",
            "common/torch_training.py",
        )
    )
)


def tasks():
    return [
        dict(model=m, seed=s, fold=VALIDATION_TOOL, experiment="bce_tversky")
        for m in MODELS
        for s in SEEDS
    ]


def task_at(index):
    if not 0 <= index < len(tasks()):
        raise ValueError("Task id outside 0..299")
    return tasks()[index]


def selection_args(task):
    return cv.training_args(task) + ["--checkpoint-policy", "f2"]


def prepare(data_root, destination):
    data_root, destination = (Path(data_root).resolve(), Path(destination).resolve())
    if destination.exists():
        raise FileExistsError(f"Use a new package: {destination}")
    records = cv.inventory(data_root, "train")
    if len(records) != 130:
        raise ValueError("Expected the 130 original train images")
    if len({r["image_sha256"] for r in records}) != 130:
        raise ValueError("Duplicate image content")
    fold = next((f for f in cv.make_folds(records) if f["tool"] == VALIDATION_TOOL))
    if (len(fold["train_ids"]), len(fold["val_ids"])) != (99, 31):
        raise ValueError("Expected 99 train / 31 T1 validation")
    source = Path(__file__).resolve().parents[1]
    destination.mkdir(parents=True)
    code_files = []
    for relative in REQUIRED:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
        code_files.append(dict(path=relative, sha256=cv.sha256(target)))
    for record in records:
        for kind in ("image", "mask"):
            target = destination / record[kind]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(data_root / record[kind], target)
    protocol = dict(
        version=VERSION,
        created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="finalist_variability_on_fixed_T1",
        models=list(MODELS),
        seeds=list(SEEDS),
        validation_tool=VALIDATION_TOOL,
        files=records,
        folds=[fold],
        code_files=code_files,
        tasks=[dict(t, argv=selection_args(t)) for t in tasks()],
        storage="only best_f2 per selection fit; no optimizer state; no persistent fold_data",
        test_policy="not read or copied; test must not select seeds, architecture, threshold or epoch",
        limitations=[
            "T1 validation already examined; selection scores, not independent performance.",
            "Best of 150 is optimistic; seed variability conditional on fixed train/validation data.",
            "Best seed on 99 images need not be best on 130; threshold transfer is an assumption.",
            "Historical 33-image test already exposed and shares physical tools with development.",
            "This is a fixed-tool validation seed study, not 150 cross-validations or new tools.",
        ],
    )
    cv.write_json(destination / PROTOCOL, protocol)
    verify(destination)
    return protocol


def verify(root):
    root = Path(root).resolve()
    p = cv.read_json(root / PROTOCOL)
    if p["version"] != VERSION or p["models"] != list(MODELS) or p["seeds"] != list(SEEDS):
        raise ValueError("Unsupported or altered model/seed protocol")
    if (root / "test").exists():
        raise ValueError("Package must not contain test/")
    if p["validation_tool"] != VALIDATION_TOOL:
        raise ValueError("Validation tool changed")
    records = p["files"]
    if len(records) != 130 or len({r["id"] for r in records}) != 130:
        raise ValueError("Expected 130 unique development images")
    expected = set()
    for r in records:
        if cv.tool_group(r["id"]) != r["tool"]:
            raise ValueError("Tool mismatch")
        for kind, folder in [("image", "Imagenes"), ("mask", "Mascaras")]:
            path = cv.safe_path(root, r[kind])
            if path.relative_to(root).parts[:2] != ("train", folder) or path.stem != r["id"]:
                raise ValueError("Only original train pairs allowed")
            if cv.sha256(path) != r[kind + "_sha256"]:
                raise ValueError("Dataset hash mismatch")
            expected.add(r[kind])
    actual = {f.relative_to(root).as_posix() for f in (root / "train").rglob("*") if f.is_file()}
    if actual != expected:
        raise ValueError("Unexpected/missing data")
    fold = next((f for f in cv.make_folds(records) if f["tool"] == VALIDATION_TOOL))
    if p["folds"] != [fold] or (len(fold["train_ids"]), len(fold["val_ids"])) != (99, 31):
        raise ValueError("Partitions altered")
    listed = [r["path"] for r in p["code_files"]]
    if set(listed) != set(REQUIRED) or len(listed) != len(set(listed)):
        raise ValueError("Missing/duplicate training dependency")
    for item in p["code_files"]:
        if cv.sha256(cv.safe_path(root, item["path"])) != item["sha256"]:
            raise ValueError(f"Code changed: {item['path']}")
    if p["tasks"] != [dict(t, argv=selection_args(t)) for t in tasks()]:
        raise ValueError("Task configuration changed")
    return p


def new_output(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing overwrite: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def run_selection(root, task_id, output):
    root = Path(root).resolve()
    p = verify(root)
    task = task_at(task_id)
    output = new_output(output)
    with tempfile.TemporaryDirectory(prefix="fausto-seed-fold-") as temp:
        split = Path(temp) / "fold_data"
        fold = cv.materialize_fold(root, p, VALIDATION_TOOL, split)
        argv = selection_args(task)
        for role in ("train", "val"):
            argv += [
                f"--{role}-image-dir",
                str(split / role / "Imagenes"),
                f"--{role}-mask-dir",
                str(split / role / "Mascaras"),
            ]
        argv += ["--output-dir", str(output / "model_output")]
        command = [sys.executable, str(root / "training/train.py"), "--model", task["model"], *argv]
        cv.write_json(
            output / "run.json",
            dict(
                **task,
                stage="selection",
                task_id=task_id,
                protocol_sha256=cv.sha256(root / PROTOCOL),
                fold_partition=fold,
                command=command,
                fold_data_storage="temporary_only",
                test_used=False,
            ),
        )
        shutil.copy2(root / PROTOCOL, output / PROTOCOL)
        with (output / "environment_requirements.txt").open("x", encoding="utf-8") as f:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode:
            cv.write_json(output / "completion.json", dict(exit_code=result.returncode))
            return result.returncode
        selected = cv.read_json(output / "model_output/selection_f2.json")
        checkpoint = cv.safe_path(output / "model_output", selected["checkpoint"])
        import torch

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        if (
            payload["epoch"] != selected["epoch"]
            or payload["train_args"]["seed"] != task["seed"]
            or payload["model_name"] != task["model"]
        ):
            raise ValueError("Checkpoint identity/epoch mismatch")
        if not math.isclose(payload["threshold"], selected["threshold"], abs_tol=1e-07):
            raise ValueError("Checkpoint threshold mismatch")
        if "optimizer_state" in payload:
            raise ValueError("Unexpected optimizer archive")
        files = ["selection_f2.json", "history.csv", "config.json", checkpoint.name]
        cv.write_json(
            output / "completion.json",
            dict(
                exit_code=0,
                test_used=False,
                artifacts={name: cv.sha256(output / "model_output" / name) for name in files},
            ),
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--data-root", type=Path, required=True)
    prepare_parser.add_argument("--destination", type=Path, required=True)
    for action in ("verify", "run"):
        command = sub.add_parser(action)
        command.add_argument("--root", type=Path, required=True)
        if action == "run":
            command.add_argument("--task-id", type=int, required=True)
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data_root, args.destination)
    elif args.action == "verify":
        verify(args.root)
    else:
        return run_selection(args.root, args.task_id, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
