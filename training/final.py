"""Select duration on T1 at fixed F2@0.5, then refit all 130 development images."""

from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import comparison as cv
from training import refit

MODEL, SEED = (refit.MODEL, refit.SEED)
PROTOCOL = "final_two_phase_protocol.json"
LOCK = refit.LOCK
MIN_SELECTION_EPOCH = 20
MIN_UNFROZEN_EPOCHS = 10
REQUIRED = tuple(
    (
        "training/" + n
        for n in (
            "__init__.py",
            "comparison.py",
            "refit.py",
            "final.py",
            "final_training_config.json",
            "requirements_publication.txt",
            "common/__init__.py",
            "common/data.py",
            "common/metrics.py",
            "common/simple_unet.py",
            "common/torch_models.py",
            "common/torch_training.py",
            "models.py",
            "train.py",
        )
    )
)


def minimum_selection_epoch(config):
    """Inclusive epoch after at least ten complete unfrozen epochs (11..20 normally)."""
    return max(MIN_SELECTION_EPOCH, int(config["frozen_epochs"]) + MIN_UNFROZEN_EPOCHS)


def selection_argv(config):
    argv = []
    for key in refit.TRAIN_KEYS:
        if key == "loss":
            continue
        value = config[key]
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            elif key == "augment":
                argv.append("--no-augment")
        else:
            argv.extend([flag, str(value)])
    return argv + [
        "--seed",
        str(SEED),
        "--threshold",
        "0.5",
        "--threshold-grid",
        "0.5",
        "--epochs",
        "200",
        "--early-stopping-monitor",
        "val_f2",
        "--early-stopping-patience",
        "20",
        "--early-stopping-min-delta",
        "0.0001",
        "--min-epochs-before-stop",
        str(minimum_selection_epoch(config)),
        "--min-epoch-for-f2-selection",
        str(minimum_selection_epoch(config)),
        "--lr-scheduler",
        "plateau",
        "--lr-patience",
        "6",
        "--lr-factor",
        "0.5",
        "--lr-cooldown",
        "0",
        "--min-lr",
        "1e-7",
        "--checkpoint-policy",
        "f2",
        "--no-tune-threshold",
    ]


def prepare(data_root, destination):
    data_root, destination = (Path(data_root).resolve(), Path(destination).resolve())
    if destination.exists():
        raise FileExistsError("Use a new package; do not overwrite prior protocols")
    source = Path(__file__).resolve().parents[1]
    base = cv.read_json(source / "training/final_training_config.json")
    records = cv.inventory(data_root, "train")
    if len(records) != 130 or len({r["image_sha256"] for r in records}) != 130:
        raise ValueError("Expected 130 distinct development images")
    fold = next((f for f in cv.make_folds(records) if f["tool"] == "T1"))
    if (len(fold["train_ids"]), len(fold["val_ids"])) != (99, 31):
        raise ValueError("Expected 99 development train / 31 T1 validation")
    source = Path(__file__).resolve().parents[1]
    code = []
    for relative in REQUIRED:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
        code.append(dict(path=relative, sha256=cv.sha256(target)))
    for r in records:
        for kind in ("image", "mask"):
            target = destination / r[kind]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(data_root / r[kind], target)
    protocol = dict(
        version=3,
        stage="two_phase_fixed_f2_05",
        model=MODEL,
        seed=SEED,
        created_utc=datetime.now(timezone.utc).isoformat(),
        threshold=0.5,
        test_used=False,
        files=records,
        folds=[fold],
        code_files=code,
        training_base=base,
        selection_argv=selection_argv(base),
        phase1=dict(
            n_train=99,
            n_val=31,
            validation_tool="T1",
            monitor="val_f2",
            threshold=0.5,
            tune_threshold=False,
            max_epochs=200,
            patience=20,
            min_delta=0.0001,
            scheduler="ReduceLROnPlateau(mode=max)",
            scheduler_patience=6,
            scheduler_factor=0.5,
            min_epochs_before_stop=minimum_selection_epoch(base),
            min_epoch_for_f2_selection=minimum_selection_epoch(base),
            minimum_unfrozen_epochs=MIN_UNFROZEN_EPOCHS,
            patience_baseline="first eligible epoch; ignore earlier scores",
        ),
        phase2=dict(
            n_train=130,
            n_val=0,
            initialization="fresh ImageNet and seeded decoder",
            epochs="best eligible checkpoint epoch from phase1, not stopping epoch",
            scheduler="replay actual base LR used in phase1 through selected epoch",
            early_stopping=False,
            threshold=0.5,
        ),
        source=dict(seed_rule="DeepLab seed 2048 fixed by the published development selection"),
        reference="Goodfellow, Bengio & Courville, Deep Learning (2016), section 7.8, algorithm 7.2",
        limitations=[
            "Selection eligibility floor is a project design constraint, not a literature guarantee of better performance.",
            "Revision follows inspection of historical test 22251; this test is not a new blind confirmatory sample.",
            "Epoch count, not optimizer update count, is transferred (49 vs 65 batches/epoch).",
            "F2 prioritizes recall; it does not minimize morphological error.",
            "Known T1 validation is for selection, not an independent final estimate.",
            "Historical test was previously examined and shares tools with development.",
            "A duration transferred to more data is not guaranteed to be optimal.",
        ],
    )
    cv.write_json(destination / PROTOCOL, protocol)
    verify(destination)
    return protocol


def verify(root):
    root = Path(root).resolve()
    p = cv.read_json(root / PROTOCOL)
    if (p["version"], p["stage"], p["model"], p["seed"], p["threshold"], p["test_used"]) != (
        3,
        "two_phase_fixed_f2_05",
        MODEL,
        SEED,
        0.5,
        False,
    ):
        raise ValueError("Wrong two-phase protocol")
    if (root / "test").exists():
        raise ValueError("test/ must not be present")
    for r in p["files"]:
        for kind, folder in (("image", "Imagenes"), ("mask", "Mascaras")):
            path = cv.safe_path(root, r[kind])
            if path.relative_to(root).parts[:2] != ("train", folder):
                raise ValueError("Only train paths allowed")
    if len(p["files"]) != 130 or cv.inventory(root, "train") != p["files"]:
        raise ValueError("Development dataset changed")
    fold = next((f for f in cv.make_folds(p["files"]) if f["tool"] == "T1"))
    if p["folds"] != [fold] or (len(fold["train_ids"]), len(fold["val_ids"])) != (99, 31):
        raise ValueError("Wrong T1 partition")
    if p["selection_argv"] != selection_argv(p["training_base"]):
        raise ValueError("Selection must use F2@0.5 without threshold tuning")
    minimum = minimum_selection_epoch(p["training_base"])
    if (
        p["phase1"].get("min_epoch_for_f2_selection") != minimum
        or p["phase1"].get("min_epochs_before_stop") != minimum
        or p["phase1"].get("minimum_unfrozen_epochs") != MIN_UNFROZEN_EPOCHS
    ):
        raise ValueError("Wrong minimum eligible selection epoch / unfrozen duration")
    if sorted((r["path"] for r in p["code_files"])) != sorted(REQUIRED):
        raise ValueError("Wrong runtime dependency list")
    for r in p["code_files"]:
        if cv.sha256(cv.safe_path(root, r["path"])) != r["sha256"]:
            raise ValueError("Runtime code changed: " + r["path"])
    return p


def lr_plan(history, epoch, config):
    if not history or [int(r["epoch"]) for r in history] != list(range(1, len(history) + 1)):
        raise ValueError("Nonsequential history")
    if not 1 <= epoch <= len(history) <= 200:
        raise ValueError("Invalid selected epoch")
    result = [
        (
            config["lr"]
            if e == 1
            else (
                config["lr"] * config["unfrozen_lr_factor"]
                if e == config["frozen_epochs"] + 1
                else float(history[e - 2]["lr"])
            )
        )
        for e in range(1, epoch + 1)
    ]
    if not all((math.isfinite(v) and 0 < v <= config["lr"] for v in result)):
        raise ValueError("Invalid learning rate")
    return result


def freeze_selection(root, output):
    """Called only after a successful phase-1 process; verify the actual checkpoint."""
    root, output = (Path(root).resolve(), Path(output).resolve())
    p = verify(root)
    folder = output / "model_output"
    selected = cv.read_json(folder / "selection_f2.json")
    config = cv.read_json(folder / "config.json")
    a = config["args"]
    if any((a[k] != p["training_base"][k] for k in refit.TRAIN_KEYS)):
        raise ValueError("Phase-1 training settings differ from protocol")
    if (
        a["seed"],
        a["threshold"],
        a["tune_threshold"],
        a["early_stopping_monitor"],
        a["lr_scheduler"],
    ) != (SEED, 0.5, False, "val_f2", "plateau"):
        raise ValueError("Wrong phase-1 selection configuration")
    if selected["threshold"] != 0.5 or selected["threshold_grid"] != [0.5]:
        raise ValueError("An auto-tuned threshold is forbidden")
    if selected["checkpoint"] != f"best_f2_{MODEL}.pth":
        raise ValueError("Wrong selected checkpoint")
    with (folder / "history.csv").open(encoding="utf-8-sig", newline="") as f:
        history = list(csv.DictReader(f))
    epoch = selected["epoch"]
    minimum = minimum_selection_epoch(p["training_base"])
    if (
        not isinstance(epoch, int)
        or epoch < minimum
        or a.get("min_epoch_for_f2_selection") != minimum
        or (selected.get("min_epoch_for_f2_selection") != minimum)
    ):
        raise ValueError("Checkpoint is not eligible: minimum selection epoch violated")
    plan = lr_plan(history, epoch, p["training_base"])
    best, best_epoch = (-math.inf, None)
    for row in history:
        if not all((math.isfinite(float(row[k])) for k in ("train_loss", "val_loss"))):
            raise ValueError("Nonfinite phase-1 loss")
        score = float(row["val_f2"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid F2 history")
        if int(row["epoch"]) < minimum:
            continue
        if score > best + 0.0001:
            best, best_epoch = (score, int(row["epoch"]))
    if best_epoch != epoch or not math.isclose(best, selected["f2"], abs_tol=1e-10):
        raise ValueError("Selected epoch/F2 disagrees with history")
    metrics = selected["metrics"]
    tp, fp, fn = (float(metrics["val_" + key]) for key in ("tp", "fp", "fn"))
    denominator = 5 * tp + fp + 4 * fn
    if denominator <= 0 or not math.isclose(best, 5 * tp / denominator, abs_tol=1e-07):
        raise ValueError("F2/pixel counts disagree")
    import torch

    checkpoint = folder / selected["checkpoint"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if (
        payload["epoch"],
        payload["model_name"],
        payload["train_args"]["seed"],
        payload["threshold"],
    ) != (epoch, MODEL, SEED, 0.5) or payload["train_args"]["tune_threshold"]:
        raise ValueError("Checkpoint identity/threshold mismatch")
    names = ["selection_f2.json", "history.csv", "config.json", checkpoint.name]
    hashes = {name: cv.sha256(folder / name) for name in names}
    lock = dict(
        version=3,
        stage="two_phase_refit_all_130",
        model=MODEL,
        seed=SEED,
        protocol_sha256=cv.sha256(root / PROTOCOL),
        test_used=False,
        n_train=130,
        n_val=0,
        epochs=epoch,
        threshold=0.5,
        threshold_rule="fixed_0.5_in_both_phases",
        lr_plan=plan,
        training_config=refit.configuration(p["training_base"], epoch),
        phase1_stopped_epoch=len(history),
        selected_validation_f2=best,
        phase1_artifacts=hashes,
        min_epoch_for_f2_selection=minimum,
        minimum_unfrozen_epochs=MIN_UNFROZEN_EPOCHS,
        selected_unfrozen_epochs=epoch - p["training_base"]["frozen_epochs"],
        duration_rule="best eligible F2@0.5 epoch; min_delta=1e-4; not stopping epoch",
        limitations=p["limitations"],
    )
    cv.write_json(output / LOCK, lock)
    cv.write_json(
        output / "completion.json",
        dict(
            exit_code=0,
            stage="phase1_selection",
            model=MODEL,
            seed=SEED,
            test_used=False,
            protocol_sha256=cv.sha256(root / PROTOCOL),
            selected_epoch=epoch,
            stopped_epoch=len(history),
            reached_epoch_cap=len(history) == 200,
            threshold=0.5,
            artifacts=hashes,
            selection_lock_sha256=cv.sha256(output / LOCK),
        ),
    )
    print(
        f"LOCKED: best epoch={epoch}; phase1 stopped at={len(history)}; F2@0.5={best:.6f}",
        flush=True,
    )
    return lock


def verify_lock(root, lock_path):
    p = verify(root)
    lock = cv.read_json(lock_path)
    if (
        lock["version"],
        lock["stage"],
        lock["model"],
        lock["seed"],
        lock["threshold"],
        lock["test_used"],
    ) != (3, "two_phase_refit_all_130", MODEL, SEED, 0.5, False):
        raise ValueError("Wrong phase-2 lock")
    if lock["protocol_sha256"] != cv.sha256(Path(root) / PROTOCOL):
        raise ValueError("Lock comes from a different package")
    if (lock["n_train"], lock["n_val"]) != (130, 0):
        raise ValueError("Final refit must use all 130 without validation")
    epoch = lock["epochs"]
    minimum = minimum_selection_epoch(p["training_base"])
    if not isinstance(epoch, int) or not minimum <= epoch <= lock["phase1_stopped_epoch"] <= 200:
        raise ValueError("Invalid locked duration")
    if (
        lock.get("min_epoch_for_f2_selection") != minimum
        or lock.get("minimum_unfrozen_epochs") != MIN_UNFROZEN_EPOCHS
        or lock.get("selected_unfrozen_epochs") != epoch - p["training_base"]["frozen_epochs"]
    ):
        raise ValueError("Wrong locked selection eligibility")
    if lock["training_config"] != refit.configuration(p["training_base"], epoch):
        raise ValueError("Refit configuration changed")
    plan = lock["lr_plan"]
    if len(plan) != epoch or not all(
        (math.isfinite(v) and 0 < v <= p["training_base"]["lr"] for v in plan)
    ):
        raise ValueError("Invalid locked LR plan")
    return lock


def verify_selection(root, output):
    output = Path(output).resolve()
    lock = verify_lock(root, output / LOCK)
    done = cv.read_json(output / "completion.json")
    if done["exit_code"] != 0 or done["selection_lock_sha256"] != cv.sha256(output / LOCK):
        raise ValueError("Phase 1 incomplete or lock changed")
    if done["artifacts"] != lock["phase1_artifacts"]:
        raise ValueError("Phase-1 artifacts differ from lock")
    for name, digest in done["artifacts"].items():
        if cv.sha256(cv.safe_path(output / "model_output", name)) != digest:
            raise ValueError("Phase-1 artifact changed: " + name)
    return lock


def select(root, output):
    root, output = (Path(root).resolve(), Path(output).resolve())
    p = verify(root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to mix with a previous selection")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / PROTOCOL, output / PROTOCOL)
    with tempfile.TemporaryDirectory(prefix="fausto-final-selection-") as tmp:
        split = Path(tmp) / "fold_data"
        fold = cv.materialize_fold(root, p, "T1", split)
        argv = list(p["selection_argv"])
        for role in ("train", "val"):
            argv += [
                f"--{role}-image-dir",
                str(split / role / "Imagenes"),
                f"--{role}-mask-dir",
                str(split / role / "Mascaras"),
            ]
        argv += ["--output-dir", str(output / "model_output")]
        command = [sys.executable, str(root / "training/train.py"), "--model", MODEL, *argv]
        cv.write_json(
            output / "run.json",
            dict(
                model=MODEL,
                seed=SEED,
                stage="phase1_selection",
                protocol_sha256=cv.sha256(root / PROTOCOL),
                command=command,
                fold_partition=fold,
                test_used=False,
                threshold=0.5,
                tune_threshold=False,
            ),
        )
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode:
            cv.write_json(output / "completion.json", dict(exit_code=result.returncode))
            return result.returncode
    freeze_selection(root, output)
    return 0


def train_final(root, lock_path, output):
    lock = verify_lock(root, lock_path)
    verified = verify_selection(root, Path(lock_path).resolve().parent)
    if verified != lock:
        raise ValueError("Lock differs from the verified phase-1 selection")
    return refit.train_locked(root, output, lock, lock_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    for name in ("verify", "select", "verify-selection", "refit"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path.cwd())
        if name in ("select", "refit"):
            p.add_argument("--output", type=Path, required=True)
        if name == "verify-selection":
            p.add_argument("--selection-dir", type=Path, required=True)
        if name == "refit":
            p.add_argument("--lock", type=Path, required=True)
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a.data_root, a.destination)
        print("Prepared two phases: select F2@0.5 on 99/31, then refit all 130. No test.")
    elif a.action == "verify":
        protocol = verify(a.root)
        minimum = minimum_selection_epoch(protocol["training_base"])
        print(
            f"Verified portable v3: 130 train pairs, fixed F2@0.5, selection epoch >= {minimum}, at least {MIN_UNFROZEN_EPOCHS} unfrozen epochs; runtime only, no test required."
        )
    elif a.action == "verify-selection":
        verify_selection(a.root, a.selection_dir)
        print("Verified phase-1 completion, weights, metadata and lock.")
    elif a.action == "select":
        return select(a.root, a.output)
    else:
        return train_final(a.root, a.lock, a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
