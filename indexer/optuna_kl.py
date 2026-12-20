"""Resumable Optuna hyperparameter tuning for the KL neural indexer."""

import csv
import os
import shutil
import time

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState
import torch

from indexer.model import load_checkpoint
from indexer.train import seed_everything, train_kl
from shared.config import SEED


def export_study_csv(study, csv_path):
    """Export all Optuna trials of a study to CSV."""
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        "trial_number",
        "state",
        "val_recall",
        "best_epoch",
        "val_kl",
        "lr",
        "n_heads",
        "d_head",
        "weight_decay",
        "epochs",
        "duration_seconds",
    ]
    rows = []
    for t in study.trials:
        duration = None
        if t.datetime_start is not None and t.datetime_complete is not None:
            duration = round((t.datetime_complete - t.datetime_start).total_seconds(), 2)
        rows.append(
            {
                "trial_number": t.number,
                "state": t.state.name,
                "val_recall": t.value,
                "best_epoch": t.user_attrs.get("best_epoch"),
                "val_kl": t.user_attrs.get("best_val_kl"),
                "lr": t.params.get("lr"),
                "n_heads": t.params.get("n_heads"),
                "d_head": t.params.get("d_head"),
                "weight_decay": t.params.get("weight_decay"),
                "epochs": t.user_attrs.get("epochs"),
                "duration_seconds": duration,
            }
        )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _current_saved_best(ckpt_path):
    if not os.path.exists(ckpt_path):
        return -1.0
    _, info = load_checkpoint(ckpt_path, map_location="cpu")
    meta = info.get("metadata") or {}
    return float(meta.get("val_recall", -1.0))


def run_kl_optuna_study(
    layer,
    train_data,
    val_data,
    device,
    db_path,
    csv_path,
    best_ckpt_path,
    tmp_dir="checkpoints/optuna_tmp",
    max_trials=30,
    epochs=40,
    seed=SEED,
    n_startup_trials=5,
    n_warmup_steps=5,
    verbose=True,
    epoch_verbose=False,
):
    """Run or resume a single-layer Optuna KL study in SQLite."""
    for p in (db_path, csv_path, best_ckpt_path):
        parent = os.path.dirname(p)
        if parent:
            os.makedirs(parent, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    storage = f"sqlite:///{os.path.abspath(db_path)}"
    study_name = f"kl_indexer_L{layer}"
    pruner = MedianPruner(n_startup_trials=n_startup_trials, n_warmup_steps=n_warmup_steps)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=TPESampler(seed=seed),
        pruner=pruner,
        load_if_exists=True,
    )
    if len(study.trials) > 0:
        study.sampler = TPESampler(seed=seed + len(study.trials))

    finished_states = (TrialState.COMPLETE, TrialState.PRUNED)
    n_done = sum(1 for t in study.trials if t.state in finished_states)
    remaining = max(0, max_trials - n_done)

    if verbose:
        print(
            f"[Layer {layer}] Study '{study_name}': {n_done}/{max_trials} trials finished, "
            f"{remaining} remaining.",
            flush=True,
        )

    best_saved_recall = _current_saved_best(best_ckpt_path)
    completed_vals = [t.value for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    study_best = max(completed_vals) if completed_vals else -1.0
    if study_best > best_saved_recall + 1e-9:
        print(
            f"[Layer {layer}] WARNING: study best_value={study_best:.4f} exceeds saved checkpoint "
            f"({best_saved_recall:.4f}) at {best_ckpt_path}.",
            flush=True,
        )
    best_state = {"val_recall": max(best_saved_recall, study_best)}

    if remaining == 0:
        export_study_csv(study, csv_path)
        return study

    def objective(trial):
        lr = trial.suggest_float("lr", 3e-4, 1e-2, log=True)
        n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
        d_head = trial.suggest_categorical("d_head", [16, 32, 64])
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)

        trial.set_user_attr("epochs", epochs)
        tmp_ckpt = os.path.join(tmp_dir, f"L{layer}_trial{trial.number}.pt")
        t0 = time.time()

        try:
            res = train_kl(
                train_data=train_data,
                val_data=val_data,
                device=device,
                epochs=epochs,
                lr=lr,
                weight_decay=weight_decay,
                n_heads=n_heads,
                d_head=d_head,
                seed=seed,
                save_path=tmp_ckpt,
                metadata={"layer": layer, "trial_number": trial.number},
                trial=trial,
                verbose=epoch_verbose,
            )
        except optuna.TrialPruned:
            if os.path.exists(tmp_ckpt):
                os.remove(tmp_ckpt)
            if verbose:
                print(
                    f"[L{layer:2d} | T{trial.number:2d}] PRUNED    "
                    f"lr={lr:.4g} nh={n_heads} dh={d_head:2d} wd={weight_decay:.3g} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
            raise
        except Exception:
            if os.path.exists(tmp_ckpt):
                os.remove(tmp_ckpt)
            raise

        trial.set_user_attr("best_epoch", res["best_epoch"])
        trial.set_user_attr("best_val_kl", res["best_kl"])

        mark = ""
        if res["best_recall"] > best_state["val_recall"] and os.path.exists(tmp_ckpt):
            best_state["val_recall"] = res["best_recall"]
            shutil.copy2(tmp_ckpt, best_ckpt_path)
            mark = " *BEST*"
        if verbose:
            print(
                f"[L{layer:2d} | T{trial.number:2d}] COMPLETE  "
                f"lr={lr:.4g} nh={n_heads} dh={d_head:2d} wd={weight_decay:.3g} -> "
                f"val_recall={res['best_recall']:.4f} (ep {res['best_epoch']:2d}, {time.time() - t0:.1f}s){mark}",
                flush=True,
            )

        if os.path.exists(tmp_ckpt):
            os.remove(tmp_ckpt)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return res["best_recall"]

    def _on_trial_end(study_obj, _trial):
        export_study_csv(study_obj, csv_path)

    study.optimize(objective, n_trials=remaining, callbacks=[_on_trial_end])
    export_study_csv(study, csv_path)
    return study
