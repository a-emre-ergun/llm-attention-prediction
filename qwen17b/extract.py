"""Hook-based extraction for Qwen3-1.7B (28 layers, hidden_size=2048, BF16 on GPU).

Captures only layers [2, 14, 26] via forward hooks (never stores all 28 attention
maps). Test and passkey splits are blocked until results/final_models.csv is
manually confirmed.
"""

import gc
import json
import os
import shutil
import time
from pathlib import Path

import torch

from dataset.make_passkey import is_correct
from dataset.utils import run_info, save_atomic
from evaluation.freeze import require_freeze_confirmed
from shared.config import CHUNK_CHARS, DATA_DIR, LAYERS, PASSKEY_DEPTHS, WINDOW
from shared.data import load_window, usable_files, window_path

MODEL_NAME_1_7B = "Qwen/Qwen3-1.7B"
DATA_DIR_1_7B = "data_1_7b"
DTYPE_1_7B = torch.bfloat16


def _plain_meta(obj):
    """Convert non-tensor metadata recursively to plain Python types (no TorchVersion/Path/numpy scalars)."""
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str.__str__(obj)
    if isinstance(obj, dict):
        return {str(k): _plain_meta(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain_meta(v) for v in obj]
    return str(obj)


def load_hooked_qwen(model_name=MODEL_NAME_1_7B, dtype=DTYPE_1_7B, device=None, layers=LAYERS):
    """Load Qwen3 with eager attention and lightweight hooks on `layers` only."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, attn_implementation="eager"
        )
        .to(device)
        .eval()
    )

    state = {"enabled": False, "H": {}, "A": {}}
    handles = []

    for L in layers:
        def pre_hook(_module, inputs, L=L):
            if state["enabled"]:
                state["H"][L] = inputs[0][0].detach().to(torch.float16).cpu()

        def attn_hook(_module, _inputs, output, L=L):
            if state["enabled"]:
                # Average over query heads immediately and move fp16 matrix to CPU.
                state["A"][L] = output[1][0].detach().float().mean(dim=0).to(torch.float16).cpu()

        handles.append(model.model.layers[L].register_forward_pre_hook(pre_hook))
        handles.append(model.model.layers[L].self_attn.register_forward_hook(attn_hook))

    return tok, model, state, handles, device


@torch.no_grad()
def extract_window(model, state, token_ids, device):
    """Run one 2048-token window and return CPU fp16 dicts {L: H}, {L: A}."""
    state["H"].clear()
    state["A"].clear()
    state["enabled"] = True
    try:
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        _ = model(ids, output_hidden_states=False, use_cache=False)
        H = dict(state["H"])
        A = dict(state["A"])
    finally:
        state["enabled"] = False
        state["H"].clear()
        state["A"].clear()
    return H, A


def sync_metadata_files(src_dir=DATA_DIR, dst_dir=DATA_DIR_1_7B, include_test_queries=False):
    """Copy manifest.csv and query JSONs from src_dir to dst_dir."""
    os.makedirs(dst_dir, exist_ok=True)
    names = ["manifest.csv", "queries_validation.json"]
    if include_test_queries:
        require_freeze_confirmed()
        names.append("queries_test.json")
    for name in names:
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)


def extract_splits(
    splits=("train", "validation"),
    src_dir=DATA_DIR,
    dst_dir=DATA_DIR_1_7B,
    model_name=MODEL_NAME_1_7B,
    dtype=DTYPE_1_7B,
    device=None,
    limit=None,
):
    """Extract H and A for the requested splits into dst_dir (resumable)."""
    splits = list(splits)
    if any(s in ("test", "passkey") for s in splits):
        require_freeze_confirmed()

    sync_metadata_files(
        src_dir=src_dir,
        dst_dir=dst_dir,
        include_test_queries=("test" in splits),
    )

    # Check if everything requested already exists before loading the 1.7B model.
    pending = {}
    for split in splits:
        os.makedirs(os.path.join(dst_dir, split), exist_ok=True)
        files = usable_files(src_dir, split)
        if limit is not None:
            files = files[:limit]
        todo = [p for p in files if not os.path.exists(os.path.join(dst_dir, split, os.path.basename(p)))]
        pending[split] = (files, todo)

    if all(len(todo) == 0 for _, todo in pending.values()):
        print(f"All requested splits {splits} already complete in {dst_dir}.", flush=True)
        return

    tok, model, state, handles, device = load_hooked_qwen(
        model_name=model_name, dtype=dtype, device=device
    )
    info = _plain_meta(run_info(model, device))
    print(f"Loaded {model_name} on {device} ({model.dtype}, {model.config._attn_implementation})", flush=True)

    try:
        for split in splits:
            all_files, todo = pending[split]
            print(f"\nSplit '{split}': {len(all_files) - len(todo)}/{len(all_files)} done, {len(todo)} to extract.", flush=True)
            if split == "passkey":
                _extract_passkey(all_files, dst_dir, tok, model, state, device, info, model_name)
                continue

            for idx_i, src_path in enumerate(todo, start=1):
                t0 = time.time()
                d = load_window(src_path)
                dst_path = os.path.join(dst_dir, split, os.path.basename(src_path))
                H, A = extract_window(model, state, d["token_ids"], device)
                payload = {
                    "split": str(split),
                    "idx": int(d["idx"]),
                    "title": str(d["title"]),
                    "url": str(d["url"]),
                    "chunk_start_char": int(d["chunk_start_char"]),
                    "window_start_char": int(d["window_start_char"]),
                    "window_end_char": int(d["window_end_char"]),
                    "chunk_chars": int(d.get("chunk_chars", CHUNK_CHARS)),
                    "model": str(model_name),
                    "layers": [int(x) for x in LAYERS],
                    **_plain_meta(info),
                    "token_ids": d["token_ids"].clone(),
                    "H": H,
                    "A": A,
                }
                save_atomic(payload, dst_path)
                del d, H, A, payload
                if idx_i == 1 or idx_i % 10 == 0 or idx_i == len(todo):
                    print(f"  {split} {idx_i}/{len(todo)} ({Path(src_path).stem}) {time.time() - t0:.2f}s", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _extract_passkey(all_files, dst_dir, tok, model, state, device, info, model_name):
    require_freeze_confirmed()
    res_path = os.path.join(dst_dir, "passkey_results.json")
    rep_path = os.path.join(dst_dir, "passkey_report.json")
    results = json.load(open(res_path, encoding="utf-8")) if os.path.exists(res_path) else {}

    for idx_i, src_path in enumerate(all_files, start=1):
        ex_id = Path(src_path).stem
        dst_path = os.path.join(dst_dir, "passkey", os.path.basename(src_path))
        if os.path.exists(dst_path) and ex_id in results:
            continue

        t0 = time.time()
        d = load_window(src_path)
        token_ids = d["token_ids"]
        H, A = extract_window(model, state, token_ids, device)

        with torch.no_grad():
            ids_gpu = token_ids.to(device=device, dtype=torch.long).unsqueeze(0)
            gen = model.generate(
                ids_gpu,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        answer = tok.decode(gen[0, WINDOW:], skip_special_tokens=True)
        key = int(d["key"])
        depth = int(d["depth"])
        correct = bool(is_correct(answer, key))

        payload = {
            "split": "passkey",
            "idx": int(d["idx"]),
            "title": str(d["title"]),
            "url": str(d["url"]),
            "chunk_start_char": int(d["chunk_start_char"]),
            "window_start_char": int(d["window_start_char"]),
            "window_end_char": int(d["window_end_char"]),
            "chunk_chars": int(d.get("chunk_chars", CHUNK_CHARS)),
            "model": str(model_name),
            "layers": [int(x) for x in LAYERS],
            **_plain_meta(info),
            "token_ids": token_ids.clone(),
            "H": H,
            "A": A,
            "key": int(key),
            "depth": int(depth),
            "needle_start": int(d["needle_start"]),
            "needle_end": int(d["needle_end"]),
            "digit_positions": [int(x) for x in d["digit_positions"]],
            "qwen_answer": str(answer),
            "qwen_1_7b_correct": bool(correct),
        }
        save_atomic(payload, dst_path)
        results[ex_id] = {
            "title": d["title"],
            "depth": depth,
            "key": key,
            "answer": answer,
            "correct": correct,
            "saved": True,
        }
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)

        del d, H, A, payload
        if idx_i == 1 or idx_i % 10 == 0 or idx_i == len(all_files):
            print(
                f"  passkey {idx_i}/{len(all_files)} ({ex_id}) depth={depth}% "
                f"correct={correct} ({time.time() - t0:.2f}s)",
                flush=True,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {}
    for depth in PASSKEY_DEPTHS:
        rs = [v for v in results.values() if int(v["depth"]) == depth]
        report[f"{depth}%"] = {
            "total": len(rs),
            "correct": sum(1 for v in rs if v["correct"]),
            "kept": len(rs),
        }
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("1.7B passkey report:", json.dumps(report), flush=True)
