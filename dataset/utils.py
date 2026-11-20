"""Model loading, window cutting, extraction and saving for building the dataset."""

import os
import random

import torch

from shared.config import (CHUNK_CHARS, EST_CHARS_PER_TOKEN, LAYERS, MODEL_NAME, SEED,
                           SKIP_FRAC, WINDOW)

MANIFEST_FIELDS = ["split", "idx", "status", "title", "url", "publication_date",
                   "n_chars", "chunk_start_char", "window_start_char", "window_end_char"]


def rng_for(*parts):
    """Deterministic RNG per task, e.g. rng_for("queries", "test", 7)."""
    return random.Random(f"{SEED}-" + "-".join(str(p) for p in parts))


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def cut_window(tok, text, rng, tries=30):
    """Cut a 2048-token window from the middle 50% of a book.

    Pick a random start character, tokenize CHUNK_CHARS characters, drop the
    first token (may be a partial word) and keep the next 2048. Retry if the
    window runs past the 75% mark.

    Reproduce with: tok(text[chunk_start_char : chunk_start_char + CHUNK_CHARS],
                        add_special_tokens=False)["input_ids"][1:2049]
    """
    n = len(text)
    lo, hi = int(n * SKIP_FRAC), int(n * (1 - SKIP_FRAC))
    need = (WINDOW + 1) * EST_CHARS_PER_TOKEN
    if hi - lo < need // 2:
        return None                                   # middle part too short
    for _ in range(tries):
        start = rng.randint(lo, max(lo, hi - need))
        enc = tok(text[start: start + CHUNK_CHARS], add_special_tokens=False,
                  return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        if len(ids) < WINDOW + 2:                     # one extra so the last token is complete
            continue
        end_char = start + offs[WINDOW][1]
        if end_char > hi:
            continue
        return {"ids": ids[1: WINDOW + 1],
                "chunk_start_char": start,
                "window_start_char": start + offs[1][0],
                "window_end_char": end_char}
    return None


def load_model():
    """Load Qwen3 with eager attention and hook the self-attention of LAYERS."""
    from transformers import AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float32, attn_implementation="eager").to(device).eval()
    captured = {}
    for L in LAYERS:
        def hook(module, inputs, output, L=L):
            captured[L] = output[1]                   # (1, 16, T, T) attention weights
        model.model.layers[L].self_attn.register_forward_hook(hook)
    return tok, model, captured, device


def run_info(model, device):
    """Library versions and model settings stored in every new file."""
    import transformers
    return {"torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "device": str(device),
            "dtype": str(model.dtype),
            "attn_implementation": model.config._attn_implementation}


@torch.no_grad()
def extract(model, captured, ids, device):
    """Run one window through Qwen. For each layer L:
    H = hidden_states[L], the input to layer L    -> (2048, 1024) fp16
    A = attention of layer L, mean over 16 heads  -> (2048, 2048) fp16"""
    captured.clear()
    out = model(torch.tensor([ids], device=device), output_hidden_states=True, use_cache=False)
    H = {L: out.hidden_states[L][0].to(torch.float16).cpu() for L in LAYERS}
    A = {L: captured[L][0].float().mean(dim=0).to(torch.float16).cpu() for L in LAYERS}
    captured.clear()
    return H, A


def save_atomic(obj, path):
    """Write to a temporary file and rename, so an interrupted run leaves no partial file."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

