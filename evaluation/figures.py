"""Step 7 & 8: Generate all final report tables (CSV + LaTeX) and single-column PDF figures.

Reads only saved evaluation CSVs, training logs, and frozen RF models; never opens
test or passkey .pt files.
"""

import gc
import json
import os
import re
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, ttest_rel, wilcoxon

from shared.config import LAYERS, SEED

matplotlib.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

FIG_DIR = Path("results/figures")
SLIDE_FIG_DIR = FIG_DIR / "slides"
TAB_DIR = Path("results/tables")
EVAL_DIR = Path("results/final_eval")

METHOD_LABELS = {
    "nearest_k": "Nearest-k",
    "logreg_pos": "LogReg (pos)",
    "svm_pos": "Linear SVM (pos)",
    "rf_pos": "Random Forest (pos)",
    "logreg_all": "LogReg (all)",
    "svm_all": "Linear SVM (all)",
    "rf_all": "Random Forest (all)",
    "rf_best": "Random Forest (all)",
    "logreg_best": "LogReg",
    "svm_best": "Linear SVM",
    "neural_kl": "KL Indexer",
    "neural_bce": "BCE Indexer",
    "qwen_attention": "Qwen Attention",
}

FEATURE_LABELS = {
    "log_distance": "Log distance",
    "rel_key_pos": "Key position",
    "is_first": "First token",
    "cos_sim": "Cosine similarity",
    "key_norm": "Key norm",
}

FEATURE_SET_LABELS = {
    "-": "--",
    "pos": "positional",
    "all": "all",
    "hidden_states": "hidden states",
}

METHOD_ORDER_06 = [
    "nearest_k",
    "logreg_pos",
    "svm_pos",
    "rf_pos",
    "logreg_all",
    "svm_all",
    "rf_all",
    "neural_kl",
    "neural_bce",
]

METHOD_ORDER_17 = [
    "nearest_k",
    "rf_best",
    "neural_kl",
    "neural_bce",
]


def _save_latex_table(df, tex_path, caption=None, label=None, col_format=None):
    tex_path = Path(tex_path)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    body = df.to_latex(index=False, escape=True, column_format=col_format)
    tex_path.write_text(body, encoding="utf-8")


def extract_kl_epoch_curves_from_notebook(
    nb_path="notebooks/indexer.ipynb",
    out_csv="results/neural_indexer/kl_baseline_epoch_logs.csv",
):
    """Extract the 40-epoch 0.6B KL training curves from notebooks/indexer.ipynb outputs."""
    out_p = Path(out_csv)
    if out_p.exists():
        return pd.read_csv(out_p)
    nb = json.load(open(nb_path, encoding="utf-8"))
    # Cell 29 = L14 (40 epochs), Cell 32 = L2 (first 40 epochs), Cell 34 = L26 (40 epochs, lr=1e-3)
    pat = re.compile(r"epoch\s+(\d+)\s+train KL\s+([0-9.]+)\s+val KL\s+([0-9.]+)\s+val recall@32\s+([0-9.]+)")
    rows = []

    def _parse_cell(cell_idx, layer, max_ep=40):
        txt = "".join(
            "".join(o.get("text", []))
            for o in nb["cells"][cell_idx].get("outputs", [])
            if o.get("output_type") == "stream"
        )
        found = pat.findall(txt)[:max_ep]
        for ep, tkl, vkl, vrec in found:
            rows.append(
                {
                    "layer": layer,
                    "epoch": int(ep),
                    "train_kl": float(tkl),
                    "val_kl": float(vkl),
                    "val_recall": float(vrec),
                }
            )

    _parse_cell(29, 14, 40)
    _parse_cell(32, 2, 40)
    _parse_cell(34, 26, 40)
    df = pd.DataFrame(rows)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)
    return df


def generate_test_recall_tables_and_figure(eval_dir=EVAL_DIR, tab_dir=TAB_DIR, fig_dir=FIG_DIR, slide_dir=SLIDE_FIG_DIR):
    """Test recall@32 per method and layer with std across windows (0.6B and 1.7B)."""
    sum_df = pd.read_csv(Path(eval_dir) / "test_summary.csv")
    tab_dir, fig_dir, slide_dir = Path(tab_dir), Path(fig_dir), Path(slide_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    slide_dir.mkdir(parents=True, exist_ok=True)

    for teacher, tag in [("Qwen3-0.6B", "0_6b"), ("Qwen3-1.7B", "1_7b")]:
        sub = sum_df[sum_df["teacher"] == teacher]
        if sub.empty:
            continue
        if tag == "0_6b":
            order = METHOD_ORDER_06
        else:
            present = list(dict.fromkeys(sub["method"].tolist()))
            order = [m for m in METHOD_ORDER_17 if m in present] + [m for m in present if m not in METHOD_ORDER_17]
        table_rows = []
        for m in order:
            ms = sub[sub["method"] == m]
            if ms.empty:
                continue
            fs_raw = "/".join(dict.fromkeys(ms["feature_set"].astype(str).tolist()))
            fs = FEATURE_SET_LABELS.get(fs_raw, fs_raw.replace("_", " "))
            row = {"Model": METHOD_LABELS.get(m, m), "Features": fs}
            for L in LAYERS:
                ml = ms[ms["layer"] == L]
                if not ml.empty:
                    mean_v = float(ml["mean_recall_at_32"].iloc[0])
                    std_v = float(ml["std_across_windows"].iloc[0])
                    row[f"Layer {L}"] = f"{mean_v:.3f} +/- {std_v:.3f}"
                else:
                    row[f"Layer {L}"] = "--"
            table_rows.append(row)
        tdf = pd.DataFrame(table_rows)
        tdf.to_csv(tab_dir / f"tab_test_recall_{tag}.csv", index=False)

        best_by_layer = {}
        for L in LAYERS:
            sL = sub[sub["layer"] == L]
            if not sL.empty:
                best_by_layer[L] = float(sL["mean_recall_at_32"].max())
        tex_rows = []
        for m in order:
            ms = sub[sub["method"] == m]
            if ms.empty:
                continue
            fs_raw = "/".join(dict.fromkeys(ms["feature_set"].astype(str).tolist()))
            fs = FEATURE_SET_LABELS.get(fs_raw, fs_raw.replace("_", " "))
            row = {"Model": METHOD_LABELS.get(m, m), "Features": fs}
            for L in LAYERS:
                ml = ms[ms["layer"] == L]
                if not ml.empty:
                    mean_v = float(ml["mean_recall_at_32"].iloc[0])
                    std_v = float(ml["std_across_windows"].iloc[0])
                    cell = f"{mean_v:.3f} $\\pm$ {std_v:.3f}"
                    if L in best_by_layer and abs(mean_v - best_by_layer[L]) < 1e-9:
                        cell = f"\\textbf{{{mean_v:.3f} $\\pm$ {std_v:.3f}}}"
                    row[f"Layer {L}"] = cell
                else:
                    row[f"Layer {L}"] = "--"
            tex_rows.append(row)
        tex_body = pd.DataFrame(tex_rows).to_latex(index=False, escape=False, column_format="llccc")
        (tab_dir / f"tab_test_recall_{tag}.tex").write_text(tex_body, encoding="utf-8")

    # Figure: 0.6B test recall@32 across methods with std error bars (report + slide versions)
    sub06 = sum_df[sum_df["teacher"] == "Qwen3-0.6B"]
    if not sub06.empty:
        methods = [m for m in METHOD_ORDER_06 if m in set(sub06["method"])]
        x = np.arange(len(methods))
        width = 0.25

        def _plot_06b(figsize, out_paths, font_scale=1.0):
            with plt.rc_context({
                "font.size": 9 * font_scale,
                "axes.titlesize": 10 * font_scale,
                "axes.labelsize": 9.5 * font_scale,
                "xtick.labelsize": 8.2 * font_scale,
                "ytick.labelsize": 8.5 * font_scale,
                "legend.fontsize": 8.8 * font_scale,
            }):
                fig, ax = plt.subplots(figsize=figsize)
                for i, L in enumerate(LAYERS):
                    means, stds = [], []
                    for m in methods:
                        ml = sub06[(sub06["method"] == m) & (sub06["layer"] == L)]
                        means.append(float(ml["mean_recall_at_32"].iloc[0]))
                        stds.append(float(ml["std_across_windows"].iloc[0]))
                    ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=2.5, label=f"Layer {L}")
                ax.set_xticks(x)
                ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=26, ha="right")
                ax.set_ylabel("Test recall@32 (mean ± std)")
                ax.set_title("Qwen3-0.6B Test Recall@32 Across Methods and Layers", pad=22 * font_scale)
                ax.set_ylim(0, 1.0)
                ax.grid(axis="y", alpha=0.25)
                ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3)
                fig.tight_layout()
                for p, kw in out_paths:
                    fig.savefig(p, **kw)
                plt.close(fig)

        _plot_06b(
            (6.4, 3.7),
            [
                (fig_dir / "fig_test_recall_0_6b.pdf", {"bbox_inches": "tight"}),
                (fig_dir / "fig_test_recall_0_6b.png", {"dpi": 200, "bbox_inches": "tight"}),
            ],
            font_scale=1.0,
        )
        _plot_06b(
            (7.6, 5.0),
            [(slide_dir / "slide_test_recall_0_6b.png", {"dpi": 220, "bbox_inches": "tight"})],
            font_scale=1.45,
        )

    # Figure: 0.6B vs 1.7B test recall comparison (shared top legend outside axes)
    sub17 = sum_df[sum_df["teacher"] == "Qwen3-1.7B"]
    if not sub06.empty and not sub17.empty:
        pairs = [
            ("Nearest-k", "nearest_k", "nearest_k"),
            ("Random Forest", "rf_all", "rf_best"),
            ("KL Indexer", "neural_kl", "neural_kl"),
            ("BCE Indexer", "neural_bce", "neural_bce"),
        ]

        def _plot_06_vs_17(figsize, out_paths, font_scale=1.0):
            with plt.rc_context({
                "font.size": 9 * font_scale,
                "axes.titlesize": 10 * font_scale,
                "axes.labelsize": 9.5 * font_scale,
                "xtick.labelsize": 8.2 * font_scale,
                "ytick.labelsize": 8.5 * font_scale,
                "legend.fontsize": 9 * font_scale,
            }):
                fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
                for ax, L in zip(axes, LAYERS):
                    labels, v06, v17 = [], [], []
                    for disp, m06, m17 in pairs:
                        r06 = sub06[(sub06["layer"] == L) & (sub06["method"] == m06)]
                        r17 = sub17[(sub17["layer"] == L) & (sub17["method"] == m17)]
                        if r17.empty and m17 == "rf_best":
                            r17 = sub17[(sub17["layer"] == L) & (sub17["method"].str.endswith("_best"))]
                        if not r06.empty and not r17.empty:
                            labels.append(disp)
                            v06.append(float(r06["mean_recall_at_32"].iloc[0]))
                            v17.append(float(r17["mean_recall_at_32"].iloc[0]))
                    xp = np.arange(len(labels))
                    w = 0.36
                    ax.bar(xp - w / 2, v06, w, label="Qwen3-0.6B")
                    ax.bar(xp + w / 2, v17, w, label="Qwen3-1.7B")
                    ax.set_title(f"Layer {L}")
                    ax.set_xticks(xp)
                    ax.set_xticklabels(labels, rotation=24, ha="right")
                    ax.set_ylim(0, 1.0)
                    ax.grid(axis="y", alpha=0.25)
                axes[0].set_ylabel("Test recall@32")
                handles, leg_labels = axes[0].get_legend_handles_labels()
                fig.suptitle("Test Recall@32: Qwen3-0.6B vs Qwen3-1.7B", y=1.02)
                fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False)
                fig.tight_layout(rect=[0, 0, 1, 0.90])
                for p, kw in out_paths:
                    fig.savefig(p, **kw)
                plt.close(fig)

        _plot_06_vs_17(
            (6.5, 3.0),
            [
                (fig_dir / "fig_test_0_6b_vs_1_7b.pdf", {"bbox_inches": "tight"}),
                (fig_dir / "fig_test_0_6b_vs_1_7b.png", {"dpi": 200, "bbox_inches": "tight"}),
            ],
            font_scale=1.0,
        )
        _plot_06_vs_17(
            (10.6, 3.9),
            [(slide_dir / "slide_test_0_6b_vs_1_7b.png", {"dpi": 220, "bbox_inches": "tight"})],
            font_scale=1.45,
        )


def compute_validation_distance_bins(
    freeze_csv="results/final_models.csv",
    out_csv=EVAL_DIR / "val_distance_bins.csv",
    device=None,
):
    """Compute found/missed top-32 counts on 0.6B validation with key==0 as its own bin."""
    out_path = Path(out_csv)
    if out_path.exists():
        return pd.read_csv(out_path)

    import torch
    from classical.score import load_scorer as load_classical_scorer
    from indexer.model import N_BUCKETS, distance_bucket
    from indexer.score import load_scorer as load_indexer_scorer
    from shared.config import DATA_DIR, K, WINDOW
    from shared.data import load_queries, load_window, usable_files
    from shared.metrics import causal_mask, nearest_k_scores

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fdf = pd.read_csv(freeze_csv)
    focus_methods = ["nearest_k", "rf_all", "neural_kl", "neural_bce"]
    sub = fdf[(fdf["teacher"] == "Qwen3-0.6B") & (fdf["method"].isin(focus_methods))]

    files = usable_files(DATA_DIR, "validation")
    queries_dict = load_queries(DATA_DIR, "validation")
    keys_ar = torch.arange(WINDOW, dtype=torch.long)

    rows = []
    for L in LAYERS:
        layer_df = sub[sub["layer"] == L]
        for _, r in layer_df.iterrows():
            method = str(r["method"])
            fs = str(r["feature_set"])
            mpath = "" if pd.isna(r.get("model_path")) else str(r.get("model_path"))
            if method == "nearest_k":
                score_fn = lambda H, q: nearest_k_scores(H, q)
                scorer = None
            elif mpath.endswith(".joblib"):
                scorer = load_classical_scorer(path=mpath)
                score_fn = scorer.score
            else:
                scorer = load_indexer_scorer(path=mpath, device=device, layer=L, variant=method)
                score_fn = scorer.score

            found_b = np.zeros(N_BUCKETS, dtype=np.int64)
            missed_b = np.zeros(N_BUCKETS, dtype=np.int64)
            found_first = 0
            missed_first = 0

            for path in files:
                d = load_window(path)
                win_id = Path(path).stem
                queries = torch.tensor(queries_dict[win_id], dtype=torch.long)
                H = d["H"][L].float()
                A_q = d["A"][L][queries].float()
                mask = causal_mask(queries, H.shape[0])
                qwen_top = A_q.masked_fill(~mask, -1.0).topk(K, dim=1).indices
                in_qwen = torch.zeros_like(mask).scatter_(1, qwen_top, True)

                scores = score_fn(H, queries)
                model_top = scores.masked_fill(~mask, float("-inf")).topk(K, dim=1).indices
                in_model = torch.zeros_like(mask).scatter_(1, model_top, True)

                is_first = (keys_ar[None, :] == 0).expand_as(mask)
                non_first = ~is_first
                buckets = distance_bucket(queries[:, None] - keys_ar[None, :])

                found_first += int((in_qwen & in_model & is_first).sum().item())
                missed_first += int((in_qwen & (~in_model) & is_first).sum().item())

                fb = buckets[in_qwen & in_model & non_first].numpy()
                mb = buckets[in_qwen & (~in_model) & non_first].numpy()
                found_b += np.bincount(fb, minlength=N_BUCKETS)
                missed_b += np.bincount(mb, minlength=N_BUCKETS)
                del d, H, A_q

            del scorer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tot_first = found_first + missed_first
            rows.append(
                {
                    "teacher": "Qwen3-0.6B",
                    "split": "validation",
                    "layer": int(L),
                    "method": method,
                    "feature_set": fs,
                    "bin_type": "first_token",
                    "bucket": -1,
                    "dist_min": 0,
                    "dist_max": 0,
                    "found_count": found_first,
                    "missed_count": missed_first,
                    "miss_rate": (missed_first / tot_first) if tot_first > 0 else float("nan"),
                }
            )
            for b in range(N_BUCKETS):
                fc = int(found_b[b])
                mc = int(missed_b[b])
                tot = fc + mc
                rows.append(
                    {
                        "teacher": "Qwen3-0.6B",
                        "split": "validation",
                        "layer": int(L),
                        "method": method,
                        "feature_set": fs,
                        "bin_type": "distance_non_first",
                        "bucket": b,
                        "dist_min": (2 ** b) - 1,
                        "dist_max": min(WINDOW - 1, (2 ** (b + 1)) - 2),
                        "found_count": fc,
                        "missed_count": mc,
                        "miss_rate": (mc / tot) if tot > 0 else float("nan"),
                    }
                )

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def generate_distance_error_analysis(eval_dir=EVAL_DIR, tab_dir=TAB_DIR, fig_dir=FIG_DIR, slide_dir=SLIDE_FIG_DIR):
    """Distance distribution of missed vs found top-32 keys on 0.6B validation (key==0 separate)."""
    df = compute_validation_distance_bins(out_csv=Path(eval_dir) / "val_distance_bins.csv")
    sub = df[df["teacher"] == "Qwen3-0.6B"]
    if sub.empty:
        return
    tab_dir, fig_dir, slide_dir = Path(tab_dir), Path(fig_dir), Path(slide_dir)
    slide_dir.mkdir(parents=True, exist_ok=True)
    focus_methods = ["nearest_k", "rf_all", "neural_kl", "neural_bce"]

    # Summary table on Layer 26: First token (key==0) + non-first ranges (0-62, 63-510, 511-2046)
    def _range_group(row):
        if row["bin_type"] == "first_token":
            return "First token"
        b = int(row["bucket"])
        if b <= 5:
            return "0-62"
        if b <= 8:
            return "63-510"
        return "511-2046"

    s26 = sub[(sub["layer"] == 26) & (sub["method"].isin(focus_methods))].copy()
    s26 = s26[(s26["found_count"] + s26["missed_count"]) > 0].copy()
    s26["range"] = s26.apply(_range_group, axis=1)
    agg = s26.groupby(["method", "range"], sort=False)[["found_count", "missed_count"]].sum().reset_index()
    agg["miss_rate"] = agg["missed_count"] / (agg["found_count"] + agg["missed_count"]).clip(lower=1)
    col_order = ["First token", "0-62", "63-510", "511-2046"]
    piv = agg.pivot(index="method", columns="range", values="miss_rate").reindex(focus_methods)
    piv = piv[[c for c in col_order if c in piv.columns]].reset_index()
    piv.rename(columns={"method": "Model"}, inplace=True)
    piv["Model"] = piv["Model"].map(lambda m: METHOD_LABELS.get(m, m))
    for col in col_order:
        if col in piv.columns:
            piv[col] = piv[col].map(lambda v: "--" if pd.isna(v) else f"{v:.3f}")
    piv.to_csv(tab_dir / "tab_distance_miss_rate_L26.csv", index=False)
    tex_piv = piv.rename(columns={"0-62": "0--62", "63-510": "63--510", "511-2046": "511--2046"})
    tex_body = tex_piv.to_latex(index=False, escape=False, column_format="lcccc")
    (tab_dir / "tab_distance_miss_rate_L26.tex").write_text(tex_body, encoding="utf-8")

    # Report figure: all 3 layers, drop empty buckets (e.g. bucket 11 has 0 non-first keys)
    token0_offsets = [-0.24, -0.08, 0.08, 0.24]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.0), sharey=True)
    for ax, L in zip(axes, LAYERS):
        sL = sub[(sub["layer"] == L) & (sub["method"].isin(focus_methods))]
        for idx, m in enumerate(focus_methods):
            sm_dist = sL[(sL["method"] == m) & (sL["bin_type"] == "distance_non_first")]
            sm_dist = sm_dist[(sm_dist["found_count"] + sm_dist["missed_count"]) > 0].sort_values("bucket")
            sm_first = sL[(sL["method"] == m) & (sL["bin_type"] == "first_token")]
            if sm_dist.empty:
                continue
            line, = ax.plot(
                sm_dist["bucket"], sm_dist["miss_rate"], marker="o", markersize=3, label=METHOD_LABELS.get(m, m)
            )
            if not sm_first.empty and (int(sm_first["found_count"].iloc[0]) + int(sm_first["missed_count"].iloc[0])) > 0:
                ax.plot(
                    [11.8 + token0_offsets[idx]], [float(sm_first["miss_rate"].iloc[0])],
                    marker="s", markersize=4.5, color=line.get_color(), linestyle="none",
                )
        ax.axvline(10.8, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(f"Layer {L}")
        ax.set_xticks([0, 3, 6, 9, 11.8])
        ax.set_xticklabels(["0", "3", "6", "9", "Token 0"])
        ax.set_xlim(-0.5, 12.9)
        ax.set_ylim(-0.04, 1.06)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Miss rate on Qwen top-32")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Missed Top-32 Keys by Distance (Qwen3-0.6B Validation, Final Models)", y=1.01)
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False, fontsize=7.8)
    fig.supxlabel("Log distance bucket (other tokens) and token 0", y=0.01, fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.87])
    fig.savefig(fig_dir / "fig_distance_missed_vs_found.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_distance_missed_vs_found.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Slide figure: Layer 26 ONLY, drop empty buckets (0..10 plotted), large projector fonts
    with plt.rc_context({
        "font.size": 13,
        "axes.titlesize": 14.5,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 12,
    }):
        fig, ax = plt.subplots(figsize=(9.2, 3.6))
        sL = sub[(sub["layer"] == 26) & (sub["method"].isin(focus_methods))]
        for m in focus_methods:
            sm_dist = sL[(sL["method"] == m) & (sL["bin_type"] == "distance_non_first")]
            sm_dist = sm_dist[(sm_dist["found_count"] + sm_dist["missed_count"]) > 0].sort_values("bucket")
            sm_first = sL[(sL["method"] == m) & (sL["bin_type"] == "first_token")]
            if sm_dist.empty:
                continue
            line, = ax.plot(
                sm_dist["bucket"], sm_dist["miss_rate"], marker="o", markersize=6, linewidth=2.4,
                label=METHOD_LABELS.get(m, m),
            )
            if not sm_first.empty and (int(sm_first["found_count"].iloc[0]) + int(sm_first["missed_count"].iloc[0])) > 0:
                ax.plot(
                    [11.6], [float(sm_first["miss_rate"].iloc[0])],
                    marker="s", markersize=8.5, color=line.get_color(), linestyle="none",
                )
        ax.axvline(10.8, color="gray", linestyle=":", linewidth=1.3)
        ax.set_title("Missed Top-32 Keys at Layer 26 (Qwen3-0.6B Validation)", pad=28)
        ax.set_xlabel("Log distance bucket (other tokens) and token 0")
        ax.set_ylabel("Miss rate on Qwen top-32")
        ax.set_xticks([0, 2, 4, 6, 8, 10, 11.6])
        ax.set_xticklabels(["0", "2", "4", "6", "8", "10", "Token 0"])
        ax.set_xlim(-0.5, 12.6)
        ax.set_ylim(-0.05, 1.07)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False)
        fig.tight_layout()
        fig.savefig(slide_dir / "slide_distance_L26.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def generate_passkey_tables_and_figure(eval_dir=EVAL_DIR, tab_dir=TAB_DIR, fig_dir=FIG_DIR, slide_dir=SLIDE_FIG_DIR):
    """Passkey digit recall per method and layer, and by insertion depth."""
    overall = pd.read_csv(Path(eval_dir) / "passkey_overall.csv")
    by_depth = pd.read_csv(Path(eval_dir) / "passkey_by_depth.csv")
    tab_dir, fig_dir, slide_dir = Path(tab_dir), Path(fig_dir), Path(slide_dir)
    slide_dir.mkdir(parents=True, exist_ok=True)

    for teacher, tag in [("Qwen3-0.6B", "0_6b"), ("Qwen3-1.7B", "1_7b")]:
        sub = overall[overall["teacher"] == teacher]
        if sub.empty:
            continue
        if tag == "0_6b":
            order = ["qwen_attention"] + METHOD_ORDER_06
        else:
            present = [m for m in dict.fromkeys(sub["method"]) if m != "qwen_attention"]
            order = ["qwen_attention"] + [m for m in METHOD_ORDER_17 if m in present] + [m for m in present if m not in METHOD_ORDER_17]
        rows = []
        for m in order:
            ms = sub[sub["method"] == m]
            if ms.empty:
                continue
            row = {"Model": METHOD_LABELS.get(m, m)}
            for L in LAYERS:
                ml = ms[ms["layer"] == L]
                row[f"Layer {L}"] = f"{float(ml['digit_recall'].iloc[0]):.3f}" if not ml.empty else "--"
            rows.append(row)
        tdf = pd.DataFrame(rows)
        tdf.to_csv(tab_dir / f"tab_passkey_overall_{tag}.csv", index=False)
        _save_latex_table(tdf, tab_dir / f"tab_passkey_overall_{tag}.tex", col_format="lccc")

    # Passkey by depth table for Layer 26 with example counts per depth
    depth_counts = (
        by_depth[(by_depth["teacher"] == "Qwen3-0.6B") & (by_depth["layer"] == 26) & (by_depth["method"] == "qwen_attention")]
        .set_index("depth")["n_examples"]
        .to_dict()
    )
    depth_cols = [f"{d}% (n={int(depth_counts.get(d, 0))})" for d in [10, 30, 50, 70, 90]]
    depth_table_rows = []
    for teacher in ("Qwen3-0.6B", "Qwen3-1.7B"):
        sub_d = by_depth[(by_depth["teacher"] == teacher) & (by_depth["layer"] == 26)]
        if sub_d.empty:
            continue
        m_list = ["qwen_attention", "nearest_k", "rf_all", "rf_best", "neural_kl", "neural_bce"]
        for m in m_list:
            sm = sub_d[sub_d["method"] == m]
            if sm.empty:
                continue
            rdict = {"Model Size": teacher, "Method": METHOD_LABELS.get(m, m)}
            for d, col in zip([10, 30, 50, 70, 90], depth_cols):
                sd = sm[sm["depth"] == d]
                rdict[col] = f"{float(sd['digit_recall'].iloc[0]):.3f}" if not sd.empty else "--"
            depth_table_rows.append(rdict)
    if depth_table_rows:
        dt_df = pd.DataFrame(depth_table_rows)
        dt_df.to_csv(tab_dir / "tab_passkey_by_depth_L26.csv", index=False)
        _save_latex_table(dt_df, tab_dir / "tab_passkey_by_depth_L26.tex", col_format="llccccc")

    # Depth figure for Layer 26: shared top legend outside axes + single shared supxlabel
    teachers_present = [t for t in ("Qwen3-0.6B", "Qwen3-1.7B") if t in set(by_depth["teacher"])]
    xtick_labels = [f"{d}%\n(n={int(depth_counts.get(d, 0))})" for d in [10, 30, 50, 70, 90]]

    def _plot_passkey(figsize, out_paths, font_scale=1.0, lw=1.6, ms=4.5):
        with plt.rc_context({
            "font.size": 9 * font_scale,
            "axes.titlesize": 10 * font_scale,
            "axes.labelsize": 9.5 * font_scale,
            "xtick.labelsize": 8.5 * font_scale,
            "ytick.labelsize": 8.5 * font_scale,
            "legend.fontsize": 8.3 * font_scale,
        }):
            fig, axes = plt.subplots(1, len(teachers_present), figsize=figsize, sharey=True)
            if len(teachers_present) == 1:
                axes = [axes]
            plot_specs = [
                ("Qwen Attention", ["qwen_attention"]),
                ("Nearest-k", ["nearest_k"]),
                ("Random Forest", ["rf_all", "rf_best"]),
                ("KL Indexer", ["neural_kl"]),
                ("BCE Indexer", ["neural_bce"]),
            ]
            for ax, teacher in zip(axes, teachers_present):
                sub = by_depth[(by_depth["teacher"] == teacher) & (by_depth["layer"] == 26)]
                for disp, cands in plot_specs:
                    for m in cands:
                        sm = sub[sub["method"] == m].sort_values("depth")
                        if not sm.empty:
                            ls = "--" if m == "nearest_k" else "-"
                            zo = 5 if m == "nearest_k" else 3
                            ax.plot(
                                sm["depth"], sm["digit_recall"],
                                marker="o", markersize=ms, linewidth=lw, linestyle=ls, zorder=zo, label=disp,
                            )
                            break
                ax.set_title(f"{teacher} (Layer 26)")
                ax.set_xticks([10, 30, 50, 70, 90])
                ax.set_xticklabels(xtick_labels)
                ax.set_ylim(-0.06, 1.06)
                ax.grid(alpha=0.25)
            axes[0].set_ylabel("Passkey digit recall@32")
            handles, leg_labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
            fig.supxlabel("Passkey insertion depth (examples per depth)", y=0.01, fontsize=9.5 * font_scale)
            fig.tight_layout(rect=[0, 0.04, 1, 0.86])
            for p, kw in out_paths:
                fig.savefig(p, **kw)
            plt.close(fig)

    _plot_passkey(
        (6.5, 3.3),
        [
            (fig_dir / "fig_passkey_by_depth.pdf", {"bbox_inches": "tight"}),
            (fig_dir / "fig_passkey_by_depth.png", {"dpi": 200, "bbox_inches": "tight"}),
        ],
        font_scale=1.0,
        lw=1.6,
        ms=4.5,
    )
    _plot_passkey(
        (10.2, 4.1),
        [(slide_dir / "slide_passkey_by_depth.png", {"dpi": 220, "bbox_inches": "tight"})],
        font_scale=1.45,
        lw=2.5,
        ms=6.5,
    )


def generate_training_curves_figure(fig_dir=FIG_DIR, slide_dir=SLIDE_FIG_DIR):
    """Validation recall@32 over 40 training epochs: KL default vs BCE (0.6B)."""
    fig_dir, slide_dir = Path(fig_dir), Path(slide_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    slide_dir.mkdir(parents=True, exist_ok=True)
    kl_df = extract_kl_epoch_curves_from_notebook()
    bce_val = pd.read_csv("results/neural_indexer/bce_val.csv")
    bce_sel = bce_val[bce_val["status"] == "selected"].set_index("layer")

    def _plot_curves(figsize, out_paths, font_scale=1.0, lw=1.6):
        with plt.rc_context({
            "font.size": 9 * font_scale,
            "axes.titlesize": 10 * font_scale,
            "axes.labelsize": 9.5 * font_scale,
            "xtick.labelsize": 8.5 * font_scale,
            "ytick.labelsize": 8.5 * font_scale,
            "legend.fontsize": 9 * font_scale,
        }):
            fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
            for ax, L in zip(axes, LAYERS):
                kL = kl_df[kl_df["layer"] == L].sort_values("epoch")
                ax.plot(kL["epoch"], kL["val_recall"], linewidth=lw, label="KL Indexer (default)")
                if L in bce_sel.index:
                    bpath = Path(str(bce_sel.loc[L, "log_csv"]))
                    if bpath.exists():
                        bL = pd.read_csv(bpath).sort_values("epoch")
                        ax.plot(bL["epoch"], bL["val_recall"], linestyle="--", linewidth=lw, label="BCE Indexer")
                ax.set_title(f"Layer {L}")
                ax.set_xlabel("Epoch")
                ax.set_ylim(0.25, 0.85)
                ax.grid(alpha=0.25)
            axes[0].set_ylabel("Validation recall@32")
            handles, leg_labels = axes[0].get_legend_handles_labels()
            fig.suptitle("Validation Recall@32 Over Training Epochs (Qwen3-0.6B)", y=1.02)
            fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
            fig.tight_layout(rect=[0, 0, 1, 0.89])
            for p, kw in out_paths:
                fig.savefig(p, **kw)
            plt.close(fig)

    _plot_curves(
        (6.5, 2.8),
        [
            (fig_dir / "fig_training_curves_kl_vs_bce.pdf", {"bbox_inches": "tight"}),
            (fig_dir / "fig_training_curves_kl_vs_bce.png", {"dpi": 200, "bbox_inches": "tight"}),
        ],
        font_scale=1.0,
        lw=1.7,
    )
    _plot_curves(
        (10.6, 3.8),
        [(slide_dir / "slide_training_curves.png", {"dpi": 220, "bbox_inches": "tight"})],
        font_scale=1.45,
        lw=2.5,
    )


def generate_rf_importances_table_and_figure(
    freeze_csv="results/final_models.csv", tab_dir=TAB_DIR, fig_dir=FIG_DIR, slide_dir=SLIDE_FIG_DIR
):
    """Feature importances of the final 0.6B all-features Random Forest models."""
    tab_dir, fig_dir, slide_dir = Path(tab_dir), Path(fig_dir), Path(slide_dir)
    slide_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if Path(freeze_csv).exists():
        fdf = pd.read_csv(freeze_csv)
        rf_rows = fdf[(fdf["teacher"] == "Qwen3-0.6B") & (fdf["method"] == "rf_all")]
        for _, r in rf_rows.iterrows():
            mpath = str(r["model_path"])
            if mpath and Path(mpath).exists():
                saved = joblib.load(mpath)
                for fname, imp in zip(saved["feature_names"], saved["model"].feature_importances_):
                    rows.append({"layer": int(r["layer"]), "feature": fname, "importance": float(imp)})
                del saved
                gc.collect()
    if not rows and Path("results/classical/rf_importances.csv").exists():
        old = pd.read_csv("results/classical/rf_importances.csv")
        old = old[old["feature_set"] == "all"]
        for _, r in old.iterrows():
            rows.append({"layer": int(r["layer"]), "feature": r["feature"], "importance": float(r["importance"])})
    if not rows:
        return

    df = pd.DataFrame(rows)
    feats = list(dict.fromkeys(df["feature"].tolist()))
    piv = df.pivot(index="feature", columns="layer", values="importance").reindex(feats).reset_index()
    piv["feature"] = piv["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
    piv.columns = ["Feature"] + [f"Layer {c}" for c in piv.columns[1:]]
    for c in piv.columns[1:]:
        piv[c] = piv[c].map(lambda v: "--" if pd.isna(v) else f"{v:.3f}")
    piv.to_csv(tab_dir / "tab_rf_importances.csv", index=False)
    _save_latex_table(piv, tab_dir / "tab_rf_importances.tex", col_format="lccc")

    x = np.arange(len(feats))
    w = 0.25
    plain_feats = [FEATURE_LABELS.get(f, f) for f in feats]

    def _plot_rf(figsize, out_paths, font_scale=1.0):
        with plt.rc_context({
            "font.size": 9 * font_scale,
            "axes.titlesize": 10 * font_scale,
            "axes.labelsize": 9.5 * font_scale,
            "xtick.labelsize": 8.5 * font_scale,
            "ytick.labelsize": 8.5 * font_scale,
            "legend.fontsize": 9 * font_scale,
        }):
            fig, ax = plt.subplots(figsize=figsize)
            for i, L in enumerate(LAYERS):
                sL = df[df["layer"] == L].set_index("feature")["importance"]
                vals = [float(sL.get(f, 0.0)) for f in feats]
                ax.bar(x + (i - 1) * w, vals, w, label=f"Layer {L}")
            ax.set_xticks(x)
            ax.set_xticklabels(plain_feats, rotation=18, ha="right")
            ax.set_ylabel("Impurity-based importance (Gini)")
            ax.set_title("Random Forest Feature Importances (Qwen3-0.6B)", pad=26 * font_scale)
            ax.set_ylim(0, 0.82)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
            fig.tight_layout()
            for p, kw in out_paths:
                fig.savefig(p, **kw)
            plt.close(fig)

    _plot_rf(
        (6.0, 3.1),
        [
            (fig_dir / "fig_rf_importances.pdf", {"bbox_inches": "tight"}),
            (fig_dir / "fig_rf_importances.png", {"dpi": 200, "bbox_inches": "tight"}),
        ],
        font_scale=1.0,
    )
    _plot_rf(
        (7.4, 4.8),
        [(slide_dir / "slide_rf_importances.png", {"dpi": 220, "bbox_inches": "tight"})],
        font_scale=1.45,
    )


def generate_auxiliary_tables(tab_dir=TAB_DIR):
    """Export pipeline precision check and 1.7B validation comparison tables to LaTeX."""
    tab_dir = Path(tab_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)

    pcheck = Path("results/qwen17b/pipeline_check_bf16_vs_fp32.csv")
    if pcheck.exists():
        df = pd.read_csv(pcheck)
        agg = df.groupby("layer", as_index=False).agg(
            max_abs_diff_H=("max_abs_diff_H", "max"),
            max_abs_diff_A=("max_abs_diff_A", "max"),
            top32_overlap_mean=("top32_overlap_mean", "mean"),
            top32_overlap_min=("top32_overlap_min", "min"),
        )
        out = pd.DataFrame(
            {
                "Layer": agg["layer"],
                "Max |dH|": agg["max_abs_diff_H"].map(lambda v: f"{v:.4f}"),
                "Max |dA|": agg["max_abs_diff_A"].map(lambda v: f"{v:.4f}"),
                "Mean Top-32 Overlap": agg["top32_overlap_mean"].map(lambda v: f"{v:.4f}"),
                "Min Top-32 Overlap": agg["top32_overlap_min"].map(lambda v: f"{v:.4f}"),
            }
        )
        out.to_csv(tab_dir / "tab_pipeline_check.csv", index=False)
        tex_out = out.rename(columns={"Max |dH|": r"$\max |\Delta H|$", "Max |dA|": r"$\max |\Delta A|$"})
        tex_body = tex_out.to_latex(index=False, escape=False, column_format="ccccc")
        (tab_dir / "tab_pipeline_check.tex").write_text(tex_body, encoding="utf-8")

    v17 = Path("results/qwen17b/validation_summary.csv")
    if v17.exists():
        df = pd.read_csv(v17)
        method_rank = {"nearest_k": 0, "rf_best": 1, "rf_all": 1, "neural_kl": 2, "neural_bce": 3}
        df = df.copy()
        df["_mrank"] = df["method"].map(lambda m: method_rank.get(m, 99))
        df = df.sort_values(["layer", "_mrank"]).reset_index(drop=True)
        out = pd.DataFrame(
            {
                "Layer": df["layer"],
                "Method": df["method"].map(lambda m: METHOD_LABELS.get(m, m)),
                "0.6B Val": df["val_recall_0_6b"].map(lambda v: f"{v:.3f}"),
                "1.7B Val": df["val_recall_1_7b"].map(lambda v: f"{v:.3f}"),
                "Delta": df["delta_1_7b_minus_0_6b"].map(lambda v: f"{v:+.3f}"),
            }
        )
        out.to_csv(tab_dir / "tab_validation_0_6b_vs_1_7b.csv", index=False)
        tex_out = out.copy()
        tex_out["Delta"] = df["delta_1_7b_minus_0_6b"].map(
            lambda v: f"${v:+.3f}$"
        )
        tex_body = tex_out.to_latex(index=False, escape=False, column_format="clccc")
        (tab_dir / "tab_validation_0_6b_vs_1_7b.tex").write_text(tex_body, encoding="utf-8")


def generate_paired_comparison_table(
    eval_dir=EVAL_DIR, tab_dir=TAB_DIR
):
    """Paired t-test (main), Wilcoxon signed-rank (robustness), and 95% CI over 50 test windows."""
    pw = pd.read_csv(Path(eval_dir) / "test_per_window.csv")
    tab_dir = Path(tab_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for teacher in ("Qwen3-0.6B", "Qwen3-1.7B"):
        sub_t = pw[pw["teacher"] == teacher]
        if sub_t.empty:
            continue
        rf_method = "rf_all" if teacher == "Qwen3-0.6B" else "rf_best"
        pairs = [
            ("BCE vs KL", "neural_bce", "neural_kl"),
            ("KL vs RF", "neural_kl", rf_method),
            ("RF vs Nearest-k", rf_method, "nearest_k"),
        ]
        for L in LAYERS:
            sub_l = sub_t[sub_t["layer"] == L]
            for label, m_a, m_b in pairs:
                a = sub_l[sub_l["method"] == m_a].set_index("window")["mean_recall_at_32"]
                b = sub_l[sub_l["method"] == m_b].set_index("window")["mean_recall_at_32"]
                common = a.index.intersection(b.index)
                if len(common) == 0:
                    continue
                va = a.loc[common].to_numpy(dtype=np.float64)
                vb = b.loc[common].to_numpy(dtype=np.float64)
                diff = va - vb
                n = len(diff)
                mean_diff = float(np.mean(diff))
                se = float(np.std(diff, ddof=1) / np.sqrt(n))
                t_crit = float(student_t.ppf(0.975, df=n - 1))
                ci_lo = mean_diff - t_crit * se
                ci_hi = mean_diff + t_crit * se
                if np.allclose(diff, 0.0):
                    t_stat, t_p = 0.0, 1.0
                    w_stat, w_p = 0.0, 1.0
                else:
                    tres = ttest_rel(va, vb, alternative="two-sided")
                    t_stat, t_p = float(tres.statistic), float(tres.pvalue)
                    wres = wilcoxon(diff, alternative="two-sided")
                    w_stat, w_p = float(wres.statistic), float(wres.pvalue)
                n_better = int(np.sum(diff > 0))
                n_ties = int(np.sum(diff == 0))
                rows.append(
                    {
                        "teacher": teacher,
                        "layer": int(L),
                        "comparison": label,
                        "n_windows": int(n),
                        "n_first_better": n_better,
                        "n_ties": n_ties,
                        "mean_diff": mean_diff,
                        "ci95_low": float(ci_lo),
                        "ci95_high": float(ci_hi),
                        "t_stat": t_stat,
                        "t_p_value": t_p,
                        "wilcoxon_stat": w_stat,
                        "wilcoxon_p_value": w_p,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(tab_dir / "tab_paired_tests.csv", index=False)

    tex_df = pd.DataFrame(
        {
            "Teacher": df["teacher"],
            "Layer": df["layer"],
            "Comparison": df["comparison"],
            "Wins (ties)": [
                f"{w}/{n} ({t})" for w, n, t in zip(df["n_first_better"], df["n_windows"], df["n_ties"])
            ],
            "Mean Diff (95\\% CI)": [
                f"${m:+.4f}$ [${lo:+.4f}$, ${hi:+.4f}$]"
                for m, lo, hi in zip(df["mean_diff"], df["ci95_low"], df["ci95_high"])
            ],
            "Paired $t$ $p$": ["$< 0.001$" if p < 0.001 else f"{p:.4f}" for p in df["t_p_value"]],
            "Wilcoxon $p$": ["$< 0.001$" if p < 0.001 else f"{p:.4f}" for p in df["wilcoxon_p_value"]],
        }
    )
    tex_body = tex_df.to_latex(index=False, escape=False, column_format="lclcccc")
    (tab_dir / "tab_paired_tests.tex").write_text(tex_body, encoding="utf-8")
    return df


def generate_all():
    """Run all table and figure generators."""
    generate_test_recall_tables_and_figure()
    generate_paired_comparison_table()
    generate_distance_error_analysis()
    generate_passkey_tables_and_figure()
    generate_training_curves_figure()
    generate_rf_importances_table_and_figure()
    generate_auxiliary_tables()
    print(f"Generated tables in {TAB_DIR}, report figures in {FIG_DIR}, and slide figures in {SLIDE_FIG_DIR}.")


if __name__ == "__main__":
    generate_all()
