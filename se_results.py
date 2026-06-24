#!/usr/bin/env python3
"""
Parse speech-enhancement experiment logs into tidy tables and plots.

Handles two experiment sets in one log:
  * WHISPER-FROZEN     - SE models scored with a frozen Whisper ASR
  * WHISPER-TRAINABLE  - SE models scored with a fine-tuned Whisper ASR

For each set, 3 SE models (CM-GAN, MP-SENet, Fast-FullSubNet) are evaluated
under 3 enhancement conditions (pretrained / fine-tuned / SNR-trained).

Outputs
  summary_vbtest.csv  - one row per (whisper, model, condition): VB-test means + ASR
  snr_sweep_long.csv  - one row per (whisper, model, condition, input_snr)
  pivot_*.csv         - wide comparison tables
  plots/*.png         - SNR-sweep line charts + VB-test bar charts

Usage
  python se_results.py results.txt --outdir out
  # or, in a notebook:
  #   from se_results import parse, build_tables, make_all_plots
  #   summary, snr = parse(open("results.txt").read())
"""

import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # safe for headless / Colab; remove for inline
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# 1. PARSING
# --------------------------------------------------------------------------- #

# "==== [F1] CM-GAN | pretrained | VB test ===="
# "==== [F1] CM-GAN | enh=pretrained | Whisper-FT(combo1) | VB test ===="
HDR_RE  = re.compile(r"^====\s*\[F1\]\s*(.*?)\s*\|\s*VB test\s*====")
# "  SI-SDR   noisy=8.793  enhanced=21.287"
MEAN_RE = re.compile(r"^\s*(SI-SDR|SNR|STOI|PESQ)\s+noisy=([-\d.]+)\s+enhanced=([-\d.]+)")
# "  ASR[enhanced] WER=0.008 CER=0.002 EM=0.925"
ASR_RE  = re.compile(r"ASR\[\s*(\w+)\s*\]\s+WER=([-\d.]+)\s+CER=([-\d.]+)\s+EM=([-\d.]+)")
# "  SNR= 1dB | enh: SI-SDR=11.68 PESQ=2.100 STOI=0.892 | enhWER=0.046"
SNR_RE  = re.compile(
    r"SNR=\s*(\d+)\s*dB\s*\|\s*enh:\s*SI-SDR=([-\d.]+)\s+PESQ=([-\d.]+)"
    r"\s+STOI=([-\d.]+)\s*\|\s*enhWER=([-\d.]+)"
)


def _norm_cond(s: str) -> str:
    """'enh=fine-tuned(F2)' -> 'fine-tuned';  'pretrained' -> 'pretrained'."""
    s = s.replace("enh=", "")
    s = re.sub(r"\(F\d+\)", "", s)
    return s.strip()


def parse(text: str):
    """Return (summary_df, snr_df) parsed from a raw log string."""
    whisper = None
    summary_rows, snr_rows = [], []
    cur, cur_meta = None, None

    def flush():
        nonlocal cur
        if cur is not None:
            summary_rows.append(cur)
            cur = None

    for line in text.splitlines():
        if "WHISPER-FROZEN" in line:
            whisper = "frozen";    continue
        if "WHISPER-TRAINABLE" in line:
            whisper = "trainable"; continue

        m = HDR_RE.match(line)
        if m:
            flush()
            parts = [p.strip() for p in m.group(1).split("|")]
            model = parts[0]
            combo = None
            for p in parts[1:]:
                cm = re.search(r"combo\s*(\d+)", p)
                if cm:
                    combo = int(cm.group(1))
            cond = _norm_cond(parts[1]) if len(parts) > 1 else ""
            cur_meta = dict(whisper=whisper, model=model, condition=cond, combo=combo)
            cur = dict(cur_meta)
            continue

        mm = MEAN_RE.match(line)
        if mm and cur is not None:
            metric = mm.group(1).replace("-", "")          # SI-SDR -> SISDR
            cur[f"noisy_{metric}"] = float(mm.group(2))
            cur[f"enh_{metric}"]   = float(mm.group(3))
            continue

        am = ASR_RE.search(line)
        if am and cur is not None:
            src = am.group(1)
            cur[f"WER_{src}"] = float(am.group(2))
            cur[f"CER_{src}"] = float(am.group(3))
            cur[f"EM_{src}"]  = float(am.group(4))
            continue

        sm = SNR_RE.search(line)
        if sm and cur_meta is not None:
            snr_rows.append(dict(
                **cur_meta,
                input_snr=int(sm.group(1)),
                SISDR=float(sm.group(2)),
                PESQ=float(sm.group(3)),
                STOI=float(sm.group(4)),
                enhWER=float(sm.group(5)),
            ))
            continue

    flush()
    return pd.DataFrame(summary_rows), pd.DataFrame(snr_rows)


# --------------------------------------------------------------------------- #
# 2. TABLES
# --------------------------------------------------------------------------- #

MODELS = ["CM-GAN", "MP-SENet", "Fast-FullSubNet"]
CONDS  = ["pretrained", "fine-tuned", "SNR-trained"]
MODE_ORDER = ["frozen", "trainable"]


def _order(df, col, order):
    df[col] = pd.Categorical(df[col], categories=order, ordered=True)
    return df


def build_tables(summary_df, snr_df):
    """Return a dict of ready-to-read DataFrames."""
    s = summary_df.copy()
    s = _order(s, "model", MODELS)
    s = _order(s, "condition", CONDS)
    s = _order(s, "whisper", MODE_ORDER)
    s = s.sort_values(["whisper", "model", "condition"]).reset_index(drop=True)

    # Compact VB-test view (the metrics people actually read)
    vb_cols = ["whisper", "model", "condition",
               "enh_PESQ", "enh_STOI", "enh_SISDR", "enh_SNR",
               "WER_clean", "WER_noisy", "WER_enhanced"]
    vb_cols = [c for c in vb_cols if c in s.columns]
    vbtest = s[vb_cols].copy()

    # Wide pivots for quick model x condition comparison
    piv_pesq = s.pivot_table(index=["whisper", "model"], columns="condition",
                             values="enh_PESQ", observed=True)
    piv_wer  = s.pivot_table(index=["whisper", "model"], columns="condition",
                             values="WER_enhanced", observed=True)

    # Frozen vs trainable enhanced-WER, side by side
    fz_tr = s.pivot_table(index=["model", "condition"], columns="whisper",
                          values="WER_enhanced", observed=True)
    if {"frozen", "trainable"}.issubset(fz_tr.columns):
        fz_tr["delta (tr-fz)"] = (fz_tr["trainable"] - fz_tr["frozen"]).round(4)

    # SNR sweep -> enhWER matrix (rows=config, cols=input SNR)
    sn = snr_df.copy()
    sn = _order(sn, "model", MODELS)
    sn = _order(sn, "condition", CONDS)
    sn = _order(sn, "whisper", MODE_ORDER)
    snr_wer = sn.pivot_table(index=["whisper", "model", "condition"],
                             columns="input_snr", values="enhWER", observed=True)

    return dict(
        vbtest=vbtest,
        pivot_pesq=piv_pesq,
        pivot_wer=piv_wer,
        frozen_vs_trainable_wer=fz_tr,
        snr_sweep_enhWER=snr_wer,
        summary_full=s,
        snr_long=sn,
    )


# --------------------------------------------------------------------------- #
# 3. PLOTS
# --------------------------------------------------------------------------- #

COND_STYLE = {
    "pretrained":  dict(color="#1f77b4", marker="o"),
    "fine-tuned":  dict(color="#ff7f0e", marker="s"),
    "SNR-trained": dict(color="#2ca02c", marker="^"),
}


def plot_snr_metric(snr_df, metric, ylabel, fname, outdir, note=""):
    """2 rows (frozen/trainable) x 3 cols (models); a line per condition."""
    fig, axes = plt.subplots(len(MODE_ORDER), len(MODELS),
                             figsize=(15, 8), sharex=True)
    for r, mode in enumerate(MODE_ORDER):
        for c, model in enumerate(MODELS):
            ax = axes[r, c]
            sub = snr_df[(snr_df.whisper == mode) & (snr_df.model == model)]
            for cond in CONDS:
                d = sub[sub.condition == cond].sort_values("input_snr")
                if len(d):
                    ax.plot(d.input_snr, d[metric], label=cond,
                            linewidth=1.8, markersize=5, **COND_STYLE[cond])
            ax.grid(True, alpha=0.3)
            if r == 0:
                ax.set_title(model, fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"Whisper {mode}\n{ylabel}", fontsize=10)
            if r == len(MODE_ORDER) - 1:
                ax.set_xlabel("Input SNR (dB)")
    axes[0, 0].legend(fontsize=8, framealpha=0.9)
    fig.suptitle(f"{ylabel} vs input SNR{note}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = Path(outdir) / fname
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_vbtest_bars(summary_df, outdir, fname="vbtest_bars.png"):
    """Grouped bars over models; 6 bars = 2 whisper modes x 3 conditions."""
    metrics = [("enh_PESQ",     "PESQ  (higher better)"),
               ("enh_STOI",     "STOI  (higher better)"),
               ("enh_SISDR",    "SI-SDR dB  (higher better)"),
               ("WER_enhanced", "Enhanced-audio WER  (lower better)")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    x = np.arange(len(MODELS))
    n_bars = len(MODE_ORDER) * len(CONDS)              # 6
    width = 0.8 / n_bars

    for ax, (col, title) in zip(axes.ravel(), metrics):
        idx = 0
        for mode in MODE_ORDER:
            hatch = "" if mode == "frozen" else "//"
            for cond in CONDS:
                vals = []
                for model in MODELS:
                    row = summary_df[(summary_df.whisper == mode) &
                                     (summary_df.model == model) &
                                     (summary_df.condition == cond)]
                    vals.append(row[col].values[0] if len(row) else np.nan)
                off = (idx - (n_bars - 1) / 2) * width
                ax.bar(x + off, vals, width,
                       color=COND_STYLE[cond]["color"], hatch=hatch,
                       edgecolor="black", linewidth=0.4,
                       label=f"{mode} | {cond}")
                idx += 1
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("VoiceBank-DEMAND test set - enhanced-audio metrics",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    p = Path(outdir) / fname
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def make_all_plots(summary_df, snr_df, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    paths.append(plot_snr_metric(snr_df, "enhWER", "Enhanced WER",
                                 "snr_enhWER.png", outdir, "  (lower is better)"))
    paths.append(plot_snr_metric(snr_df, "PESQ", "PESQ",
                                 "snr_PESQ.png", outdir))
    paths.append(plot_snr_metric(snr_df, "SISDR", "SI-SDR (dB)",
                                 "snr_SISDR.png", outdir))
    paths.append(plot_snr_metric(snr_df, "STOI", "STOI",
                                 "snr_STOI.png", outdir))
    paths.append(plot_vbtest_bars(summary_df, outdir))
    return paths


# --------------------------------------------------------------------------- #
# 4. CLI
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logfile", help="path to the results log (.txt)")
    ap.add_argument("--outdir", default="se_out", help="output directory")
    args = ap.parse_args()

    out = Path(args.outdir)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    text = Path(args.logfile).read_text()
    summary_df, snr_df = parse(text)
    tables = build_tables(summary_df, snr_df)

    # tidy CSVs
    tables["summary_full"].to_csv(out / "summary_vbtest.csv", index=False)
    tables["snr_long"].to_csv(out / "snr_sweep_long.csv", index=False)
    tables["pivot_pesq"].to_csv(out / "pivot_enhPESQ.csv")
    tables["pivot_wer"].to_csv(out / "pivot_enhWER.csv")
    tables["frozen_vs_trainable_wer"].to_csv(out / "pivot_frozen_vs_trainable_WER.csv")
    tables["snr_sweep_enhWER"].to_csv(out / "pivot_snr_enhWER.csv")

    paths = make_all_plots(summary_df, snr_df, out / "plots")

    print(f"Parsed {len(summary_df)} VB-test rows and {len(snr_df)} SNR-sweep rows.")
    print("\n=== VB-test summary ===")
    with pd.option_context("display.width", 160, "display.max_columns", 30):
        print(tables["vbtest"].to_string(index=False))
    print(f"\nCSVs written to {out}/  |  plots written to {out}/plots/")
    for p in paths:
        print("  -", p)


if __name__ == "__main__":
    main()
