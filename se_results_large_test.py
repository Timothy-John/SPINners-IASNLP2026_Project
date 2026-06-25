#!/usr/bin/env python3
"""
Parse speech-enhancement experiment logs into a comparable table + plots.

Handles two experiment families found in the log:
  1. WHISPER-FROZEN     : SE model (pretrained / fine-tuned) -> frozen Whisper ASR
  2. WHISPER-TRAINABLE  : SE model -> Whisper fine-tuned on enhanced audio
                          combo1 = enhanced by *pretrained* SE model
                          combo2 = enhanced by *fine-tuned* SE model

Each result block looks like:

    ==== [F1] CM-GAN | pretrained | VB test ====
    SE (means):
      SNR      noisy=8.446  enhanced=20.242
      SI-SDR   noisy=8.446  enhanced=20.224
      STOI     noisy=0.921  enhanced=0.958
      PESQ     noisy=1.971  enhanced=3.408
      ASR[clean   ] WER=0.014 CER=0.005 EM=0.926
      ASR[noisy   ] WER=0.025 CER=0.012 EM=0.893
      ASR[enhanced] WER=0.023 CER=0.011 EM=0.893
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # safe non-interactive backend (see note for Colab)
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _f(x):
    """float() that maps 'nan' (any case) to np.nan."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


HEADER_RE = re.compile(r"^={3,}\s*(.+?)\s*={3,}\s*$", re.MULTILINE)

SE_RE = {
    "SNR":   re.compile(r"SNR\s+noisy=([-\d.]+)\s+enhanced=([-\d.]+)"),
    "SISDR": re.compile(r"SI-SDR\s+noisy=([-\d.]+)\s+enhanced=([-\d.]+)"),
    "STOI":  re.compile(r"STOI\s+noisy=([-\d.]+)\s+enhanced=([-\d.]+)"),
    "PESQ":  re.compile(r"PESQ\s+noisy=([-\d.]+)\s+enhanced=([-\d.]+)"),
}
ASR_RE = re.compile(
    r"ASR\[(clean|noisy|enhanced)\s*\]\s*"
    r"WER=(nan|[-\d.]+)\s*CER=(nan|[-\d.]+)\s*EM=(nan|[-\d.]+)"
)
MODEL_RE = re.compile(r"\[F\d+\]\s*([A-Za-z0-9\-]+)")


def _descriptor_fields(desc):
    """Pull model / SE-condition / Whisper-condition out of a header descriptor."""
    model = MODEL_RE.search(desc)
    model = model.group(1) if model else "?"

    if "fine-tuned" in desc:
        se_cond = "fine-tuned"
    elif "pretrained" in desc:
        se_cond = "pretrained"
    else:
        se_cond = "?"

    if "combo1" in desc:
        whisper = "trainable(combo1)"
    elif "combo2" in desc:
        whisper = "trainable(combo2)"
    elif "Whisper-FT" in desc:
        whisper = "trainable(?)"
    else:
        whisper = "frozen"

    return model, se_cond, whisper


def parse_log(path):
    text = open(path, "r", encoding="utf-8", errors="replace").read()

    headers = list(HEADER_RE.finditer(text))
    rows = []
    for i, h in enumerate(headers):
        desc = h.group(1)
        start = h.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        block = text[start:end]

        model, se_cond, whisper = _descriptor_fields(desc)
        row = {"whisper": whisper, "model": model, "se_model": se_cond,
               "raw_header": desc.strip()}

        # SE objective metrics
        for key, rx in SE_RE.items():
            m = rx.search(block)
            row[f"{key}_noisy"] = _f(m.group(1)) if m else np.nan
            row[f"{key}_enh"]   = _f(m.group(2)) if m else np.nan

        # ASR metrics (clean / noisy / enhanced)
        asr = {kind: (np.nan, np.nan, np.nan) for kind in ("clean", "noisy", "enhanced")}
        for m in ASR_RE.finditer(block):
            asr[m.group(1)] = (_f(m.group(2)), _f(m.group(3)), _f(m.group(4)))
        for kind, short in (("clean", "clean"), ("noisy", "noisy"), ("enhanced", "enh")):
            row[f"WER_{short}"], row[f"CER_{short}"], row[f"EM_{short}"] = asr[kind]

        rows.append(row)

    df = pd.DataFrame(rows)

    # Derived improvement columns (enhanced - noisy)
    df["dSNR"]   = df["SNR_enh"]   - df["SNR_noisy"]
    df["dSISDR"] = df["SISDR_enh"] - df["SISDR_noisy"]
    df["dSTOI"]  = df["STOI_enh"]  - df["STOI_noisy"]
    df["dPESQ"]  = df["PESQ_enh"]  - df["PESQ_noisy"]
    # WER change from enhancement (negative = enhancement helped ASR)
    df["dWER_enh_vs_noisy"] = df["WER_enh"] - df["WER_noisy"]
    df["asr_valid"] = ~df["WER_enh"].isna()

    # Stable, readable ordering
    model_order   = {"CM-GAN": 0, "MP-SENet": 1, "Fast-FullSubNet": 2}
    whisper_order = {"frozen": 0, "trainable(combo1)": 1, "trainable(combo2)": 2}
    se_order      = {"pretrained": 0, "fine-tuned": 1}
    df["_w"] = df["whisper"].map(whisper_order).fillna(9)
    df["_m"] = df["model"].map(model_order).fillna(9)
    df["_s"] = df["se_model"].map(se_order).fillna(9)
    df = df.sort_values(["_w", "_m", "_s"]).drop(columns=["_w", "_m", "_s"]).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def print_tables(df):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 100)

    se_cols = ["whisper", "model", "se_model",
               "SNR_enh", "SISDR_enh", "STOI_enh", "PESQ_enh",
               "dSNR", "dSISDR", "dSTOI", "dPESQ"]
    asr_cols = ["whisper", "model", "se_model",
                "WER_clean", "WER_noisy", "WER_enh",
                "CER_enh", "EM_enh", "dWER_enh_vs_noisy"]

    noisy = df[["SNR_noisy", "SISDR_noisy", "STOI_noisy", "PESQ_noisy"]].iloc[0]
    print("\n" + "=" * 78)
    print("NOISY BASELINE (constant across the test set)")
    print("=" * 78)
    print(f"  SNR={noisy['SNR_noisy']:.3f}  SI-SDR={noisy['SISDR_noisy']:.3f}  "
          f"STOI={noisy['STOI_noisy']:.3f}  PESQ={noisy['PESQ_noisy']:.3f}")

    print("\n" + "=" * 78)
    print("SPEECH-ENHANCEMENT QUALITY  (enhanced values; d* = enhanced - noisy)")
    print("=" * 78)
    print(df[se_cols].round(3).to_string(index=False))

    print("\n" + "=" * 78)
    print("ASR (Whisper large-v3)  WER / CER / EM  -- lower WER/CER, higher EM is better")
    print("dWER_enh_vs_noisy < 0  =>  enhancement reduced WER")
    print("=" * 78)
    print(df[asr_cols].round(4).to_string(index=False))

    n_bad = int((~df["asr_valid"]).sum())
    if n_bad:
        print(f"\n[!] {n_bad}/{len(df)} runs have ASR = nan (eval failed). "
              "These are excluded from ASR plots.")
        print(df.loc[~df["asr_valid"], ["whisper", "model", "se_model"]].to_string(index=False))


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
MODEL_COLORS = {"CM-GAN": "#4C72B0", "MP-SENet": "#DD8452", "Fast-FullSubNet": "#55A868"}


def _bar_per_metric(ax, sub, metric_col, baseline, title, ylabel):
    """Grouped bars: x = model, hue = pretrained/fine-tuned."""
    models = ["CM-GAN", "MP-SENet", "Fast-FullSubNet"]
    conds = ["pretrained", "fine-tuned"]
    x = np.arange(len(models))
    w = 0.38
    hatch = {"pretrained": "", "fine-tuned": "//"}
    for j, c in enumerate(conds):
        vals = [sub[(sub.model == m) & (sub.se_model == c)][metric_col].mean() for m in models]
        bars = ax.bar(x + (j - 0.5) * w, vals, w,
                      label=c, hatch=hatch[c],
                      color=[MODEL_COLORS[m] for m in models],
                      edgecolor="black", alpha=0.95 if c == "pretrained" else 0.75)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7)
    if baseline is not None and not np.isnan(baseline):
        ax.axhline(baseline, ls="--", lw=1.2, color="red")
        ax.set_xlim(left=-0.75)
        ax.text(-0.7, baseline, f"noisy\n{baseline:.2f}", color="red",
                va="center", ha="left", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="red", alpha=0.85))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12)
    ax.grid(axis="y", alpha=0.3)


def plot_se_quality(df, fname):
    """SE objective metrics for the frozen-Whisper experiments (the genuine SE runs)."""
    sub = df[df.whisper == "frozen"].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    specs = [("SNR_enh", "SNR_noisy", "SNR (dB)", "dB"),
             ("SISDR_enh", "SISDR_noisy", "SI-SDR (dB)", "dB"),
             ("STOI_enh", "STOI_noisy", "STOI", "score"),
             ("PESQ_enh", "PESQ_noisy", "PESQ", "score")]
    for ax, (col, base_col, title, yl) in zip(axes.ravel(), specs):
        _bar_per_metric(ax, sub, col, sub[base_col].iloc[0], title, yl)
    # one shared legend
    handles = [plt.Rectangle((0, 0), 1, 1, fc="grey", ec="black", hatch=h)
               for h in ["", "//"]]
    fig.legend(handles, ["pretrained", "fine-tuned"], loc="upper center",
               ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Speech-enhancement quality vs noisy baseline  (frozen-Whisper runs)",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_pesq_finetune_effect(df, fname):
    """How fine-tuning the SE model shifts PESQ/STOI (perceptual quality)."""
    sub = df[df.whisper == "frozen"].copy()
    models = ["CM-GAN", "MP-SENet", "Fast-FullSubNet"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, name in zip(axes, ["PESQ_enh", "STOI_enh"], ["PESQ", "STOI"]):
        pre = [sub[(sub.model == m) & (sub.se_model == "pretrained")][metric].mean() for m in models]
        ft = [sub[(sub.model == m) & (sub.se_model == "fine-tuned")][metric].mean() for m in models]
        x = np.arange(len(models))
        for i, m in enumerate(models):
            ax.plot([0, 1], [pre[i], ft[i]], "-o", color=MODEL_COLORS[m], label=m, lw=2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pretrained", "fine-tuned"])
        ax.set_title(f"{name}: effect of 1-epoch SE fine-tune", fontweight="bold")
        ax.set_ylabel(name); ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_asr(df, fname):
    """WER for clean / noisy / enhanced, frozen-Whisper runs (the complete-data ASR set)."""
    sub = df[(df.whisper == "frozen")].copy()
    models = ["CM-GAN", "MP-SENet", "Fast-FullSubNet"]
    conds = ["pretrained", "fine-tuned"]
    labels, wer_clean, wer_noisy, wer_enh = [], [], [], []
    for m in models:
        for c in conds:
            r = sub[(sub.model == m) & (sub.se_model == c)]
            if r.empty:
                continue
            labels.append(f"{m}\n{c}")
            wer_clean.append(r["WER_clean"].iloc[0])
            wer_noisy.append(r["WER_noisy"].iloc[0])
            wer_enh.append(r["WER_enh"].iloc[0])

    x = np.arange(len(labels)); w = 0.26
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w, wer_clean, w, label="clean (oracle)", color="#999999", edgecolor="black")
    ax.bar(x,     wer_noisy, w, label="noisy",          color="#C44E52", edgecolor="black")
    ax.bar(x + w, wer_enh,   w, label="enhanced",       color="#4C72B0", edgecolor="black")
    for xi, (a, b, c) in enumerate(zip(wer_clean, wer_noisy, wer_enh)):
        for off, v in ((-w, a), (0, b), (w, c)):
            ax.text(xi + off, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("WER (lower is better)")
    ax.set_title("Whisper-FROZEN ASR: WER on clean vs noisy vs enhanced audio",
                 fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_frozen_vs_trainable_wer(df, fname):
    """
    Compare enhanced-audio WER between frozen Whisper and Whisper fine-tuned on
    enhanced audio. Trainable runs that produced nan are annotated as failed.
    """
    models = ["CM-GAN", "MP-SENet", "Fast-FullSubNet"]
    # frozen + pretrained-SE  vs  trainable combo1 (pretrained-SE -> Whisper FT)
    frozen = df[(df.whisper == "frozen") & (df.se_model == "pretrained")]
    combo1 = df[df.whisper == "trainable(combo1)"]

    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    fz = [frozen[frozen.model == m]["WER_enh"].mean() for m in models]
    c1 = [combo1[combo1.model == m]["WER_enh"].mean() for m in models]

    b1 = ax.bar(x - w / 2, fz, w, label="Whisper frozen", color="#8172B3", edgecolor="black")
    b2 = ax.bar(x + w / 2, c1, w, label="Whisper FT on enhanced (combo1)",
                color="#CCB974", edgecolor="black")
    for bars, vals in ((b1, fz), (b2, c1)):
        for b, v in zip(bars, vals):
            if np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, 0.001, "nan\n(eval failed)",
                        ha="center", va="bottom", fontsize=8, color="red", rotation=0)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("WER on enhanced audio")
    ax.set_title("Frozen vs trainable Whisper — enhanced-audio WER\n"
                 "(only CM-GAN combo1 produced valid ASR numbers in this log)",
                 fontweight="bold", fontsize=11)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


# --------------------------------------------------------------------------- #
# Optional: training-loss curves (bonus — parsed from the same log)
# --------------------------------------------------------------------------- #
def parse_losses(path):
    """Return a list of training runs. Each occurrence of an [F2]/[F5] header
    starts a NEW run, so repeated fine-tunes of the same model are not merged."""
    lines = open(path, "r", encoding="utf-8", errors="replace").read().splitlines()
    runs, cur = [], None
    se_ft   = re.compile(r"\[F2\] Fine-tuning ([A-Za-z0-9\-]+)")
    wh_ft   = re.compile(r"\[F5\].*?on ([A-Za-z0-9\-]+)-enhanced")
    step_re = re.compile(r"step\s+(\d+)\s+loss\s+([-\d.]+)")
    for ln in lines:
        m = se_ft.search(ln)
        if m:
            cur = {"kind": "SE", "model": m.group(1), "points": []}
            runs.append(cur); continue
        m = wh_ft.search(ln)
        if m:
            cur = {"kind": "Whisper", "model": m.group(1), "points": []}
            runs.append(cur); continue
        m = step_re.search(ln)
        if m and cur is not None:
            cur["points"].append((int(m.group(1)), float(m.group(2))))
    return [r for r in runs if r["points"]]


def plot_losses(path, fname, smooth=7):
    runs = parse_losses(path)
    se = [r for r in runs if r["kind"] == "SE"]
    wh = [r for r in runs if r["kind"] == "Whisper"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # SE panel: thin raw line + bold smoothed line per run, colour by model
    seen = set()
    for r in se:
        xs, ys = zip(*sorted(r["points"]))
        c = MODEL_COLORS.get(r["model"])
        lbl = r["model"] if r["model"] not in seen else None
        seen.add(r["model"])
        axes[0].plot(xs, ys, color=c, alpha=0.30, lw=1)
        ys_s = pd.Series(ys).rolling(smooth, center=True, min_periods=1).mean()
        axes[0].plot(xs, ys_s, color=c, lw=2.2, label=lbl)
    axes[0].set_title("SE model fine-tuning loss\n(per run; faint = raw, bold = smoothed)",
                      fontweight="bold")
    axes[0].set_xlabel("training step"); axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8, title="model")

    # Whisper panel: 4-point trajectories, one line per run, colour by model
    seen = set()
    for r in wh:
        xs, ys = zip(*sorted(r["points"]))
        lbl = r["model"] if r["model"] not in seen else None
        seen.add(r["model"])
        axes[1].plot(xs, ys, marker="o", lw=1.8,
                     color=MODEL_COLORS.get(r["model"]), label=lbl)
    axes[1].set_title("Whisper fine-tuning loss\n(each model fine-tuned twice: combo1 & combo2)",
                      fontweight="bold")
    axes[1].set_xlabel("training step"); axes[1].set_ylabel("loss")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8, title="enhanced by")

    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default="full_log_large_test.txt",
                    help="path to the experiment log")
    ap.add_argument("--outdir", default=".", help="where to write CSV + PNGs")
    args = ap.parse_args()

    df = parse_log(args.log)
    print_tables(df)

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = f"{args.outdir}/se_results_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[saved] full results table -> {csv_path}")

    made = [
        plot_se_quality(df, f"{args.outdir}/plot_1_se_quality.png"),
        plot_pesq_finetune_effect(df, f"{args.outdir}/plot_2_finetune_effect.png"),
        plot_asr(df, f"{args.outdir}/plot_3_asr_frozen.png"),
        plot_frozen_vs_trainable_wer(df, f"{args.outdir}/plot_4_frozen_vs_trainable.png"),
        plot_losses(args.log, f"{args.outdir}/plot_5_training_loss.png"),
    ]
    print("[saved] figures:")
    for f in made:
        print("   ", f)


if __name__ == "__main__":
    main()
