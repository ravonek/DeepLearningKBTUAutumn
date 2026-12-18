"""Make the report figures (PNG + PDF) from saved files only.

Usage:  python scripts/make_figures.py
Writes results/figures/figNN_<name>.png/.pdf. A figure whose inputs do not exist yet
(e.g. before training or before the final evaluation) is skipped with a message.

  fig01 train/validation size per class x language      (data, available now)
  fig02 review length in words per language              (data, available now)
  fig03 train/validation loss per epoch, every run       (results/runs/*/history.csv)
  fig04 validation Macro-F1 per epoch, every run         (results/runs/*/history.csv)
  fig05 test Macro-F1 mean +- std, BiLSTM vs Transformer (results/summary.json)
  fig06 test Macro-F1 per language                       (results/summary.json)
  fig07 confusion matrices, seed-42 runs                 (results/runs/*/test_metrics.json)
  fig08 sequence-length study (max_len 64/128/256)       (results/summary.json)

Colors: BiLSTM blue, Transformer teal (checked for color-vision deficiency); bars also
carry value labels and the Transformer bars a hatch, so color is never the only cue.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import load_labels, load_yaml, read_csv, usable_rows  # noqa: E402

OUT = ROOT / "results" / "figures"
RUNS = ROOT / "results" / "runs"
SUMMARY = ROOT / "results" / "summary.json"
MODEL_COLOR = {"lstm": "#257de0", "transformer": "#0f9b8e"}
MODEL_NAME = {"lstm": "BiLSTM", "transformer": "Transformer"}
MODEL_HATCH = {"lstm": "", "transformer": "//"}
LANG_COLOR = {"kz": "#f47230", "ru": "#6a4ce2", "mix": "#f2a600"}
TEXT = "#191919"
MUTED = "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def save(fig, name):
    """Write PNG and PDF and close the figure."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def skip(name, why):
    """Report a figure that cannot be drawn yet."""
    print(f"skip {name}: {why}")


def label_bars(ax, bars, fmt="{:.0f}"):
    """Small value label above each bar (direct labels, not color alone)."""
    for b in bars:
        h = b.get_height()
        if h > 0:
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7,
                        color=TEXT)


def fig01_class_language(train, val, labels):
    """Grouped bars: rows per class, one bar per language; train and validation panels."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, (name, df) in zip(axes, (("train", train), ("validation", val))):
        counts = pd.crosstab(df["label"], df["language"]).reindex(labels).fillna(0)
        langs = [lang for lang in ("kz", "ru", "mix") if lang in counts.columns]
        x = np.arange(len(labels))
        width = 0.8 / len(langs)
        for k, lang in enumerate(langs):
            bars = ax.bar(x + (k - (len(langs) - 1) / 2) * width, counts[lang], width * 0.92,
                          color=LANG_COLOR[lang], label=lang)
            label_bars(ax, bars)
        ax.set_xticks(x, [lab.replace("_", "\n") for lab in labels])
        ax.set_title(f"{name} (n={len(df)})", color=TEXT, loc="left")
        ax.set_ylabel("reviews")
    axes[0].legend(title="language")
    save(fig, "fig01_class_language")


def fig02_lengths(train):
    """Histogram of words per review, per language (train)."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    words = train["text"].str.split().str.len()
    bins = np.arange(0, 201, 5)
    for lang in ("kz", "ru"):
        ax.hist(words[train["language"] == lang].clip(upper=200), bins=bins, histtype="step",
                linewidth=2, color=LANG_COLOR[lang], label=f"{lang} (median {int(words[train['language'] == lang].median())})")
    ax.set_xlabel("words per review (train; longer than 200 shown at 200)")
    ax.set_ylabel("reviews")
    ax.legend()
    save(fig, "fig02_lengths")


def run_histories():
    """{run name: (model_type, history DataFrame)} for every run with a history.csv."""
    out = {}
    for path in sorted(RUNS.glob("*/history.csv")):
        cfg = load_yaml(path.parent / "config.yaml")
        out[path.parent.name] = (cfg["model_type"], pd.read_csv(path))
    return out


def fig03_04_curves(histories):
    """Loss curves (fig03) and validation Macro-F1 curves (fig04) for every run."""
    if not histories:
        skip("fig03/fig04", "no results/runs/*/history.csv yet (experiments not run)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for run, (mtype, h) in histories.items():
        c = MODEL_COLOR[mtype]
        axes[0].plot(h["epoch"], h["train_loss"], color=c, linewidth=2, alpha=0.9)
        axes[1].plot(h["epoch"], h["val_loss"], color=c, linewidth=2, alpha=0.9)
        axes[1].annotate(run, (h["epoch"].iloc[-1], h["val_loss"].iloc[-1]), fontsize=6,
                         color=MUTED, xytext=(3, 0), textcoords="offset points")
    for ax, title in zip(axes, ("train loss", "validation loss")):
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_xlabel("epoch")
    for mtype in MODEL_COLOR:
        axes[0].plot([], [], color=MODEL_COLOR[mtype], linewidth=2, label=MODEL_NAME[mtype])
    axes[0].legend()
    save(fig, "fig03_loss_curves")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for run, (mtype, h) in histories.items():
        ax.plot(h["epoch"], h["val_macro_f1"], color=MODEL_COLOR[mtype], linewidth=2,
                marker="o", markersize=4)
        ax.annotate(run, (h["epoch"].iloc[-1], h["val_macro_f1"].iloc[-1]), fontsize=6,
                    color=MUTED, xytext=(3, 0), textcoords="offset points")
    for mtype in MODEL_COLOR:
        ax.plot([], [], color=MODEL_COLOR[mtype], linewidth=2, label=MODEL_NAME[mtype])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation Macro-F1")
    ax.legend()
    save(fig, "fig04_val_f1_curves")


def bar_with_std(ax, x, entry, mtype, width):
    """One bar = mean over seeds, error bar = sample std (ddof=1)."""
    mean, std = entry["mean"], entry["std"]
    if mean is None:
        return
    bars = ax.bar(x, mean, width, color=MODEL_COLOR[mtype], hatch=MODEL_HATCH[mtype],
                  edgecolor="white", label=MODEL_NAME[mtype],
                  yerr=std if std is not None else None, capsize=4, ecolor=TEXT)
    text = f"{mean:.3f}" + (f"\n±{std:.3f}" if std is not None else "")
    ax.annotate(text, (x, mean + (std or 0)), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7, color=TEXT)
    return bars


def fig05_06_main(summary):
    """Main comparison overall (fig05) and per language (fig06)."""
    groups = summary["groups"]
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    for k, mtype, key in ((0, "lstm", "baseline"), (1, "transformer", "transformer")):
        bar_with_std(ax, k, groups[key]["macro_f1"], mtype, 0.6)
    ax.set_xticks([0, 1], ["BiLSTM\n(EXP01-03)", "Transformer\n(EXP04-06)"])
    ax.set_ylabel("test Macro-F1 (mean ± std, 3 seeds)")
    ax.set_ylim(0, 1.05)
    save(fig, "fig05_main_comparison")

    langs = sorted(groups["baseline"]["by_language"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, lang in enumerate(langs):
        for j, (mtype, key) in enumerate((("lstm", "baseline"), ("transformer", "transformer"))):
            entry = groups[key]["by_language"].get(lang, {"mean": None})
            if entry["mean"] is None:
                ax.annotate("n<20", (k + (j - 0.5) * 0.38, 0.02), ha="center", fontsize=7, color=MUTED)
                continue
            bar_with_std(ax, k + (j - 0.5) * 0.38, entry, mtype, 0.36)
    ax.set_xticks(range(len(langs)), langs)
    ax.set_ylabel("test Macro-F1 (mean ± std)")
    ax.set_ylim(0, 1.05)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(dict(zip(names, handles)).values(), dict(zip(names, handles)).keys())
    save(fig, "fig06_per_language")


def fig07_confusion(labels):
    """Row-normalized test confusion matrices of the two seed-42 runs (EXP01, EXP04)."""
    paths = [RUNS / r / "test_metrics.json" for r in ("EXP01", "EXP04")]
    if not all(p.exists() for p in paths):
        skip("fig07", "test_metrics.json of EXP01/EXP04 missing (final evaluation not run)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, path, mtype in zip(axes, paths, ("lstm", "transformer")):
        cm = np.array(json.loads(path.read_text())["overall"]["confusion_matrix"], dtype=float)
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{int(cm[i, j])}\n{share[i, j]:.0%}", ha="center", va="center",
                        fontsize=7, color="white" if share[i, j] > 0.55 else TEXT)
        short = [lab.split("_")[0] for lab in labels]
        ax.set_xticks(range(len(labels)), short)
        ax.set_yticks(range(len(labels)), short)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(f"{MODEL_NAME[mtype]} ({path.parent.name})", loc="left", color=TEXT)
    save(fig, "fig07_confusion")


def fig08_seq_len(summary, exp_cfg):
    """Test Macro-F1 of the Transformer at max_len 64 / 128 / 256 (single seed 42)."""
    groups = summary["groups"]
    xs, ys = [], []
    for exp_id in exp_cfg["seq_len_study"]:
        if exp_id in groups and groups[exp_id]["macro_f1"]["mean"] is not None:
            xs.append(exp_cfg["experiments"][exp_id]["max_len"])
            ys.append(groups[exp_id]["macro_f1"]["mean"])
    if not xs:
        skip("fig08", "sequence-length runs not evaluated")
        return
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.plot(xs, ys, color=MODEL_COLOR["transformer"], linewidth=2, marker="o", markersize=8)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=7, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_xlabel("max_len (subword tokens)")
    ax.set_ylabel("test Macro-F1 (seed 42)")
    save(fig, "fig08_seq_len")


def main():
    """Draw every figure whose inputs exist."""
    paths = load_yaml("configs/data.yaml")["paths"]
    labels = load_labels()
    train = usable_rows(read_csv(paths["train"]))
    val = usable_rows(read_csv(paths["validation"]))
    fig01_class_language(train, val, labels)
    fig02_lengths(train)
    fig03_04_curves(run_histories())
    if SUMMARY.exists():
        summary = json.loads(SUMMARY.read_text())
        fig05_06_main(summary)
        fig08_seq_len(summary, load_yaml("configs/experiments.yaml"))
    else:
        skip("fig05/fig06/fig08", "results/summary.json missing (final evaluation not run)")
    fig07_confusion(labels)


if __name__ == "__main__":
    main()
