"""Turn the experiment results into figures, tables and a demo summary.

Reads results/eval/*.json, results/throughput.json and results/ledger.jsonl.
Writes docs/plots/*.png, results/summary.json (used by the demo) and
results/tables.md (pasted into the README).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import load_config, project_path  # noqa: E402

# Reference palette, fixed order: one hue per model, everywhere
COLORS = {"matryoshka": "#257de0", "standard": "#f47230", "base": "#00b894"}
LABELS = {
    "matryoshka": "Matryoshka fine-tune",
    "standard": "Standard fine-tune",
    "base": "EmbeddingGemma (no fine-tune)",
}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PRECISION_STYLE = {"float32": "-", "int8": "--", "binary": ":"}
MODES = ("base", "standard", "matryoshka")


def style_axes(ax: plt.Axes) -> None:
    """Apply recessive grid and axes to one plot.

    Args:
        ax: Axes to style.
    """
    ax.set_facecolor("#ffffff")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)


def titled(fig: plt.Figure, title: str, subtitle: str) -> None:
    """Put a title and a subtitle at the top-left of a figure.

    Args:
        fig: Figure to title.
        title: The finding, in a few words.
        subtitle: What was measured and how.
    """
    fig.text(0.01, 0.985, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.925, subtitle, fontsize=10.5, color=INK_2, va="top")


def load_runs(config: dict) -> list[dict]:
    """Load every evaluation file.

    Args:
        config: Parsed config.yaml.

    Returns:
        One results dict per evaluated model run.
    """
    folder = project_path(config, "results") / "eval"
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def summarise(runs: list[dict]) -> dict:
    """Average every metric over seeds, per model and setting.

    Args:
        runs: Results from load_runs.

    Returns:
        "mode|method|precision|dim" mapped to means, spreads and seed count.
    """
    grouped = defaultdict(list)
    for run in runs:
        for row in run["retrieval"]:
            key = f"{run['mode']}|{row['method']}|{row['precision']}|{row['dim']}"
            grouped[key].append(row)

    summary = {}
    for key, rows in grouped.items():
        entry = {"n_seeds": len(rows), "bytes_per_doc": rows[0]["bytes_per_doc"]}
        for metric in ("ndcg@10", "mrr@10", "recall@1", "recall@10", "recall@100"):
            values = [r[metric] for r in rows]
            entry[f"{metric}_mean"] = statistics.mean(values)
            entry[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[key] = entry
    return summary


def series(summary: dict, mode: str, method: str, precision: str, dims: list[int]):
    """Pull one model's curve out of the summary.

    Args:
        summary: Output of summarise.
        mode: "base", "standard" or "matryoshka".
        method: "flat" or "adaptive".
        precision: "float32", "int8" or "binary".
        dims: Sizes to look up.

    Returns:
        The sizes found, their mean nDCG@10 and its spread.
    """
    found = [d for d in dims if f"{mode}|{method}|{precision}|{d}" in summary]
    rows = [summary[f"{mode}|{method}|{precision}|{d}"] for d in found]
    return (
        found,
        [r["ndcg@10_mean"] for r in rows],
        [r["ndcg@10_std"] for r in rows],
    )


def plot_quality_vs_size(summary: dict, config: dict, out: Path) -> None:
    """Figure 1: search quality as the embedding shrinks.

    Args:
        summary: Output of summarise.
        config: Parsed config.yaml.
        out: PNG path to write.
    """
    dims = config["matryoshka"]["dims"]
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.8, top=0.82, bottom=0.12)
    style_axes(ax)

    # Sizes EmbeddingGemma never trained for
    trained_min = min(config["matryoshka"]["base_dims"])
    ax.axvspan(24, trained_min * 0.85, color="#f3f4f6", zorder=0)
    ax.text(
        trained_min * 0.8,
        0.93,
        "sizes EmbeddingGemma\nwas not trained for",
        color=INK_2,
        fontsize=9,
        ha="left",
        transform=ax.get_xaxis_transform(),
    )

    # One line per model, with the seed spread as a band
    retention = {}
    for mode in MODES:
        found, mean, std = series(summary, mode, "flat", "float32", dims)
        if not found:
            continue
        ax.plot(found, mean, color=COLORS[mode], lw=2, marker="o", ms=6, zorder=3)
        lower = [m - s for m, s in zip(mean, std)]
        upper = [m + s for m, s in zip(mean, std)]
        ax.fill_between(found, lower, upper, color=COLORS[mode], alpha=0.15, lw=0)
        retention[mode] = mean[-1] / mean[0]
        ax.annotate(
            f"{LABELS[mode].split(' (')[0]}\n{mean[-1]:.3f} at 32 "
            f"(keeps {retention[mode]:.0%})",
            (found[-1], mean[-1]),
            xytext=(12, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.set_xlim(24, 768 * 1.05)
    ax.invert_xaxis()
    ax.set_xlabel("Embedding size (numbers kept per paper)", color=INK_2)
    ax.set_ylabel("nDCG@10", color=INK_2)

    titled(
        fig,
        "Shrinking EmbeddingGemma from 768 to 32 numbers",
        f"NeurIPS 2025 title → abstract search, {summary_queries(config)} papers "
        "never seen in training.\nFine-tunes: mean ± sd over 3 seeds; "
        "labels give the score at 32 and the share of its own 768 score kept.",
    )
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_quality_vs_bytes(summary: dict, config: dict, out: Path) -> None:
    """Figure 2: quality against storage, for every size and precision.

    Args:
        summary: Output of summarise.
        config: Parsed config.yaml.
        out: PNG path to write.
    """
    dims = config["matryoshka"]["dims"]
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.82, bottom=0.12)
    style_axes(ax)

    # One line per model and precision, from 768 numbers down to 32
    for mode in ("standard", "matryoshka"):
        for precision, line in PRECISION_STYLE.items():
            found, mean, _ = series(summary, mode, "flat", precision, dims)
            if not found:
                continue
            sizes = [summary[f"{mode}|flat|{precision}|{d}"]["bytes_per_doc"] for d in found]
            ax.plot(
                sizes,
                mean,
                color=COLORS[mode],
                ls=line,
                lw=2,
                marker="o",
                ms=5,
                label=f"{LABELS[mode]} · {precision}",
            )

    ax.set_xscale("log", base=2)
    ticks = [4, 16, 64, 256, 1024, 3072]
    ax.set_xticks(ticks, ["4 B", "16 B", "64 B", "256 B", "1 KB", "3 KB"])
    ax.set_xlabel("Bytes stored per paper (log scale)", color=INK_2)
    ax.set_ylabel("nDCG@10", color=INK_2)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="lower right",
        labelcolor=INK,
        handlelength=4,
    )
    titled(
        fig,
        "Quality per byte: every size × precision",
        "Each line runs from 768 numbers (right) to 32 (left). float32 = 4 bytes "
        "per number, int8 = 1, binary = 1 bit.\n768 × float32 is 3,072 bytes; "
        "32 × binary is 4 bytes.",
    )
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_adaptive(summary: dict, config: dict, out: Path) -> None:
    """Figure 3: adaptive retrieval against plain search at the same size.

    Args:
        summary: Output of summarise.
        config: Parsed config.yaml.
        out: PNG path to write.
    """
    settings = [
        (d, p)
        for p in ("float32", "binary")
        for d in config["evaluate"]["adaptive_dims"]
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 5),
        dpi=200,
        sharey=True,
        sharex=True,
    )
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.12, wspace=0.08)

    for ax, mode in zip(axes, ("standard", "matryoshka")):
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        full = summary.get(f"{mode}|flat|float32|768")

        # Dumbbell: plain search (hollow) to adaptive (filled)
        for y, (dim, precision) in enumerate(settings):
            flat = summary.get(f"{mode}|flat|{precision}|{dim}")
            adaptive = summary.get(f"{mode}|adaptive|{precision}|{dim}")
            if not flat or not adaptive:
                continue
            a, b = flat["ndcg@10_mean"], adaptive["ndcg@10_mean"]
            ax.plot([a, b], [y, y], color=COLORS[mode], lw=2, alpha=0.5)
            ax.scatter(a, y, s=60, facecolor="white", edgecolor=COLORS[mode], lw=2, zorder=3)
            ax.scatter(b, y, s=60, color=COLORS[mode], zorder=3)
        if full:
            ax.axvline(full["ndcg@10_mean"], color=INK_2, ls="--", lw=1)
            ax.text(
                full["ndcg@10_mean"],
                -0.75,
                "768 × float32",
                color=INK_2,
                fontsize=9,
                ha="right",
            )
        ax.set_title(LABELS[mode], color=COLORS[mode], fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("nDCG@10", color=INK_2)

    axes[0].set_yticks(
        range(len(settings)),
        [f"{d} × {p}" for d, p in settings],
    )
    axes[0].set_ylim(len(settings) - 0.5, -0.95)
    titled(
        fig,
        "Adaptive retrieval: shortlist small, re-rank 100 at full size",
        "Hollow: search at the small size only. Filled: same search, then the "
        "top 100 re-ranked with 768 numbers (paper §4.3).",
    )
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_nanobeir(runs: list[dict], out: Path) -> bool:
    """Figure 4: general retrieval (NanoBEIR) before and after fine-tuning.

    Args:
        runs: Results from load_runs.
        out: PNG path to write.

    Returns:
        Whether there was NanoBEIR data to plot.
    """
    curves = {
        run["mode"]: run["nanobeir"]
        for run in runs
        if run.get("nanobeir") and run.get("seed") in (None, 0)
    }
    if not curves:
        return False

    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.8, top=0.8, bottom=0.12)
    style_axes(ax)
    for mode in MODES:
        if mode not in curves:
            continue
        dims = [r["dim"] for r in curves[mode]]
        scores = [r["ndcg@10"] for r in curves[mode]]
        ax.plot(dims, scores, color=COLORS[mode], lw=2, marker="o", ms=6)
        ax.annotate(
            LABELS[mode],
            (dims[-1], scores[-1]),
            xytext=(12, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    ax.set_xscale("log", base=2)
    all_dims = sorted({r["dim"] for c in curves.values() for r in c}, reverse=True)
    ax.set_xticks(all_dims, [str(d) for d in all_dims])
    ax.invert_xaxis()
    ax.set_xlabel("Embedding size", color=INK_2)
    ax.set_ylabel("NanoBEIR nDCG@10 (mean of 3)", color=INK_2)
    titled(
        fig,
        "Outside NeurIPS: general retrieval after fine-tuning",
        "NanoBEIR SciFact, SCIDOCS and NFCorpus, seed 0. Checks what the "
        "NeurIPS fine-tune costs on other tasks.",
    )
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return True


def summary_queries(config: dict) -> str:
    """Number of test queries, for figure subtitles.

    Args:
        config: Parsed config.yaml.

    Returns:
        The count with a thousands separator.
    """
    for run in load_runs(config):
        return f"{run['n_queries']:,}"
    return "?"


def cell(summary: dict, key: str) -> str:
    """Format one mean ± sd table cell.

    Args:
        summary: Output of summarise.
        key: "mode|method|precision|dim".

    Returns:
        The cell text, or "–" when missing.
    """
    row = summary.get(key)
    if not row:
        return "–"
    if row["n_seeds"] > 1:
        return f"{row['ndcg@10_mean']:.3f} ± {row['ndcg@10_std']:.3f}"
    return f"{row['ndcg@10_mean']:.3f}"


def write_tables(summary: dict, runs: list[dict], config: dict, out: Path) -> None:
    """Write the README's result tables as markdown.

    Args:
        summary: Output of summarise.
        runs: Results from load_runs.
        config: Parsed config.yaml.
        out: Markdown file to write.
    """
    dims = config["matryoshka"]["dims"]
    lines = ["### nDCG@10 by embedding size (float32, flat search)", ""]
    lines.append("| Size | " + " | ".join(LABELS[m] for m in MODES) + " |")
    lines.append("|---" * (len(MODES) + 1) + "|")
    for d in dims:
        cells = [cell(summary, f"{m}|flat|float32|{d}") for m in MODES]
        lines.append(f"| {d} | " + " | ".join(cells) + " |")

    # Every precision, for the two fine-tunes
    lines += ["", "### Size × precision (nDCG@10)", ""]
    lines.append("| Size | Bytes (f32 / int8 / bin) | Standard f32 | Matryoshka f32 | "
                 "Standard int8 | Matryoshka int8 | Standard binary | Matryoshka binary |")
    lines.append("|---" * 8 + "|")
    for d in dims:
        cells = [
            cell(summary, f"{m}|flat|{p}|{d}")
            for p in ("float32", "int8", "binary")
            for m in ("standard", "matryoshka")
        ]
        lines.append(f"| {d} | {d * 4:g} / {d:g} / {d / 8:g} | " + " | ".join(cells) + " |")

    # Adaptive retrieval
    lines += ["", "### Adaptive retrieval (shortlist 100, re-rank at 768)", ""]
    lines.append("| First pass | Standard: flat → adaptive | Matryoshka: flat → adaptive |")
    lines.append("|---|---|---|")
    for p in ("float32", "binary"):
        for d in config["evaluate"]["adaptive_dims"]:
            cells = [
                f"{cell(summary, f'{m}|flat|{p}|{d}')} → {cell(summary, f'{m}|adaptive|{p}|{d}')}"
                for m in ("standard", "matryoshka")
            ]
            lines.append(f"| {d} × {p} | " + " | ".join(cells) + " |")

    # Recall@1 at full and smallest size, easier to read than nDCG
    lines += ["", "### Recall@1: the right paper is the first result", ""]
    lines.append("| Model | 768 | 128 | 64 | 32 |")
    lines.append("|---|---|---|---|---|")
    for m in MODES:
        values = []
        for d in (768, 128, 64, 32):
            row = summary.get(f"{m}|flat|float32|{d}")
            values.append(f"{row['recall@1_mean']:.1%}" if row else "–")
        lines.append(f"| {LABELS[m]} | " + " | ".join(values) + " |")

    # NanoBEIR
    nano = {r["mode"]: r["nanobeir"] for r in runs if r.get("nanobeir") and r.get("seed") in (None, 0)}
    if nano:
        nano_dims = [r["dim"] for r in next(iter(nano.values()))]
        lines += ["", "### NanoBEIR nDCG@10 (SciFact, SCIDOCS, NFCorpus; seed 0)", ""]
        lines.append("| Model | " + " | ".join(str(d) for d in nano_dims) + " |")
        lines.append("|---" * (len(nano_dims) + 1) + "|")
        for m in MODES:
            if m in nano:
                lines.append(f"| {LABELS[m]} | " + " | ".join(f"{r['ndcg@10']:.3f}" for r in nano[m]) + " |")

    out.write_text("\n".join(lines) + "\n")


def write_ledger(config: dict, out: Path) -> None:
    """Append the GPU-hours ledger and throughput to the tables.

    Args:
        config: Parsed config.yaml.
        out: Markdown file to append to.
    """
    results = project_path(config, "results")
    ledger = results / "ledger.jsonl"
    if not ledger.exists():
        return
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line]

    # Group the stages: training and evaluation runs add up
    groups = defaultdict(float)
    for r in rows:
        stage = r["stage"]
        if stage.startswith("discarded"):
            name = "first attempt, discarded (seeds gave identical batches)"
        elif stage.startswith("train"):
            name = "train (6 runs)"
        elif stage.startswith("evaluate"):
            name = "evaluate (7 models)"
        else:
            name = stage
        groups[name] += r["seconds"]
    price = config["runpod"]["price_per_hr"]
    total = sum(groups.values())

    lines = ["", f"### GPU time ({config['runpod']['gpu']}, ${price}/hr)", ""]
    lines.append("| Stage | Time | GPU-hours | Cost |")
    lines.append("|---|---|---|---|")
    for name, seconds in groups.items():
        lines.append(f"| {name} | {seconds / 60:.1f} min | {seconds / 3600:.3f} | ${seconds / 3600 * price:.2f} |")
    lines.append(f"| **Total** | **{total / 60:.1f} min** | **{total / 3600:.3f}** | **${total / 3600 * price:.2f}** |")

    throughput = results / "throughput.json"
    if throughput.exists():
        t = json.loads(throughput.read_text())
        lines += [
            "",
            "### Embedding throughput and cost on Runpod",
            "",
            "| GPU | Documents/s | Queries/s | $ per 1M documents | $ per 1M queries |",
            "|---|---|---|---|---|",
            f"| {t['gpu']} | {t['documents_per_sec']:,.0f} (avg {t['avg_document_tokens']:.0f} tokens) "
            f"| {t['queries_per_sec']:,.0f} | ${t['usd_per_million_documents']:.3f} "
            f"| ${t['usd_per_million_queries']:.3f} |",
        ]
    with out.open("a") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> None:
    """Make every figure and table from whatever results exist."""
    config = load_config()
    runs = load_runs(config)
    summary = summarise(runs)
    plots = project_path(config, "plots")
    results = project_path(config, "results")

    (results / "summary.json").write_text(json.dumps(summary, indent=1))
    plot_quality_vs_size(summary, config, plots / "1_quality_vs_size.png")
    plot_quality_vs_bytes(summary, config, plots / "2_quality_vs_bytes.png")
    plot_adaptive(summary, config, plots / "3_adaptive_retrieval.png")
    plot_nanobeir(runs, plots / "4_nanobeir.png")
    write_tables(summary, runs, config, results / "tables.md")
    write_ledger(config, results / "tables.md")
    print((results / "tables.md").read_text())


if __name__ == "__main__":
    main()
