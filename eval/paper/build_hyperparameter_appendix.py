"""Build paper-ready appendix assets from the matched checkpoint evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


BACKBONES = ("BrickNet", "Qwen")
COLORS = {"BrickNet": "#2563a5", "Qwen": "#d67518"}
LEVELS = (0.01, 0.05, 0.10), (0.05, 0.10, 0.15)
METRICS = ("delta", "valid")
LABELS = {"delta": r"$\Delta$ log-odds", "valid": "NoEOSValid (bricks)"}
SUPERVISION = {"full_g": "Full-G", "mixed_3g_1m": "Interleaved 75:25",
               "g_then_m": "Staged 75:25", "m_only": r"$M$-only"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.titleweight": "semibold"})


def metric(row, key):
    if key == "valid":
        return row["no_eos"]["mean"] if row["no_eos"] else np.nan
    return row["completion"]["delta_log_odds"]["mean"]


def interval(row, key):
    if key == "valid":
        return row["no_eos"]["ci95"] if row["no_eos"] else (np.nan, np.nan)
    summary = row["completion"]["delta_log_odds"]
    return summary["ci95_low"], summary["ci95_high"]


def regularization_plot(grid, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.15), layout="constrained")
    matrices = {}
    for i, model in enumerate(BACKBONES):
        rows = {(p["weight_decay"], p["dropout"]): p for p in grid if p["backbone"] == model}
        assert len(rows) == 9
        for j, key in enumerate(METRICS):
            matrices[i, j] = np.asarray([[metric(rows[wd, drop], key) for drop in LEVELS[1]]
                                         for wd in LEVELS[0]])
    for j, key in enumerate(METRICS):
        values = np.concatenate([matrices[i, j].ravel() for i in range(2)])
        finite = values[np.isfinite(values)]
        norm = Normalize(float(min(finite)), float(max(finite))) if finite.size else Normalize(0, 1)
        cmap = matplotlib.colormaps[("Blues", "YlOrBr")[j]].with_extremes(bad="#f1f3f5")
        for i, model in enumerate(BACKBONES):
            axis = axes[i, j]
            data = matrices[i, j]
            image = axis.imshow(data, cmap=cmap, norm=norm, aspect="auto")
            axis.set_title(f"{model} · {LABELS[key]}", loc="left", fontsize=10)
            axis.set_xticks(range(3), [f"{v:.2f}" for v in LEVELS[1]])
            axis.set_yticks(range(3), [f"{v:.2f}" for v in LEVELS[0]])
            if i == 1:
                axis.set_xlabel("LoRA dropout")
            if j == 0:
                axis.set_ylabel("AdamW weight decay")
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0)
            axis.set_xticks(np.arange(-0.5, 3, 1), minor=True)
            axis.set_yticks(np.arange(-0.5, 3, 1), minor=True)
            axis.grid(which="minor", color="white", linewidth=1.5)
            axis.tick_params(which="minor", length=0)
            for (r, c), value in np.ndenumerate(data):
                fill = cmap(norm(value)) if np.isfinite(value) else (1, 1, 1, 1)
                bright = np.dot(fill[:3], [.2126, .7152, .0722])
                axis.text(c, r, f"{value:.2f}" if np.isfinite(value) else "—", ha="center", va="center",
                          color="white" if bright < .49 else "#191c25", fontweight="semibold")
        fig.colorbar(image, ax=axes[:, j], fraction=.049, pad=.025, shrink=.88)
    fig.savefig(path, bbox_inches="tight", pad_inches=.05)
    fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


def study_plot(lr, supervision, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 3.85), layout="constrained")
    for j, key in enumerate(METRICS):
        for i, (title, grouped_rows, ticks) in enumerate((
            ("Learning-rate sweep", lr, ("Half", "Center", "Double")),
            ("Supervision schedule", supervision, ("Full-G", "Interleaved\n75:25", "Staged\n75:25", "$M$-only")),
        )):
            axis = axes[i, j]
            n = len(ticks)
            axis.set_title(f"{title} · {LABELS[key]}", loc="left", fontsize=9.5)
            for m, model in enumerate(BACKBONES):
                rows = grouped_rows[model]
                y = np.asarray([metric(row, key) for row in rows])
                x = np.arange(n) + (-.09, .09)[m]
                low, high = np.asarray([interval(row, key) for row in rows]).T
                axis.vlines(x, low, high, color=COLORS[model], lw=1, alpha=.5, zorder=1)
                if i == 0:
                    axis.plot(x, y, color=COLORS[model], lw=1.2, alpha=.7, zorder=2)
                axis.scatter(x, y, s=32, marker=("o", "D")[m], c=COLORS[model],
                             label=model, edgecolor="white", linewidth=.6, zorder=3)
            axis.set_xticks(range(n), ticks)
            axis.set_xlim(-.25, n - .75)
            axis.margins(y=.20)
            axis.grid(axis="y", linewidth=.7, color="#dce2ea")
            axis.set_axisbelow(True)
            if i == j == 0:
                axis.legend(frameon=False, loc="best", fontsize=8)
    fig.savefig(path, bbox_inches="tight", pad_inches=.05)
    fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


def result_columns(row, exact):
    completion = row["completion"]
    hits = exact[row["weight_arm"]]
    return [f"{metric(row, 'delta'):.2f}", f"{completion['pose_f1_original']['mean']:.3f}",
            f"{completion['pose_f1_stretched']['mean']:.3f}", f"{hits['original']:.1f}",
            f"{hits['stretched']:.1f}", f"{metric(row, 'valid'):.2f}" if row["no_eos"] else "--"]


def metric_header(n):
    return (r" & & \multicolumn{2}{c}{Pose F1} & \multicolumn{2}{c}{Exact@4 (\%)} & \\" + "\n" +
            rf"\cmidrule(lr){{{n+2}-{n+3}}}\cmidrule(lr){{{n+4}-{n+5}}}")


def latex_table(caption, label, fields, alignment, rows, exact):
    n = len(fields)
    return "\n".join((r"\begin{table}[!htbp]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{@{{}}{alignment}rrrrrr@{{}}}}", r"\toprule",
        " &" * (n - 1) + metric_header(n),
        " & ".join(fields + [r"$\Delta$ log-odds", "Orig.", "Stretch.", "Orig.", "Stretch.", "NoEOSValid"]) + r" \\",
        r"\midrule", *(" & ".join(values + result_columns(row, exact)) + r" \\" if row else values[0]
                      for values, row in rows), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))


def figure(filename, caption, label):
    return "\n".join((r"\begin{figure}[!htbp]", r"\centering",
        rf"\includegraphics[width=\linewidth]{{fig/{filename}.pdf}}", rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", r"\end{figure}", ""))


def regularization_findings(grid, complete):
    sentences = []
    for model in BACKBONES:
        rows = [row for row in grid if row["backbone"] == model]
        best_delta = max(rows, key=lambda p: metric(p, "delta"))
        config = lambda p: f"({p['weight_decay']:.2f}, {p['dropout']:.2f})"
        sentence = (f"For {model}, the largest $\\Delta$ log-odds is {metric(best_delta, 'delta'):.2f} "
                    f"at {config(best_delta)}")
        if complete:
            best_valid = max(rows, key=lambda p: metric(p, "valid"))
            sentence += (f", and the longest mean valid prefix is {metric(best_valid, 'valid'):.2f} bricks "
                         f"at {config(best_valid)}")
        sentences.append(sentence + ".")
    return " ".join(sentences)


def study_findings(group, staged=False):
    sentences = []
    for model in BACKBONES:
        rows = group[model]
        if not all(row["no_eos"] for row in rows):
            continue
        if staged:
            _, interleaved, sequential, _ = rows
            sentences.append(f"For {model}, staging gives {metric(sequential, 'delta'):.2f} $\\Delta$ log-odds "
                             f"and {metric(sequential, 'valid'):.2f} valid bricks, versus "
                             f"{metric(interleaved, 'delta'):.2f} and {metric(interleaved, 'valid'):.2f} "
                             "under interleaving.")
        else:
            labels = {row["arm"]: level for row, level in zip(rows, ("half", "center", "double"), strict=True)}
            best_delta = max(rows, key=lambda row: metric(row, "delta"))
            best_valid = max(rows, key=lambda row: metric(row, "valid"))
            sentence = (f"For {model}, the {labels[best_delta['arm']]} rate has the highest "
                        f"$\\Delta$ log-odds ({metric(best_delta, 'delta'):.2f})")
            if best_delta is best_valid:
                sentence += " and the longest mean valid prefix"
            else:
                sentence += f", and the {labels[best_valid['arm']]} rate gives the longest mean valid prefix"
            sentences.append(f"{sentence} ({metric(best_valid, 'valid'):.2f} bricks).")
    return " ".join(sentences)


def rate(row):
    return {0.00005: r"$5\times10^{-5}$", 0.0001: r"$1\times10^{-4}$",
            0.0002: r"$2\times10^{-4}$", 0.0004: r"$4\times10^{-4}$"}[row["learning_rate"]]


def section(data, exact):
    grid = data["regularization"]
    study = data["learning_and_supervision"]
    complete = all(row["no_eos"] for row in grid + study + data["additional_qwen_checkpoints"])
    lr = {model: sorted((p for p in study if p["backbone"] == model.lower() and p["supervision"] == "full_g"),
                        key=lambda p: p["learning_rate"]) for model in BACKBONES}
    supervision = {model: [lr[model][1]] + [next(p for p in study if p["backbone"] == model.lower() and
                                         p["supervision"] == objective) for objective in list(SUPERVISION)[1:]]
                   for model in BACKBONES}

    grid_rows = []
    for model in BACKBONES:
        rows = sorted((p for p in grid if p["backbone"] == model), key=lambda p: (p["weight_decay"], p["dropout"]))
        for i, p in enumerate(rows):
            grid_rows.append(([model if i == 0 else "", f"{p['weight_decay']:.2f}", f"{p['dropout']:.2f}", str(p["step"])], p))
        grid_rows.append(([r"\addlinespace"], None))
    for i, p in enumerate(data["additional_qwen_checkpoints"]):
        grid_rows.append((["Qwen (additional)" if i == 0 else "", f"{p['weight_decay']:.2f}",
                           f"{p['dropout']:.2f}", str(p["step"])], p))
    lr_rows = [([model if i == 0 else "", rate(p)], p) for model in BACKBONES for i, p in enumerate(lr[model])]
    supervision_rows = [([model if i == 0 else "", SUPERVISION[p["supervision"]],
                          f"{p['dev_full_g_loss']:.3f}", f"{p['dev_m_only_loss']:.3f}"], p)
                        for model in BACKBONES for i, p in enumerate(supervision[model])]

    content = [r"""\clearpage
\section{Hyperparameter sensitivity}
\label{app:hyperparameter-sweeps}

\paragraph{Evaluation protocol.}
All experiments in this section use the RMA training split and the same 100 paired DFS test assemblies.
We compute $\Delta$ log-odds by teacher forcing the long target under each reference condition.
For Pose F1 and Exact@4, we supply the first target brick, draw four completions per condition at each
of three decoding seeds, and average the scores across seeds. Exact@4 requires a fully parseable
completion with the correct part types and poses and no extra parts, ignoring color. NoEOSValid
measures single-brick continuation without an assembly reference. We
reuse the same 64 random starting bricks in three decoding runs with EOS suppressed, count only
newly generated bricks in the valid prefix (up to 99), and average over all 192 continuations per
checkpoint. Sampling uses temperature 1, top-$k$ of 20, and top-$p$ of 0.95. The sweep uses one
training run per setting.

\subsection{Weight decay and LoRA dropout}

For each initialization, we cross AdamW weight decay $\{0.01, 0.05, 0.10\}$ with LoRA input
dropout $\{0.05, 0.10, 0.15\}$ under Full-G supervision. We fix the learning rate at $10^{-4}$
for BrickNet and $2\times10^{-4}$ for Qwen. The LoRA rank and scaling parameter $(r,\alpha)$
are $(16,32)$ for BrickNet and $(64,128)$ for Qwen. We apply LoRA to the attention query,
key, value, and output projections and the feed-forward gate, up, and down projections.
BrickNet is evaluated at step 500 throughout. Qwen uses the development-selected
checkpoints listed in Table~\ref{tab:app-reg-sweep}. Their steps range from 750 to 1500, so the Qwen comparisons include
variation in checkpoint step. The two additional Qwen checkpoints in the table show how results
also vary across steps at the same weight decay and dropout. The step-750 checkpoint at
$(0.01, 0.05)$ is the Qwen Full-G baseline in Table~\ref{tab:tradeoff}. Figure~\ref{fig:app-reg-sweep}
shows the nine grid checkpoints for each initialization.""",
        regularization_findings(grid, complete),
        figure("hyperparameter_regularization", r"Full-G regularization sweep on RMA. Each panel shows all nine combinations of AdamW weight decay and LoRA dropout for one initialization and metric. Color scales are shared across initializations within each metric.", "fig:app-reg-sweep"),
        r"\clearpage",
        latex_table(r"Full-G regularization results. Rows labeled additional report separately evaluated Qwen checkpoints at settings also present in the grid. WD and DO denote AdamW weight decay and LoRA dropout.",
                    "tab:app-reg-sweep", ["Initialization", "WD", "DO", "Step"], "lrrr", grid_rows, exact),
        r"""\subsection{Learning rate}

We halve or double the learning rate around each initialization's Full-G setting and compare
all checkpoints at step 500. BrickNet uses weight decay $0.01$, LoRA dropout $0.10$, and a center
rate of $10^{-4}$. Qwen uses weight decay $0.01$, LoRA dropout $0.15$, and a center rate of
$2\times10^{-4}$. Within each initialization, these trials share AdamW, cosine decay with
3\% warmup, a batch of 32 sequences per optimizer step, and the adapter configuration
from the regularization sweep.""",
        study_findings(lr),
        latex_table(r"Full-G learning-rate sweep at step 500. Each initialization has a separate center rate.",
                    "tab:app-lr-sweep", ["Initialization", "Learning rate"], "lr", lr_rows, exact),
        r"\clearpage",
        r"""\subsection{Supervision mix and order}

For each initialization we reuse the center learning rate and regularization from the learning-rate
sweep. The Full-G objective supervises the full sequence, and $M$-only supervises the missing
module. We compare the pure objectives with two schedules that allocate 75\% of microbatches to
Full-G and 25\% to $M$-only. The interleaved schedule uses six Full-G and two $M$-only
microbatches at each optimizer step. The staged schedule uses Full-G for steps 1--375 and
$M$-only for steps 376--500, carrying forward the AdamW state and learning-rate schedule.
Both mixed schedules use the same ordered training assemblies and a fixed 500-step budget.
Figure~\ref{fig:app-lr-supervision} compares the learning-rate and supervision results.""",
        study_findings(supervision, staged=True),
        "Relative to interleaving, staging improves Pose F1 in both reference conditions for BrickNet, "
        "while Qwen's Pose F1 falls in both conditions.",
        latex_table(r"Supervision comparison at step 500. Dev-G and Dev-M are the held-out losses under the Full-G and $M$-only objectives, measured on the RMA development split.",
                    "tab:app-supervision", ["Initialization", "Schedule", "Dev-G", "Dev-M"], "llrr", supervision_rows, exact),
        figure("hyperparameter_lr_supervision", r"Reference sensitivity and single-brick continuation across learning rates (top) and supervision schedules (bottom). Half and double are relative to each initialization's center rate. Intervals are percentile 95\% bootstrap intervals over paired assemblies for $\Delta$ log-odds and over shared starting bricks for NoEOSValid.", "fig:app-lr-supervision"),
        r"\clearpage",
    ]
    return "\n\n".join(filter(None, content)) + "\n", lr, supervision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("exact", type=Path)
    parser.add_argument("appendix", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layout-preview", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    exact = json.loads(args.exact.read_text(encoding="utf-8"))
    groups = ("regularization", "learning_and_supervision", "additional_qwen_checkpoints")
    rows = [row for group in groups for row in data[group]]
    assert len(rows) == 32 and data["unique_checkpoints"] == len(exact) == 31
    if not args.layout_preview:
        assert all(row["no_eos"] and row["no_eos"]["samples"] == 192 for row in rows)
    for row in rows:
        row["exact_at_4_percent"] = exact[row["weight_arm"]]
    figures = args.destination / "fig"
    figures.mkdir(parents=True, exist_ok=True)
    fragment, lr, supervision = section(data, exact)
    regularization_plot(data["regularization"], figures / "hyperparameter_regularization.pdf")
    study_plot(lr, supervision, figures / "hyperparameter_lr_supervision.pdf")
    (args.destination / "hyperparameter_appendix_section.tex").write_text(fragment, encoding="utf-8", newline="\n")
    (args.destination / "appendix.tex").write_bytes(args.appendix.read_bytes() + b"\n\n" + fragment.encode("utf-8"))
    (args.destination / "hyperparameter_results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
