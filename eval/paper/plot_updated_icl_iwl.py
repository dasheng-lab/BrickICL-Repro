"""Draw the ICL–IWL figure from the updated appendix evaluation."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D


BLUE, ORANGE, GRAY = "#2464a6", "#db781c", "#adb4be"
INK, RED = "#131d31", "#b72318"

COMPARISONS = (
    (1, "frozen_official", "BrickNet PT (released)", BLUE),
    (2, "fullg_pt", "BrickNet · RMA · Full-G", BLUE),
    (3, "direct_g", "Qwen · RMA · Full-G · WD .01 / DO .05", ORANGE),
    (4, "post_pt", "BrickNet · RMA · M-only", BLUE),
    (5, "plain", "BrickNet · original · Full-G", GRAY),
    (6, "qwen_order_plain", "Qwen · original · Full-G", GRAY),
)

# Both panels share the same .01/.05 checkpoint for point 3.
GRID = (
    (3, ".01/.05", "direct_g"),
    (9, ".01/.10", "grid_qwen_fullg_wd001_do010"),
    (10, ".01/.15", "grid_qwen_fullg_wd001_do015"),
    (11, ".05/.05", "grid_qwen_fullg_wd005_do005"),
    (7, ".05/.10", "grid_qwen_fullg_wd005_do010"),
    (12, ".05/.15", "grid_qwen_fullg_wd005_do015"),
    (13, ".10/.05", "grid_qwen_fullg_wd010_do005"),
    (14, ".10/.10", "grid_qwen_fullg_wd010_do010"),
    (8, ".10/.15", "qwen_regularized_1000"),
)
SELECTED_GRID_POINT = 14


def numbered_point(axis, xy, number, color, circle_size, starred=False):
    x, y = xy
    axis.scatter(x, y, s=540 if starred else circle_size, marker="*" if starred else "o",
                 color=color, edgecolors="white", linewidths=1, zorder=4)
    label = axis.annotate(str(number), xy, (0, -.55), textcoords="offset points", ha="center", va="center",
                          fontsize=7.1 if number >= 10 else 7.7, weight="bold", color="white", zorder=5)
    if color == GRAY:
        label.set_path_effects([patheffects.withStroke(linewidth=.7, foreground="#6a7380")])


def plot(rows, output):
    def coordinate(arm):
        row = rows[arm]
        assert row["no_eos"]["samples"] in (64, 192)
        return row["no_eos"]["valid"], row["delta_log_odds"]

    samples = {rows[arm]["no_eos"]["samples"] for _, arm, _, _ in COMPARISONS}
    samples.update(rows[arm]["no_eos"]["samples"] for _, _, arm in GRID)
    sample_count, = samples

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 4.2), facecolor="white")
    main = fig.add_axes([.286, .157, .398, .689])
    zoom = fig.add_axes([.746, .157, .233, .689])
    fig.text(.023, .972, "ICL and IWL under different training choices", fontsize=16, weight="bold", va="top")

    for axis, title in ((main, "(a) Brick prior and training objective"), (zoom, "(b) Regularization zoom")):
        axis.set_title(title, loc="left", weight="bold", fontsize=11, pad=9)
        axis.set_xlabel("IWL: no-EOS valid length (added bricks)")
        axis.set_ylabel("ICL: Δ log-odds")
        axis.grid(color="#e0e6ee")
        axis.set_axisbelow(True)

    main.set(xlim=(54, 97), ylim=(12, 47.5), xticks=[55, 65, 75, 85, 95], yticks=[15, 20, 25, 30, 35, 40, 45])
    points = {number: coordinate(arm) for number, arm, _, _ in COMPARISONS}
    for start, end, color in ((1, 2, INK), (2, 3, INK), (2, 4, RED)):
        main.annotate("", xy=points[end], xytext=points[start],
                      arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.9,
                                  "shrinkA": 6.1, "shrinkB": 5.7}, zorder=4.5)
    label_x = 66.5
    start_x, start_y = points[2]
    end_x, end_y = points[3]
    arrow_y = start_y + (end_y - start_y) * (label_x - start_x) / (end_x - start_x)
    main.text(label_x, max(22, arrow_y + 1.4), "weaker brick prior", size=8.5,
              style="italic", rotation=-2, color=INK)
    for number, _, _, color in COMPARISONS:
        numbered_point(main, points[number], number, color, circle_size=190)

    handles = [Line2D([], [], marker="o", markersize=5, lw=0, color=color, label=label)
               for color, label in ((BLUE, "BrickNet"), (ORANGE, "Qwen"), (GRAY, "original data (control)"))]
    handles += [Line2D([], [], color=INK, label="prior-strength chain (1→2→3)"),
                Line2D([], [], color=RED, label="training-objective chain (2→4)")]
    main.legend(handles=handles, loc="upper right", frameon=False, fontsize=7.6, handletextpad=.8)

    zoom.set(xlim=(52.3, 66.55), ylim=(20.25, 24.2), xticks=[54, 57, 60, 63, 66], yticks=[21, 22, 23, 24])
    for number, _, arm in GRID:
        numbered_point(zoom, coordinate(arm), number, ORANGE, circle_size=188, starred=number == SELECTED_GRID_POINT)

    fig.text(.023, .827, "(a) Checkpoints", fontsize=9, weight="bold", va="center")
    for index, (number, _, label, color) in enumerate(COMPARISONS):
        y = .765 - index * .062
        fig.text(.023, y, str(number), weight="bold", color=color, va="center")
        fig.text(.041, y, label, fontsize=8.1, va="center")
    fig.text(.023, .36, "(b) WD / DO", fontsize=9, weight="bold", va="center")
    for index, (number, label, _) in enumerate(GRID):
        row, column = divmod(index, 3)
        x, y = .023 + column * .075, .298 - row * .057
        fig.text(x, y, str(number), color=ORANGE, weight="bold", va="center")
        fig.text(x + .02, y, "Baseline" if number in points else label.replace("/", " / "), fontsize=8,
                 weight="bold" if number == SELECTED_GRID_POINT else "normal", va="center")
    fig.text(.023, .112, "Star: selected configuration", fontsize=8, va="center")
    if sample_count == 192:
        fig.text(.023, .067, "No-EOS means over 3 runs × 64 starting bricks", fontsize=8, va="center")

    for axis, coordinates, margin in ((main, list(points.values()), 1.5),
                                      (zoom, [coordinate(arm) for _, _, arm in GRID], .7)):
        start, stop = axis.get_xlim()
        axis.set_xlim(min(start, min(x for x, _ in coordinates) - margin),
                      max(stop, max(x for x, _ in coordinates) + margin))
        bottom,top=axis.get_ylim()
        axis.set_ylim(min(bottom,min(y for _,y in coordinates)-.8),max(top,max(y for _,y in coordinates)+.8))
        assert all(axis.get_xlim()[0] < x < axis.get_xlim()[1] and axis.get_ylim()[0] < y < axis.get_ylim()[1]
                   for x, y in coordinates)

    start, end = points[4], points[2]
    dx, dy = main.transData.transform(end) - main.transData.transform(start)
    length = math.hypot(dx, dy)
    center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    main.annotate("M-only ← Full-G", center, (-8 * dy / length, 8 * dx / length),
                  textcoords="offset points", fontsize=8, color=RED, ha="center", va="center",
                  rotation=math.degrees(math.atan2(dy, dx)), rotation_mode="anchor")

    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--point3-grid", type=Path,
                        help="Use the development-selected .01/.05 checkpoint in the appendix results.")
    args = parser.parse_args()
    with args.data.open(encoding="utf-8") as source:
        records = {r["arm"]: r for r in json.load(source)}
    if args.point3_grid is not None:
        with args.point3_grid.open(encoding="utf-8") as source:
            grid_results = json.load(source)["regularization"]
        point3, = [row for row in grid_results if row["arm"] == "grid_qwen_fullg_wd001_do005"]
        assert point3["step"] == 1500 and point3["no_eos"]["samples"] == 192
        records["direct_g"] = {
            "delta_log_odds": point3["completion"]["delta_log_odds"]["mean"],
            "no_eos": {"valid": point3["no_eos"]["mean"], "samples": point3["no_eos"]["samples"]},
        }
    assert len({setting for _, setting, _ in GRID}) == len(GRID) == 9
    assert {number for number, *_ in COMPARISONS + GRID} == set(range(1, 15))
    plot(records, args.output)
