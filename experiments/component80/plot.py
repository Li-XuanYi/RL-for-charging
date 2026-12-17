"""Draw the 80% SOC component comparison from the archived episode scores."""
import csv
from pathlib import Path
from statistics import mean

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
SEEDS = (7, 17, 27, 37, 47)
LABELS = {
    "mba_rl": "MBA-RL",
    "no_mixer": "No mixer",
    "no_sharing": "No parameter\nsharing",
    "no_balance": "No balancing\nreward",
}
CASES = tuple(f"E3_test_{i:03d}" for i in range(12))
INK, GRAY, GRID = "#182D3D", "#485E70", "#DCE4EA"
TEAL, BLUE, LIGHT, ORANGE = "#007969", "#376FA0", "#77A7CA", "#BF4B12"


def load_results(path):
    """Keep the true case order within each run, including the lone success in seed 47."""
    data = {m: {s: {} for s in SEEDS} for m in (*LABELS, "base_qmix")}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = data[row["method"]][int(row["seed"])]
            case = row["case"]
            value = float(row["imbalance_soc_s"])
            completed = int(row["completed"])
            if case in group or not 0 < value < float("inf") or completed not in (0, 1):
                raise ValueError(f"Invalid or duplicate episode: {row}")
            if not completed and float(row["charge_s"]) != 5400:
                raise ValueError("A non-timeout failure needs a separate marker.")
            group[case] = value, completed
    for method, runs in data.items():
        for seed, run in runs.items():
            if set(run) != set(CASES):
                raise ValueError(f"{method}, seed {seed} needs all 12 test conditions.")
    return data


def run_means(runs):
    return [mean(v for v, _ in runs[s].values()) for s in SEEDS]


def draw(data, *, numeric=False):
    # Work in typographic points so that text and marks scale together at column width.
    width, height = 270, 140
    fig = Figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, content, size=7.6, color=INK, align="center", bold=False, **kwargs):
        ax.text(x, y, content, fontsize=size, ha=align, va="center", color=color,
                weight="bold" if bold else "normal", linespacing=1.08, **kwargs)

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, edgecolor="none", facecolor=color))

    def line(x1, y1, x2, y2, color=GRID, lw=.5, **kwargs):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="butt", **kwargs)

    label(1, 7, "a", 11, align="left", bold=True)
    label(14, 7, "Accumulated imbalance (SOC·s)", 8.25, align="left", bold=True)
    label(158, 7, "b", 11, align="left", bold=True)
    label(171, 7, "Imbalance by seed" if numeric else "Task completion", 8.5,
          align="left", bold=True)
    seed_x = [166.5 + 17*j for j in range(len(SEEDS))]
    n = len(SEEDS) * len(CASES)
    if numeric:
        for x, seed in zip(seed_x, SEEDS):
            label(x, 20, str(seed), 7.1, GRAY, bold=True)
    else:
        label(197.5, 20, f"{n} test episodes", 7.1, GRAY)

    # Use a linear scale. Only the three historical variants share the Base QMIX target.
    def position(area):
        if not 0 <= area <= 400:
            raise ValueError("Update the horizontal scale for the supplied data.")
        return 54 + 78 * area / 400

    for tick in range(0, 401, 100):
        x = position(tick)
        line(x, 26, x, 123, zorder=.2)
        label(x, 132, str(tick), 7.1, GRAY)
    line(position(0), 123, position(400), 123, GRAY, .6)
    base = mean(run_means(data["base_qmix"]))
    label(position(base), 20, f"Base QMIX  {base:.2f}", 7.1, GRAY, bold=True)
    line(position(base), 26, position(base), 123, INK, .85, ls=(0, (2.5, 2)))

    for (method, name), y in zip(LABELS.items(), (35, 61, 87, 113)):
        full = method == "mba_rl"
        runs = data[method]
        values = run_means(runs)
        avg = mean(values)
        label(1.5, y, name, 7.65, TEAL if full else INK, "left", full)
        box(position(0), y-6, position(avg)-position(0), 12, TEAL if full else BLUE)
        label(position(avg)+2.4, y, f"{avg:.2f}", 7.5, align="left", bold=True,
              bbox=dict(facecolor="white", edgecolor="none", pad=.35))
        counts = [sum(runs[seed][case][1] for case in CASES) for seed in SEEDS]
        total = sum(counts)
        if numeric:
            for x, count, value in zip(seed_x, counts, values):
                timed_out = count < len(CASES)
                box(x-8, y-6.8, 16, 13.6, ORANGE if timed_out else "#DEEBF5")
                label(x, y, f"{value:.0f}", 7.05, "white" if timed_out else INK, bold=timed_out)
        else:
            # One continuous strip per method, grouped by outcome across all runs.
            for k in range(n):
                xx, yy = 158.5 + (k // 3)*3.95, y-5.55 + (k % 3)*3.95
                box(xx, yy, 3.2, 3.2, LIGHT if k < total else ORANGE)
                if k >= total:
                    line(xx+.5, yy+2.7, xx+2.7, yy+.5, "white", .48)
        pct = f"{100*total/n:.2f}".rstrip("0").rstrip(".")
        label(268.5, y, pct+"%", 7.75, ORANGE if total < n else INK, "right", True)
    if numeric:
        box(174, 129.3, 5.4, 5.4, ORANGE)
        label(182, 132, "Run with timeouts", 7, GRAY, "left")
    else:
        box(159, 129.3, 5.4, 5.4, LIGHT)
        label(167, 132, "Completed", 7, GRAY, "left")
        box(216, 129.3, 5.4, 5.4, ORANGE)
        line(217, 133.7, 220.4, 130.3, "white", .65)
        label(224, 132, "Timed out", 7, GRAY, "left")
    return fig


def main():
    data = load_results(HERE / "cases.csv")
    with rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "component80"}):
        fig = draw(data)
        fig.savefig(HERE / "preview.png", dpi=400)
        fig.savefig(HERE / "component_ablation.svg", metadata={"Date": None})
        fig.savefig(HERE.parents[1] / "figures/component_ablation.pdf", metadata={"CreationDate": None})
        draw(data, numeric=True).savefig(HERE / "by_seed.png", dpi=400)


if __name__ == "__main__":
    main()
