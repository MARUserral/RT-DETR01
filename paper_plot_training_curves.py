import argparse
import csv
import math
import os
from pathlib import Path


DEFAULT_RESULTS_CSV = Path(
    os.getenv(
        "RESULTS_CSV",
        str(
            Path.home()
            / "Desktop/科研工作区/RT-DETR/实验结果/rtdetr_aifi_hilo_hwd_sfchd_b16_100e/train/results.csv"
        ),
    )
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot publication-ready RT-DETR training curves.")
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--out-dir", type=Path, default=Path("paper_outputs/training_curves"))
    parser.add_argument("--run-label", default="AIFI-HiLo + HWD")
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--formats", default="png,pdf,svg", help="Comma-separated export formats.")
    return parser.parse_args()


def read_results(path):
    if not path.exists():
        raise FileNotFoundError(f"results.csv not found: {path}")
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            rows.append({key.strip(): value.strip() for key, value in row.items()})
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def as_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def series(rows, column):
    if column not in rows[0]:
        available = ", ".join(rows[0].keys())
        raise KeyError(f"Column '{column}' not found. Available columns: {available}")
    return [as_float(row[column]) for row in rows]


def moving_average(values, window):
    if window <= 1:
        return values
    radius = window // 2
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        subset = [v for v in values[start:end] if not math.isnan(v)]
        smoothed.append(sum(subset) / len(subset) if subset else math.nan)
    return smoothed


def best_epoch(rows):
    values = series(rows, "metrics/mAP50-95(B)")
    best_idx = max(range(len(values)), key=lambda idx: values[idx])
    epoch_values = series(rows, "epoch")
    return int(epoch_values[best_idx]), values[best_idx]


def configure_matplotlib():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
        }
    )


def save_figure(fig, out_base, formats, dpi):
    for fmt in formats:
        fmt = fmt.strip().lower().lstrip(".")
        if not fmt:
            continue
        output = out_base.with_suffix(f".{fmt}")
        if fmt in {"png", "jpg", "jpeg", "tif", "tiff"}:
            fig.savefig(output, dpi=dpi, bbox_inches="tight")
        else:
            fig.savefig(output, bbox_inches="tight")
        print(f"Saved: {output}")


def plot_grid(rows, panels, title, out_base, formats, dpi, run_label, smooth_window, y_limits=None):
    import matplotlib.pyplot as plt

    epochs = [int(v) for v in series(rows, "epoch")]
    best_ep, best_map = best_epoch(rows)
    fig, axes = plt.subplots(2, 2 if len(panels) <= 4 else 3, figsize=(7.2, 5.0), constrained_layout=True)
    axes = list(axes.ravel())

    color = "#2F6FBB"
    smooth_color = "#C84630"
    for ax, (column, label) in zip(axes, panels):
        raw = series(rows, column)
        smooth = moving_average(raw, smooth_window)
        ax.plot(epochs, raw, color=color, linewidth=1.0, alpha=0.28, label=f"{run_label} raw")
        ax.plot(epochs, smooth, color=smooth_color, linewidth=1.8, label=f"{run_label} smooth")
        if column == "metrics/mAP50-95(B)":
            ax.axvline(best_ep, color="#333333", linestyle="--", linewidth=0.8)
            ax.text(best_ep, best_map, f" best {best_map:.3f}@{best_ep}", fontsize=7, va="bottom")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        if y_limits and column in y_limits:
            ax.set_ylim(*y_limits[column])

    for ax in axes[len(panels) :]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(title, y=1.10, fontsize=10, fontweight="bold")
    save_figure(fig, out_base, formats, dpi)
    plt.close(fig)


def write_summary(rows, out_dir):
    best_ep, best_map = best_epoch(rows)
    last = rows[-1]
    summary_path = out_dir / "training_curve_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "value"])
        writer.writerow(["epochs", len(rows)])
        writer.writerow(["best_epoch_by_mAP50_95", best_ep])
        writer.writerow(["best_mAP50_95", f"{best_map:.6f}"])
        writer.writerow(["last_epoch", last["epoch"]])
        writer.writerow(["last_precision", last["metrics/precision(B)"]])
        writer.writerow(["last_recall", last["metrics/recall(B)"]])
        writer.writerow(["last_mAP50", last["metrics/mAP50(B)"]])
        writer.writerow(["last_mAP50_95", last["metrics/mAP50-95(B)"]])
    print(f"Saved: {summary_path}")


def main():
    args = parse_args()
    try:
        import matplotlib.pyplot  # noqa: F401
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("matplotlib is required. Install it in your RT-DETR environment.") from exc

    configure_matplotlib()
    rows = read_results(args.results_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    formats = [fmt.strip() for fmt in args.formats.split(",") if fmt.strip()]

    metric_panels = [
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
        ("metrics/mAP50(B)", "mAP@0.50"),
        ("metrics/mAP50-95(B)", "mAP@0.50:0.95"),
    ]
    plot_grid(
        rows,
        metric_panels,
        "Validation metrics during training",
        args.out_dir / "training_metrics_curve",
        formats,
        args.dpi,
        args.run_label,
        args.smooth_window,
        y_limits={column: (0.0, 1.0) for column, _ in metric_panels},
    )

    loss_panels = [
        ("train/giou_loss", "Train GIoU loss"),
        ("train/cls_loss", "Train classification loss"),
        ("train/l1_loss", "Train L1 loss"),
        ("val/giou_loss", "Validation GIoU loss"),
        ("val/cls_loss", "Validation classification loss"),
        ("val/l1_loss", "Validation L1 loss"),
    ]
    plot_grid(
        rows,
        loss_panels,
        "Training and validation losses",
        args.out_dir / "training_loss_curve",
        formats,
        args.dpi,
        args.run_label,
        args.smooth_window,
    )
    write_summary(rows, args.out_dir)


if __name__ == "__main__":
    main()
