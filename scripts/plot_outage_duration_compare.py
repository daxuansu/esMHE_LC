#!/usr/bin/python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kfgins.gnss_outage import _load_nav_table, _position_errors_at_times  # noqa: E402


def _read_summary(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _as_float(value, default=np.nan):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def _duration_tag(duration_s):
    value = float(duration_s)
    return f"{int(value) if value.is_integer() else value:g}s"


def _resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def _intervals_for_duration(rows, duration_s):
    intervals = []
    for row in rows:
        if row.get("row_type") != "interval":
            continue
        if abs(_as_float(row.get("duration_s")) - float(duration_s)) > 1e-9:
            continue
        if row.get("method") != "KF":
            continue
        start = _as_float(row.get("outage_start"))
        end = _as_float(row.get("outage_end"))
        if np.isfinite(start) and np.isfinite(end):
            intervals.append((start, end))
    intervals.sort(key=lambda item: item[0])
    return intervals


def _nav_paths_for_duration(rows, duration_s):
    paths = {}
    for row in rows:
        if row.get("row_type") != "aggregate":
            continue
        if abs(_as_float(row.get("duration_s")) - float(duration_s)) > 1e-9:
            continue
        method = row.get("method")
        nav_path = row.get("nav_path")
        if method and nav_path:
            paths[method] = _resolve_path(nav_path)
    return paths


def _aggregate_rows_for_duration(rows, duration_s):
    out = {}
    for row in rows:
        if row.get("row_type") != "aggregate":
            continue
        if abs(_as_float(row.get("duration_s")) - float(duration_s)) > 1e-9:
            continue
        out[row.get("method")] = row
    return out


def _shade_intervals(ax, intervals):
    for start, end in intervals:
        ax.axvspan(start, end, color="tab:red", alpha=0.14, linewidth=0)


def _savefig(fig, path, dpi=180):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=path.suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        fig.savefig(tmp_path, dpi=dpi)
        if path.exists():
            path.unlink()
        shutil.move(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _build_error_curves(nav_path, truth_path, intervals, pad_s):
    nav = _load_nav_table(str(nav_path))
    truth = _load_nav_table(str(truth_path))
    times = nav[:, 1].astype(float)
    t0 = max(float(times[0]), min(start for start, _ in intervals) - float(pad_s))
    t1 = min(float(times[-1]), max(end for _, end in intervals) + float(pad_s))
    mask = (times >= t0) & (times <= t1)
    curve_times = times[mask]
    errors = _position_errors_at_times(nav, truth, curve_times)
    horizontal = np.linalg.norm(errors[:, 0:2], axis=1)
    error_3d = np.linalg.norm(errors, axis=1)
    return {
        "times": curve_times,
        "horizontal": horizontal,
        "error_3d": error_3d,
    }


def _plot_error_curves(duration_s, curves, intervals, outdir):
    tag = _duration_tag(duration_s)
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for method, curve in curves.items():
        axes[0].plot(curve["times"], curve["horizontal"], label=method, linewidth=1.0)
        axes[1].plot(curve["times"], curve["error_3d"], label=method, linewidth=1.0)

    labels = [
        "Horizontal error (m)",
        "3D error (m)",
    ]
    for ax, label in zip(axes, labels):
        _shade_intervals(ax, intervals)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
    axes[-1].set_xlabel("GPS time (s)")
    fig.suptitle(f"GNSS Outage KF vs MHE, duration={tag}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = outdir / f"outage_{tag}_kf_mhe_error_curves.png"
    _savefig(fig, path, dpi=180)
    plt.close(fig)
    return path


def _plot_metric_bars(duration_s, aggregate_rows, outdir):
    tag = _duration_tag(duration_s)
    metrics = [
        ("rms_horizontal_max", "RMS H max (m)"),
        ("rms_3d_max", "RMS 3D max (m)"),
        ("horizontal_max_error", "Worst H max (m)"),
        ("error_3d_max", "Worst 3D max (m)"),
        ("outage_end_horizontal_error", "Mean end H (m)"),
        ("recovery_jump_3d", "Mean recovery jump 3D (m)"),
    ]
    methods = [m for m in ("KF", "MHE") if m in aggregate_rows]
    x = np.arange(len(metrics), dtype=float)
    width = 0.36

    fig, ax = plt.subplots(1, 1, figsize=(13, 5.5))
    for idx, method in enumerate(methods):
        values = [_as_float(aggregate_rows[method].get(key)) for key, _ in metrics]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        ax.bar(x + offset, values, width=width, label=method)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], rotation=20, ha="right")
    ax.set_ylabel("Error (m)")
    ax.set_title(f"GNSS Outage Aggregate Metrics, duration={tag}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    path = outdir / f"outage_{tag}_kf_mhe_metric_bars.png"
    _savefig(fig, path, dpi=180)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Plot KF/MHE outage comparison for selected outage durations.")
    parser.add_argument(
        "--summary",
        default=str(PROJECT_DIR / "temp" / "outage_duration_sweep" / "outage_duration_sweep_summary.csv"),
    )
    parser.add_argument("--truth", default=str(PROJECT_DIR / "dataset" / "truth.nav"))
    parser.add_argument("--durations", nargs="+", type=float, default=[5, 30])
    parser.add_argument(
        "--outdir",
        default=str(PROJECT_DIR / "temp" / "outage_duration_sweep" / "plots"),
    )
    parser.add_argument("--pad-s", type=float, default=30.0, help="seconds shown before first outage and after last outage")
    args = parser.parse_args()

    rows = _read_summary(args.summary)
    truth_path = _resolve_path(args.truth)
    outdir = _resolve_path(args.outdir)
    if not outdir.exists():
        outdir.mkdir(parents=True, exist_ok=True)

    written = []
    for duration_s in args.durations:
        intervals = _intervals_for_duration(rows, duration_s)
        if not intervals:
            raise RuntimeError(f"No intervals found in summary for duration={duration_s:g}s")
        nav_paths = _nav_paths_for_duration(rows, duration_s)
        missing = [method for method in ("KF", "MHE") if method not in nav_paths]
        if missing:
            raise RuntimeError(f"Missing nav path for duration={duration_s:g}s methods={missing}")

        curves = {
            method: _build_error_curves(nav_path, truth_path, intervals, args.pad_s)
            for method, nav_path in nav_paths.items()
            if method in ("KF", "MHE")
        }
        aggregate_rows = _aggregate_rows_for_duration(rows, duration_s)

        written.append(_plot_error_curves(duration_s, curves, intervals, outdir))
        written.append(_plot_metric_bars(duration_s, aggregate_rows, outdir))

    for path in written:
        print(f"[OUTAGE_PLOT] wrote plot: {path}")


if __name__ == "__main__":
    main()
