#!/usr/bin/python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from kfgins.gnss_outage import _interp_blh_many, _load_nav_table, _position_error_ned, _position_errors_at_times  # noqa: E402


def _unwrap_deg(values):
    return np.unwrap(np.asarray(values, dtype=float) * np.pi / 180.0) * 180.0 / np.pi


def _interp_columns(nav, times, columns, unwrap_angle=False):
    out = np.zeros((len(times), len(columns)), dtype=float)
    nav_time = nav[:, 1].astype(float)
    for j, col in enumerate(columns):
        src = _unwrap_deg(nav[:, col]) if unwrap_angle else nav[:, col].astype(float)
        out[:, j] = np.interp(times, nav_time, src)
    return out


def _error_curves(nav_path, truth_path):
    nav = _load_nav_table(nav_path)
    truth = _load_nav_table(truth_path)

    t_start = max(float(nav[0, 1]), float(truth[0, 1]))
    t_end = min(float(nav[-1, 1]), float(truth[-1, 1]))
    if t_end <= t_start:
        raise ValueError(f"No overlapping time range: {nav_path}")

    times = nav[:, 1].astype(float)
    mask = (times >= t_start) & (times <= t_end)
    times = times[mask]

    pos_err = _position_errors_at_times(nav, truth, times)
    vel_est = _interp_columns(nav, times, [5, 6, 7])
    vel_ref = _interp_columns(truth, times, [5, 6, 7])
    att_est = _interp_columns(nav, times, [8, 9, 10], unwrap_angle=True)
    att_ref = _interp_columns(truth, times, [8, 9, 10], unwrap_angle=True)

    vel_err = vel_est - vel_ref
    att_err = att_est - att_ref
    return {
        "times": times,
        "pos_err": pos_err,
        "vel_err": vel_err,
        "att_err": att_err,
        "pos_norm": np.linalg.norm(pos_err, axis=1),
        "vel_norm": np.linalg.norm(vel_err, axis=1),
        "att_norm": np.linalg.norm(att_err, axis=1),
    }


def _downsample_curves(curves, max_points):
    max_points = int(max_points)
    if max_points <= 0 or curves["times"].size <= max_points:
        return curves
    idx = np.linspace(0, curves["times"].size - 1, max_points).astype(int)
    return {
        "times": curves["times"][idx],
        "pos_err": curves["pos_err"][idx, :],
        "vel_err": curves["vel_err"][idx, :],
        "att_err": curves["att_err"][idx, :],
        "pos_norm": curves["pos_norm"][idx],
        "vel_norm": curves["vel_norm"][idx],
        "att_norm": curves["att_norm"][idx],
    }


def _downsample_indices(size, max_points):
    max_points = int(max_points)
    if max_points <= 0 or size <= max_points:
        return np.arange(size, dtype=int)
    return np.linspace(0, size - 1, max_points).astype(int)


def _fixed_ned_trajectory(nav, times, origin_blh):
    blh_many = _interp_blh_many(nav, times)
    ned = np.zeros((times.size, 3), dtype=float)
    for idx in range(times.size):
        ned[idx, :] = _position_error_ned(blh_many[idx], origin_blh)
    return ned


def _trajectory_curves(methods, truth_path, max_points):
    truth = _load_nav_table(truth_path)
    t_start = float(truth[0, 1])
    t_end = float(truth[-1, 1])
    loaded_methods = []
    for label, nav_path in methods:
        nav = _load_nav_table(nav_path)
        t_start = max(t_start, float(nav[0, 1]))
        t_end = min(t_end, float(nav[-1, 1]))
        loaded_methods.append((label, nav))
    if t_end <= t_start:
        raise ValueError("No overlapping time range for trajectory plotting")

    truth_times_all = truth[:, 1].astype(float)
    mask = (truth_times_all >= t_start) & (truth_times_all <= t_end)
    truth_times = truth_times_all[mask]
    idx = _downsample_indices(truth_times.size, max_points)
    times = truth_times[idx]
    origin_blh = _interp_blh_many(truth, np.array([times[0]], dtype=float))[0]

    curves = {
        "Truth": {
            "times": times,
            "ned": _fixed_ned_trajectory(truth, times, origin_blh),
            "height": _interp_blh_many(truth, times)[:, 2],
        }
    }
    for label, nav in loaded_methods:
        curves[label] = {
            "times": times,
            "ned": _fixed_ned_trajectory(nav, times, origin_blh),
            "height": _interp_blh_many(nav, times)[:, 2],
        }
    return curves


def _rms(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(values * values)))


def _mae(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.mean(np.abs(values)))


def _max_abs(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.max(np.abs(values)))


def _metrics(label, curves):
    pos = curves["pos_err"]
    vel = curves["vel_err"]
    att = curves["att_err"]
    return {
        "method": label,
        "samples": int(curves["times"].size),
        "time_start": float(curves["times"][0]),
        "time_end": float(curves["times"][-1]),
        "pos_norm_rmse": _rms(curves["pos_norm"]),
        "pos_norm_mae": _mae(curves["pos_norm"]),
        "pos_norm_max": _max_abs(curves["pos_norm"]),
        "posN_rmse": _rms(pos[:, 0]),
        "posE_rmse": _rms(pos[:, 1]),
        "posD_rmse": _rms(pos[:, 2]),
        "vel_norm_rmse": _rms(curves["vel_norm"]),
        "vel_norm_mae": _mae(curves["vel_norm"]),
        "vel_norm_max": _max_abs(curves["vel_norm"]),
        "velN_rmse": _rms(vel[:, 0]),
        "velE_rmse": _rms(vel[:, 1]),
        "velD_rmse": _rms(vel[:, 2]),
        "att_norm_rmse": _rms(curves["att_norm"]),
        "att_norm_mae": _mae(curves["att_norm"]),
        "att_norm_max": _max_abs(curves["att_norm"]),
        "roll_rmse": _rms(att[:, 0]),
        "pitch_rmse": _rms(att[:, 1]),
        "yaw_rmse": _rms(att[:, 2]),
    }


def _write_csv(path, rows):
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _transpose_rows(rows):
    if not rows:
        return []
    metric_names = [name for name in rows[0].keys() if name != "method"]
    labels = [row["method"] for row in rows]
    transposed = []
    for metric in metric_names:
        row = {"metric": metric}
        for label, src in zip(labels, rows):
            row[label] = src.get(metric, "")
        transposed.append(row)
    return transposed


def _write_transposed_csv(path, rows):
    transposed = _transpose_rows(rows)
    if not transposed:
        return
    fieldnames = list(transposed[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in transposed:
            writer.writerow(row)


def _parse_method_specs(specs):
    methods = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Method spec must be LABEL=PATH, got: {spec}")
        label, path = spec.split("=", 1)
        label = label.strip()
        path = path.strip()
        if not label or not path:
            raise ValueError(f"Invalid method spec: {spec}")
        methods.append((label, path))
    return methods

def _plot_norm_curves(curves_by_label, outdir):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for label, curves in curves_by_label.items():
        times = curves["times"]
        axes[0].plot(times, curves["pos_norm"], label=label, linewidth=1.0)
        axes[1].plot(times, curves["vel_norm"], label=label, linewidth=1.0)
        axes[2].plot(times, curves["att_norm"], label=label, linewidth=1.0)
    axes[0].set_ylabel("Position error norm (m)")
    axes[1].set_ylabel("Velocity error norm (m/s)")
    axes[2].set_ylabel("Attitude error norm (deg)")
    axes[2].set_xlabel("GPS time (s)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle("Normal Loose-Coupled Performance")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(outdir, "normal_error_norms.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_component_curves(curves_by_label, outdir):
    groups = [
        ("pos_err", ["N", "E", "D"], "Position error (m)", "normal_position_errors.png"),
        ("vel_err", ["N", "E", "D"], "Velocity error (m/s)", "normal_velocity_errors.png"),
        ("att_err", ["R", "P", "Y"], "Attitude error (deg)", "normal_attitude_errors.png"),
    ]
    paths = []
    for key, component_labels, ylabel, filename in groups:
        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
        for label, curves in curves_by_label.items():
            for idx in range(3):
                axes[idx].plot(curves["times"], curves[key][:, idx], label=label, linewidth=1.0)
        for idx, ax in enumerate(axes):
            ax.set_ylabel(f"{component_labels[idx]} {ylabel}")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left")
        axes[-1].set_xlabel("GPS time (s)")
        fig.tight_layout()
        path = os.path.join(outdir, filename)
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def _plot_trajectory_curves(traj_by_label, outdir):
    fig, ax = plt.subplots(1, 1, figsize=(9, 9))
    for label, traj in traj_by_label.items():
        if label == "Truth":
            ax.plot(traj["ned"][:, 1], traj["ned"][:, 0], label=label, color="black", linewidth=2.0)
        else:
            ax.plot(traj["ned"][:, 1], traj["ned"][:, 0], label=label, linewidth=1.1)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("Horizontal Trajectory")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    horizontal_path = os.path.join(outdir, "normal_horizontal_trajectory.png")
    fig.savefig(horizontal_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(13, 5))
    for label, traj in traj_by_label.items():
        if label == "Truth":
            ax.plot(traj["times"], traj["height"], label=label, color="black", linewidth=2.0)
        else:
            ax.plot(traj["times"], traj["height"], label=label, linewidth=1.1)
    ax.set_xlabel("GPS time (s)")
    ax.set_ylabel("Height (m)")
    ax.set_title("Vertical Height Profile")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    height_path = os.path.join(outdir, "normal_height_profile.png")
    fig.savefig(height_path, dpi=180)
    plt.close(fig)
    return [horizontal_path, height_path]


def main():
    parser = argparse.ArgumentParser(description="Evaluate normal loose-coupled KF/MHE experiment results.")
    parser.add_argument("--truth", default=os.path.join(PROJECT_DIR, "dataset", "truth.nav"), help="truth nav path")
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="method spec in LABEL=PATH format; can be repeated",
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(PROJECT_DIR, "temp", "normal_compare"),
        help="output directory for tables and plots",
    )
    parser.add_argument("--max-plot-points", type=int, default=200000, help="downsample plots only; metrics stay full")
    parser.add_argument("--max-points", type=int, default=None, help="deprecated alias for --max-plot-points")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    methods = _parse_method_specs(args.method)

    rows = []
    curves_by_label = {}
    for label, nav_path in methods:
        curves = _error_curves(nav_path, args.truth)
        curves_by_label[label] = _downsample_curves(
            curves,
            args.max_points if args.max_points is not None else args.max_plot_points,
        )
        rows.append(_metrics(label, curves))
    traj_by_label = _trajectory_curves(
        methods,
        args.truth,
        args.max_points if args.max_points is not None else args.max_plot_points,
    )

    summary_csv = os.path.join(args.outdir, "normal_summary.csv")
    _write_transposed_csv(summary_csv, rows)
    norm_plot = _plot_norm_curves(curves_by_label, args.outdir)
    component_plots = _plot_component_curves(curves_by_label, args.outdir)
    trajectory_plots = _plot_trajectory_curves(traj_by_label, args.outdir)

    print(f"[NORMAL_EVAL] wrote summary: {summary_csv}")
    print(f"[NORMAL_EVAL] wrote plot: {norm_plot}")
    for path in component_plots + trajectory_plots:
        print(f"[NORMAL_EVAL] wrote plot: {path}")


if __name__ == "__main__":
    main()
