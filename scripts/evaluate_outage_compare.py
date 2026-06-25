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
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from kfgins.gnss_outage import (  # noqa: E402
    _load_nav_table,
    _position_errors_at_times,
    build_gnss_outage_mask,
    evaluate_outage_performance,
)


def _finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else np.nan


def _build_error_curve(nav_path, truth_path, intervals):
    nav = _load_nav_table(nav_path)
    truth = _load_nav_table(truth_path)
    times = nav[:, 1].astype(float)
    interval_min = min(start for start, _ in intervals)
    interval_max = max(end for _, end in intervals)
    mask = (times >= interval_min - 30.0) & (times <= interval_max + 30.0)
    curve_times = times[mask]
    errors = _position_errors_at_times(nav, truth, curve_times)
    horizontal = np.linalg.norm(errors[:, 0:2], axis=1)
    error_3d = np.linalg.norm(errors, axis=1)
    return curve_times, horizontal, error_3d


def _shade_outages(ax, intervals):
    for start, end in intervals:
        ax.axvspan(start, end, color="tab:red", alpha=0.16, linewidth=0)


def _write_summary_csv(path, rows):
    fieldnames = [
        "method",
        "outage_index",
        "start",
        "end",
        "samples",
        "outage_end_time",
        "horizontal_max_error",
        "vertical_max_error",
        "error_3d_max",
        "outage_end_horizontal_error",
        "recovery_jump",
        "recovery_jump_3d",
        "rms_horizontal_max",
        "rms_vertical_max",
        "rms_3d_max",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_summary_markdown(path, rows):
    lines = [
        "| method | outage | H max / m | V max / m | 3D max / m | end H / m | jump H / m | jump 3D / m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {method} | {outage_index} | {horizontal_max_error:.6f} | "
            "{vertical_max_error:.6f} | {error_3d_max:.6f} | "
            "{outage_end_horizontal_error:.6f} | {recovery_jump:.6f} | "
            "{recovery_jump_3d:.6f} |".format(**row)
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate GNSS outage performance and plot comparisons.")
    parser.add_argument("--conf", default=os.path.join(PROJECT_DIR, "dataset", "kf-gins.yaml"), help="yaml config path")
    parser.add_argument(
        "--kf-nav",
        default=os.path.join(PROJECT_DIR, "dataset", "KF", "KF_GINS_Navresult.nav"),
        help="KF outage nav result path",
    )
    parser.add_argument(
        "--mhe-nav",
        default=os.path.join(PROJECT_DIR, "dataset", "MHE", "KF_GINS_Navresult.nav"),
        help="MHE outage nav result path",
    )
    parser.add_argument("--truth", default=os.path.join(PROJECT_DIR, "dataset", "truth.nav"), help="truth nav path")
    parser.add_argument("--gnss", default=os.path.join(PROJECT_DIR, "dataset", "GNSS-RTK.txt"), help="GNSS text file path")
    parser.add_argument("--mhe-factors", default=None, help="Deprecated: kept for old commands, not plotted by default")
    parser.add_argument(
        "--outdir",
        default=os.path.join(PROJECT_DIR, "temp", "stage5_full_eval"),
        help="output directory for table and plots",
    )
    parser.add_argument("--kf-label", default="KF-outage")
    parser.add_argument("--mhe-label", default="MHE-outage")
    parser.add_argument("--starttime", type=float, default=None)
    parser.add_argument("--endtime", type=float, default=None)
    parser.add_argument("--init-time", type=float, default=None)
    parser.add_argument("--outage-duration", type=float, default=None)
    parser.add_argument("--interval", type=float, default=None)
    parser.add_argument("--offset", type=float, default=None)
    parser.add_argument("--recover-margin", type=float, default=None)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    config = {}
    outage_cfg = {}
    if args.conf is not None:
        with open(args.conf, "r", encoding="utf-8-sig") as f:
            config = yaml.safe_load(f) or {}
        outage_cfg = config.get("gnss_outage", {}) or {}

    if args.starttime is None and "starttime" not in config:
        raise ValueError("starttime must be provided either by --starttime or --conf")

    starttime = float(args.starttime if args.starttime is not None else config.get("starttime"))
    endtime_arg = args.endtime if args.endtime is not None else config.get("endtime", -1.0)
    init_time = float(args.init_time if args.init_time is not None else outage_cfg.get("init_time", 300.0))
    outage_duration = float(
        args.outage_duration if args.outage_duration is not None else outage_cfg.get("outage_duration", 60.0)
    )
    interval = float(args.interval if args.interval is not None else outage_cfg.get("interval", 180.0))
    offset = float(args.offset if args.offset is not None else outage_cfg.get("offset", 0.0))
    recover_margin = float(
        args.recover_margin if args.recover_margin is not None else outage_cfg.get("recover_margin", 30.0)
    )

    gnss_data = np.loadtxt(args.gnss)
    gnss_time_all = gnss_data[:, 0].astype(float)
    endtime = float(endtime_arg)
    if endtime < 0.0:
        endtime = float(gnss_time_all[-1])
    process_mask = (gnss_time_all >= starttime) & (gnss_time_all <= endtime)
    gnss_time = gnss_time_all[process_mask]
    gnss_mask, intervals = build_gnss_outage_mask(
        gnss_time,
        init_time=init_time,
        outage_duration=outage_duration,
        interval=interval,
        offset=offset,
        recover_margin=recover_margin,
        base_time=starttime,
    )
    if not intervals:
        raise RuntimeError("No outage intervals were generated for the requested time span.")

    used_config_path = os.path.join(args.outdir, "outage_eval_config.txt")
    with open(used_config_path, "w", encoding="utf-8") as f:
        f.write(f"conf={args.conf}\n")
        f.write(f"starttime={starttime}\n")
        f.write(f"endtime={endtime_arg}\n")
        f.write(f"init_time={init_time}\n")
        f.write(f"outage_duration={outage_duration}\n")
        f.write(f"interval={interval}\n")
        f.write(f"offset={offset}\n")
        f.write(f"recover_margin={recover_margin}\n")
        for idx, (start, end) in enumerate(intervals, start=1):
            f.write(f"outage_{idx}=[{start:.9f},{end:.9f})\n")

    methods = [
        (args.kf_label, args.kf_nav),
        (args.mhe_label, args.mhe_nav),
    ]
    rows = []
    curves = {}
    for label, nav_path in methods:
        result = evaluate_outage_performance(nav_path, args.truth, intervals)
        rms = result["rms_outage_max_errors"]
        for item in result["per_outage"]:
            rows.append({
                "method": label,
                "outage_index": int(item["index"]),
                "start": _finite_float(item["start"]),
                "end": _finite_float(item["end"]),
                "samples": int(item["samples"]),
                "outage_end_time": _finite_float(item["outage_end_time"]),
                "horizontal_max_error": _finite_float(item["horizontal_max_error"]),
                "vertical_max_error": _finite_float(item["vertical_max_error"]),
                "error_3d_max": _finite_float(item["error_3d_max"]),
                "outage_end_horizontal_error": _finite_float(item["outage_end_horizontal_error"]),
                "recovery_jump": _finite_float(item["recovery_jump"]),
                "recovery_jump_3d": _finite_float(item["recovery_jump_3d"]),
                "rms_horizontal_max": _finite_float(rms["horizontal"]),
                "rms_vertical_max": _finite_float(rms["vertical"]),
                "rms_3d_max": _finite_float(rms["error_3d"]),
            })
        curves[label] = _build_error_curve(nav_path, args.truth, intervals)

    summary_csv = os.path.join(args.outdir, "outage_summary.csv")
    summary_md = os.path.join(args.outdir, "outage_summary.md")
    _write_summary_csv(summary_csv, rows)
    _write_summary_markdown(summary_md, rows)
    print(f"[OUTAGE_EVAL] wrote summary: {summary_csv}")
    print(f"[OUTAGE_EVAL] wrote markdown: {summary_md}")

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for label, (times, horizontal, error_3d) in curves.items():
        axes[0].plot(times, horizontal, label=label, linewidth=1.2)
        axes[1].plot(times, error_3d, label=label, linewidth=1.2)
    _shade_outages(axes[0], intervals)
    _shade_outages(axes[1], intervals)
    axes[0].set_ylabel("Horizontal error (m)")
    axes[1].set_ylabel("3D error (m)")
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)

    axes[1].set_xlabel("GPS time (s)")

    fig.suptitle("GNSS Outage Performance")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    plot_path = os.path.join(args.outdir, "outage_performance.png")
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"[OUTAGE_EVAL] wrote plot: {plot_path}")


if __name__ == "__main__":
    main()
