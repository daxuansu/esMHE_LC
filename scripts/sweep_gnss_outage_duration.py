#!/usr/bin/python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kfgins.gnss_outage import build_gnss_outage_mask, evaluate_outage_performance  # noqa: E402


def _resolve_project_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def _load_base_config(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def _load_gnss_times(gnss_path, starttime, endtime):
    data = np.loadtxt(gnss_path)
    times = np.asarray(data[:, 0], dtype=float)
    if float(endtime) < 0.0:
        endtime = float(times[-1])
    mask = (times >= float(starttime)) & (times <= float(endtime))
    return times[mask], float(endtime)


def _window_relation(duration_s, window_size):
    duration_s = float(duration_s)
    window_size = float(window_size)
    if duration_s < window_size:
        return "shorter_than_window"
    if duration_s > window_size:
        return "longer_than_window"
    return "equal_to_window"


def _write_case_config(base_cfg, mode, duration_s, output_rel, case_conf_path, window_size):
    cfg = dict(base_cfg)
    cfg["mode"] = mode
    cfg["outputpath"] = output_rel

    outage_cfg = dict(cfg.get("gnss_outage", {}) or {})
    outage_cfg["enable"] = True
    outage_cfg["outage_duration"] = float(duration_s)
    cfg["gnss_outage"] = outage_cfg

    delay_cfg = dict(cfg.get("gnss_delay", {}) or {})
    delay_cfg["enable"] = False
    cfg["gnss_delay"] = delay_cfg

    zupt_cfg = dict(cfg.get("zupt", {}) or {})
    zupt_cfg["enable"] = False
    cfg["zupt"] = zupt_cfg

    mhe_cfg = dict(cfg.get("mhe", {}) or {})
    mhe_cfg["window_size"] = int(window_size)
    cfg["mhe"] = mhe_cfg

    case_conf_path.parent.mkdir(parents=True, exist_ok=True)
    with open(case_conf_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return cfg


def _run_solver(conf_path, log_path):
    cmd = [sys.executable, str(PROJECT_DIR / "src" / "kf_gins.py"), "--conf", str(conf_path)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="ignore") as log:
        log.write("[COMMAND] " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(PROJECT_DIR), stdout=log, stderr=subprocess.STDOUT)
    return int(proc.returncode)


def _rms(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(values * values)))


def _mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.mean(values))


def _max(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.max(values))


def _evaluate_case(method, nav_path, truth_path, intervals):
    result = evaluate_outage_performance(str(nav_path), str(truth_path), intervals)
    per = result["per_outage"]
    rms = result["rms_outage_max_errors"]

    aggregate = {
        "method": method,
        "row_type": "aggregate",
        "outage_index": "ALL",
        "outage_start": "",
        "outage_end": "",
        "samples": int(sum(int(item["samples"]) for item in per)),
        "outage_end_time": "",
        "horizontal_max_error": _max([item["horizontal_max_error"] for item in per]),
        "vertical_max_error": _max([item["vertical_max_error"] for item in per]),
        "error_3d_max": _max([item["error_3d_max"] for item in per]),
        "outage_end_horizontal_error": _mean([item["outage_end_horizontal_error"] for item in per]),
        "recovery_jump": _mean([item["recovery_jump"] for item in per]),
        "recovery_jump_3d": _mean([item["recovery_jump_3d"] for item in per]),
        "rms_horizontal_max": float(rms["horizontal"]),
        "rms_vertical_max": float(rms["vertical"]),
        "rms_3d_max": float(rms["error_3d"]),
    }

    rows = [aggregate]
    for item in per:
        rows.append(
            {
                "method": method,
                "row_type": "interval",
                "outage_index": int(item["index"]),
                "outage_start": float(item["start"]),
                "outage_end": float(item["end"]),
                "samples": int(item["samples"]),
                "outage_end_time": float(item["outage_end_time"]),
                "horizontal_max_error": float(item["horizontal_max_error"]),
                "vertical_max_error": float(item["vertical_max_error"]),
                "error_3d_max": float(item["error_3d_max"]),
                "outage_end_horizontal_error": float(item["outage_end_horizontal_error"]),
                "recovery_jump": float(item["recovery_jump"]),
                "recovery_jump_3d": float(item["recovery_jump_3d"]),
                "rms_horizontal_max": float(rms["horizontal"]),
                "rms_vertical_max": float(rms["vertical"]),
                "rms_3d_max": float(rms["error_3d"]),
            }
        )
    return rows


def _write_csv(path, rows):
    fieldnames = [
        "duration_s",
        "window_size",
        "duration_vs_window",
        "method",
        "row_type",
        "outage_index",
        "outage_start",
        "outage_end",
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
        "nav_path",
        "log_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Run and evaluate normal GNSS outage sweep with fixed MHE window size."
    )
    parser.add_argument("--base-conf", default=str(PROJECT_DIR / "dataset" / "kf-gins.yaml"))
    parser.add_argument("--outdir", default=str(PROJECT_DIR / "temp" / "outage_duration_sweep"))
    parser.add_argument("--durations", nargs="+", type=float, default=[1, 2, 5, 10, 30, 60])
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--skip-run", action="store_true", help="Only evaluate existing outputs in outdir.")
    args = parser.parse_args()

    base_conf_path = Path(args.base_conf)
    outdir = Path(args.outdir)
    base_cfg = _load_base_config(base_conf_path)
    truth_path = _resolve_project_path(base_cfg.get("truthpath", "./dataset/truth.nav"))
    gnss_path = _resolve_project_path(base_cfg["gnsspath"])
    starttime = float(base_cfg["starttime"])
    endtime_cfg = float(base_cfg.get("endtime", -1.0))

    outage_cfg = dict(base_cfg.get("gnss_outage", {}) or {})
    init_time = float(outage_cfg.get("init_time", 300.0))
    interval = float(outage_cfg.get("interval", 180.0))
    offset = float(outage_cfg.get("offset", 0.0))
    recover_margin = float(outage_cfg.get("recover_margin", 30.0))

    gnss_times, endtime = _load_gnss_times(gnss_path, starttime, endtime_cfg)
    all_rows = []

    for duration_s in args.durations:
        duration_tag = f"{int(duration_s) if float(duration_s).is_integer() else duration_s:g}s"
        case_root = outdir / f"duration_{duration_tag}"
        output_rel = os.path.relpath(case_root / "outputs", PROJECT_DIR).replace("\\", "/")

        _, intervals = build_gnss_outage_mask(
            gnss_times,
            init_time=init_time,
            outage_duration=float(duration_s),
            interval=interval,
            offset=offset,
            recover_margin=recover_margin,
            base_time=starttime,
        )
        if not intervals:
            raise RuntimeError(f"No outage intervals generated for duration={duration_s}")

        for mode in ("KF", "MHE"):
            conf_path = case_root / f"{mode.lower()}_outage_{duration_tag}.yaml"
            log_path = case_root / f"{mode.lower()}_outage_{duration_tag}.log"
            _write_case_config(base_cfg, mode, duration_s, output_rel, conf_path, args.window_size)
            if not args.skip_run:
                print(f"[SWEEP] running duration={duration_s:g}s mode={mode}")
                code = _run_solver(conf_path, log_path)
                if code != 0:
                    raise RuntimeError(f"{mode} failed for duration={duration_s:g}s, see {log_path}")

            nav_path = case_root / "outputs" / mode / "KF_GINS_Navresult_outage.nav"
            if not nav_path.exists():
                raise FileNotFoundError(f"Missing nav result: {nav_path}")

            rows = _evaluate_case(mode, nav_path, truth_path, intervals)
            for row in rows:
                row["duration_s"] = float(duration_s)
                row["window_size"] = int(args.window_size)
                row["duration_vs_window"] = _window_relation(duration_s, args.window_size)
                row["nav_path"] = str(nav_path)
                row["log_path"] = str(log_path)
                all_rows.append(row)

    summary_path = outdir / "outage_duration_sweep_summary.csv"
    _write_csv(summary_path, all_rows)
    print(f"[SWEEP] wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
