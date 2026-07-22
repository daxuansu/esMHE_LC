#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""GNSS 延迟输入扫参数实验脚本。

对 KF(naive/oosm) 和 MHE 在不同 GNSS 延迟秒数下的导航精度进行批量评估，
将所有统计结果汇总到同一个 CSV 文件中。

用法示例:
    python scripts/sweep_gnss_delay.py
    python scripts/sweep_gnss_delay.py --delays 1 2 3 4 5 --methods KF_naive KF_oosm MHE
"""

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

from kfgins.gnss_outage import _load_nav_table, _position_errors_at_times  # noqa: E402


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _resolve_project_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path_value


def _load_base_config(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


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
    """计算位置/速度/姿态误差曲线。"""
    nav = _load_nav_table(str(nav_path))
    truth = _load_nav_table(str(truth_path))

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


def _compute_metrics(method, curves):
    """从误差曲线计算统计指标。"""
    pos = curves["pos_err"]
    vel = curves["vel_err"]
    att = curves["att_err"]
    return {
        "method": method,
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


# ---------------------------------------------------------------------------
# 配置生成与求解
# ---------------------------------------------------------------------------

def _write_case_config(base_cfg, mode, delay_steps, kf_mode, output_rel,
                       case_conf_path, window_size):
    """为单个实验用例生成 YAML 配置文件。"""
    cfg = dict(base_cfg)
    cfg["mode"] = mode
    cfg["outputpath"] = output_rel

    # GNSS 延迟配置
    delay_cfg = dict(cfg.get("gnss_delay", {}) or {})
    delay_cfg["enable"] = True
    delay_cfg["delay_steps"] = int(delay_steps)
    delay_cfg["kf_mode"] = kf_mode
    cfg["gnss_delay"] = delay_cfg

    # 禁用 outage 和 ZUPT
    outage_cfg = dict(cfg.get("gnss_outage", {}) or {})
    outage_cfg["enable"] = False
    cfg["gnss_outage"] = outage_cfg

    zupt_cfg = dict(cfg.get("zupt", {}) or {})
    zupt_cfg["enable"] = False
    cfg["zupt"] = zupt_cfg

    # MHE 窗口大小
    mhe_cfg = dict(cfg.get("mhe", {}) or {})
    mhe_cfg["window_size"] = int(window_size)
    cfg["mhe"] = mhe_cfg

    case_conf_path.parent.mkdir(parents=True, exist_ok=True)
    with open(case_conf_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return cfg


def _run_solver(conf_path, log_path):
    """运行 kf_gins.py 求解器。"""
    cmd = [sys.executable, str(PROJECT_DIR / "src" / "kf_gins.py"),
           "--conf", str(conf_path)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="ignore") as log:
        log.write("[COMMAND] " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(PROJECT_DIR),
                              stdout=log, stderr=subprocess.STDOUT)
    return int(proc.returncode)


def _nav_filename_for(mode, kf_mode):
    """根据模式和 kf_mode 返回导航结果文件名。

    文件名规则来自 kf_gins.py:
      KF  -> KF_GINS_Navresult_delay_{kf_mode}.nav
      MHE -> KF_GINS_Navresult_delay.nav
    """
    if mode.upper() == "KF":
        return f"KF_GINS_Navresult_delay_{kf_mode}.nav"
    return "KF_GINS_Navresult_delay.nav"


def _parse_method(method_str):
    """解析方法字符串，返回 (mode, kf_mode)。

    KF_naive  -> ("KF", "naive")
    KF_oosm   -> ("KF", "oosm")
    MHE       -> ("MHE", "naive")  # kf_mode 对 MHE 无效
    """
    method_upper = method_str.upper()
    if method_upper.startswith("KF_"):
        mode = "KF"
        kf_mode = method_str.split("_", 1)[1].lower()
        if kf_mode not in ("naive", "oosm"):
            raise ValueError(f"Unknown KF mode in method '{method_str}': "
                             f"kf_mode must be 'naive' or 'oosm'")
    elif method_upper == "MHE":
        mode = "MHE"
        kf_mode = "naive"
    else:
        raise ValueError(f"Unknown method: {method_str}. "
                         f"Expected KF_naive, KF_oosm, or MHE.")
    return mode, kf_mode


# ---------------------------------------------------------------------------
# CSV 输出
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "delay_s",
    "delay_steps",
    "method",
    "mode",
    "kf_mode",
    "window_size",
    "samples",
    "time_start",
    "time_end",
    "pos_norm_rmse",
    "pos_norm_mae",
    "pos_norm_max",
    "posN_rmse",
    "posE_rmse",
    "posD_rmse",
    "vel_norm_rmse",
    "vel_norm_mae",
    "vel_norm_max",
    "velN_rmse",
    "velE_rmse",
    "velD_rmse",
    "att_norm_rmse",
    "att_norm_mae",
    "att_norm_max",
    "roll_rmse",
    "pitch_rmse",
    "yaw_rmse",
    "nav_path",
    "log_path",
]


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run and evaluate GNSS delay-input sweep for KF/MHE."
    )
    parser.add_argument(
        "--base-conf",
        default=str(PROJECT_DIR / "dataset" / "kf-gins.yaml"),
        help="基础配置文件路径 (默认: dataset/kf-gins.yaml)",
    )
    parser.add_argument(
        "--outdir",
        default=str(PROJECT_DIR / "temp" / "gnss_delay_sweep"),
        help="输出目录 (默认: temp/gnss_delay_sweep)",
    )
    parser.add_argument(
        "--delays",
        nargs="+",
        type=float,
        default=[1, 2, 3, 4, 5],
        help="GNSS 延迟秒数列表 (默认: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["KF_naive", "MHE"],
        help="实验方法列表: KF_naive, KF_oosm, MHE (默认: KF_naive MHE)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="MHE 窗口大小 (默认: 10)",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="跳过求解，仅评估已有输出结果",
    )
    args = parser.parse_args()

    base_conf_path = Path(args.base_conf)
    outdir = Path(args.outdir)
    base_cfg = _load_base_config(base_conf_path)
    truth_path = _resolve_project_path(
        base_cfg.get("truthpath", "./dataset/truth.nav")
    )

    # 确认 GNSS 采样率，计算 delay_steps
    gnss_path = _resolve_project_path(base_cfg["gnsspath"])
    gnss_data = np.loadtxt(gnss_path)
    gnss_dt = float(np.median(np.diff(gnss_data[:, 0]))) if len(gnss_data) > 1 else 1.0
    print(f"[SWEEP] GNSS sampling interval: {gnss_dt:.6f} s "
          f"({1.0 / gnss_dt:.2f} Hz)")

    all_rows = []

    for delay_s in args.delays:
        # GNSS 为 1Hz 时 delay_steps 直接等于延迟秒数
        delay_steps = max(1, int(round(delay_s / gnss_dt)))
        delay_tag = (f"{int(delay_s) if float(delay_s).is_integer() else delay_s:g}s")
        case_root = outdir / f"delay_{delay_tag}"
        output_rel = os.path.relpath(
            case_root / "outputs", PROJECT_DIR
        ).replace("\\", "/")

        for method in args.methods:
            mode, kf_mode = _parse_method(method)

            conf_name = f"{method.lower()}_delay_{delay_tag}.yaml"
            log_name = f"{method.lower()}_delay_{delay_tag}.log"
            conf_path = case_root / conf_name
            log_path = case_root / log_name

            _write_case_config(
                base_cfg, mode, delay_steps, kf_mode,
                output_rel, conf_path, args.window_size,
            )

            if not args.skip_run:
                print(f"[SWEEP] running delay={delay_s:g}s "
                      f"method={method} ...")
                code = _run_solver(conf_path, log_path)
                if code != 0:
                    raise RuntimeError(
                        f"{method} failed for delay={delay_s:g}s, "
                        f"see {log_path}"
                    )

            nav_filename = _nav_filename_for(mode, kf_mode)
            nav_path = case_root / "outputs" / mode / nav_filename
            if not nav_path.exists():
                raise FileNotFoundError(
                    f"Missing nav result: {nav_path}"
                )

            curves = _error_curves(nav_path, truth_path)
            metrics = _compute_metrics(method, curves)
            metrics["delay_s"] = float(delay_s)
            metrics["delay_steps"] = int(delay_steps)
            metrics["mode"] = mode
            metrics["kf_mode"] = kf_mode
            metrics["window_size"] = int(args.window_size)
            metrics["nav_path"] = str(nav_path)
            metrics["log_path"] = str(log_path)
            all_rows.append(metrics)

            print(f"[SWEEP]   {method} delay={delay_s:g}s  "
                  f"pos_rmse={metrics['pos_norm_rmse']:.4f} m  "
                  f"vel_rmse={metrics['vel_norm_rmse']:.4f} m/s  "
                  f"att_rmse={metrics['att_norm_rmse']:.4f} deg")

    summary_path = outdir / "gnss_delay_sweep_summary.csv"
    _write_csv(summary_path, all_rows)
    print(f"[SWEEP] wrote summary: {summary_path}")
    print(f"[SWEEP] total cases: {len(all_rows)}")


if __name__ == "__main__":
    main()
