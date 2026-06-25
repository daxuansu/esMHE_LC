import os
import sys
import argparse
import yaml
import time
from collections import deque
import numpy as np
cur_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(cur_dir, '..')
sys.path.append(src_dir)

from kfgins.kf_gins_types import GINSOptions
from common.angle import Angle
from common.earth import Earth
from common.types import IMU, GNSS
from fileio.gnssfileloader import GnssFileLoader
from fileio.imufileloader import ImuFileLoader
from kfgins.gi_engine import GIEngine
from kfgins.gnss_outage import build_gnss_outage_mask


def load_numeric_table(filepath, expected_cols=11):
    raw = open(filepath, 'rb').read()
    text = raw.replace(b'\x00', b'').decode('utf-8', errors='ignore')
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        vals = np.fromstring(s, sep=' ')
        if vals.size != expected_cols:
            continue
        rows.append(vals)
    if not rows:
        return None
    return np.vstack(rows)


def interp_scalar_at_time(table, time_value, col_idx):
    if table is None or len(table) == 0:
        return None
    t = table[:, 1]
    if time_value < t[0] or time_value > t[-1]:
        return None
    return float(np.interp(time_value, t, table[:, col_idx]))


def interp_scalar_at_time_col0(table, time_value, col_idx):
    if table is None or len(table) == 0:
        return None
    t = table[:, 0]
    if time_value < t[0] or time_value > t[-1]:
        return None
    return float(np.interp(time_value, t, table[:, col_idx]))


def wrap_deg(angle_deg):
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def clone_gnss(gnss_data: GNSS) -> GNSS:
    out = GNSS()
    out.time = float(gnss_data.time)
    out.blh = np.array(gnss_data.blh, dtype=float).copy()
    out.std = np.array(gnss_data.std, dtype=float).copy()
    out.vel = np.array(getattr(gnss_data, "vel", np.zeros(3)), dtype=float).copy()
    out.vel_std = np.array(getattr(gnss_data, "vel_std", np.zeros(3)), dtype=float).copy()
    out.has_vel = bool(getattr(gnss_data, "has_vel", False))
    out.isvalid = bool(getattr(gnss_data, "isvalid", False))
    for name in ("available", "measurement_time", "arrival_time"):
        if hasattr(gnss_data, name):
            setattr(out, name, getattr(gnss_data, name))
    return out


def compute_nav_metrics(nav_table, truth_table, sample_times=None):
    if nav_table is None or truth_table is None or len(nav_table) == 0 or len(truth_table) == 0:
        return None
    nav_t = nav_table[:, 1].astype(float)
    truth_t = truth_table[:, 1].astype(float)

    if sample_times is None:
        mask = (nav_t >= truth_t[0]) & (nav_t <= truth_t[-1])
        if not np.any(mask):
            return None
        nav = nav_table[mask]
        t = nav[:, 1].astype(float)
        nav_interp = nav
    else:
        t = np.asarray(sample_times, dtype=float)
        if t.size == 0:
            return None
        t_min = max(nav_t[0], truth_t[0])
        t_max = min(nav_t[-1], truth_t[-1])
        mask = (t >= t_min) & (t <= t_max)
        if not np.any(mask):
            return None
        t = t[mask]
        nav_interp = np.zeros((len(t), 11), dtype=float)
        nav_interp[:, 1] = t
        for idx in range(2, 11):
            nav_interp[:, idx] = np.interp(t, nav_t, nav_table[:, idx].astype(float))

    truth_interp = {}
    for idx in range(2, 11):
        truth_interp[idx] = np.interp(t, truth_t, truth_table[:, idx].astype(float))

    pos_errs = np.zeros((len(nav_interp), 3), dtype=float)
    for i in range(len(nav_interp)):
        est_blh = np.array([nav_interp[i, 2] * Angle.D2R, nav_interp[i, 3] * Angle.D2R, nav_interp[i, 4]], dtype=float)
        tr_blh = np.array([
            truth_interp[2][i] * Angle.D2R,
            truth_interp[3][i] * Angle.D2R,
            truth_interp[4][i],
        ], dtype=float)
        pos_errs[i, :] = Earth.global2local(tr_blh, est_blh)

    vel_errs = np.column_stack([
        nav_interp[:, 5] - truth_interp[5],
        nav_interp[:, 6] - truth_interp[6],
        nav_interp[:, 7] - truth_interp[7],
    ])
    att_errs = np.column_stack([
        np.vectorize(wrap_deg)(nav_interp[:, 8] - truth_interp[8]),
        np.vectorize(wrap_deg)(nav_interp[:, 9] - truth_interp[9]),
        np.vectorize(wrap_deg)(nav_interp[:, 10] - truth_interp[10]),
    ])

    if pos_errs.size == 0:
        return None

    def _rmse(arr):
        return np.sqrt(np.mean(arr * arr, axis=0))

    def _mae(arr):
        return np.mean(np.abs(arr), axis=0)

    pos_rmse = _rmse(pos_errs)
    vel_rmse = _rmse(vel_errs)
    att_rmse = _rmse(att_errs)
    pos_norm = np.linalg.norm(pos_errs, axis=1)
    att_norm = np.linalg.norm(att_errs, axis=1)

    return {
        "samples": int(pos_errs.shape[0]),
        "pos_rmse": pos_rmse,
        "pos_mae": _mae(pos_errs),
        "vel_rmse": vel_rmse,
        "vel_mae": _mae(vel_errs),
        "att_rmse_deg": att_rmse,
        "att_mae_deg": _mae(att_errs),
        "pos_norm_rmse": float(np.sqrt(np.mean(pos_norm * pos_norm))),
        "pos_norm_mae": float(np.mean(np.abs(pos_norm))),
        "att_norm_rmse_deg": float(np.sqrt(np.mean(att_norm * att_norm))),
        "att_norm_mae_deg": float(np.mean(np.abs(att_norm))),
    }


def make_nav_metrics_report(tag, metrics):
    if metrics is None:
        return None
    return (
        f"[NAV_METRICS] tag={tag}, samples={metrics['samples']}, "
        f"pos_norm_rmse={metrics['pos_norm_rmse']:.6f} m, pos_norm_mae={metrics['pos_norm_mae']:.6f} m, "
        f"att_norm_rmse={metrics['att_norm_rmse_deg']:.6f} deg, att_norm_mae={metrics['att_norm_mae_deg']:.6f} deg, "
        f"pos_rmse(N,E,D)=({metrics['pos_rmse'][0]:.6f},{metrics['pos_rmse'][1]:.6f},{metrics['pos_rmse'][2]:.6f}) m, "
        f"vel_rmse(N,E,D)=({metrics['vel_rmse'][0]:.6f},{metrics['vel_rmse'][1]:.6f},{metrics['vel_rmse'][2]:.6f}) m/s, "
        f"att_rmse(R,P,Y)=({metrics['att_rmse_deg'][0]:.6f},{metrics['att_rmse_deg'][1]:.6f},{metrics['att_rmse_deg'][2]:.6f}) deg"
    )


def compute_imu_err_metrics(err_table, sample_times=None):
    if err_table is None or len(err_table) == 0:
        return None
    err_t = err_table[:, 0].astype(float)
    if sample_times is None:
        t = err_t
        data = err_table[:, 1:13].astype(float)
    else:
        t = np.asarray(sample_times, dtype=float)
        if t.size == 0:
            return None
        t_min = err_t[0]
        t_max = err_t[-1]
        mask = (t >= t_min) & (t <= t_max)
        if not np.any(mask):
            return None
        t = t[mask]
        data = np.zeros((len(t), 12), dtype=float)
        for idx in range(12):
            data[:, idx] = np.interp(t, err_t, err_table[:, idx + 1].astype(float))

    def _rms(arr):
        return np.sqrt(np.mean(arr * arr, axis=0))

    means = np.mean(data, axis=0)
    rmss = _rms(data)
    return {
        "samples": int(data.shape[0]),
        "gyrbias_mean_dph": means[0:3],
        "accbias_mean_mgal": means[3:6],
        "gyrscale_mean_ppm": means[6:9],
        "accscale_mean_ppm": means[9:12],
        "gyrbias_rms_dph": rmss[0:3],
        "accbias_rms_mgal": rmss[3:6],
        "gyrscale_rms_ppm": rmss[6:9],
        "accscale_rms_ppm": rmss[9:12],
    }


def make_imu_err_metrics_report(tag, metrics):
    if metrics is None:
        return None
    return (
        f"[IMU_ERR_METRICS] tag={tag}, samples={metrics['samples']}, "
        f"gyrbias_rms(dph)=({metrics['gyrbias_rms_dph'][0]:.6f},{metrics['gyrbias_rms_dph'][1]:.6f},{metrics['gyrbias_rms_dph'][2]:.6f}), "
        f"accbias_rms(mGal)=({metrics['accbias_rms_mgal'][0]:.6f},{metrics['accbias_rms_mgal'][1]:.6f},{metrics['accbias_rms_mgal'][2]:.6f}), "
        f"gyrscale_rms(ppm)=({metrics['gyrscale_rms_ppm'][0]:.6f},{metrics['gyrscale_rms_ppm'][1]:.6f},{metrics['gyrscale_rms_ppm'][2]:.6f}), "
        f"accscale_rms(ppm)=({metrics['accscale_rms_ppm'][0]:.6f},{metrics['accscale_rms_ppm'][1]:.6f},{metrics['accscale_rms_ppm'][2]:.6f}), "
        f"accbias_mean_z={metrics['accbias_mean_mgal'][2]:.6f} mGal, "
        f"accscale_mean_z={metrics['accscale_mean_ppm'][2]:.6f} ppm"
    )


def compute_imu_err_compare_metrics(table_a, table_b, sample_times=None):
    if table_a is None or table_b is None or len(table_a) == 0 or len(table_b) == 0:
        return None
    ta = table_a[:, 0].astype(float)
    tb = table_b[:, 0].astype(float)
    if sample_times is None:
        t_min = max(ta[0], tb[0])
        t_max = min(ta[-1], tb[-1])
        mask = (ta >= t_min) & (ta <= t_max)
        if not np.any(mask):
            return None
        t = ta[mask]
    else:
        t = np.asarray(sample_times, dtype=float)
        if t.size == 0:
            return None
        t_min = max(ta[0], tb[0])
        t_max = min(ta[-1], tb[-1])
        mask = (t >= t_min) & (t <= t_max)
        if not np.any(mask):
            return None
        t = t[mask]

    a = np.zeros((len(t), 12), dtype=float)
    b = np.zeros((len(t), 12), dtype=float)
    for idx in range(12):
        a[:, idx] = np.interp(t, ta, table_a[:, idx + 1].astype(float))
        b[:, idx] = np.interp(t, tb, table_b[:, idx + 1].astype(float))

    diff = a - b
    rms = np.sqrt(np.mean(diff * diff, axis=0))
    mean = np.mean(diff, axis=0)
    return {
        "samples": int(diff.shape[0]),
        "gyrbias_diff_rms_dph": rms[0:3],
        "accbias_diff_rms_mgal": rms[3:6],
        "gyrscale_diff_rms_ppm": rms[6:9],
        "accscale_diff_rms_ppm": rms[9:12],
        "accbias_diff_mean_mgal": mean[3:6],
        "accscale_diff_mean_ppm": mean[9:12],
    }


def make_imu_err_compare_report(tag, metrics):
    if metrics is None:
        return None
    return (
        f"[IMU_ERR_COMPARE] tag={tag}, samples={metrics['samples']}, "
        f"gyrbias_diff_rms(dph)=({metrics['gyrbias_diff_rms_dph'][0]:.6f},{metrics['gyrbias_diff_rms_dph'][1]:.6f},{metrics['gyrbias_diff_rms_dph'][2]:.6f}), "
        f"accbias_diff_rms(mGal)=({metrics['accbias_diff_rms_mgal'][0]:.6f},{metrics['accbias_diff_rms_mgal'][1]:.6f},{metrics['accbias_diff_rms_mgal'][2]:.6f}), "
        f"gyrscale_diff_rms(ppm)=({metrics['gyrscale_diff_rms_ppm'][0]:.6f},{metrics['gyrscale_diff_rms_ppm'][1]:.6f},{metrics['gyrscale_diff_rms_ppm'][2]:.6f}), "
        f"accscale_diff_rms(ppm)=({metrics['accscale_diff_rms_ppm'][0]:.6f},{metrics['accscale_diff_rms_ppm'][1]:.6f},{metrics['accscale_diff_rms_ppm'][2]:.6f}), "
        f"accbias_diff_mean_z={metrics['accbias_diff_mean_mgal'][2]:.6f} mGal, "
        f"accscale_diff_mean_z={metrics['accscale_diff_mean_ppm'][2]:.6f} ppm"
    )


def make_nav_result_row(timestamp, navstate):
    return np.array([
        np.round(0, 9),
        np.round(timestamp, 9),
        np.round(navstate.pos[0] * Angle.R2D, 9),
        np.round(navstate.pos[1] * Angle.R2D, 9),
        np.round(navstate.pos[2], 9),
        np.round(navstate.vel[0], 9),
        np.round(navstate.vel[1], 9),
        np.round(navstate.vel[2], 9),
        np.round(navstate.euler[0] * Angle.R2D, 9),
        np.round(navstate.euler[1] * Angle.R2D, 9),
        np.round(navstate.euler[2] * Angle.R2D, 9),
    ])

# 浠庨厤缃枃浠朵腑璇诲彇GIEngine鐩稿叧鐨勫垵濮嬬姸鎬侊紝骞惰浆鎹负鏍囧噯鍗曚綅
# Load initial states of GIEngine from configuration file and convert them to standard units
def loadConfig(config, options:GINSOptions):
    # 璇诲彇鍒濆浣嶇疆(绾害 缁忓害 楂樼▼)銆?鍖楀悜閫熷害 涓滃悜閫熷害 鍨傚悜閫熷害)銆佸Э鎬?娆ф媺瑙掞紝ZYX鏃嬭浆椤哄簭, 妯粴瑙掋€佷刊浠拌銆佽埅鍚戣)
    # load initial position(latitude longitude altitude)
    #              velocity(speeds in the directions of north, east and down)
    #              attitude(euler angle, ZYX, roll, pitch and yaw)
    vec1 = (np.array(config["initpos"])).astype(np.double) 
    vec2 = (np.array(config["initvel"])).astype(np.double)
    vec3 = (np.array(config["initatt"])).astype(np.double)

    options.initstate.pos   = np.array([vec1[0], vec1[1], vec1[2]]) * Angle.D2R
    options.initstate.vel   = np.array([vec2[0], vec2[1], vec2[2]])
    options.initstate.euler = np.array([vec3[0], vec3[1], vec3[2]]) * Angle.D2R
    options.initstate.pos[2] *= Angle.R2D

    # 璇诲彇IMU璇樊鍒濆鍊?闆跺亸鍜屾瘮渚嬪洜瀛?
    # load initial imu error (bias and scale factor)
    vec1 = (np.array(config["initgyrbias"])).astype(np.double)
    vec2 = (np.array(config["initaccbias"])).astype(np.double)
    vec3 = (np.array(config["initgyrscale"])).astype(np.double)
    vec4 = (np.array(config["initaccscale"])).astype(np.double)

    options.initstate.imuerror.gyrbias = np.array([vec1[0], vec1[1], vec1[2]])  * Angle.D2R / 3600.0
    options.initstate.imuerror.accbias = np.array([vec2[0], vec2[1], vec2[2]]) * 1e-5
    options.initstate.imuerror.gyrscale = np.array([vec3[0], vec3[1], vec3[2]]) * 1e-6
    options.initstate.imuerror.accscale = np.array([vec4[0], vec4[1], vec4[2]]) * 1e-6

    # 璇诲彇鍒濆浣嶇疆銆侀€熷害銆佸Э鎬?娆ф媺瑙?鐨勬爣鍑嗗樊
    # load initial position std, velocity std and attitude(euler angle) std
    vec1 = (np.array(config["initposstd"])).astype(np.double)
    vec2 = (np.array(config["initvelstd"])).astype(np.double)
    vec3 = (np.array(config["initattstd"])).astype(np.double)

    options.initstate_std.pos = np.array([vec1[0], vec1[1], vec1[2]])
    options.initstate_std.vel = np.array([vec2[0], vec2[1], vec2[2]])
    options.initstate_std.euler = np.array([vec3[0], vec3[1], vec3[2]]) * Angle.D2R
    
    # 璇诲彇IMU鍣０鍙傛暟
    # load imu noise parameters
    vec1 = (np.array(config["imunoise"]["arw"])).astype(np.double)
    vec2 = (np.array(config["imunoise"]["vrw"])).astype(np.double)
    vec3 = (np.array(config["imunoise"]["gbstd"])).astype(np.double)
    vec4 = (np.array(config["imunoise"]["abstd"])).astype(np.double)
    vec5 = (np.array(config["imunoise"]["gsstd"])).astype(np.double)
    vec6 = (np.array(config["imunoise"]["asstd"])).astype(np.double)

    options.imunoise.corr_time = (np.array(config["imunoise"]["corrtime"])).astype(np.double)
    options.imunoise.gyr_arw = np.array([vec1[0], vec1[1], vec1[2]])
    options.imunoise.acc_vrw = np.array([vec2[0], vec2[1], vec2[2]])
    options.imunoise.gyrbias_std = np.array([vec3[0], vec3[1], vec3[2]])
    options.imunoise.accbias_std = np.array([vec4[0], vec4[1], vec4[2]])
    options.imunoise.gyrscale_std = np.array([vec5[0], vec5[1], vec5[2]])
    options.imunoise.accscale_std = np.array([vec6[0], vec6[1], vec6[2]])
    
    # 璇诲彇IMU璇樊鍒濆鏍囧噯宸?濡傛灉閰嶇疆鏂囦欢涓病鏈夎缃紝鍒欓噰鐢↖MU鍣０鍙傛暟涓殑闆跺亸鍜屾瘮渚嬪洜瀛愮殑鏍囧噯宸?
    # Load initial imu bias and scale std, set to bias and scale instability std if load failed
    try:
        vec1 = config['initbgstd']
    except:
        vec1 = [options.imunoise.gyrbias_std[0], options.imunoise.gyrbias_std[1], options.imunoise.gyrbias_std[2]]
    
    try:
        vec2 = config['initbastd']
    except:
        vec2 = [options.imunoise.accbias_std[0], options.imunoise.accbias_std[1], options.imunoise.accbias_std[2]]
    
    try:
        vec3 = config['initsgstd']
    except:
        vec3 = [options.imunoise.gyrscale_std[0], options.imunoise.gyrscale_std[1], options.imunoise.gyrscale_std[2]]
    
    try:
        vec4 = config['initsastd']
    except:
        vec4 = [options.imunoise.accscale_std[0], options.imunoise.accscale_std[1], options.imunoise.accscale_std[2]]
    
    # IMU鍒濆璇樊杞崲涓烘爣鍑嗗崟浣?
    # convert initial IMU errors' units to standard units
    options.initstate_std.imuerror.gyrbias = np.array([vec1[0], vec1[1], vec1[2]]) * Angle.D2R / 3600.0
    options.initstate_std.imuerror.accbias = np.array([vec2[0], vec2[1], vec2[2]]) * 1e-5
    options.initstate_std.imuerror.gyrscale = np.array([vec3[0], vec3[1], vec3[2]]) * 1e-6
    options.initstate_std.imuerror.accscale = np.array([vec4[0], vec4[1], vec4[2]]) * 1e-6

    # IMU鍣０鍙傛暟杞崲涓烘爣鍑嗗崟浣?
    # convert imu noise parameters' units to standard units
    options.imunoise.gyr_arw *= (Angle.D2R / 60.0)
    options.imunoise.acc_vrw /= 60.0
    options.imunoise.gyrbias_std *= (Angle.D2R / 3600.0)
    options.imunoise.accbias_std *= 1e-5
    options.imunoise.gyrscale_std *= 1e-6
    options.imunoise.accscale_std *= 1e-6
    options.imunoise.corr_time *= 3600

    # GNSS澶╃嚎鏉嗚噦, GNSS澶╃嚎鐩镐綅涓績鍦↖MU鍧愭爣绯讳笅浣嶇疆
    # gnss antenna leverarm, position of GNSS antenna phase center in IMU frame
    if("antlever" in config):
        vec1 = (np.array(config["antlever"])).astype(np.double)
        options.antlever = vec1

    # 杩愯妯″紡涓嶮HE鍙傛暟
    # running mode and MHE parameters
    options.mode = config.get("mode", "KF").upper()
    if "mhe" in config:
        mhe_cfg = config["mhe"]
        if "output_node_lag" in mhe_cfg:
            options.mhe.output_node_lag = max(0, int(mhe_cfg["output_node_lag"]))
        if "arrival_min_std" in mhe_cfg:
            options.mhe.arrival_min_std = float(mhe_cfg["arrival_min_std"])
        if "window_size" in mhe_cfg:
            options.mhe.window_size = int(mhe_cfg["window_size"])
        if "max_nfev" in mhe_cfg:
            options.mhe.max_nfev = int(mhe_cfg["max_nfev"])
        if "solver_ftol" in mhe_cfg:
            options.mhe.solver_ftol = float(mhe_cfg["solver_ftol"])
        if "solver_xtol" in mhe_cfg:
            options.mhe.solver_xtol = float(mhe_cfg["solver_xtol"])
        if "solver_gtol" in mhe_cfg:
            options.mhe.solver_gtol = float(mhe_cfg["solver_gtol"])
        if "dyn_residual_mode" in mhe_cfg:
            options.mhe.dyn_residual_mode = str(mhe_cfg["dyn_residual_mode"])

    if "zupt" in config:
        zupt_cfg = config["zupt"] or {}
        options.zupt.enable = bool(zupt_cfg.get("enable", options.zupt.enable))
        options.zupt.window_size = int(zupt_cfg.get("window_size", options.zupt.window_size))
        options.zupt.min_interval = float(zupt_cfg.get("min_interval", options.zupt.min_interval))
        options.zupt.gyro_mean_threshold = float(
            zupt_cfg.get("gyro_mean_threshold", options.zupt.gyro_mean_threshold)
        )
        options.zupt.gyro_std_threshold = float(
            zupt_cfg.get("gyro_std_threshold", options.zupt.gyro_std_threshold)
        )
        options.zupt.acc_norm_std_threshold = float(
            zupt_cfg.get("acc_norm_std_threshold", options.zupt.acc_norm_std_threshold)
        )
        options.zupt.acc_norm_mean_threshold = float(
            zupt_cfg.get("acc_norm_mean_threshold", options.zupt.acc_norm_mean_threshold)
        )
        if "vel_std" in zupt_cfg:
            options.zupt.vel_std = np.array(zupt_cfg["vel_std"], dtype=float)

    if "gnss_delay" in config:
        delay_cfg = config["gnss_delay"] or {}
        options.gnss_delay.enable = bool(delay_cfg.get("enable", options.gnss_delay.enable))
        options.gnss_delay.delay_steps = max(0, int(delay_cfg.get("delay_steps", options.gnss_delay.delay_steps)))
        if "kf_mode" in delay_cfg:
            kf_delay_mode = str(delay_cfg.get("kf_mode", "")).lower()
            if kf_delay_mode not in ("naive", "oosm"):
                raise ValueError("gnss_delay.kf_mode must be 'naive' or 'oosm'.")
            options.gnss_delay.kf_mode = kf_delay_mode

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='KF-GINS')
    parser.add_argument('--conf', type=str, help='configuration file path')
    args = parser.parse_args()
    
    print("\033[1m" + "KF-GINS: An EKF-Based GNSS/INS Integrated Navigation System\n" + "\033[0m")

    src_dir += '/'
    try:
        filename = None
        if args.conf is None:
            filename = os.path.abspath(src_dir + './dataset/kf-gins.yaml')
        else:
            filename = args.conf
        with open(filename, 'r', encoding='utf-8') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
    except Exception as e:
        print(f"Error details: {str(e)}")
        raise Exception("Failed to read configuration file. Please check the path and format of the configuration file!")

    options = GINSOptions()
    loadConfig(config, options)

    imupath     = os.path.abspath(src_dir + config['imupath'])
    gnsspath    = os.path.abspath(src_dir + config['gnsspath'])
    outputpath  = os.path.abspath(src_dir + config['outputpath'])
    imudatalen  = int(config["imudatalen"])
    imudatarate = int(config["imudatarate"])
    starttime   = float(config["starttime"])
    endtime     = float(config["endtime"])

    # 鍔犺浇GNSS鏂囦欢鍜孖MU鏂囦欢
    # load GNSS file and IMU file
    gnssfile = GnssFileLoader(gnsspath)
    imufile = ImuFileLoader(imupath, imudatalen, imudatarate)

    # 鏋勯€燝IEngine
    # Construct GIEngine
    giengine = GIEngine(options)

    if endtime < 0 :
        endtime = imufile.endtime()

    if (endtime > 604800 or starttime < imufile.starttime() or starttime > endtime):
        print("Process time ERROR!")

    outage_cfg = config.get("gnss_outage", {}) or {}
    mode_upper = options.mode.upper()
    gnss_outage_enabled = bool(outage_cfg.get("enable", False)) and mode_upper in ("KF", "MHE")
    gnss_available_by_time = {}
    outage_intervals = []
    outage_counts = {
        "kf_update": 0,
        "kf_skipped": 0,
        "mhe_available": 0,
        "mhe_blocked": 0,
    }
    delay_cfg_runtime = getattr(options, "gnss_delay", None)
    gnss_delay_enabled = bool(getattr(delay_cfg_runtime, "enable", False)) and mode_upper in ("KF", "MHE")
    gnss_delay_seconds = 0.0
    gnss_delay_schedule = {}
    gnss_delay_counts = {
        "total": 0,
        "delay_steps": int(getattr(delay_cfg_runtime, "delay_steps", 0)) if delay_cfg_runtime is not None else 0,
        "queued": 0,
        "delivered": 0,
        "kf_update": 0,
        "kf_oosm_match": 0,
        "kf_oosm_miss": 0,
        "kf_oosm_update": 0,
        "kf_oosm_buffer": 0,
        "kf_oosm_lag_sum": 0.0,
        "kf_oosm_lag_max": 0,
        "kf_oosm_res_before_sum": 0.0,
        "kf_oosm_res_after_sum": 0.0,
        "kf_oosm_dx_norm_sum": 0.0,
        "kf_oosm_replay": 0,
        "kf_oosm_replay_fail": 0,
        "kf_oosm_replay_imu_sum": 0.0,
        "kf_oosm_replay_last_start": 0.0,
        "kf_oosm_replay_last_end": 0.0,
        "mhe_accept": 0,
        "mhe_drop": 0,
        "mhe_drop_out_of_window": 0,
        "mhe_drop_solve_failed": 0,
        "mhe_drop_other": 0,
        "mhe_reprop": 0,
        "mhe_lag_sum": 0.0,
        "mhe_lag_max": 0,
        "outage_skip": 0,
        "delay_sum": 0.0,
    }
    kf_gnss_delay_active = False
    mhe_gnss_delay_active = False
    kf_delay_mode = str(getattr(delay_cfg_runtime, "kf_mode", "naive")).lower() if delay_cfg_runtime is not None else "naive"
    kf_oosm_delay_active = False
    oosm_history_by_time = {}
    oosm_pending_times = deque()
    oosm_imu_history = deque()

    if gnss_outage_enabled:
        all_gnss_time = np.asarray(gnssfile.data_[:, 0], dtype=float).reshape(-1)
        process_mask = (all_gnss_time >= starttime) & (all_gnss_time <= endtime)
        process_gnss_time = all_gnss_time[process_mask]
        gnss_mask, outage_intervals = build_gnss_outage_mask(
            process_gnss_time,
            init_time=float(outage_cfg.get("init_time", 300.0)),
            outage_duration=float(outage_cfg.get("outage_duration", 60.0)),
            interval=float(outage_cfg.get("interval", 180.0)),
            offset=float(outage_cfg.get("offset", 0.0)),
            recover_margin=float(outage_cfg.get("recover_margin", 30.0)),
            base_time=starttime,
        )
        gnss_available_by_time = {
            round(float(t), 9): bool(is_available)
            for t, is_available in zip(process_gnss_time, gnss_mask)
        }
        print(f"[GNSS_OUTAGE] total GNSS count: {len(process_gnss_time)}")
        print(f"[GNSS_OUTAGE] available GNSS count: {int(np.count_nonzero(gnss_mask))}")
        print(f"[GNSS_OUTAGE] blocked GNSS count: {int(gnss_mask.size - np.count_nonzero(gnss_mask))}")
        for idx, (outage_start, outage_end) in enumerate(outage_intervals, start=1):
            blocked_count = int(np.count_nonzero((process_gnss_time >= outage_start) & (process_gnss_time < outage_end)))
            print(
                f"[GNSS_OUTAGE] outage #{idx:02d}: "
                f"[{outage_start:.3f}, {outage_end:.3f}) removed {blocked_count} GNSS points"
            )

    if gnss_delay_enabled:
        all_gnss_time = np.asarray(gnssfile.data_[:, 0], dtype=float).reshape(-1)
        process_mask = (all_gnss_time >= starttime) & (all_gnss_time <= endtime)
        process_gnss_time = all_gnss_time[process_mask]
        if process_gnss_time.size >= 2:
            gnss_dt = float(np.median(np.diff(process_gnss_time)))
        else:
            gnss_dt = 1.0
        gnss_delay_seconds = float(options.gnss_delay.delay_steps) * gnss_dt
        gnss_delay_schedule = {
            round(float(t), 9): float(t) + gnss_delay_seconds
            for t in process_gnss_time
        }
        gnss_delay_counts["total"] = int(process_gnss_time.size)
        print(f"[GNSS_DELAY] total GNSS count: {int(process_gnss_time.size)}")
        print(f"[GNSS_DELAY] delay steps: {int(options.gnss_delay.delay_steps)} GNSS epochs")
        print(f"[GNSS_DELAY] inferred GNSS dt: {gnss_dt:.6f} s")
        print(f"[GNSS_DELAY] delay seconds: {gnss_delay_seconds:.6f} s")
        print(f"[GNSS_DELAY] KF delayed GNSS policy: {kf_delay_mode}")
        if process_gnss_time.size > 0:
            first_t = float(process_gnss_time[0])
            last_t = float(process_gnss_time[-1])
            print(f"[GNSS_DELAY] first measurement/arrival: {first_t:.9f} -> {first_t + gnss_delay_seconds:.9f}")
            print(f"[GNSS_DELAY] last measurement/arrival: {last_t:.9f} -> {last_t + gnss_delay_seconds:.9f}")
        kf_gnss_delay_active = mode_upper == "KF"
        mhe_gnss_delay_active = mode_upper == "MHE"
        kf_oosm_delay_active = kf_gnss_delay_active and kf_delay_mode == "oosm"
        if kf_oosm_delay_active:
            oosm_pending_times = deque(float(t) for t in process_gnss_time)
            imu_history_len = max(1000, int(imudatarate * (gnss_delay_seconds + 10.0)) + 10)
            oosm_imu_history = deque(maxlen=imu_history_len)

    def is_gnss_available_for_filter(gnss_data):
        if not gnss_outage_enabled:
            return True
        return gnss_available_by_time.get(round(float(gnss_data.time), 9), True)

    def add_gnss_with_outage_policy(gnss_data):
        gnss_available = is_gnss_available_for_filter(gnss_data)
        if mode_upper == "KF":
            if gnss_available:
                giengine.addGnssData(gnss_data)
                if gnss_outage_enabled:
                    outage_counts["kf_update"] += 1
            elif gnss_outage_enabled:
                outage_counts["kf_skipped"] += 1
        elif mode_upper == "MHE":
            gnss_data.available = bool(gnss_available)
            giengine.addGnssData(gnss_data)
            if gnss_outage_enabled:
                if gnss_available:
                    outage_counts["mhe_available"] += 1
                else:
                    outage_counts["mhe_blocked"] += 1
        else:
            giengine.addGnssData(gnss_data)

    delayed_gnss_queue = []

    def enqueue_delayed_gnss(gnss_data):
        event = clone_gnss(gnss_data)
        measurement_time = float(event.time)
        arrival_time = gnss_delay_schedule.get(
            round(measurement_time, 9),
            measurement_time + gnss_delay_seconds,
        )
        event.measurement_time = measurement_time
        event.arrival_time = float(arrival_time)
        delayed_gnss_queue.append(event)
        gnss_delay_counts["queued"] += 1

    def deliver_delayed_gnss_for_kf(current_time):
        delivered_now = 0
        while len(delayed_gnss_queue) > 0 and float(delayed_gnss_queue[0].arrival_time) <= float(current_time) + 1e-9:
            event = delayed_gnss_queue.pop(0)
            delivered_now += 1
            gnss_delay_counts["delivered"] += 1
            gnss_delay_counts["delay_sum"] += float(event.arrival_time) - float(event.measurement_time)

            if not is_gnss_available_for_filter(event):
                gnss_delay_counts["outage_skip"] += 1
                if gnss_outage_enabled:
                    outage_counts["kf_skipped"] += 1
                continue

            if kf_oosm_delay_active:
                node_key = round(float(event.measurement_time), 9)
                node = oosm_history_by_time.get(node_key)
                if node is None:
                    gnss_delay_counts["kf_oosm_miss"] += 1
                    continue
                gnss_delay_counts["kf_oosm_match"] += 1
                lag = max(0, int(gnss_delay_counts["kf_oosm_buffer"]) - int(node["index"]) - 1)
                gnss_delay_counts["kf_oosm_lag_sum"] += float(lag)
                gnss_delay_counts["kf_oosm_lag_max"] = max(int(gnss_delay_counts["kf_oosm_lag_max"]), lag)
                update_info = giengine.oosmHistoricalGnssUpdate(node["navstate"], node["cov"], event)
                node["updated_navstate"] = update_info["state"]
                node["updated_cov"] = update_info["cov"]
                node["updated_dx"] = update_info["dx"]
                node["residual_norm_before"] = update_info["residual_norm_before"]
                node["residual_norm_after"] = update_info["residual_norm_after"]
                node["dx_norm"] = update_info["dx_norm"]
                gnss_delay_counts["kf_oosm_update"] += 1
                gnss_delay_counts["kf_oosm_res_before_sum"] += update_info["residual_norm_before"]
                gnss_delay_counts["kf_oosm_res_after_sum"] += update_info["residual_norm_after"]
                gnss_delay_counts["kf_oosm_dx_norm_sum"] += update_info["dx_norm"]
                imu_sequence = get_oosm_replay_imu_sequence(node["snapshot_time"], current_time)
                replay_info = giengine.oosmReplayToCurrent(update_info["state"], update_info["cov"], imu_sequence)
                node["replay_info"] = replay_info
                if bool(replay_info.get("success", False)):
                    gnss_delay_counts["kf_oosm_replay"] += 1
                    gnss_delay_counts["kf_oosm_replay_imu_sum"] += float(replay_info.get("imu_steps", 0))
                    gnss_delay_counts["kf_oosm_replay_last_start"] = float(replay_info.get("start_time", 0.0))
                    gnss_delay_counts["kf_oosm_replay_last_end"] = float(replay_info.get("end_time", 0.0))
                else:
                    gnss_delay_counts["kf_oosm_replay_fail"] += 1
                continue

            update_gnss = clone_gnss(event)
            # KF naive baseline: use the delayed measurement content at the
            # current filter epoch, intentionally keeping the time mismatch.
            update_gnss.time = float(current_time)
            giengine.addGnssData(update_gnss)
            gnss_delay_counts["kf_update"] += 1
            if gnss_outage_enabled:
                outage_counts["kf_update"] += 1
        return delivered_now

    def add_mhe_delay_placeholder_node(gnss_data):
        placeholder = clone_gnss(gnss_data)
        placeholder.available = False
        placeholder.delay_placeholder = True
        giengine.addGnssData(placeholder)

    def deliver_delayed_gnss_for_mhe(current_time):
        delivered_now = 0
        while len(delayed_gnss_queue) > 0 and float(delayed_gnss_queue[0].arrival_time) <= float(current_time) + 1e-9:
            event = delayed_gnss_queue.pop(0)
            delivered_now += 1
            gnss_delay_counts["delivered"] += 1
            gnss_delay_counts["delay_sum"] += float(event.arrival_time) - float(event.measurement_time)

            if not is_gnss_available_for_filter(event):
                gnss_delay_counts["outage_skip"] += 1
                if gnss_outage_enabled:
                    outage_counts["mhe_blocked"] += 1
                continue

            status, factor_index = giengine.mheDelayedGnssUpdate(event, current_time=current_time)
            if status == "accepted":
                gnss_delay_counts["mhe_accept"] += 1
                gnss_delay_counts["mhe_reprop"] += 1
                if factor_index is not None:
                    window_size_now = len(getattr(giengine.mhe_engine_, "_cpp_factors", []))
                    lag = max(0, int(window_size_now - 1 - factor_index))
                    gnss_delay_counts["mhe_lag_sum"] += float(lag)
                    gnss_delay_counts["mhe_lag_max"] = max(int(gnss_delay_counts["mhe_lag_max"]), lag)
                if gnss_outage_enabled:
                    outage_counts["mhe_available"] += 1
            else:
                gnss_delay_counts["mhe_drop"] += 1
                if status == "dropped_out_of_window":
                    gnss_delay_counts["mhe_drop_out_of_window"] += 1
                elif status == "solve_failed":
                    gnss_delay_counts["mhe_drop_solve_failed"] += 1
                else:
                    gnss_delay_counts["mhe_drop_other"] += 1
        return delivered_now

    def record_oosm_kf_history(current_time):
        if not kf_oosm_delay_active:
            return
        while len(oosm_pending_times) > 0 and float(oosm_pending_times[0]) <= float(current_time) + GIEngine.TIME_ALIGN_ERR:
            node_time = float(oosm_pending_times.popleft())
            node_key = round(node_time, 9)
            if node_key in oosm_history_by_time:
                continue
            oosm_history_by_time[node_key] = {
                "index": int(gnss_delay_counts["kf_oosm_buffer"]),
                "measurement_time": node_time,
                "snapshot_time": float(current_time),
                "navstate": giengine.getNavState(),
                "cov": giengine.getCovariance().copy(),
            }
            gnss_delay_counts["kf_oosm_buffer"] += 1

    def get_oosm_replay_imu_sequence(start_time, end_time):
        if not kf_oosm_delay_active:
            return []
        start_time = float(start_time)
        end_time = float(end_time)
        seq = [
            GIEngine._clone_imu(imu)
            for imu in oosm_imu_history
            if float(imu.time) >= start_time - GIEngine.TIME_ALIGN_ERR
            and float(imu.time) <= end_time + GIEngine.TIME_ALIGN_ERR
        ]
        if len(seq) < 2:
            return []
        seq.sort(key=lambda item: float(item.time))
        return seq
    
    # 鏁版嵁瀵归綈
    # data alignment
    imu_cur = IMU()
    while True:
        imu_cur = imufile.next()
        if imu_cur is None:
            raise RuntimeError("IMU file exhausted before reaching starttime")
        if imu_cur.time >= starttime:
            break

    gnss = GNSS()
    while True:
        gnss = gnssfile.next()
        if gnss is None:
            raise RuntimeError("GNSS file exhausted before reaching starttime")
        if gnss.time >= starttime:
            break
    
    # 娣诲姞IMU鍜孏NSS鏁版嵁鍒癎IEngine涓紝琛ュ伩IMU璇樊
    # add imudata and gnssdata to GIEngine, compensate IMU error
    giengine.addImuData(imu_cur, False)
    if kf_gnss_delay_active:
        enqueue_delayed_gnss(gnss)
        gnss = gnssfile.next()
        deliver_delayed_gnss_for_kf(imu_cur.time)
    elif mhe_gnss_delay_active:
        enqueue_delayed_gnss(gnss)
        add_mhe_delay_placeholder_node(gnss)
        deliver_delayed_gnss_for_mhe(imu_cur.time)
    else:
        add_gnss_with_outage_policy(gnss)

    nav_result = np.empty((0, 11))
    error_result = np.empty((0, 13))

    process_time = time.time()
    metrics_enabled = os.environ.get("MHE_METRICS", "1").strip().lower() not in ("", "0", "false", "off", "no")
    output_node_lag = int(getattr(options.mhe, "output_node_lag", 0)) if options.mode.upper() == "MHE" else 0
    truth_nav_table = None
    truth_rel = config.get("truthpath", "./dataset/truth.nav")
    truth_path = os.path.abspath(src_dir + truth_rel)
    if metrics_enabled:
        truth_nav_table = load_numeric_table(truth_path, expected_cols=11)
        if truth_nav_table is None:
            print(f"[warn] NAV_METRICS disabled: failed to load truth nav from {truth_path}")
            metrics_enabled = False

    mode_tag = options.mode.upper()
    file_suffixes = []
    if gnss_delay_enabled:
        if mode_tag == "KF":
            file_suffixes.append(f"delay_{kf_delay_mode}")
        else:
            file_suffixes.append("delay")
    if gnss_outage_enabled:
        file_suffixes.append("outage")
    if bool(getattr(options.zupt, "enable", False)):
        file_suffixes.append("zupt")
    file_suffix = "" if not file_suffixes else "_" + "_".join(file_suffixes)
    nav_filename = f"KF_GINS_Navresult{file_suffix}.nav"
    err_filename = f"KF_GINS_IMU_ERR{file_suffix}.txt"
    output_dir = os.path.join(outputpath, mode_tag)
    os.makedirs(output_dir, exist_ok=True)

    f_nav = open(os.path.join(output_dir, nav_filename), 'w')
    f_err = open(os.path.join(output_dir, err_filename), 'w')
    f_mhe_opt = None
    f_mhe_lag = None
    f_mhe_lag_now = None
    f_mhe_lag_full = None
    lagged_nav_path = None
    lagged_now_nav_path = None
    lagged_full_nav_path = None
    last_aux_prop_written_time = None
    if options.mode.upper() == "MHE":
        f_mhe_opt = open(os.path.join(output_dir, f'MHE_OptimizedEndState{file_suffix}.nav'), 'w')
        if output_node_lag > 0:
            lagged_nav_path = os.path.join(output_dir, f'MHE_OutputLag{output_node_lag}{file_suffix}.nav')
            f_mhe_lag = open(lagged_nav_path, 'w')
            lagged_now_nav_path = os.path.join(output_dir, f'MHE_OutputLag{output_node_lag}PropNow{file_suffix}.nav')
            f_mhe_lag_now = open(lagged_now_nav_path, 'w')
            lagged_full_nav_path = os.path.join(output_dir, f'MHE_OutputLag{output_node_lag}PropFull{file_suffix}.nav')
            f_mhe_lag_full = open(lagged_full_nav_path, 'w')

    last_progress_percent = -1
    while True:
        # 褰撳墠IMU鐘舵€佹椂闂存柊浜嶨NSS鏃堕棿鏃讹紝璇诲彇骞舵坊鍔犳柊鐨凣NSS鏁版嵁鍒癎IEngine
        # load new gnssdata when current state time is newer than GNSS time and add it to GIEngine
        if kf_gnss_delay_active:
            while gnss is not None and float(gnss.time) <= float(imu_cur.time) + 1e-9:
                enqueue_delayed_gnss(gnss)
                gnss = gnssfile.next()
            deliver_delayed_gnss_for_kf(imu_cur.time)
        elif mhe_gnss_delay_active:
            if gnss is not None and gnss.time < imu_cur.time and not gnssfile.isEof():
                gnss = gnssfile.next()
                if gnss is None:
                    break
                enqueue_delayed_gnss(gnss)
                add_mhe_delay_placeholder_node(gnss)
            deliver_delayed_gnss_for_mhe(imu_cur.time)
        else:
            if gnss is not None and gnss.time < imu_cur.time and not gnssfile.isEof():
                gnss = gnssfile.next()
                if gnss is None:
                    break
                add_gnss_with_outage_policy(gnss)

        # 璇诲彇骞舵坊鍔犳柊鐨処MU鏁版嵁鍒癎IEngine
        # load new imudata and add it to GIEngine
        imu_cur = imufile.next()
        if imu_cur is None:
            break
        if imu_cur.time > endtime:
            break
        giengine.addImuData(imu_cur)

        # 澶勭悊鏂扮殑IMU鏁版嵁
        # process new imudata
        giengine.newImuProcess()

        timestamp = giengine.timestamp()
        if kf_oosm_delay_active:
            oosm_imu_history.append(GIEngine._clone_imu(imu_cur))
        record_oosm_kf_history(timestamp)
        navstate  = giengine.getNavState()
        imuerr = navstate.imuerror
        # cov       = giengine.getCovariance()

        result1 = make_nav_result_row(timestamp, navstate)

        result2 = np.array([
            np.round(timestamp, 9),
            np.round(imuerr.gyrbias[0]*Angle.R2D*3600, 9),
            np.round(imuerr.gyrbias[1]*Angle.R2D*3600, 9),
            np.round(imuerr.gyrbias[2]*Angle.R2D*3600, 9),
            np.round(imuerr.accbias[0]*1e5, 9),
            np.round(imuerr.accbias[1]*1e5, 9),
            np.round(imuerr.accbias[2]*1e5, 9),
            np.round(imuerr.gyrscale[0]*1e6, 9),
            np.round(imuerr.gyrscale[1]*1e6, 9),
            np.round(imuerr.gyrscale[2]*1e6, 9),
            np.round(imuerr.accscale[0]*1e6, 9),
            np.round(imuerr.accscale[1]*1e6, 9),
            np.round(imuerr.accscale[2]*1e6, 9)])

        np.savetxt(f_nav, [result1], delimiter=" ", fmt="%.9f")
        np.savetxt(f_err, [result2], delimiter=" ", fmt="%.9f")
        if f_mhe_lag_full is not None:
            aux_item_live = giengine.getAuxPropState()
            if aux_item_live is not None:
                aux_time_live, aux_state_live = aux_item_live
                if (last_aux_prop_written_time is None) or abs(float(aux_time_live) - float(last_aux_prop_written_time)) > 1e-9:
                    np.savetxt(f_mhe_lag_full, [make_nav_result_row(aux_time_live, aux_state_live)], delimiter=" ", fmt="%.9f")
                    last_aux_prop_written_time = float(aux_time_live)
        if f_mhe_opt is not None:
            opt_item = giengine.consumeLastMheOptimizedEndState()
            if opt_item is not None:
                opt_timestamp, opt_state = opt_item
                opt_result = make_nav_result_row(opt_timestamp, opt_state)
                np.savetxt(f_mhe_opt, [opt_result], delimiter=" ", fmt="%.9f")
            window_item = getattr(giengine, "consumeLastMheWindowOptStates", lambda: None)()
            if window_item is not None:
                if f_mhe_lag is not None and len(window_item) > output_node_lag:
                    lag_timestamp, lag_state = window_item[-1 - output_node_lag]
                    lag_result = make_nav_result_row(lag_timestamp, lag_state)
                    np.savetxt(f_mhe_lag, [lag_result], delimiter=" ", fmt="%.9f")
                    if f_mhe_lag_now is not None:
                        lag_now_item = giengine.mhe_engine_.get_last_window_output_lag_propagated(output_node_lag)
                        if lag_now_item is not None:
                            lag_now_timestamp, lag_now_state = lag_now_item
                            lag_now_result = make_nav_result_row(lag_now_timestamp, lag_now_state)
                            np.savetxt(f_mhe_lag_now, [lag_now_result], delimiter=" ", fmt="%.9f")
                            if f_mhe_lag_full is not None:
                                giengine.setAuxPropState(lag_now_timestamp, lag_now_state)
                                np.savetxt(f_mhe_lag_full, [lag_now_result], delimiter=" ", fmt="%.9f")
                                last_aux_prop_written_time = float(lag_now_timestamp)
        progress = (timestamp - starttime) / (endtime - starttime) * 100.0
        progress_percent = int(np.floor(progress))
        if progress_percent > last_progress_percent:
            sys.stdout.write(f"\r[{progress_percent}%]")
            sys.stdout.flush()
            last_progress_percent = progress_percent
    
    print("\nFinished in {:.2f} seconds".format(time.time() - process_time))
    if getattr(options.zupt, "enable", False):
        print(f"[ZUPT] update count: {int(getattr(giengine, 'zupt_update_count_', 0))}")
    if gnss_outage_enabled:
        if mode_upper == "KF":
            print(f"[GNSS_OUTAGE] KF GNSS update count: {outage_counts['kf_update']}")
            print(f"[GNSS_OUTAGE] KF GNSS skipped count: {outage_counts['kf_skipped']}")
        elif mode_upper == "MHE":
            print(f"[GNSS_OUTAGE] MHE GNSS available node count: {outage_counts['mhe_available']}")
            print(f"[GNSS_OUTAGE] MHE GNSS blocked node count: {outage_counts['mhe_blocked']}")
    if kf_gnss_delay_active or mhe_gnss_delay_active:
        delivered = int(gnss_delay_counts["delivered"])
        avg_delay = float(gnss_delay_counts["delay_sum"]) / delivered if delivered > 0 else 0.0
        print(f"[GNSS_DELAY] queued count: {int(gnss_delay_counts['queued'])}")
        print(f"[GNSS_DELAY] delivered count: {delivered}")
        print(f"[GNSS_DELAY] pending count: {len(delayed_gnss_queue)}")
        print(f"[GNSS_DELAY] KF delayed update count: {int(gnss_delay_counts['kf_update'])}")
        if kf_oosm_delay_active:
            matched = int(gnss_delay_counts["kf_oosm_match"])
            hist_updates = int(gnss_delay_counts["kf_oosm_update"])
            replays = int(gnss_delay_counts["kf_oosm_replay"])
            replay_fail = int(gnss_delay_counts["kf_oosm_replay_fail"])
            avg_lag = float(gnss_delay_counts["kf_oosm_lag_sum"]) / float(matched) if matched > 0 else 0.0
            avg_res_before = float(gnss_delay_counts["kf_oosm_res_before_sum"]) / float(hist_updates) if hist_updates > 0 else 0.0
            avg_res_after = float(gnss_delay_counts["kf_oosm_res_after_sum"]) / float(hist_updates) if hist_updates > 0 else 0.0
            avg_dx_norm = float(gnss_delay_counts["kf_oosm_dx_norm_sum"]) / float(hist_updates) if hist_updates > 0 else 0.0
            avg_replay_imu = float(gnss_delay_counts["kf_oosm_replay_imu_sum"]) / float(replays) if replays > 0 else 0.0
            if len(oosm_history_by_time) > 0:
                hist_times = [item["measurement_time"] for item in oosm_history_by_time.values()]
                hist_first = min(hist_times)
                hist_last = max(hist_times)
            else:
                hist_first = 0.0
                hist_last = 0.0
            print(f"[OOSM_KF] buffer node count: {int(gnss_delay_counts['kf_oosm_buffer'])}")
            print(f"[OOSM_KF] buffer time range: [{hist_first:.9f}, {hist_last:.9f}]")
            print(f"[OOSM_KF] matched delayed GNSS count: {matched}")
            print(f"[OOSM_KF] missed delayed GNSS count: {int(gnss_delay_counts['kf_oosm_miss'])}")
            print(f"[OOSM_KF] historical update count: {hist_updates}")
            print(f"[OOSM_KF] avg residual norm before/after: {avg_res_before:.6f} / {avg_res_after:.6f} m")
            print(f"[OOSM_KF] avg historical dx norm: {avg_dx_norm:.6f}")
            print(f"[OOSM_KF] replay success/fail count: {replays} / {replay_fail}")
            print(f"[OOSM_KF] avg replay IMU steps: {avg_replay_imu:.3f}")
            print(
                f"[OOSM_KF] last replay time range: "
                f"[{float(gnss_delay_counts['kf_oosm_replay_last_start']):.9f}, "
                f"{float(gnss_delay_counts['kf_oosm_replay_last_end']):.9f}]"
            )
            print(f"[OOSM_KF] mean node lag: {avg_lag:.3f}")
            print(f"[OOSM_KF] max node lag: {int(gnss_delay_counts['kf_oosm_lag_max'])}")
        print(f"[GNSS_DELAY] MHE delayed accepted count: {int(gnss_delay_counts['mhe_accept'])}")
        print(f"[GNSS_DELAY] MHE delayed dropped count: {int(gnss_delay_counts['mhe_drop'])}")
        print(f"[GNSS_DELAY] MHE drop out-of-window count: {int(gnss_delay_counts['mhe_drop_out_of_window'])}")
        print(f"[GNSS_DELAY] MHE drop solve-failed count: {int(gnss_delay_counts['mhe_drop_solve_failed'])}")
        print(f"[GNSS_DELAY] MHE drop other count: {int(gnss_delay_counts['mhe_drop_other'])}")
        print(f"[GNSS_DELAY] MHE reprop count: {int(gnss_delay_counts['mhe_reprop'])}")
        if int(gnss_delay_counts["mhe_accept"]) > 0:
            avg_lag = float(gnss_delay_counts["mhe_lag_sum"]) / float(gnss_delay_counts["mhe_accept"])
        else:
            avg_lag = 0.0
        print(f"[GNSS_DELAY] MHE mean node lag: {avg_lag:.3f}")
        print(f"[GNSS_DELAY] MHE max node lag: {int(gnss_delay_counts['mhe_lag_max'])}")
        if mhe_gnss_delay_active and getattr(giengine, "mhe_engine_", None) is not None:
            factors = getattr(giengine.mhe_engine_, "_cpp_factors", [])
            if len(factors) > 0:
                print(
                    f"[GNSS_DELAY] MHE final window: count={len(factors)}, "
                    f"first={float(factors[0]['time']):.9f}, last={float(factors[-1]['time']):.9f}"
                )
            else:
                print("[GNSS_DELAY] MHE final window: count=0")
        print(f"[GNSS_DELAY] outage skipped count: {int(gnss_delay_counts['outage_skip'])}")
        print(f"[GNSS_DELAY] average delivered delay: {avg_delay:.6f} s")
    if options.mode.upper() == "MHE":
        mhe_engine = getattr(giengine, "mhe_engine_", None)
        if mhe_engine is not None:
            gnss_factor_history = getattr(mhe_engine, "get_cpp_gnss_factor_history", lambda: [])()
            if len(gnss_factor_history) > 0:
                gnss_factor_path = os.path.join(output_dir, f"MHE_NumGnssFactors{file_suffix}.txt")
                gnss_factor_table = np.array(
                    [
                        [
                            item["time"],
                            item["num_gnss_factors"],
                            item.get("num_zupt_factors", 0),
                            item["window_size"],
                        ]
                        for item in gnss_factor_history
                    ],
                    dtype=float,
                )
                np.savetxt(
                    gnss_factor_path,
                    gnss_factor_table,
                    delimiter=" ",
                    fmt=["%.9f", "%d", "%d", "%d"],
                    header="time num_gnss_factors num_zupt_factors window_size",
                    comments="",
                )
                print(f"[MHE_GNSS_FACTORS] wrote {len(gnss_factor_history)} rows to {gnss_factor_path}")
            for line in getattr(mhe_engine, "get_term_scale_report_lines", lambda: [])():
                print(line)
    f_nav.close()
    f_err.close()
    if f_mhe_opt is not None:
        f_mhe_opt.close()
    if f_mhe_lag is not None:
        f_mhe_lag.close()
    if f_mhe_lag_now is not None:
        f_mhe_lag_now.close()
    if f_mhe_lag_full is not None:
        f_mhe_lag_full.close()
    if metrics_enabled and truth_nav_table is not None:
        current_nav_path = os.path.join(output_dir, nav_filename)
        current_err_path = os.path.join(output_dir, err_filename)
        current_nav_table = load_numeric_table(current_nav_path, expected_cols=11)
        current_err_table = load_numeric_table(current_err_path, expected_cols=13)
        current_metrics = compute_nav_metrics(current_nav_table, truth_nav_table)
        current_report = make_nav_metrics_report(mode_tag, current_metrics)
        if current_report:
            print(current_report)
        current_err_metrics = compute_imu_err_metrics(current_err_table)
        current_err_report = make_imu_err_metrics_report(mode_tag, current_err_metrics)
        if current_err_report:
            print(current_err_report)

        for tag, nav_path in [
            (f"MHE_LAG{output_node_lag}", lagged_nav_path),
            (f"MHE_LAG{output_node_lag}_NOW", lagged_now_nav_path),
            (f"MHE_LAG{output_node_lag}_FULL", lagged_full_nav_path),
        ]:
            if nav_path is not None and os.path.exists(nav_path):
                nav_table = load_numeric_table(nav_path, expected_cols=11)
                nav_metrics = compute_nav_metrics(nav_table, truth_nav_table)
                nav_report = make_nav_metrics_report(tag, nav_metrics)
                if nav_report:
                    print(nav_report)

        counterpart_mode = "KF" if mode_tag == "MHE" else "MHE"
        counterpart_nav_path = os.path.join(outputpath, counterpart_mode, nav_filename)
        counterpart_err_path = os.path.join(outputpath, counterpart_mode, err_filename)
        if os.path.exists(counterpart_nav_path):
            counterpart_nav_table = load_numeric_table(counterpart_nav_path, expected_cols=11)
            counterpart_metrics = compute_nav_metrics(counterpart_nav_table, truth_nav_table)
            counterpart_report = make_nav_metrics_report(counterpart_mode, counterpart_metrics)
            if counterpart_report:
                print(counterpart_report)
            if os.path.exists(counterpart_err_path):
                counterpart_err_table = load_numeric_table(counterpart_err_path, expected_cols=13)
                counterpart_err_metrics = compute_imu_err_metrics(counterpart_err_table)
                counterpart_err_report = make_imu_err_metrics_report(counterpart_mode, counterpart_err_metrics)
                if counterpart_err_report:
                    print(counterpart_err_report)
                err_compare = compute_imu_err_compare_metrics(current_err_table, counterpart_err_table)
                err_compare_report = make_imu_err_compare_report(f"{mode_tag}_vs_{counterpart_mode}", err_compare)
                if err_compare_report:
                    print(err_compare_report)
