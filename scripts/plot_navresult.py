#!/usr/bin/python3
# -*- coding: utf-8 -*-

import numpy as np
import math as m
import matplotlib.pyplot as plt
import os
import argparse
from scipy.spatial.transform import Rotation

# WGS84参数
WGS84_RA = 6378137.0
WGS84_E1 = 0.00669437999013
WGS84_WIE = 7.2921151467e-5

D2R = np.pi / 180.0
R2D = 180.0 / np.pi


def load_numeric_table(filepath, expected_cols=None, name=None):
    raw = open(filepath, 'rb').read()
    text = raw.replace(b'\x00', b'').decode('utf-8', errors='ignore')
    rows = []
    skipped = 0
    for idx, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        vals = np.fromstring(s, sep=' ')
        if vals.size == 0:
            skipped += 1
            continue
        if expected_cols is not None and vals.size != expected_cols:
            skipped += 1
            continue
        rows.append(vals)
    if len(rows) == 0:
        raise ValueError(f"{name or 'data'} has no valid numeric rows: {filepath}")
    out = np.vstack(rows)
    if skipped > 0:
        print(f"[warn] {name or 'data'} skipped malformed rows: {skipped}")
    return out


# 计算子午圈半径和卯酉圈半径
# 输入参数: lat(纬度)[rad]
def radiusmn(lat):
    tmp = np.square(m.sin(lat))
    tmp = 1 - WGS84_E1 * tmp
    sqrttmp = np.sqrt(tmp)

    radm = WGS84_RA * (1 - WGS84_E1) / (sqrttmp * tmp)
    radn = WGS84_RA / sqrttmp
    return radm, radn


# 地理坐标系增量转成n系下坐标增量
# 参数: rm, rn 子午圈半径和卯酉圈半径; pos当前位置地理位置[rad, rad, m], drad(地理坐标系相对增量)[rad, rad, m]
# @param: return: dm, n系下增量
def drad2dm(rm, rn, pos, drad):
    dm = np.zeros([3, 1])
    dm[0] = drad[0] * (rm + pos[2])
    dm[1] = drad[1] * (rn + pos[2]) * m.cos(pos[0])
    dm[2] = -drad[2]
    return dm


def plotNavresult(navresult_filepath):
    navresult = load_numeric_table(navresult_filepath, expected_cols=11, name='navresult')

    # 小范围内将位置转到第一个位置确定的n系
    pos = np.zeros([len(navresult), 4])
    navresult[:, 2:4] = navresult[:, 2:4] * D2R
    pos[:, 0] = navresult[:, 1]

    blh_station = navresult[0, 2:5]
    rm, rn = radiusmn(blh_station[0])

    for i in range(len(pos)):
        delta_blh = navresult[i, 2:5] - navresult[0, 2:5]
        pos[i, 1:4] = drad2dm(rm, rn, blh_station, delta_blh).reshape(1, 3)

    print('plotting estimated navigation result!')

    # 绘图
    plt.figure('horizontal position')
    plt.plot(pos[:, 2], pos[:, 1])
    plt.axis('equal')
    plt.xlabel('East [m]')
    plt.ylabel('North [m]')
    plt.title('Horizontal Position')
    plt.grid()
    plt.tight_layout()

    plt.figure('height')
    plt.plot(navresult[:, 1], navresult[:, 4])
    plt.xlabel('Time [s]')
    plt.ylabel('Height [m]')
    plt.title('Height')
    plt.grid()
    plt.tight_layout()

    plt.figure()
    plt.plot(navresult[:, 1], navresult[:, 5:8])
    plt.legend(['North', 'East', 'Down'])
    plt.xlabel('Time [s]')
    plt.ylabel('Velocity [m/s]')
    plt.title('Velocity')
    plt.grid()
    plt.tight_layout()

    plt.figure()
    plt.plot(navresult[:, 1], navresult[:, 8:11])
    plt.legend(['Roll', 'Pitch', 'Yaw'])
    plt.xlabel('Time [s]')
    plt.ylabel('Angle [deg]')
    plt.title('Attitude')
    plt.grid()
    plt.tight_layout()

    plt.show()


def plotIMUerror(imuerr_filepath):
    imuerr = load_numeric_table(imuerr_filepath, expected_cols=13, name='imuerr')
    print('plotting estimated IMU error!')

    plt.figure('gyro bias')
    plt.plot(imuerr[:, 0], imuerr[:, 1:4])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('Bias [deg/h]')
    plt.title('Gyroscope Bias')
    plt.grid()
    plt.tight_layout()

    plt.figure('accel bias')
    plt.plot(imuerr[:, 0], imuerr[:, 4:7])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('Bias [mGal]')
    plt.title('Accelerometer Bias')
    plt.grid()
    plt.tight_layout()

    plt.figure('gyro scale')
    plt.plot(imuerr[:, 0], imuerr[:, 7:10])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('Scale [ppm]')
    plt.title('Gyroscope Scale')
    plt.grid()
    plt.tight_layout()

    plt.figure('accel scale')
    plt.plot(imuerr[:, 0], imuerr[:, 10:13])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('Scale [ppm]')
    plt.title('Accelerometer Scale')
    plt.grid()
    plt.tight_layout()

    plt.show()


def plotNavError(navresult_filepath, refresult_filepath):

    naverror = calcNavresultError(navresult_filepath, refresult_filepath)
    print('calculate mavigtion result error finished!')
    print('plotting navigation error!')

    # 绘制误差曲线
    plt.figure('position error')
    plt.plot(naverror[:, 1], naverror[:, 2:5])
    plt.legend(['North', 'East', 'Down'])
    plt.xlabel('Time [s]')
    plt.ylabel('Error [m]')
    plt.title('Position Error')
    plt.grid()
    plt.tight_layout()

    plt.figure('velocity error')
    plt.plot(naverror[:, 1], naverror[:, 5:8])
    plt.legend(['North', 'East', 'Down'])
    plt.xlabel('Time [s]')
    plt.ylabel('Error [m/s]')
    plt.title('Velocity Error')
    plt.grid()
    plt.tight_layout()

    plt.figure('attitude error')
    plt.plot(naverror[:, 1], naverror[:, 8:11])
    plt.legend(['Roll', 'Pitch', 'Yaw'])
    plt.xlabel('Time [s]')
    plt.ylabel('Error [deg]')
    plt.title('Attitude Error')
    plt.grid()
    plt.tight_layout()

    plt.show()


def plotSTD(std_filepath):
    std = load_numeric_table(std_filepath, name='std')
    print('plotting estimated STD!')

    plt.figure('position std')
    plt.plot(std[:, 0], std[:, 1:4])
    plt.legend(['North', 'East', 'Down'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [m]')
    plt.title('Position STD')
    plt.grid()
    plt.tight_layout()

    plt.figure('velocity std')
    plt.plot(std[:, 0], std[:, 4:7])
    plt.legend(['North', 'East', 'Down'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [m/s]')
    plt.title('Velocity STD')
    plt.grid()
    plt.tight_layout()

    plt.figure('attitude std')
    plt.plot(std[:, 0], std[:, 7:10])
    plt.legend(['Roll', 'Pitch', 'Yaw'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [deg]')
    plt.title('Attitude STD')
    plt.grid()
    plt.tight_layout()

    plt.figure('gyrobias std')
    plt.plot(std[:, 0], std[:, 10:13])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [deg/h]')
    plt.title('Gyroscope Bias STD')
    plt.grid()
    plt.tight_layout()

    plt.figure('accelbias std')
    plt.plot(std[:, 0], std[:, 13:16])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [mGal]')
    plt.title('Accelerometer Bias STD')
    plt.grid()
    plt.tight_layout()

    plt.figure('gyroscale std')
    plt.plot(std[:, 0], std[:, 16:19])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [ppm]')
    plt.title('Gyroscope Scale STD')
    plt.grid()
    plt.tight_layout()

    plt.figure('accelscale std')
    plt.plot(std[:, 0], std[:, 19:22])
    plt.legend(['X', 'Y', 'Z'])
    plt.xlabel('Time [s]')
    plt.ylabel('STD [ppm]')
    plt.title('Accelerometer Scale STD')
    plt.grid()
    plt.tight_layout()

    plt.show()


def quat_normalize(q):
    n = np.linalg.norm(q)
    if n <= 0:
        return q
    return q / n


def quat_slerp(q0, q1, ratio):
    q0n = quat_normalize(q0)
    q1n = quat_normalize(q1)
    dot = float(np.dot(q0n, q1n))
    if dot < 0.0:
        q1n = -q1n
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return quat_normalize((1.0 - ratio) * q0n + ratio * q1n)
    theta0 = float(np.arccos(dot))
    sin_theta0 = float(np.sin(theta0))
    if abs(sin_theta0) < 1e-12:
        return quat_normalize((1.0 - ratio) * q0n + ratio * q1n)
    theta = theta0 * ratio
    s0 = float(np.sin(theta0 - theta) / sin_theta0)
    s1 = float(np.sin(theta) / sin_theta0)
    return quat_normalize(s0 * q0n + s1 * q1n)


def interp_truth_att_quat(refresult, t):
    times = refresult[:, 1]
    right = int(np.searchsorted(times, t, side='left'))
    if right <= 0:
        left = 0
        right = 0
        ratio = 0.0
    elif right >= len(times):
        left = len(times) - 1
        right = len(times) - 1
        ratio = 0.0
    else:
        left = right - 1
        t0 = float(times[left])
        t1 = float(times[right])
        ratio = 0.0 if t1 <= t0 else float((t - t0) / (t1 - t0))

    euler0 = refresult[left, 8:11] * D2R
    euler1 = refresult[right, 8:11] * D2R
    q0 = Rotation.from_euler('xyz', euler0).as_quat()
    q1 = Rotation.from_euler('xyz', euler1).as_quat()
    q = quat_slerp(q0, q1, ratio)
    euler = Rotation.from_quat(q).as_euler('xyz')
    return euler * R2D


def calcNavresultError(navresult_filepath, refresult_filepath, att_error_mode='euler', pos_error_frame='moving_ned'):
    navresult = load_numeric_table(navresult_filepath, expected_cols=11, name='navresult')
    refresult = load_numeric_table(refresult_filepath, expected_cols=11, name='truth')

    # 航向角平滑（仅欧拉差模式使用，保持兼容原行为）
    if att_error_mode == 'euler':
        for i in range(1, len(navresult)):
            if navresult[i, 10] - navresult[i - 1, 10] < -180:
                navresult[i:, 10] = navresult[i:, 10] + 360
            if navresult[i, 10] - navresult[i - 1, 10] > 180:
                navresult[i:, 10] = navresult[i:, 10] - 360

        for i in range(1, len(refresult)):
            if refresult[i, 10] - refresult[i - 1, 10] < -180:
                refresult[i:, 10] = refresult[i:, 10] + 360
            if refresult[i, 10] - refresult[i - 1, 10] > 180:
                refresult[i:, 10] = refresult[i:, 10] - 360

    # 找到数据重合部分，参考结果内插到测试结果
    start_time = refresult[0, 1] if refresult[0, 1] >= navresult [0, 1] else navresult [0, 1]
    end_time = refresult[-1, 1] if refresult[-1, 1] <= navresult [-1, 1] else navresult [-1, 1]
    start_index = np.argwhere(navresult[:, 1] >= start_time)[0, 0]
    end_index = np.argwhere(navresult[:, 1] <= end_time)[-1, 0]
    navresult = navresult[start_index:end_index + 1, :]
    navresult[:, 2:4] = navresult[:, 2:4] * D2R
    refresult[:, 2:4] = refresult[:, 2:4] * D2R

    refinter = np.zeros_like(navresult)
    refinter[:, 1] = navresult[:, 1]
    for col in range(2, 8):
        refinter[:, col] = np.interp(navresult[:, 1], refresult[:, 1], refresult[:, col])

    if att_error_mode == 'euler':
        for col in range(8, 11):
            refinter[:, col] = np.interp(navresult[:, 1], refresult[:, 1], refresult[:, col])
    else:
        for i in range(len(navresult)):
            refinter[i, 8:11] = interp_truth_att_quat(refresult, float(navresult[i, 1]))

    # 计算误差
    naverror = np.zeros_like(navresult)
    naverror[:, 1] = navresult[:, 1]
    naverror[:, 2:8] = navresult[:, 2:8] - refinter[:, 2:8]

    if att_error_mode == 'euler':
        naverror[:, 8:11] = navresult[:, 8:11] - refinter[:, 8:11]
        for i in range(len(naverror)):
            if naverror[i, 10] > 180:
                naverror[i, 10] -= 360
            if naverror[i, 10] < -180:
                naverror[i, 10] += 360
    else:
        for i in range(len(naverror)):
            euler_nav = navresult[i, 8:11] * D2R
            euler_ref = refinter[i, 8:11] * D2R
            cnb_nav = Rotation.from_euler('xyz', euler_nav).as_matrix()
            cnb_ref = Rotation.from_euler('xyz', euler_ref).as_matrix()
            dC = cnb_nav @ cnb_ref.T
            rotvec = Rotation.from_matrix(dC).as_rotvec()
            naverror[i, 8:11] = rotvec * R2D

    # 位置误差口径
    # moving_ned: 每个时刻都在该时刻参考轨迹的n系展开（默认，与速度误差口径更一致）
    # fixed_ned : 在首个位置确定的固定n系展开（兼容旧行为）
    if pos_error_frame == 'fixed_ned':
        blh_station = navresult[0, 2:5]
        rm, rn = radiusmn(blh_station[0])
        for i in range(len(naverror)):
            naverror[i, 2:5] = drad2dm(rm, rn, blh_station, naverror[i, 2:5]).reshape(1, 3)
    else:
        for i in range(len(naverror)):
            dr = np.zeros((3, 3))
            blh_ref = refinter[i, 2:5]
            rm, rn = radiusmn(blh_ref[0])
            dr[0, 0] = rm + blh_ref[2]
            dr[1, 1] = (rn + blh_ref[2]) * m.cos(blh_ref[0])
            dr[2, 2] = -1.0
            naverror[i, 2:5] = (dr @ naverror[i, 2:5].reshape(3, 1)).reshape(1, 3)

    return naverror


def check_pos_vel_consistency(naverror):
    t = naverror[:, 1]
    p = naverror[:, 2:5]
    v = naverror[:, 5:8]
    if len(t) < 3:
        return {"n": 0.0, "e": 0.0, "d": 0.0, "all": 0.0}

    dt = np.diff(t)
    valid = dt > 1e-6
    dp = np.diff(p, axis=0)
    dpdt = np.zeros_like(dp)
    dpdt[valid, :] = (dp[valid, :].T / dt[valid]).T

    v_ref = v[1:, :]
    diff = dpdt - v_ref
    rms = np.sqrt(np.mean(diff[valid, :] ** 2, axis=0)) if np.any(valid) else np.zeros(3)
    out = {
        "n": float(rms[0]),
        "e": float(rms[1]),
        "d": float(rms[2]),
        "all": float(np.sqrt(np.mean(rms ** 2))),
    }
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot KF/MHE navigation results')
    parser.add_argument('--mode', type=str, default='KF', choices=['KF', 'MHE'], help='Result mode directory')
    parser.add_argument('--plot', type=str, default='error', choices=['error', 'nav', 'imu', 'std'], help='Plot type')
    parser.add_argument('--att-error-mode', type=str, default='euler', choices=['euler', 'quat'], help='Attitude error mode when --plot error')
    parser.add_argument('--check-consistency', action='store_true', help='Check dp_err/dt and v_err consistency when --plot error')
    parser.add_argument('--pos-error-frame', type=str, default='moving_ned', choices=['moving_ned', 'fixed_ned'], help='Position error frame for calcNavresultError')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.abspath(os.path.join(script_dir, '..', 'dataset'))
    output_dir = os.path.join(dataset_dir, args.mode.upper())

    navresult_filepath = os.path.join(output_dir, 'KF_GINS_Navresult.nav')
    refresult_filepath = os.path.join(dataset_dir, 'truth.nav')
    imuerr_filepath = os.path.join(output_dir, 'KF_GINS_IMU_ERR.txt')
    std_filepath = os.path.join(output_dir, 'KF_GINS_STD.txt')

    if args.plot == 'nav':
        plotNavresult(navresult_filepath)
    elif args.plot == 'imu':
        plotIMUerror(imuerr_filepath)
    elif args.plot == 'std':
        plotSTD(std_filepath)
    else:
        naverror = calcNavresultError(
            navresult_filepath,
            refresult_filepath,
            att_error_mode=args.att_error_mode,
            pos_error_frame=args.pos_error_frame,
        )
        print('calculate mavigtion result error finished!')
        if args.check_consistency:
            cons = check_pos_vel_consistency(naverror)
            print(
                '[consistency] rms(dp_err/dt - v_err): '
                f"N={cons['n']:.6f}, E={cons['e']:.6f}, D={cons['d']:.6f}, ALL={cons['all']:.6f}"
            )
        print('plotting navigation error!')

        plt.figure('position error')
        plt.plot(naverror[:, 1], naverror[:, 2:5])
        plt.legend(['North', 'East', 'Down'])
        plt.xlabel('Time [s]')
        plt.ylabel('Error [m]')
        plt.title('Position Error')
        plt.grid()
        plt.tight_layout()

        plt.figure('velocity error')
        plt.plot(naverror[:, 1], naverror[:, 5:8])
        plt.legend(['North', 'East', 'Down'])
        plt.xlabel('Time [s]')
        plt.ylabel('Error [m/s]')
        plt.title('Velocity Error')
        plt.grid()
        plt.tight_layout()

        plt.figure('attitude error')
        plt.plot(naverror[:, 1], naverror[:, 8:11])
        plt.legend(['Roll', 'Pitch', 'Yaw'])
        plt.xlabel('Time [s]')
        plt.ylabel('Error [deg]')
        title_mode = 'Quat Rotvec' if args.att_error_mode == 'quat' else 'Euler Diff'
        plt.title(f'Attitude Error ({title_mode})')
        plt.grid()
        plt.tight_layout()

        plt.show()
