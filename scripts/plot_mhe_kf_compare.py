#!/usr/bin/python3
# -*- coding: utf-8 -*-

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

WGS84_RA = 6378137.0
WGS84_E1 = 0.00669437999013
D2R = np.pi / 180.0
R2D = 180.0 / np.pi


def load_numeric_table(filepath, expected_cols=11, name='data'):
    raw = open(filepath, 'rb').read()
    text = raw.replace(b'\x00', b'').decode('utf-8', errors='ignore')
    rows = []
    skipped = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        vals = np.fromstring(s, sep=' ')
        if vals.size != expected_cols:
            skipped += 1
            continue
        rows.append(vals)
    if len(rows) == 0:
        raise ValueError(f'{name} has no valid rows: {filepath}')
    out = np.vstack(rows)
    if skipped > 0:
        print(f'[warn] {name} skipped malformed rows: {skipped}')
    return out


def radiusmn(lat):
    tmp = 1 - WGS84_E1 * np.sin(lat) ** 2
    sqrttmp = np.sqrt(tmp)
    radm = WGS84_RA * (1 - WGS84_E1) / (sqrttmp * tmp)
    radn = WGS84_RA / sqrttmp
    return radm, radn


def drad2dm(rm, rn, pos, drad):
    out = np.zeros(3)
    out[0] = drad[0] * (rm + pos[2])
    out[1] = drad[1] * (rn + pos[2]) * np.cos(pos[0])
    out[2] = -drad[2]
    return out


def unwrap_deg(series_deg):
    return np.unwrap(series_deg * D2R) * R2D


def interp_nav_to_time(nav, t_ref):
    out = np.zeros((len(t_ref), nav.shape[1]))
    out[:, 0] = nav[0, 0]
    out[:, 1] = t_ref

    for col in range(2, 8):
        out[:, col] = np.interp(t_ref, nav[:, 1], nav[:, col])

    for col in range(8, 11):
        unwrapped = unwrap_deg(nav[:, col])
        out[:, col] = np.interp(t_ref, nav[:, 1], unwrapped)

    return out


def interp_nav_to_time_with_nan(nav, t_ref):
    out = np.full((len(t_ref), nav.shape[1]), np.nan)
    out[:, 0] = nav[0, 0]
    out[:, 1] = t_ref
    mask = (t_ref >= nav[0, 1]) & (t_ref <= nav[-1, 1])
    if not np.any(mask):
        return out
    t_valid = t_ref[mask]

    for col in range(2, 8):
        out[mask, col] = np.interp(t_valid, nav[:, 1], nav[:, col])

    for col in range(8, 11):
        unwrapped = unwrap_deg(nav[:, col])
        out[mask, col] = np.interp(t_valid, nav[:, 1], unwrapped)

    return out


def blh_series_to_ned(blh_deg_m, anchor_deg_m):
    blh = blh_deg_m.copy()
    blh[:, 0:2] *= D2R
    anchor = anchor_deg_m.copy()
    anchor[0:2] *= D2R
    rm, rn = radiusmn(anchor[0])
    ned = np.zeros((len(blh), 3))
    for i in range(len(blh)):
        ned[i, :] = drad2dm(rm, rn, anchor, blh[i, :] - anchor)
    return ned


def plot_compare_three(t, mhe, kf, truth, labels, title, ylabel):
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i in range(3):
        axs[i].plot(t, mhe[:, i], label='MHE', linewidth=1.0)
        axs[i].plot(t, kf[:, i], label='KF', linewidth=1.0, linestyle='--')
        axs[i].plot(t, truth[:, i], label='Truth', linewidth=1.0, linestyle=':')
        axs[i].set_ylabel(f'{labels[i]} {ylabel}')
        axs[i].grid(True)
        axs[i].legend(loc='best')
    axs[-1].set_xlabel('Time [s]')
    fig.suptitle(title)
    fig.tight_layout()
    return fig




def main():
    parser = argparse.ArgumentParser(description='Step-by-step comparison of MHE and KF outputs')
    parser.add_argument('--kf-nav', type=str, default=None, help='KF nav file path')
    parser.add_argument('--mhe-nav', type=str, default=None, help='MHE nav file path')
    parser.add_argument('--truth-nav', type=str, default=None, help='Truth nav file path')
    parser.add_argument('--save-dir', type=str, default=None, help='Directory to save figures')
    parser.add_argument('--no-show', action='store_true', help='Do not show GUI windows')
    parser.add_argument('--max-points', type=int, default=0, help='Limit points for quick plotting (0 means all)')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.abspath(os.path.join(script_dir, '..', 'dataset'))

    kf_nav_path = args.kf_nav or os.path.join(dataset_dir, 'KF', 'KF_GINS_Navresult.nav')
    mhe_nav_path = args.mhe_nav or os.path.join(dataset_dir, 'MHE', 'KF_GINS_Navresult.nav')
    truth_nav_path = args.truth_nav or os.path.join(dataset_dir, 'truth.nav')

    kf = load_numeric_table(kf_nav_path, expected_cols=11, name='kf_nav')
    mhe = load_numeric_table(mhe_nav_path, expected_cols=11, name='mhe_nav')

    truth = load_numeric_table(truth_nav_path, expected_cols=11, name='truth_nav')

    t_start = max(float(mhe[0, 1]), float(truth[0, 1]))
    t_end = min(float(mhe[-1, 1]), float(truth[-1, 1]))
    if t_end <= t_start:
        raise ValueError('No overlapping time range between MHE and Truth nav results')

    mhe = mhe[(mhe[:, 1] >= t_start) & (mhe[:, 1] <= t_end), :]
    if len(mhe) < 2:
        raise ValueError('Too few overlapping MHE samples for comparison')

    if args.max_points > 0 and len(mhe) > args.max_points:
        idx = np.linspace(0, len(mhe) - 1, args.max_points).astype(int)
        mhe = mhe[idx, :]

    t = mhe[:, 1]
    kf_i = interp_nav_to_time_with_nan(kf, t)
    truth_i = interp_nav_to_time(truth, t)

    anchor = truth_i[0, 2:5].copy()
    mhe_pos_ned = blh_series_to_ned(mhe[:, 2:5], anchor)

    kf_pos_ned = blh_series_to_ned(kf_i[:, 2:5], anchor)
    truth_pos_ned = blh_series_to_ned(truth_i[:, 2:5], anchor)

    mhe_vel = mhe[:, 5:8]
    kf_vel = kf_i[:, 5:8]
    truth_vel = truth_i[:, 5:8]

    mhe_att = np.column_stack([unwrap_deg(mhe[:, 8]), unwrap_deg(mhe[:, 9]), unwrap_deg(mhe[:, 10])])
    kf_att = np.column_stack([unwrap_deg(kf_i[:, 8]), unwrap_deg(kf_i[:, 9]), unwrap_deg(kf_i[:, 10])])
    truth_att = np.column_stack([unwrap_deg(truth_i[:, 8]), unwrap_deg(truth_i[:, 9]), unwrap_deg(truth_i[:, 10])])

    kf_cov = float(np.mean((t >= kf[0, 1]) & (t <= kf[-1, 1]))) * 100.0
    print(f'[info] overlap(MHE/Truth): {t[0]:.3f} -> {t[-1]:.3f}, steps={len(t)}')
    print(f'[info] KF coverage on this axis: {kf_cov:.2f}% ({kf[0,1]:.3f} -> {kf[-1,1]:.3f})')
    print('[info] plotting result trajectories (not error curves): MHE/KF/Truth')

    
    
    fig_pos = plot_compare_three(t, mhe_pos_ned, kf_pos_ned, truth_pos_ned, ['N', 'E', 'D'], 'MHE vs KF vs Truth Position (step-wise)', '[m]')
    fig_vel = plot_compare_three(t, mhe_vel, kf_vel, truth_vel, ['N', 'E', 'D'], 'MHE vs KF vs Truth Velocity (step-wise)', '[m/s]')
    fig_att = plot_compare_three(t, mhe_att, kf_att, truth_att, ['R', 'P', 'Y'], 'MHE vs KF vs Truth Attitude (step-wise)', '[deg]')

    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)
        fig_pos.savefig(os.path.join(args.save_dir, 'mhe_kf_pos_compare.png'), dpi=160)
        fig_vel.savefig(os.path.join(args.save_dir, 'mhe_kf_vel_compare.png'), dpi=160)
        fig_att.savefig(os.path.join(args.save_dir, 'mhe_kf_att_compare.png'), dpi=160)
        print(f'[info] saved figures to: {args.save_dir}')

    if args.no_show:
        plt.close('all')
    else:
        plt.show()


if __name__ == '__main__':
    main()
