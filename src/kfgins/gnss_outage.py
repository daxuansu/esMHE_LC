import numpy as np

from common.angle import Angle
from common.earth import Earth


def build_gnss_outage_mask(
    gnss_time,
    init_time=300.0,
    outage_duration=60.0,
    interval=180.0,
    offset=0.0,
    recover_margin=30.0,
    base_time=None,
):
    """Build a GNSS availability mask without modifying the original data.

    True means the GNSS observation is available. False means the observation
    is absent during an artificial outage interval [start, end).

    base_time defines the processing start epoch. If omitted, the first GNSS
    epoch is used for backward compatibility.
    """
    times = np.asarray(gnss_time, dtype=float).reshape(-1)
    mask = np.ones(times.shape, dtype=bool)
    intervals = []

    if times.size == 0:
        return mask, intervals
    if interval <= 0.0:
        raise ValueError("interval must be positive")
    if outage_duration < 0.0:
        raise ValueError("outage_duration must be non-negative")
    if recover_margin < 0.0:
        raise ValueError("recover_margin must be non-negative")

    data_end = float(times[-1])
    anchor_time = float(times[0]) if base_time is None else float(base_time)
    start = anchor_time + float(init_time) + float(offset)
    outage_duration = float(outage_duration)
    interval = float(interval)
    recover_margin = float(recover_margin)

    while True:
        end = start + outage_duration
        if end + recover_margin > data_end:
            break

        blocked = (times >= start) & (times < end)
        mask[blocked] = False
        intervals.append((float(start), float(end)))
        start += interval

    return mask, intervals


def _load_nav_table(nav_data):
    if isinstance(nav_data, (str, bytes)):
        raw = open(nav_data, "rb").read()
        text = raw.replace(b"\x00", b"").decode("utf-8", errors="ignore")
        rows = []
        for line in text.splitlines():
            vals = np.fromstring(line.strip(), sep=" ")
            if vals.size == 11:
                rows.append(vals)
        if not rows:
            raise ValueError(f"no valid 11-column navigation rows: {nav_data}")
        return np.vstack(rows)

    table = np.asarray(nav_data, dtype=float)
    if table.ndim != 2 or table.shape[1] < 5:
        raise ValueError("navigation data must be a 2D array with at least 5 columns")
    return table


def _interp_blh(nav_table, query_time):
    times = nav_table[:, 1].astype(float)
    blh = np.empty(3, dtype=float)
    blh[0] = np.interp(query_time, times, nav_table[:, 2].astype(float)) * Angle.D2R
    blh[1] = np.interp(query_time, times, nav_table[:, 3].astype(float)) * Angle.D2R
    blh[2] = np.interp(query_time, times, nav_table[:, 4].astype(float))
    return blh


def _interp_blh_many(nav_table, query_times):
    times = nav_table[:, 1].astype(float)
    query_times = np.asarray(query_times, dtype=float)
    blh = np.empty((query_times.size, 3), dtype=float)
    blh[:, 0] = np.interp(query_times, times, nav_table[:, 2].astype(float)) * Angle.D2R
    blh[:, 1] = np.interp(query_times, times, nav_table[:, 3].astype(float)) * Angle.D2R
    blh[:, 2] = np.interp(query_times, times, nav_table[:, 4].astype(float))
    return blh


def _position_error_ned(est_blh, ref_blh):
    return Earth.DR(ref_blh) @ (est_blh - ref_blh)


def _position_errors_at_times(est_nav, ref_nav, times):
    times = np.asarray(times, dtype=float)
    est_blh_many = _interp_blh_many(est_nav, times)
    ref_blh_many = _interp_blh_many(ref_nav, times)
    errors = np.zeros((times.size, 3), dtype=float)
    for idx in range(times.size):
        errors[idx, :] = _position_error_ned(est_blh_many[idx], ref_blh_many[idx])
    return errors


def evaluate_outage_performance(est_nav, ref_nav, intervals, boundary_guard=None):
    """Evaluate position-error behavior inside GNSS outage intervals.

    est_nav and ref_nav can be 11-column nav arrays or file paths. Navigation
    format is [week, time, lat_deg, lon_deg, height_m, ...].
    """
    est_nav = _load_nav_table(est_nav)
    ref_nav = _load_nav_table(ref_nav)
    intervals = [(float(start), float(end)) for start, end in intervals]

    est_times = est_nav[:, 1].astype(float)
    t_min = max(float(est_times[0]), float(ref_nav[0, 1]))
    t_max = min(float(est_times[-1]), float(ref_nav[-1, 1]))
    est_dt = np.diff(est_times)
    est_dt = est_dt[np.isfinite(est_dt) & (est_dt > 0.0)]
    if boundary_guard is None:
        boundary_guard = 0.5 * float(np.median(est_dt)) if est_dt.size > 0 else 0.0
    boundary_guard = max(0.0, float(boundary_guard))

    per_outage = []
    horizontal_max_errors = []
    vertical_max_errors = []
    error_3d_max_errors = []

    for idx, (start, end) in enumerate(intervals, start=1):
        eval_start = max(start, t_min)
        eval_end = min(end, t_max)
        if eval_start >= eval_end:
            per_outage.append({
                "index": idx,
                "start": start,
                "end": end,
                "samples": 0,
                "outage_end_time": np.nan,
                "horizontal_max_error": np.nan,
                "vertical_max_error": np.nan,
                "error_3d_max": np.nan,
                "outage_end_horizontal_error": np.nan,
                "recovery_jump": np.nan,
                "recovery_jump_3d": np.nan,
            })
            continue

        guarded_eval_end = eval_end - boundary_guard
        if guarded_eval_end <= eval_start:
            guarded_eval_end = eval_end
        mask = (est_times >= eval_start) & (est_times < guarded_eval_end)
        sample_times = est_times[mask]
        if sample_times.size == 0:
            per_outage.append({
                "index": idx,
                "start": start,
                "end": end,
                "samples": 0,
                "outage_end_time": np.nan,
                "horizontal_max_error": np.nan,
                "vertical_max_error": np.nan,
                "error_3d_max": np.nan,
                "outage_end_horizontal_error": np.nan,
                "recovery_jump": np.nan,
                "recovery_jump_3d": np.nan,
            })
            continue

        errors = _position_errors_at_times(est_nav, ref_nav, sample_times)
        horizontal = np.linalg.norm(errors[:, 0:2], axis=1)
        vertical = np.abs(errors[:, 2])
        error_3d = np.linalg.norm(errors, axis=1)

        outage_end_time = float(sample_times[-1])
        end_error = errors[-1]
        outage_end_horizontal_error = float(np.linalg.norm(end_error[0:2]))

        recovery_idx = np.where(est_times >= min(end, t_max))[0]
        if recovery_idx.size > 0:
            recovery_time = float(est_times[recovery_idx[0]])
            recovery_error = _position_errors_at_times(est_nav, ref_nav, np.array([recovery_time], dtype=float))[0]
            jump_vec = recovery_error - end_error
            recovery_jump = float(np.linalg.norm(jump_vec[0:2]))
            recovery_jump_3d = float(np.linalg.norm(jump_vec))
        else:
            recovery_jump = np.nan
            recovery_jump_3d = np.nan

        horizontal_max = float(np.max(horizontal))
        vertical_max = float(np.max(vertical))
        error_3d_max = float(np.max(error_3d))
        horizontal_max_errors.append(horizontal_max)
        vertical_max_errors.append(vertical_max)
        error_3d_max_errors.append(error_3d_max)

        per_outage.append({
            "index": idx,
            "start": start,
            "end": end,
            "samples": int(sample_times.size),
            "outage_end_time": outage_end_time,
            "horizontal_max_error": horizontal_max,
            "vertical_max_error": vertical_max,
            "error_3d_max": error_3d_max,
            "outage_end_horizontal_error": outage_end_horizontal_error,
            "recovery_jump": recovery_jump,
            "recovery_jump_3d": recovery_jump_3d,
        })

    def _rms(values):
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return np.nan
        return float(np.sqrt(np.mean(arr * arr)))

    return {
        "num_outages": int(len(intervals)),
        "per_outage": per_outage,
        "rms_outage_max_errors": {
            "horizontal": _rms(horizontal_max_errors),
            "vertical": _rms(vertical_max_errors),
            "error_3d": _rms(error_3d_max_errors),
        },
    }
