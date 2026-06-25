import os
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from common.types import IMU, GNSS
from common.rotation import RotationUtils as RU
from common.earth import Earth
from kfgins.kf_gins_types import NavState, PVA, ImuError, GINSOptions
from kfgins.insmech import INSMech as INS


class MHEEngine:
    STATE_DIM = 21
    # Disable IMU grouping acceleration for the linearized dynamics path.
    # Keep every IMU sample in phi / f0 / attitude-jacobian calculations so
    # the experiment uses the cleanest full-resolution formulation.
    ATT_JAC_GROUP = 1
    PHI_GROUP = 1
    F0_GROUP = 1

    P_ID = 0
    V_ID = 3
    PHI_ID = 6
    BG_ID = 9
    BA_ID = 12
    SG_ID = 15
    SA_ID = 18

    NOISE_DIM = 18
    ARW_ID = 0
    VRW_ID = 3
    BGSTD_ID = 6
    BASTD_ID = 9
    SGSTD_ID = 12
    SASTD_ID = 15

    # ========================== 璇樊璇箟琛紙MHE锛?==========================
    # nominal state:
    #   pos: BLH (lat, lon, h), lat/lon in rad, h in meters
    #   vel: NED (m/s)
    #   att: euler = [roll, pitch, yaw] (rad), ZYX(yaw-pitch-roll) to Cbn
    # delta (STATE_DIM=21) 椤哄簭:
    #   [pos(3), vel(3), att(3), bg(3), ba(3), sg(3), sa(3)]
    #   pos/vel: NED; att: nav frame small-angle (psi^n)
    # phi @ delta:
    #   浠呭湪绾挎€у姩鍔涘娈嬪樊妯″紡涓嬩娇鐢? delta_{k+1} 鈮?phi * delta_k
    # 闈炵嚎鎬х己闄锋ā寮?
    #   dyn_err = (x_{k+1} 鈯?f(x_k, u_{k->k+1}))
    #   鍏朵腑 鈯?浣跨敤 _state_to_delta(pred, target) 瀹氫箟
    # =====================================================================

    def __init__(self, options: GINSOptions):
        self.options_ = options
        self.window_size_ = options.mhe.window_size
        self.nodes_ = []
        self._cpp_factors = []
        self.nominals_ = []
        self._phi_cache = {}
        self._linear_dyn_cache = {}
        self._qacc_cache = {}
        self._imu_group_cache = {}
        self._window_comp_imu_segments = None
        self._window_comp_f0_imu_segments = None
        self._window_comp_att_imu_segments = None
        self._arrival_mean = np.zeros(self.STATE_DIM)
        self._arrival_ref_state = None
        self._arrival_info = None
        self._arrival_eta = None
        self._arrival_sqrt_info = None
        self._arrival_rhs = None
        self._next_arrival_ref_state = None
        self._next_arrival_info = None
        self._next_arrival_eta = None
        self._jac_sparsity_key = None
        self._jac_sparsity = None
        self._solve_count = 0
        self._last_terminal_cov = None
        self._explicit_eval_cache = None
        self._window_linear_dyn_blocks = None
        self._last_end_opt_state = None
        self._last_window_opt_states = None
        self._profile_enabled = False
        self._d_profile_enabled = False
        self._vp_profile_enabled = False
        self._term_scale_profile_enabled = True
        self._accscalez_profile_enabled = False
        self._profile = {
            "solver": 0.0,
            "dense_eval": 0.0,
            "gnss_block": 0.0,
            "dyn_block": 0.0,
            "dyn_f0": 0.0,
            "dyn_phi": 0.0,
            "dyn_att_fd": 0.0,
            "dyn_phi_comp": 0.0,
            "dyn_phi_fmat": 0.0,
            "dyn_phi_mech": 0.0,
            "arrival_shift": 0.0,
            "solver_calls": 0,
            "dense_eval_calls": 0,
            "gnss_block_calls": 0,
            "dyn_block_calls": 0,
            "dyn_f0_calls": 0,
            "dyn_phi_calls": 0,
            "dyn_att_fd_calls": 0,
            "dyn_phi_comp_calls": 0,
            "dyn_phi_fmat_calls": 0,
            "dyn_phi_mech_calls": 0,
            "arrival_shift_calls": 0,
        }
        self._d_profile = {
            "windows": 0,
            "gnss_d_abs_sum": 0.0,
            "gnss_d_abs_max": 0.0,
            "dyn_vd_abs_sum": 0.0,
            "dyn_vd_abs_max": 0.0,
            "dyn_baz_abs_sum": 0.0,
            "dyn_baz_abs_max": 0.0,
            "prior_vd_abs_sum": 0.0,
            "prior_vd_abs_max": 0.0,
            "prior_baz_abs_sum": 0.0,
            "prior_baz_abs_max": 0.0,
            "final_vd_sum": 0.0,
            "final_vd_abs_sum": 0.0,
            "final_baz_sum": 0.0,
            "final_baz_abs_sum": 0.0,
        }
        self._vp_profile = {
            "windows": 0,
            "prior_g_vd_abs_sum": 0.0,
            "gnss_g_vd_abs_sum": 0.0,
            "dyn_g_vd_abs_sum": 0.0,
            "total_g_vd_sum": 0.0,
            "total_g_vd_abs_sum": 0.0,
            "prior_h_vd_sum": 0.0,
            "gnss_h_vd_sum": 0.0,
            "dyn_h_vd_sum": 0.0,
            "total_h_vd_sum": 0.0,
            "prior_g_pitch_abs_sum": 0.0,
            "gnss_g_pitch_abs_sum": 0.0,
            "dyn_g_pitch_abs_sum": 0.0,
            "total_g_pitch_sum": 0.0,
            "total_g_pitch_abs_sum": 0.0,
            "prior_h_pitch_sum": 0.0,
            "gnss_h_pitch_sum": 0.0,
            "dyn_h_pitch_sum": 0.0,
            "total_h_pitch_sum": 0.0,
            "final_delta_vd_sum": 0.0,
            "final_delta_vd_abs_sum": 0.0,
            "final_delta_pitch_deg_sum": 0.0,
            "final_delta_pitch_deg_abs_sum": 0.0,
        }
        self._term_scale_profile = {
            "windows": 0,
            "prior_cost_before_sum": 0.0,
            "prior_rms_sum": 0.0,
            "prior_rms_before_sum": 0.0,
            "prior_mean_abs_sum": 0.0,
            "prior_mean_abs_before_sum": 0.0,
            "prior_cost_sum": 0.0,
            "gnss_cost_before_sum": 0.0,
            "gnss_rms_sum": 0.0,
            "gnss_rms_before_sum": 0.0,
            "gnss_mean_abs_sum": 0.0,
            "gnss_mean_abs_before_sum": 0.0,
            "gnss_cost_sum": 0.0,
            "dyn_cost_before_sum": 0.0,
            "dyn_rms_sum": 0.0,
            "dyn_rms_before_sum": 0.0,
            "dyn_mean_abs_sum": 0.0,
            "dyn_mean_abs_before_sum": 0.0,
            "dyn_cost_sum": 0.0,
            "total_cost_before_sum": 0.0,
            "end_vd_rms_sum": 0.0,
            "end_vd_mean_abs_sum": 0.0,
            "end_vd_cost_sum": 0.0,
            "terminal_vd_rms_sum": 0.0,
            "terminal_vd_mean_abs_sum": 0.0,
            "terminal_vd_cost_sum": 0.0,
            "total_rms_sum": 0.0,
            "total_rms_before_sum": 0.0,
            "total_mean_abs_sum": 0.0,
            "total_mean_abs_before_sum": 0.0,
            "total_cost_sum": 0.0,
        }
        self._accscalez_profile = {
            "windows": 0,
            "pre_saz_ppm_sum": 0.0,
            "post_saz_ppm_sum": 0.0,
            "delta_saz_ppm_sum": 0.0,
            "delta_saz_ppm_abs_sum": 0.0,
            "prior_g_abs_sum": 0.0,
            "gnss_g_abs_sum": 0.0,
            "dyn_g_abs_sum": 0.0,
            "total_g_sum": 0.0,
            "total_g_abs_sum": 0.0,
            "prior_h_sum": 0.0,
            "gnss_h_sum": 0.0,
            "dyn_h_sum": 0.0,
            "total_h_sum": 0.0,
        }
        self._accscalez_fd_audit = {
            "windows": 0,
            "eps_ppm": 1.0,
            "phi_dv_sum": 0.0,
            "fd_dv_sum": 0.0,
            "phi_dv_abs_sum": 0.0,
            "fd_dv_abs_sum": 0.0,
            "phi_fd_dv_sign_match": 0,
            "phi_fd_dv_relerr_sum": 0.0,
            "jac_dyn_vd_sum": 0.0,
            "fd_dyn_vd_sum": 0.0,
            "jac_dyn_vd_abs_sum": 0.0,
            "fd_dyn_vd_abs_sum": 0.0,
            "jac_fd_dyn_vd_sign_match": 0,
            "jac_fd_dyn_vd_relerr_sum": 0.0,
            "std_vd_sum": 0.0,
            "dyn_scale_sqrt_sum": 0.0,
            "phi_dyn_unscaled_sum": 0.0,
            "fd_dyn_unscaled_sum": 0.0,
            "phi_fd_dyn_unscaled_sign_match": 0,
            "phi_fd_dyn_unscaled_relerr_sum": 0.0,
            "phi_dyn_scaled_sum": 0.0,
            "fd_dyn_scaled_sum": 0.0,
            "phi_fd_dyn_scaled_sign_match": 0,
            "phi_fd_dyn_scaled_relerr_sum": 0.0,
            "jac_fd_dyn_scaled_sign_match": 0,
            "jac_fd_dyn_scaled_relerr_sum": 0.0,
        }
        self._Qc = self._build_continuous_noise_cov()
        self._cpp_gnss_factor_history = []

    def add_gnss_factor_cpp(
        self,
        time,
        prior_cov,
        transition,
        process_noise,
        residual,
        jacobian,
        measurement_noise,
        has_gnss=None,
        has_zupt=False,
        node_state=None,
        imu_segment=None,
        solve=True,
    ):
        has_measurement = residual is not None and jacobian is not None and measurement_noise is not None
        if has_gnss is None:
            has_gnss = has_measurement
        factor = {
            "time": float(time),
            "has_transition": len(self._cpp_factors) > 0,
            "prior_mean": np.zeros((self.STATE_DIM, 1)),
            "prior_cov": np.array(prior_cov, dtype=float).copy(),
            "process_residual": np.zeros((self.STATE_DIM, 1)),
            "transition": np.array(transition, dtype=float).copy(),
            "process_noise": np.array(process_noise, dtype=float).copy(),
            "has_measurement": bool(has_measurement),
            "has_gnss": bool(has_gnss),
            "has_zupt": bool(has_zupt),
            "residual": None if not has_measurement else np.array(residual, dtype=float).reshape(-1, 1).copy(),
            "jacobian": None if not has_measurement else np.array(jacobian, dtype=float).copy(),
            "measurement_noise": None if not has_measurement else np.array(measurement_noise, dtype=float).copy(),
            "node_state": None if node_state is None else self._ensure_attitude(node_state),
            "imu_segment": [] if imu_segment is None else [self._clone_imu_like(imu) for imu in imu_segment],
        }
        self._cpp_factors.append(factor)
        while len(self._cpp_factors) > self.window_size_:
            self._cpp_factors.pop(0)
        if len(self._cpp_factors) > 0:
            self._cpp_factors[0]["has_transition"] = False
        if not solve:
            return False, np.zeros(self.STATE_DIM), None
        return self._solve_cpp_linear_window()

    def update_delayed_gnss_factor_cpp(self, measurement_time, residual, jacobian, measurement_noise):
        factor_index = self._find_cpp_factor_index(measurement_time)
        if factor_index is None:
            return False, np.zeros(self.STATE_DIM), None, None, None

        factor = self._cpp_factors[factor_index]
        residual = np.array(residual, dtype=float).reshape(-1, 1).copy()
        jacobian = np.array(jacobian, dtype=float).copy()
        measurement_noise = np.array(measurement_noise, dtype=float).copy()

        if factor.get("has_measurement", False):
            if factor.get("has_gnss", False):
                # Replace the existing GNSS block. Current GNSS residual is 3D pos.
                old_res = factor["residual"]
                old_jac = factor["jacobian"]
                old_noise = factor["measurement_noise"]
                tail_res = old_res[3:, :] if old_res.shape[0] > 3 else np.zeros((0, 1))
                tail_jac = old_jac[3:, :] if old_jac.shape[0] > 3 else np.zeros((0, self.STATE_DIM))
                tail_noise = old_noise[3:, 3:] if old_noise.shape[0] > 3 else np.zeros((0, 0))
                factor["residual"] = np.vstack([residual, tail_res])
                factor["jacobian"] = np.vstack([jacobian, tail_jac])
                factor["measurement_noise"] = self._block_diag_cpp([measurement_noise, tail_noise])
            else:
                factor["residual"] = np.vstack([residual, factor["residual"]])
                factor["jacobian"] = np.vstack([jacobian, factor["jacobian"]])
                factor["measurement_noise"] = self._block_diag_cpp([measurement_noise, factor["measurement_noise"]])
        else:
            factor["has_measurement"] = True
            factor["residual"] = residual
            factor["jacobian"] = jacobian
            factor["measurement_noise"] = measurement_noise
        factor["has_gnss"] = True

        success, terminal_dx, terminal_cov, solution = self._solve_cpp_linear_window(return_solution=True)
        if not success:
            return False, np.zeros(self.STATE_DIM), None, None, factor_index
        terminal_state = self._repropagate_cpp_terminal_from_solution(factor_index, solution)
        return True, terminal_dx, terminal_cov, terminal_state, factor_index

    def _regularized_covariance_cpp(self, cov):
        regularized = 0.5 * (np.array(cov, dtype=float) + np.array(cov, dtype=float).T)
        max_diag = float(np.max(np.abs(np.diag(regularized)))) if regularized.size > 0 else 0.0
        min_diag = max(1e-18, max_diag * 1e-12)
        regularized = regularized + min_diag * np.identity(regularized.shape[0])
        return regularized

    def _covariance_inverse_cpp(self, cov):
        regularized = self._regularized_covariance_cpp(cov)
        try:
            inv = np.linalg.solve(regularized, np.identity(regularized.shape[0]))
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(regularized)
        return 0.5 * (inv + inv.T)

    def _block_diag_cpp(self, blocks):
        valid_blocks = [np.array(block, dtype=float) for block in blocks if block is not None and block.size > 0]
        total_dim = int(sum(block.shape[0] for block in valid_blocks))
        out = np.zeros((total_dim, total_dim))
        offset = 0
        for block in valid_blocks:
            dim = block.shape[0]
            out[offset:offset + dim, offset:offset + dim] = block
            offset += dim
        return out

    def _find_cpp_factor_index(self, time_value, tol=1e-6):
        target = float(time_value)
        best_index = None
        best_dt = None
        for i, factor in enumerate(self._cpp_factors):
            dt = abs(float(factor["time"]) - target)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_index = i
        if best_dt is None or best_dt > tol:
            return None
        return best_index

    def _solve_cpp_linear_window(self, return_solution=False):
        if len(self._cpp_factors) == 0:
            if return_solution:
                return False, np.zeros(self.STATE_DIM), None, None
            return False, np.zeros(self.STATE_DIM), None

        state_dim = self.STATE_DIM
        node_num = len(self._cpp_factors)
        total_dim = state_dim * node_num
        normal = np.zeros((total_dim, total_dim))
        rhs = np.zeros((total_dim, 1))

        prior_info = self._covariance_inverse_cpp(self._cpp_factors[0]["prior_cov"])
        normal[0:state_dim, 0:state_dim] += prior_info
        rhs[0:state_dim, :] += prior_info @ self._cpp_factors[0]["prior_mean"]

        for i in range(1, node_num):
            factor = self._cpp_factors[i]
            if not factor["has_transition"]:
                continue
            last_index = (i - 1) * state_dim
            curr_index = i * state_dim
            process_info = self._covariance_inverse_cpp(factor["process_noise"])
            phi = factor["transition"]
            process_res = factor["process_residual"]
            normal[last_index:last_index + state_dim, last_index:last_index + state_dim] += phi.T @ process_info @ phi
            normal[last_index:last_index + state_dim, curr_index:curr_index + state_dim] += -phi.T @ process_info
            normal[curr_index:curr_index + state_dim, last_index:last_index + state_dim] += -process_info @ phi
            normal[curr_index:curr_index + state_dim, curr_index:curr_index + state_dim] += process_info
            rhs[last_index:last_index + state_dim, :] += phi.T @ process_info @ process_res
            rhs[curr_index:curr_index + state_dim, :] += -process_info @ process_res

        for i, factor in enumerate(self._cpp_factors):
            if not factor.get("has_measurement", True):
                continue
            index = i * state_dim
            meas_info = self._covariance_inverse_cpp(factor["measurement_noise"])
            h = factor["jacobian"]
            dz = factor["residual"]
            normal[index:index + state_dim, index:index + state_dim] += h.T @ meas_info @ h
            rhs[index:index + state_dim, :] += h.T @ meas_info @ dz

        normal = 0.5 * (normal + normal.T)
        normal = normal + 1e-12 * np.identity(total_dim)
        try:
            solution = np.linalg.solve(normal, rhs)
            full_cov = np.linalg.solve(normal, np.identity(total_dim))
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(normal, rhs, rcond=None)[0]
            full_cov = np.linalg.pinv(normal)
        if not np.all(np.isfinite(solution)) or not np.all(np.isfinite(full_cov)):
            if return_solution:
                return False, np.zeros(state_dim), None, None
            return False, np.zeros(state_dim), None

        terminal_index = (node_num - 1) * state_dim
        terminal_dx = solution[terminal_index:terminal_index + state_dim, 0].copy()
        terminal_cov = full_cov[terminal_index:terminal_index + state_dim, terminal_index:terminal_index + state_dim]
        terminal_cov = 0.5 * (terminal_cov + terminal_cov.T)
        self._rebase_cpp_factors(solution)
        self._cpp_gnss_factor_history.append({
            "time": float(self._cpp_factors[-1]["time"]),
            "num_gnss_factors": int(sum(1 for factor in self._cpp_factors if factor.get("has_gnss", True))),
            "num_zupt_factors": int(sum(1 for factor in self._cpp_factors if factor.get("has_zupt", False))),
            "window_size": int(node_num),
        })
        if return_solution:
            return True, terminal_dx, terminal_cov, solution
        return True, terminal_dx, terminal_cov

    def _repropagate_cpp_terminal_from_solution(self, start_index, solution):
        if start_index is None or len(self._cpp_factors) == 0:
            return None
        state_dim = self.STATE_DIM
        start_factor = self._cpp_factors[start_index]
        if start_factor.get("node_state", None) is None:
            return None
        node_dx = solution[start_index * state_dim:(start_index + 1) * state_dim, 0]
        state = self._apply_feedback_delta(start_factor["node_state"], node_dx)
        self._cpp_factors[start_index]["node_state"] = self._ensure_attitude(state)
        for i in range(start_index + 1, len(self._cpp_factors)):
            imu_segment = self._cpp_factors[i].get("imu_segment", [])
            state = self.propagate_nominal(state, imu_segment)
            self._cpp_factors[i]["node_state"] = self._ensure_attitude(state)
        return self._ensure_attitude(state)

    def _update_cpp_node_states_from_solution(self, start_index, solution):
        if start_index is None or len(self._cpp_factors) == 0:
            return None
        state_dim = self.STATE_DIM
        terminal_state = None
        for i in range(start_index, len(self._cpp_factors)):
            factor = self._cpp_factors[i]
            if factor.get("node_state", None) is None:
                continue
            node_dx = solution[i * state_dim:(i + 1) * state_dim, 0]
            state = self._apply_feedback_delta(factor["node_state"], node_dx)
            state = self._ensure_attitude(state)
            factor["node_state"] = state
            terminal_state = state
        return terminal_state

    def _apply_feedback_delta(self, nominal: NavState, delta_vec):
        state = NavState()
        d = np.asarray(delta_vec, dtype=float).reshape(-1)
        state.pos = nominal.pos - Earth.DRi(nominal.pos) @ d[0:3]
        state.vel = nominal.vel - d[3:6]
        delta_att = d[6:9]
        c_nom = RU.euler2matrix(nominal.euler)
        c_inc = Rotation.from_rotvec(delta_att).as_matrix()
        state.euler = RU.matrix2euler(c_inc @ c_nom)

        imuerror = ImuError()
        imuerror.gyrbias = nominal.imuerror.gyrbias + d[9:12]
        imuerror.accbias = nominal.imuerror.accbias + d[12:15]
        imuerror.gyrscale = nominal.imuerror.gyrscale + d[15:18]
        imuerror.accscale = nominal.imuerror.accscale + d[18:21]
        state.imuerror = imuerror
        return state

    def _rebase_cpp_factors(self, solution):
        state_dim = self.STATE_DIM
        node_num = len(self._cpp_factors)
        for i in range(node_num):
            node_dx = solution[i * state_dim:(i + 1) * state_dim, :]
            factor = self._cpp_factors[i]
            factor["prior_mean"] = factor["prior_mean"] - node_dx
            if factor.get("has_measurement", True):
                factor["residual"] = factor["residual"] - factor["jacobian"] @ node_dx
            if i > 0 and factor["has_transition"]:
                last_dx = solution[(i - 1) * state_dim:i * state_dim, :]
                factor["process_residual"] = factor["process_residual"] + node_dx - factor["transition"] @ last_dx

    def get_cpp_gnss_factor_history(self):
        return [
            {
                "time": float(item["time"]),
                "num_gnss_factors": int(item["num_gnss_factors"]),
                "num_zupt_factors": int(item.get("num_zupt_factors", 0)),
                "window_size": int(item["window_size"]),
            }
            for item in self._cpp_gnss_factor_history
        ]

    def get_cpp_factor_node_state(self, time_value):
        factor_index = self._find_cpp_factor_index(time_value)
        if factor_index is None:
            return None
        state = self._cpp_factors[factor_index].get("node_state", None)
        if state is None:
            return None
        return self._ensure_attitude(state)

    def get_cpp_terminal_time(self):
        if len(self._cpp_factors) == 0:
            return np.nan
        return float(self._cpp_factors[-1]["time"])

    def add_measurement(self, imu_segment, gnss: GNSS, navstate_guess: NavState, arrival_cov=None) -> np.ndarray:
        node = {
            "gnss": gnss,
            "imu": list(imu_segment),
            "guess": self._ensure_attitude(navstate_guess),
        }
        self.nodes_.append(node)

        if (self._arrival_info is None) and (arrival_cov is not None):
            self._initialize_arrival_prior_from_cov(navstate_guess, arrival_cov)

        if len(self.nodes_) > self.window_size_:
            self.nodes_.pop(0)
            self._apply_shifted_arrival_prior()

        x0 = np.zeros(self.STATE_DIM * len(self.nodes_))
        x_opt = x0.copy()

        # 鍏抽敭璇箟锛歯ode[k]["imu"] 瀵瑰簲浠庤妭鐐?k-1)鍒拌妭鐐筴鐨処MU娈点€?
        # 鍥犺€岀0涓妭鐐规病鏈夌敤浜庡墠椹变紶鎾殑IMU娈碉紱浼犳挱/鍔ㄥ姏瀛︾害鏉熼兘浣跨敤 node[i+1]["imu"] 琛ㄧず i->i+1銆?
        current_nominals = [self._ensure_attitude(node["guess"]) for node in self.nodes_]
        if len(current_nominals) > 1:
            current_nominals = [self._ensure_attitude(state) for state in current_nominals]

        self.nominals_ = [self._ensure_attitude(state) for state in current_nominals]
        self._prepare_window_compensated_imu_segments()
        self._prepare_window_linear_dyn_blocks()
        self._sync_arrival_mean_to_nominal()
        self._clear_explicit_eval_cache()
        chosen_res = self._run_solver_pass(x0)
        x_opt = chosen_res.x
        opt_states = self._states_from_solution(x_opt)

        self._solve_count += 1
        if len(opt_states) == len(self.nodes_):
            for i in range(len(self.nodes_)):
                self.nodes_[i]["guess"] = self._ensure_attitude(opt_states[i])
            self._last_window_opt_states = [
                (
                    float(self.nodes_[i]["gnss"].time),
                    self._ensure_attitude(opt_states[i]),
                )
                for i in range(len(opt_states))
            ]

        self._prepare_shifted_arrival_prior(x_opt, opt_states)
        self._last_terminal_cov = self._compute_terminal_covariance(x_opt)

        if len(self.nominals_) == 0:
            return np.zeros(self.STATE_DIM)

        last_delta = x_opt[-self.STATE_DIM:]
        end_opt_state = self._apply_delta(self.nominals_[-1], last_delta)
        self._last_end_opt_state = self._ensure_attitude(end_opt_state)
        return self._state_to_delta(navstate_guess, end_opt_state)

    def get_last_terminal_cov(self):
        if self._last_terminal_cov is None:
            return None
        return np.array(self._last_terminal_cov, dtype=float).copy()

    def get_last_end_opt_state(self):
        if self._last_end_opt_state is None:
            return None
        return self._ensure_attitude(self._last_end_opt_state)

    def get_last_window_opt_states(self):
        if self._last_window_opt_states is None:
            return None
        return [
            (float(t), self._ensure_attitude(state))
            for t, state in self._last_window_opt_states
        ]

    def get_last_window_output_lag_propagated(self, lag: int):
        if self._last_window_opt_states is None:
            return None
        node_count = len(self._last_window_opt_states)
        lag_use = int(lag)
        if lag_use < 0 or lag_use >= node_count:
            return None
        if len(self.nodes_) != node_count:
            return None

        idx = node_count - 1 - lag_use
        state = self._ensure_attitude(self._last_window_opt_states[idx][1])
        for j in range(idx + 1, node_count):
            imu_segment = self.nodes_[j].get("imu", None)
            if imu_segment is None:
                return None
            state = self.propagate_nominal(state, imu_segment)

        current_time = float(self._last_window_opt_states[-1][0])
        return current_time, self._ensure_attitude(state)

    def get_last_window_output_lag_propagated_with_z_imuerror(self, lag: int, accbias_z=None, accscale_z=None):
        if self._last_window_opt_states is None:
            return None
        node_count = len(self._last_window_opt_states)
        lag_use = int(lag)
        if lag_use < 0 or lag_use >= node_count:
            return None
        if len(self.nodes_) != node_count:
            return None

        idx = node_count - 1 - lag_use
        state = self._ensure_attitude(self._last_window_opt_states[idx][1])
        if accbias_z is not None:
            state.imuerror.accbias[2] = float(accbias_z)
        if accscale_z is not None:
            state.imuerror.accscale[2] = float(accscale_z)

        for j in range(idx + 1, node_count):
            imu_segment = self.nodes_[j].get("imu", None)
            if imu_segment is None:
                return None
            state = self.propagate_nominal(state, imu_segment)

        current_time = float(self._last_window_opt_states[-1][0])
        return current_time, self._ensure_attitude(state)

    def get_last_window_output_lag_propagation_steps(self, lag: int):
        if self._last_window_opt_states is None:
            return None
        node_count = len(self._last_window_opt_states)
        lag_use = int(lag)
        if lag_use < 0 or lag_use >= node_count:
            return None
        if len(self.nodes_) != node_count:
            return None

        idx = node_count - 1 - lag_use
        state = self._ensure_attitude(self._last_window_opt_states[idx][1])
        out = [(float(self._last_window_opt_states[idx][0]), self._ensure_attitude(state))]
        for j in range(idx + 1, node_count):
            imu_segment = self.nodes_[j].get("imu", None)
            if imu_segment is None:
                return None
            state = self.propagate_nominal(state, imu_segment)
            out.append((float(self._last_window_opt_states[j][0]), self._ensure_attitude(state)))
        return out

    def _build_solver_kwargs(self, method=None, max_nfev=None, use_jac_sparsity=None):
        explicit_jac = self._should_use_explicit_jacobian()
        default_method = "lm" if explicit_jac else "trf"
        lsq_method = str(method if method is not None else default_method).strip().lower()
        if use_jac_sparsity is None:
            use_jac_sparsity = True

        solver_kwargs = {
            "max_nfev": int(max_nfev if max_nfev is not None else self.options_.mhe.max_nfev),
            "method": lsq_method,
        }
        if explicit_jac:
            # Engineering-oriented stopping tolerances: avoid oversolving each
            # small dense window once the residual reduction is already within
            # the measurement/noise scale we care about.
            solver_kwargs["ftol"] = float(self.options_.mhe.solver_ftol)
            solver_kwargs["xtol"] = float(self.options_.mhe.solver_xtol)
            solver_kwargs["gtol"] = float(self.options_.mhe.solver_gtol)
        x_scale = self._build_solver_x_scale()
        if x_scale is not None:
            solver_kwargs["x_scale"] = x_scale
        if explicit_jac:
            solver_kwargs["jac"] = self._dense_jacobian
        if (not explicit_jac) and use_jac_sparsity and lsq_method != "lm":
            solver_kwargs["jac_sparsity"] = self._build_jac_sparsity()
        return solver_kwargs, lsq_method, bool((not explicit_jac) and use_jac_sparsity and lsq_method != "lm"), explicit_jac

    def _run_solver_pass(self, x0, method=None, max_nfev=None, use_jac_sparsity=None):
        solver_kwargs, lsq_method, sparse_used, explicit_jac = self._build_solver_kwargs(
            method=method,
            max_nfev=max_nfev,
            use_jac_sparsity=use_jac_sparsity,
        )
        self._clear_explicit_eval_cache()
        t0 = time.perf_counter() if self._profile_enabled else None
        res = least_squares(
            self._residuals,
            x0,
            **solver_kwargs,
        )
        if self._profile_enabled:
            self._profile["solver"] += time.perf_counter() - t0
            self._profile["solver_calls"] += 1
        if self._term_scale_profile_enabled:
            self._update_term_scale_profile(x0, suffix="_before")
            self._update_term_scale_profile(res.x)
        return res

    def get_term_scale_report_lines(self):
        if not self._term_scale_profile_enabled:
            return []
        prof = self._term_scale_profile
        windows = int(prof.get("windows", 0))
        if windows <= 0:
            return []

        def _avg(key):
            return float(prof.get(key, 0.0)) / float(windows)

        prior_cost_before = _avg("prior_cost_before_sum")
        prior_cost = _avg("prior_cost_sum")
        gnss_cost_before = _avg("gnss_cost_before_sum")
        gnss_cost = _avg("gnss_cost_sum")
        dyn_cost_before = _avg("dyn_cost_before_sum")
        dyn_cost = _avg("dyn_cost_sum")
        total_cost_before = _avg("total_cost_before_sum")
        total_cost = _avg("total_cost_sum")
        denom = max(prior_cost + gnss_cost + dyn_cost, 1e-12)
        prior_share = 100.0 * prior_cost / denom
        gnss_share = 100.0 * gnss_cost / denom
        dyn_share = 100.0 * dyn_cost / denom

        def _ratio(before, after):
            if abs(before) < 1e-12:
                return 0.0
            return 100.0 * (before - after) / before

        return [
            (
                f"[MHE_COST] windows={windows}, "
                f"avg_cost(prior,gnss,dyn,total)=("
                f"{prior_cost:.6f},{gnss_cost:.6f},{dyn_cost:.6f},{total_cost:.6f}), "
                f"share(prior,gnss,dyn)=({prior_share:.1f}%,{gnss_share:.1f}%,{dyn_share:.1f}%)"
            ),
            (
                f"[MHE_COST_BEFORE] avg_cost(prior,gnss,dyn,total)=("
                f"{prior_cost_before:.6f},{gnss_cost_before:.6f},{dyn_cost_before:.6f},{total_cost_before:.6f}), "
                f"avg_rms(prior,gnss,dyn,total)=("
                f"{_avg('prior_rms_before_sum'):.6f},{_avg('gnss_rms_before_sum'):.6f},"
                f"{_avg('dyn_rms_before_sum'):.6f},{_avg('total_rms_before_sum'):.6f})"
            ),
            (
                f"[MHE_COST_REDUCTION] drop(prior,gnss,dyn,total)=("
                f"{_ratio(prior_cost_before, prior_cost):.1f}%,"
                f"{_ratio(gnss_cost_before, gnss_cost):.1f}%,"
                f"{_ratio(dyn_cost_before, dyn_cost):.1f}%,"
                f"{_ratio(total_cost_before, total_cost):.1f}%)"
            ),
            (
                f"[MHE_COST] avg_rms(prior,gnss,dyn,total)=("
                f"{_avg('prior_rms_sum'):.6f},{_avg('gnss_rms_sum'):.6f},"
                f"{_avg('dyn_rms_sum'):.6f},{_avg('total_rms_sum'):.6f}), "
                f"avg_mean_abs(prior,gnss,dyn,total)=("
                f"{_avg('prior_mean_abs_sum'):.6f},{_avg('gnss_mean_abs_sum'):.6f},"
                f"{_avg('dyn_mean_abs_sum'):.6f},{_avg('total_mean_abs_sum'):.6f})"
            ),
        ]

    def _fd_step(self, value):
        return max(1e-7, 1e-6 * (1.0 + abs(float(value))))

    def _build_solver_x_scale(self):
        node_count = len(self.nodes_)
        if node_count <= 0:
            return None
        options = self.options_.mhe
        base_scale = np.concatenate([
            np.maximum(options.prior_pos_std, 1e-3),
            np.maximum(options.prior_vel_std, 1e-3),
            np.maximum(options.prior_att_std, np.deg2rad(0.05)),
            np.maximum(options.prior_bg_std, 1e-8),
            np.maximum(options.prior_ba_std, 1e-8),
            np.maximum(options.prior_scale_std, 1e-9),
            np.maximum(options.prior_scale_std, 1e-9),
        ])
        return np.tile(base_scale, node_count)

    def _should_use_explicit_jacobian(self):
        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        return dyn_mode == "linear"

    def _clear_explicit_eval_cache(self):
        self._explicit_eval_cache = None

    def _get_explicit_eval(self, x):
        x_use = np.array(x, dtype=float).reshape(-1)
        cache = self._explicit_eval_cache
        if cache is not None and cache["x"].shape == x_use.shape and np.array_equal(cache["x"], x_use):
            return cache["residual"], cache["jacobian"]
        residual, jacobian = self._compute_dense_residual_and_jacobian(x_use)
        self._explicit_eval_cache = {
            "x": x_use.copy(),
            "residual": residual,
            "jacobian": jacobian,
        }
        return residual, jacobian

    def _finite_diff_local_jacobian(self, residual_fn, x_local, base_residual=None):
        x_use = np.array(x_local, dtype=float).reshape(-1)
        if base_residual is None:
            base = np.array(residual_fn(x_use), dtype=float).reshape(-1)
        else:
            base = np.array(base_residual, dtype=float).reshape(-1)
        rows = int(base.size)
        cols = int(x_use.size)
        jac = np.zeros((rows, cols))
        if rows == 0 or cols == 0:
            return jac

        for j in range(cols):
            eps = self._fd_step(x_use[j])
            xp = x_use.copy()
            xp[j] += eps
            rp = np.array(residual_fn(xp), dtype=float).reshape(-1)
            jac[:, j] = (rp - base) / eps
        return jac

    def _term_sqrt_scales(self):
        # C++-consistent mode: term weights come from covariance matrices
        # (arrival/covariance prior, GNSS R, process Qacc), not manual scales.
        return 1.0, 1.0, 1.0

    def _build_continuous_noise_cov(self):
        imunoise = self.options_.imunoise
        q = np.zeros((self.NOISE_DIM, self.NOISE_DIM))
        q[self.ARW_ID:self.ARW_ID + 3, self.ARW_ID:self.ARW_ID + 3] = np.diag(np.square(imunoise.gyr_arw))
        q[self.VRW_ID:self.VRW_ID + 3, self.VRW_ID:self.VRW_ID + 3] = np.diag(np.square(imunoise.acc_vrw))
        corr_time = max(float(imunoise.corr_time), 1e-12)
        q[self.BGSTD_ID:self.BGSTD_ID + 3, self.BGSTD_ID:self.BGSTD_ID + 3] = (
            2.0 / corr_time * np.diag(np.square(imunoise.gyrbias_std))
        )
        q[self.BASTD_ID:self.BASTD_ID + 3, self.BASTD_ID:self.BASTD_ID + 3] = (
            2.0 / corr_time * np.diag(np.square(imunoise.accbias_std))
        )
        q[self.SGSTD_ID:self.SGSTD_ID + 3, self.SGSTD_ID:self.SGSTD_ID + 3] = (
            2.0 / corr_time * np.diag(np.square(imunoise.gyrscale_std))
        )
        q[self.SASTD_ID:self.SASTD_ID + 3, self.SASTD_ID:self.SASTD_ID + 3] = (
            2.0 / corr_time * np.diag(np.square(imunoise.accscale_std))
        )
        return q

    def _sqrt_info_from_cov(self, cov, min_eig=1e-18):
        cov_use = np.array(cov, dtype=float)
        if cov_use.shape != (self.STATE_DIM, self.STATE_DIM):
            cov_use = cov_use[:self.STATE_DIM, :self.STATE_DIM]
        cov_use = self._project_spd(cov_use, min_eig=min_eig)
        info = np.linalg.inv(cov_use)
        info = self._project_spd(info, min_eig=1e-18)
        chol = np.linalg.cholesky(info)
        return chol.T

    def _prior_residual_local(self, delta0):
        options = self.options_.mhe
        delta_use = np.array(delta0, dtype=float).reshape(-1)
        if (self._arrival_ref_state is not None) and (self._arrival_sqrt_info is not None):
            state0 = self._apply_delta(self.nominals_[0], delta_use)
            prior_err = self._state_to_delta(self._arrival_ref_state, state0)
            return self._arrival_sqrt_info @ prior_err - self._arrival_rhs

        prior_std = np.concatenate([
            options.prior_pos_std,
            options.prior_vel_std,
            options.prior_att_std,
            options.prior_bg_std,
            options.prior_ba_std,
            options.prior_scale_std,
            options.prior_scale_std,
        ])
        prior_std = np.maximum(prior_std, 1e-12)
        return delta_use / prior_std

    def _gnss_residual_local(self, node_index, delta_i):
        delta_use = np.array(delta_i, dtype=float).reshape(-1)
        state = self._apply_delta(self.nominals_[node_index], delta_use)
        gnss = self.nodes_[node_index]["gnss"]
        imu_segment = self.nodes_[node_index].get("imu", None)
        res, _ = self._gnss_residual_with_stats(state, gnss, imu_segment)
        return res

    def _gnss_residual_and_jacobian_local(self, node_index, delta_i, state=None, base_residual=None):
        t0 = time.perf_counter() if self._profile_enabled else None
        delta_use = np.array(delta_i, dtype=float).reshape(-1)
        state_use = state if state is not None else self._apply_delta(self.nominals_[node_index], delta_use)
        gnss = self.nodes_[node_index]["gnss"]
        imu_segment = self.nodes_[node_index].get("imu", None)
        if base_residual is None:
            residual, _ = self._gnss_residual_with_stats(state_use, gnss, imu_segment)
        else:
            residual = np.array(base_residual, dtype=float).reshape(-1)
        jac_fast = self._gnss_position_only_jacobian_from_state(state_use, gnss)
        if jac_fast is not None:
            if self._profile_enabled:
                self._profile["gnss_block"] += time.perf_counter() - t0
                self._profile["gnss_block_calls"] += 1
            return residual, jac_fast
        jac = self._finite_diff_local_jacobian(
            lambda delta_local, idx=node_index: self._gnss_residual_local(idx, delta_local),
            delta_use,
            base_residual=residual,
        )
        if self._profile_enabled:
            self._profile["gnss_block"] += time.perf_counter() - t0
            self._profile["gnss_block_calls"] += 1
        return residual, jac

    def _gnss_jacobian_local(self, node_index, delta_i, base_residual=None):
        delta_use = np.array(delta_i, dtype=float).reshape(-1)
        jac_fast = self._gnss_position_only_jacobian_local(node_index, delta_use)
        if jac_fast is not None:
            return jac_fast
        return self._finite_diff_local_jacobian(
            lambda delta_local, idx=node_index: self._gnss_residual_local(idx, delta_local),
            delta_use,
            base_residual=base_residual,
        )

    def _gnss_position_only_jacobian_local(self, node_index, delta_i):
        delta_use = np.array(delta_i, dtype=float).reshape(-1)
        state = self._apply_delta(self.nominals_[node_index], delta_use)
        gnss = self.nodes_[node_index]["gnss"]
        return self._gnss_position_only_jacobian_from_state(state, gnss)

    def _gnss_position_only_jacobian_from_state(self, state, gnss):
        pos_std_eff = np.maximum(np.asarray(gnss.std, dtype=float), 1e-12)
        inv_std = 1.0 / np.maximum(pos_std_eff, 1e-12)

        jac = np.zeros((3, self.STATE_DIM))
        jac[:, self.P_ID:self.P_ID + 3] = np.diag(inv_std)

        lever_b = self.options_.antlever
        if np.linalg.norm(lever_b) > 0.0:
            lever_nav = state_attitude_matrix(state) @ lever_b
            jac[:, self.PHI_ID:self.PHI_ID + 3] = -np.diag(inv_std) @ RU.skewSymmetric(lever_nav)


        return jac

    def _dyn_residual_local(self, node_index, delta_i, delta_ip1):
        delta_i_use = np.array(delta_i, dtype=float).reshape(-1)
        delta_ip1_use = np.array(delta_ip1, dtype=float).reshape(-1)
        imu_segment = self.nodes_[node_index + 1]["imu"]
        _, sqrt_info = self._get_dyn_sqrt_info_cached(node_index, self.nominals_[node_index], imu_segment)
        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        if dyn_mode == "linear":
            local_delta = np.concatenate([delta_i_use, delta_ip1_use])
            f0, jac_local = self._get_linearized_dyn_block(node_index, imu_segment)
            dyn_res = f0 + jac_local @ local_delta
            return dyn_res

        state_i = self._apply_delta(self.nominals_[node_index], delta_i_use)
        state_ip1 = self._apply_delta(self.nominals_[node_index + 1], delta_ip1_use)
        pred_ip1 = self.propagate_nominal(state_i, imu_segment)
        dyn_err = self._state_to_delta(pred_ip1, state_ip1)
        return sqrt_info @ dyn_err

    def _dense_jacobian(self, x):
        _, jac = self._get_explicit_eval(x)
        return jac

    def _compute_dense_residual_and_jacobian(self, x):
        t0 = time.perf_counter() if self._profile_enabled else None
        node_count = len(self.nodes_)
        total_dim = self.STATE_DIM * node_count
        x_use = np.array(x, dtype=float).reshape(-1)
        deltas = [
            x_use[i * self.STATE_DIM:(i + 1) * self.STATE_DIM]
            for i in range(node_count)
        ]
        states = [
            self._apply_delta(self.nominals_[i], deltas[i])
            for i in range(node_count)
        ]
        prior_scale_sqrt, gnss_scale_sqrt, dyn_scale_sqrt = self._term_sqrt_scales()

        prior_res_unscaled = self._prior_residual_local(deltas[0]) if node_count > 0 else np.zeros(0)
        prior_res = prior_res_unscaled.copy()
        if prior_res.size > 0 and prior_scale_sqrt != 1.0:
            prior_res = prior_res * prior_scale_sqrt
        gnss_blocks = []
        dyn_blocks = []
        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        for i in range(node_count):
            gnss_res, gnss_jac = self._gnss_residual_and_jacobian_local(i, deltas[i], state=states[i])
            if gnss_scale_sqrt != 1.0:
                gnss_res = gnss_res * gnss_scale_sqrt
                gnss_jac = gnss_jac * gnss_scale_sqrt
            gnss_blocks.append((gnss_res, gnss_jac))
        for i in range(max(node_count - 1, 0)):
            if dyn_mode == "linear":
                imu_segment = self.nodes_[i + 1]["imu"]
                f0, jac_local = self._get_linearized_dyn_block(i, imu_segment)
                local_delta = np.concatenate([deltas[i], deltas[i + 1]])
                dyn_res = f0 + jac_local @ local_delta
                if dyn_scale_sqrt != 1.0:
                    dyn_res = dyn_res * dyn_scale_sqrt
                    jac_local = jac_local * dyn_scale_sqrt
                dyn_blocks.append((dyn_res, jac_local))
            else:
                dyn_res = self._dyn_residual_local(i, deltas[i], deltas[i + 1])
                if dyn_scale_sqrt != 1.0:
                    dyn_res = dyn_res * dyn_scale_sqrt
                dyn_blocks.append((dyn_res, None))

        total_rows = int(prior_res.size)
        total_rows += int(np.sum([block[0].size for block in gnss_blocks]))
        total_rows += int(np.sum([block[0].size for block in dyn_blocks]))
        residual = np.zeros(total_rows)
        jac = np.zeros((total_rows, total_dim))

        row = 0
        if prior_res.size > 0:
            residual[row:row + prior_res.size] = prior_res
            if (self._arrival_ref_state is not None) and (self._arrival_sqrt_info is not None):
                jac_prior = self._finite_diff_local_jacobian(self._prior_residual_local, deltas[0], base_residual=prior_res_unscaled)
            else:
                options = self.options_.mhe
                prior_std = np.concatenate([
                    options.prior_pos_std,
                    options.prior_vel_std,
                    options.prior_att_std,
                    options.prior_bg_std,
                    options.prior_ba_std,
                    options.prior_scale_std,
                    options.prior_scale_std,
                ])
                prior_std = np.maximum(prior_std, 1e-12)
                jac_prior = np.diag(1.0 / prior_std)
            if prior_scale_sqrt != 1.0:
                jac_prior = jac_prior * prior_scale_sqrt
            jac[row:row + prior_res.size, 0:self.STATE_DIM] = jac_prior
            row += prior_res.size

        for i in range(node_count):
            block, jac_block = gnss_blocks[i]
            block_size = int(block.size)
            if block_size <= 0:
                continue
            residual[row:row + block_size] = block
            col0 = i * self.STATE_DIM
            jac[row:row + block_size, col0:col0 + self.STATE_DIM] = jac_block
            row += block_size

        for i in range(max(node_count - 1, 0)):
            block, jac_local = dyn_blocks[i]
            block_size = int(block.size)
            if block_size <= 0:
                continue
            residual[row:row + block_size] = block
            col_i = i * self.STATE_DIM
            col_ip1 = (i + 1) * self.STATE_DIM
            if dyn_mode == "linear":
                jac[row:row + block_size, col_i:col_i + self.STATE_DIM] = jac_local[:, :self.STATE_DIM]
                jac[row:row + block_size, col_ip1:col_ip1 + self.STATE_DIM] = jac_local[:, self.STATE_DIM:]
            else:
                local_x = np.concatenate([deltas[i], deltas[i + 1]])
                jac_local = self._finite_diff_local_jacobian(
                    lambda local_delta, idx=i: self._dyn_residual_local(
                        idx,
                        local_delta[:self.STATE_DIM],
                        local_delta[self.STATE_DIM:],
                    ),
                    local_x,
                    base_residual=self._dyn_residual_local(i, deltas[i], deltas[i + 1]),
                )
                if dyn_scale_sqrt != 1.0:
                    jac_local = jac_local * dyn_scale_sqrt
                jac[row:row + block_size, col_i:col_i + self.STATE_DIM] = jac_local[:, :self.STATE_DIM]
                jac[row:row + block_size, col_ip1:col_ip1 + self.STATE_DIM] = jac_local[:, self.STATE_DIM:]
            row += block_size

        if self._profile_enabled:
            self._profile["dense_eval"] += time.perf_counter() - t0
            self._profile["dense_eval_calls"] += 1
        return residual, jac

    def _compute_residuals_components(self, x):
        options = self.options_.mhe
        node_count = len(self.nodes_)
        deltas = [x[i * self.STATE_DIM: (i + 1) * self.STATE_DIM] for i in range(node_count)]
        states = [self._apply_delta(self.nominals_[i], deltas[i]) for i in range(node_count)]
        prior_scale_sqrt, gnss_scale_sqrt, dyn_scale_sqrt = self._term_sqrt_scales()

        residuals = []
        gnss_list = []
        dyn_list = []

        prior_std = np.concatenate([
            options.prior_pos_std,
            options.prior_vel_std,
            options.prior_att_std,
            options.prior_bg_std,
            options.prior_ba_std,
            options.prior_scale_std,
            options.prior_scale_std,
        ])
        if (self._arrival_ref_state is not None) and (self._arrival_sqrt_info is not None):
            prior_err = self._state_to_delta(self._arrival_ref_state, states[0])
            prior = self._arrival_sqrt_info @ prior_err - self._arrival_rhs
        else:
            prior = deltas[0] / prior_std
        if prior_scale_sqrt != 1.0:
            prior = prior * prior_scale_sqrt
        residuals.append(prior)

        for i, node in enumerate(self.nodes_):
            gnss_res, _ = self._gnss_residual_with_stats(states[i], node["gnss"], node.get("imu", None))
            if gnss_scale_sqrt != 1.0:
                gnss_res = gnss_res * gnss_scale_sqrt
            residuals.append(gnss_res)
            gnss_list.append(gnss_res)

        dyn_mode = str(getattr(options, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        for i in range(node_count - 1):
            # node[i+1]["imu"] 璇箟锛歩 -> i+1 鐨処MU娈?
            imu_segment = self.nodes_[i + 1]["imu"]
            phi, sqrt_info = self._get_dyn_sqrt_info_cached(i, self.nominals_[i], imu_segment)

            if dyn_mode == "linear":
                dyn_err = deltas[i + 1] - phi @ deltas[i]
                dyn_res = sqrt_info @ dyn_err
            else:
                # 闈炵嚎鎬?defect 褰㈠紡: x_{i+1} 鈯?f(x_i, u_{i->i+1})
                pred_ip1 = self.propagate_nominal(states[i], imu_segment)
                dyn_err = self._state_to_delta(pred_ip1, states[i + 1])
                dyn_res = sqrt_info @ dyn_err
            if dyn_scale_sqrt != 1.0:
                dyn_res = dyn_res * dyn_scale_sqrt

            residuals.append(dyn_res)
            dyn_list.append(dyn_res)

        residuals = np.concatenate(residuals) if len(residuals) > 0 else np.array([])
        gnss_all = np.concatenate(gnss_list) if len(gnss_list) > 0 else np.array([])
        dyn_all = np.concatenate(dyn_list) if len(dyn_list) > 0 else np.array([])

        return residuals, prior, gnss_all, dyn_all

    def _update_d_profile(self, x, states):
        node_count = len(self.nodes_)
        if node_count == 0:
            return

        deltas = [x[i * self.STATE_DIM: (i + 1) * self.STATE_DIM] for i in range(node_count)]
        prof = self._d_profile

        if (self._arrival_ref_state is not None) and (self._arrival_sqrt_info is not None):
            prior_err = self._state_to_delta(self._arrival_ref_state, states[0])
            prior_vd = float(prior_err[self.V_ID + 2])
            prior_baz = float(prior_err[self.BA_ID + 2])
        else:
            prior_vd = float(deltas[0][self.V_ID + 2] / max(float(self.options_.mhe.prior_vel_std[2]), 1e-12))
            prior_baz = float(deltas[0][self.BA_ID + 2] / max(float(self.options_.mhe.prior_ba_std[2]), 1e-12))

        gnss_d_vals = []
        dyn_vd_vals = []
        dyn_baz_vals = []
        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()

        for i, node in enumerate(self.nodes_):
            gnss_res, _ = self._gnss_residual_with_stats(states[i], node["gnss"], node.get("imu", None))
            if gnss_res.size >= 3:
                gnss_d_vals.append(float(gnss_res[2]))

        for i in range(node_count - 1):
            imu_segment = self.nodes_[i + 1]["imu"]
            std_vec = self._build_dyn_std_vec(imu_segment)
            if dyn_mode == "linear":
                phi = self._get_phi_cached(i, self.nominals_[i], imu_segment)
                dyn_err = deltas[i + 1] - phi @ deltas[i]
            else:
                pred_ip1 = self.propagate_nominal(states[i], imu_segment)
                dyn_err = self._state_to_delta(pred_ip1, states[i + 1])
            dyn_res = dyn_err / std_vec
            dyn_vd_vals.append(float(dyn_res[self.V_ID + 2]))
            dyn_baz_vals.append(float(dyn_res[self.BA_ID + 2]))

        prof["windows"] += 1
        if gnss_d_vals:
            vals = np.abs(np.asarray(gnss_d_vals, dtype=float))
            prof["gnss_d_abs_sum"] += float(np.mean(vals))
            prof["gnss_d_abs_max"] = max(prof["gnss_d_abs_max"], float(np.max(vals)))
        if dyn_vd_vals:
            vals = np.abs(np.asarray(dyn_vd_vals, dtype=float))
            prof["dyn_vd_abs_sum"] += float(np.mean(vals))
            prof["dyn_vd_abs_max"] = max(prof["dyn_vd_abs_max"], float(np.max(vals)))
        if dyn_baz_vals:
            vals = np.abs(np.asarray(dyn_baz_vals, dtype=float))
            prof["dyn_baz_abs_sum"] += float(np.mean(vals))
            prof["dyn_baz_abs_max"] = max(prof["dyn_baz_abs_max"], float(np.max(vals)))

        prof["prior_vd_abs_sum"] += abs(prior_vd)
        prof["prior_vd_abs_max"] = max(prof["prior_vd_abs_max"], abs(prior_vd))
        prof["prior_baz_abs_sum"] += abs(prior_baz)
        prof["prior_baz_abs_max"] = max(prof["prior_baz_abs_max"], abs(prior_baz))

        final_state = states[-1]
        final_vd = float(final_state.vel[2])
        final_baz = float(final_state.imuerror.accbias[2] * 1e5)
        prof["final_vd_sum"] += final_vd
        prof["final_vd_abs_sum"] += abs(final_vd)
        prof["final_baz_sum"] += final_baz
        prof["final_baz_abs_sum"] += abs(final_baz)

    def _update_vp_profile(self, x, states):
        node_count = len(self.nodes_)
        if node_count == 0:
            return

        residual, jac = self._compute_dense_residual_and_jacobian(x)
        if residual.size == 0 or jac.size == 0:
            return

        total_dim = self.STATE_DIM * node_count
        vd_idx = total_dim - self.STATE_DIM + self.V_ID + 2
        pitch_idx = total_dim - self.STATE_DIM + self.PHI_ID + 1

        row = 0
        prior_len = self.STATE_DIM
        prior_rows = slice(row, row + prior_len)
        row += prior_len

        gnss_ranges = []
        for i, node in enumerate(self.nodes_):
            gnss_res, _ = self._gnss_residual_with_stats(states[i], node["gnss"], node.get("imu", None))
            glen = int(gnss_res.size)
            gnss_ranges.append(slice(row, row + glen))
            row += glen

        dyn_ranges = []
        for _ in range(max(node_count - 1, 0)):
            dyn_ranges.append(slice(row, row + self.STATE_DIM))
            row += self.STATE_DIM

        def _group_stats(rows):
            if rows.stop <= rows.start:
                return 0.0, 0.0, 0.0, 0.0
            r = residual[rows]
            j = jac[rows, :]
            g = j.T @ r
            h_vd = float(np.dot(j[:, vd_idx], j[:, vd_idx]))
            h_pitch = float(np.dot(j[:, pitch_idx], j[:, pitch_idx]))
            return abs(float(g[vd_idx])), h_vd, abs(float(g[pitch_idx])), h_pitch

        pg_vd, ph_vd, pg_pitch, ph_pitch = _group_stats(prior_rows)
        gg_vd = gh_vd = gg_pitch = gh_pitch = 0.0
        for rows in gnss_ranges:
            g_vd, h_vd, g_pitch, h_pitch = _group_stats(rows)
            gg_vd += g_vd
            gh_vd += h_vd
            gg_pitch += g_pitch
            gh_pitch += h_pitch

        dg_vd = dh_vd = dg_pitch = dh_pitch = 0.0
        for rows in dyn_ranges:
            g_vd, h_vd, g_pitch, h_pitch = _group_stats(rows)
            dg_vd += g_vd
            dh_vd += h_vd
            dg_pitch += g_pitch
            dh_pitch += h_pitch

        g_total = jac.T @ residual
        total_g_vd = float(g_total[vd_idx])
        total_g_pitch = float(g_total[pitch_idx])
        total_h_vd = float(np.dot(jac[:, vd_idx], jac[:, vd_idx]))
        total_h_pitch = float(np.dot(jac[:, pitch_idx], jac[:, pitch_idx]))

        deltas = [x[i * self.STATE_DIM: (i + 1) * self.STATE_DIM] for i in range(node_count)]
        final_delta = deltas[-1]
        final_delta_vd = float(final_delta[self.V_ID + 2])
        final_delta_pitch_deg = float(np.degrees(final_delta[self.PHI_ID + 1]))

        prof = self._vp_profile
        prof["windows"] += 1
        prof["prior_g_vd_abs_sum"] += pg_vd
        prof["gnss_g_vd_abs_sum"] += gg_vd
        prof["dyn_g_vd_abs_sum"] += dg_vd
        prof["total_g_vd_sum"] += total_g_vd
        prof["total_g_vd_abs_sum"] += abs(total_g_vd)
        prof["prior_h_vd_sum"] += ph_vd
        prof["gnss_h_vd_sum"] += gh_vd
        prof["dyn_h_vd_sum"] += dh_vd
        prof["total_h_vd_sum"] += total_h_vd
        prof["prior_g_pitch_abs_sum"] += pg_pitch
        prof["gnss_g_pitch_abs_sum"] += gg_pitch
        prof["dyn_g_pitch_abs_sum"] += dg_pitch
        prof["total_g_pitch_sum"] += total_g_pitch
        prof["total_g_pitch_abs_sum"] += abs(total_g_pitch)
        prof["prior_h_pitch_sum"] += ph_pitch
        prof["gnss_h_pitch_sum"] += gh_pitch
        prof["dyn_h_pitch_sum"] += dh_pitch
        prof["total_h_pitch_sum"] += total_h_pitch
        prof["final_delta_vd_sum"] += final_delta_vd
        prof["final_delta_vd_abs_sum"] += abs(final_delta_vd)
        prof["final_delta_pitch_deg_sum"] += final_delta_pitch_deg
        prof["final_delta_pitch_deg_abs_sum"] += abs(final_delta_pitch_deg)

    def _update_term_scale_profile(self, x, suffix=""):
        residuals, prior, gnss_all, dyn_all = self._compute_residuals_components(x)

        def _stats(vec):
            if vec is None or vec.size == 0:
                return 0.0, 0.0, 0.0
            arr = np.asarray(vec, dtype=float)
            return (
                float(np.sqrt(np.mean(arr * arr))),
                float(np.mean(np.abs(arr))),
                float(np.dot(arr, arr)),
            )

        prior_rms, prior_mean_abs, prior_cost = _stats(prior)
        gnss_rms, gnss_mean_abs, gnss_cost = _stats(gnss_all)
        dyn_rms, dyn_mean_abs, dyn_cost = _stats(dyn_all)
        total_rms, total_mean_abs, total_cost = _stats(residuals)

        prof = self._term_scale_profile
        if suffix == "":
            prof["windows"] += 1
        prof[f"prior_rms{suffix}_sum"] += prior_rms
        prof[f"prior_mean_abs{suffix}_sum"] += prior_mean_abs
        prof[f"prior_cost{suffix}_sum"] += prior_cost
        prof[f"gnss_rms{suffix}_sum"] += gnss_rms
        prof[f"gnss_mean_abs{suffix}_sum"] += gnss_mean_abs
        prof[f"gnss_cost{suffix}_sum"] += gnss_cost
        prof[f"dyn_rms{suffix}_sum"] += dyn_rms
        prof[f"dyn_mean_abs{suffix}_sum"] += dyn_mean_abs
        prof[f"dyn_cost{suffix}_sum"] += dyn_cost
        prof[f"total_rms{suffix}_sum"] += total_rms
        prof[f"total_mean_abs{suffix}_sum"] += total_mean_abs
        prof[f"total_cost{suffix}_sum"] += total_cost

    def _update_accscalez_profile(self, x, states):
        node_count = len(self.nodes_)
        if node_count == 0 or len(states) != node_count:
            return

        residual, jac = self._compute_dense_residual_and_jacobian(x)
        if residual.size == 0 or jac.size == 0:
            return

        total_dim = self.STATE_DIM * node_count
        saz_idx = total_dim - self.STATE_DIM + self.SA_ID + 2

        row = 0
        prior_rows = slice(row, row + self.STATE_DIM)
        row += self.STATE_DIM

        gnss_ranges = []
        for i, node in enumerate(self.nodes_):
            gnss_res, _ = self._gnss_residual_with_stats(states[i], node["gnss"], node.get("imu", None))
            glen = int(gnss_res.size)
            gnss_ranges.append(slice(row, row + glen))
            row += glen

        dyn_ranges = []
        for _ in range(max(node_count - 1, 0)):
            dyn_ranges.append(slice(row, row + self.STATE_DIM))
            row += self.STATE_DIM

        def _group_stats(rows):
            if rows.stop <= rows.start:
                return 0.0, 0.0
            r = residual[rows]
            j = jac[rows, :]
            g = j.T @ r
            h = float(np.dot(j[:, saz_idx], j[:, saz_idx]))
            return abs(float(g[saz_idx])), h

        pg, ph = _group_stats(prior_rows)
        gg = gh = 0.0
        for rows in gnss_ranges:
            g, h = _group_stats(rows)
            gg += g
            gh += h

        dg = dh = 0.0
        for rows in dyn_ranges:
            g, h = _group_stats(rows)
            dg += g
            dh += h

        g_total = jac.T @ residual
        total_g = float(g_total[saz_idx])
        total_h = float(np.dot(jac[:, saz_idx], jac[:, saz_idx]))

        final_delta = x[-self.STATE_DIM:]
        final_delta_saz_ppm = float(final_delta[self.SA_ID + 2] * 1e6)
        pre_saz_ppm = float(self.nominals_[-1].imuerror.accscale[2] * 1e6)
        post_saz_ppm = float(states[-1].imuerror.accscale[2] * 1e6)

        prof = self._accscalez_profile
        prof["windows"] += 1
        prof["pre_saz_ppm_sum"] += pre_saz_ppm
        prof["post_saz_ppm_sum"] += post_saz_ppm
        prof["delta_saz_ppm_sum"] += final_delta_saz_ppm
        prof["delta_saz_ppm_abs_sum"] += abs(final_delta_saz_ppm)
        prof["prior_g_abs_sum"] += pg
        prof["gnss_g_abs_sum"] += gg
        prof["dyn_g_abs_sum"] += dg
        prof["total_g_sum"] += total_g
        prof["total_g_abs_sum"] += abs(total_g)
        prof["prior_h_sum"] += ph
        prof["gnss_h_sum"] += gh
        prof["dyn_h_sum"] += dh
        prof["total_h_sum"] += total_h

    def _update_accscalez_fd_audit(self, x, states):
        node_count = len(self.nodes_)
        if node_count < 2 or len(states) != node_count:
            return

        edge_idx = node_count - 2
        imu_segment = self.nodes_[edge_idx + 1].get("imu", None)
        if imu_segment is None or len(imu_segment) < 2:
            return

        state_i = self._ensure_attitude(states[edge_idx])
        state_ip1 = self._ensure_attitude(states[edge_idx + 1])
        eps = float(self._accscalez_fd_audit["eps_ppm"]) * 1e-6

        def _perturb(base_state, delta_saz):
            st = self._ensure_attitude(base_state)
            st.imuerror.accscale[2] += float(delta_saz)
            return st

        std_vec = self._build_dyn_std_vec(imu_segment)
        pred_plus = self.propagate_nominal(_perturb(state_i, +eps), imu_segment)
        pred_minus = self.propagate_nominal(_perturb(state_i, -eps), imu_segment)
        fd_dv = float((pred_plus.vel[2] - pred_minus.vel[2]) / (2.0 * eps))

        dyn_plus = self._state_to_delta(pred_plus, state_ip1) / std_vec
        dyn_minus = self._state_to_delta(pred_minus, state_ip1) / std_vec
        fd_dyn_vd = float((dyn_plus[self.V_ID + 2] - dyn_minus[self.V_ID + 2]) / (2.0 * eps))
        std_vd = float(std_vec[self.V_ID + 2])
        _, _, dyn_scale_sqrt = self._term_sqrt_scales()

        phi = self._phi_over_segment(state_i, imu_segment)
        phi_dv = float(phi[self.V_ID + 2, self.SA_ID + 2])
        # The unscaled defect residual uses (x_{k+1} - f(x_k,u))/std, so its
        # sensitivity to sa_z should be -phi_dv/std_vd before any global term scaling.
        phi_dyn_vd_unscaled = float(-phi_dv / std_vd)
        fd_dyn_vd_unscaled = fd_dyn_vd
        phi_dyn_vd_scaled = float(phi_dyn_vd_unscaled * dyn_scale_sqrt)
        fd_dyn_vd_scaled = float(fd_dyn_vd_unscaled * dyn_scale_sqrt)

        residual, jac = self._compute_dense_residual_and_jacobian(x)
        row = self.STATE_DIM
        for i, node in enumerate(self.nodes_):
            gnss_res, _ = self._gnss_residual_with_stats(states[i], node["gnss"], node.get("imu", None))
            row += int(gnss_res.size)
        dyn_row_start = row + edge_idx * self.STATE_DIM
        dyn_vd_row = dyn_row_start + self.V_ID + 2
        saz_col = edge_idx * self.STATE_DIM + self.SA_ID + 2
        jac_dyn_vd = float(jac[dyn_vd_row, saz_col])

        def _sign_match(a, b):
            if abs(a) < 1e-18 or abs(b) < 1e-18:
                return False
            return (a > 0 and b > 0) or (a < 0 and b < 0)

        def _relerr(a, b):
            denom = max(abs(a), abs(b), 1e-12)
            return abs(a - b) / denom

        prof = self._accscalez_fd_audit
        prof["windows"] += 1
        prof["phi_dv_sum"] += phi_dv
        prof["fd_dv_sum"] += fd_dv
        prof["phi_dv_abs_sum"] += abs(phi_dv)
        prof["fd_dv_abs_sum"] += abs(fd_dv)
        prof["phi_fd_dv_relerr_sum"] += _relerr(phi_dv, fd_dv)
        if _sign_match(phi_dv, fd_dv):
            prof["phi_fd_dv_sign_match"] += 1

        prof["std_vd_sum"] += std_vd
        prof["dyn_scale_sqrt_sum"] += float(dyn_scale_sqrt)

        prof["phi_dyn_unscaled_sum"] += phi_dyn_vd_unscaled
        prof["fd_dyn_unscaled_sum"] += fd_dyn_vd_unscaled
        prof["phi_fd_dyn_unscaled_relerr_sum"] += _relerr(phi_dyn_vd_unscaled, fd_dyn_vd_unscaled)
        if _sign_match(phi_dyn_vd_unscaled, fd_dyn_vd_unscaled):
            prof["phi_fd_dyn_unscaled_sign_match"] += 1

        prof["phi_dyn_scaled_sum"] += phi_dyn_vd_scaled
        prof["fd_dyn_scaled_sum"] += fd_dyn_vd_scaled
        prof["phi_fd_dyn_scaled_relerr_sum"] += _relerr(phi_dyn_vd_scaled, fd_dyn_vd_scaled)
        if _sign_match(phi_dyn_vd_scaled, fd_dyn_vd_scaled):
            prof["phi_fd_dyn_scaled_sign_match"] += 1

        prof["jac_dyn_vd_sum"] += jac_dyn_vd
        prof["fd_dyn_vd_sum"] += fd_dyn_vd
        prof["jac_dyn_vd_abs_sum"] += abs(jac_dyn_vd)
        prof["fd_dyn_vd_abs_sum"] += abs(fd_dyn_vd)
        prof["jac_fd_dyn_vd_relerr_sum"] += _relerr(jac_dyn_vd, fd_dyn_vd)
        if _sign_match(jac_dyn_vd, fd_dyn_vd):
            prof["jac_fd_dyn_vd_sign_match"] += 1
        prof["jac_fd_dyn_scaled_relerr_sum"] += _relerr(jac_dyn_vd, fd_dyn_vd_scaled)
        if _sign_match(jac_dyn_vd, fd_dyn_vd_scaled):
            prof["jac_fd_dyn_scaled_sign_match"] += 1

    def _build_jac_sparsity(self):
        node_count = len(self.nodes_)
        if node_count == 0:
            return None

        gnss_lens = []
        for i, node in enumerate(self.nodes_):
            gnss_lens.append(int(self._gnss_residual(self.nominals_[i], node["gnss"]).size))

        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        key = (
            node_count,
            tuple(gnss_lens),
            dyn_mode,
        )
        if self._jac_sparsity_key == key and self._jac_sparsity is not None:
            return self._jac_sparsity

        prior_len = self.STATE_DIM
        dyn_len = self.STATE_DIM
        total_rows = prior_len + int(np.sum(gnss_lens)) + dyn_len * max(node_count - 1, 0)
        total_cols = self.STATE_DIM * node_count
        sp = lil_matrix((total_rows, total_cols), dtype=np.int8)

        row = 0
        sp[row:row + self.STATE_DIM, 0:self.STATE_DIM] = 1
        row += self.STATE_DIM

        for i, glen in enumerate(gnss_lens):
            col0 = i * self.STATE_DIM
            sp[row:row + glen, col0:col0 + self.STATE_DIM] = 1
            row += glen

        for i in range(node_count - 1):
            col_i = i * self.STATE_DIM
            col_ip1 = (i + 1) * self.STATE_DIM
            sp[row:row + self.STATE_DIM, col_i:col_i + self.STATE_DIM] = 1
            sp[row:row + self.STATE_DIM, col_ip1:col_ip1 + self.STATE_DIM] = 1
            row += self.STATE_DIM

        self._jac_sparsity_key = key
        self._jac_sparsity = sp.tocsr()
        return self._jac_sparsity

    def _rms(self, vec):
        if vec is None or vec.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(vec))))

    def _compute_terminal_covariance(self, x):
        node_count = len(self.nodes_)
        if node_count <= 0:
            return None
        try:
            _, jac = self._get_explicit_eval(x)
            hessian = jac.T @ jac
            hessian = 0.5 * (hessian + hessian.T)
            n = hessian.shape[0]
            if n <= 0:
                return None
            scale = max(1.0, float(np.trace(np.abs(hessian))) / max(n, 1))
            hessian = hessian + 1e-12 * scale * np.identity(n)
            cov_full = np.linalg.solve(hessian, np.identity(n))
            cov_full = 0.5 * (cov_full + cov_full.T)
            terminal_index = (node_count - 1) * self.STATE_DIM
            terminal_cov = cov_full[
                terminal_index:terminal_index + self.STATE_DIM,
                terminal_index:terminal_index + self.STATE_DIM,
            ]
            if not np.all(np.isfinite(terminal_cov)):
                return None
            return self._project_spd(terminal_cov, min_eig=1e-18)
        except Exception:
            return None

    def _residuals(self, x):
        if self._should_use_explicit_jacobian():
            residuals, _ = self._get_explicit_eval(x)
            return residuals
        residuals, _, _, _ = self._compute_residuals_components(x)
        return residuals

    def _initialize_arrival_prior_from_cov(self, ref_state: NavState, cov):
        if cov is None:
            return
        cov_use = np.array(cov, dtype=float)
        if cov_use.shape[0] != self.STATE_DIM or cov_use.shape[1] != self.STATE_DIM:
            cov_use = cov_use[:self.STATE_DIM, :self.STATE_DIM]
        cov_use = 0.5 * (cov_use + cov_use.T)
        min_std = max(float(self.options_.mhe.arrival_min_std), 1e-9)
        cov_use = cov_use + (min_std ** 2) * np.identity(self.STATE_DIM)
        info = np.linalg.inv(cov_use)
        eta = np.zeros(self.STATE_DIM)
        self._set_arrival_information(self._ensure_attitude(ref_state), info, eta)

    def _project_spd(self, mat, min_eig=1e-10):
        sym = 0.5 * (mat + mat.T)
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, float(min_eig))
        return vecs @ np.diag(vals) @ vecs.T

    def _solve_with_adaptive_regularization(self, mat, rhs, base_reg=1e-10, max_tries=8):
        a = 0.5 * (mat + mat.T)
        n = a.shape[0]
        scale = max(1.0, float(np.trace(np.abs(a))) / max(n, 1))
        eye = np.identity(n)
        reg = float(base_reg) * scale
        for _ in range(int(max_tries)):
            try:
                return np.linalg.solve(a + reg * eye, rhs)
            except np.linalg.LinAlgError:
                reg *= 10.0
        return None

    def _set_arrival_information(self, ref_state: NavState, info, eta):
        info_use = np.array(info, dtype=float)
        eta_use = np.array(eta, dtype=float).reshape(-1)
        if info_use.shape != (self.STATE_DIM, self.STATE_DIM) or eta_use.size != self.STATE_DIM:
            prior_std = np.concatenate([
                self.options_.mhe.prior_pos_std,
                self.options_.mhe.prior_vel_std,
                self.options_.mhe.prior_att_std,
                self.options_.mhe.prior_bg_std,
                self.options_.mhe.prior_ba_std,
                self.options_.mhe.prior_scale_std,
                self.options_.mhe.prior_scale_std,
            ])
            prior_std = np.maximum(prior_std, 1e-12)
            info_use = np.diag(1.0 / (prior_std * prior_std))
            eta_use = np.zeros(self.STATE_DIM)
        info_use = self._project_spd(info_use, min_eig=1e-10)

        jitter = 0.0
        eye = np.identity(self.STATE_DIM)
        chol = None
        for _ in range(14):
            try:
                chol = np.linalg.cholesky(info_use + jitter * eye)
                break
            except np.linalg.LinAlgError:
                jitter = max(1e-12, 10.0 * jitter) if jitter > 0 else 1e-10
        if chol is None:
            info_use = self._project_spd(info_use + 1e-6 * eye, min_eig=1e-8)
            chol = np.linalg.cholesky(info_use)
        elif jitter > 0:
            info_use = info_use + jitter * eye

        # For a canonical quadratic prior 0.5 * e^T H e - eta^T e, the residual
        # should be formed as U e - U^{-T} eta with H = U^T U. numpy.linalg.cholesky
        # returns a lower-triangular L such that H = L L^T, so the correct square-root
        # factor here is U = L^T, and the matching right-hand side is L^{-1} eta.
        sqrt_info = chol.T
        rhs = np.linalg.solve(chol, eta_use)
        self._arrival_ref_state = self._ensure_attitude(ref_state)
        self._arrival_info = info_use
        self._arrival_eta = eta_use
        self._arrival_sqrt_info = sqrt_info
        self._arrival_rhs = rhs

    def _sync_arrival_mean_to_nominal(self):
        if (self._arrival_info is None) or (self._arrival_eta is None):
            self._arrival_mean = np.zeros(self.STATE_DIM)
            return
        try:
            self._arrival_mean = np.linalg.solve(self._arrival_info, self._arrival_eta)
        except np.linalg.LinAlgError:
            self._arrival_mean = np.zeros(self.STATE_DIM)

    def _apply_shifted_arrival_prior(self):
        if self._next_arrival_ref_state is None or self._next_arrival_info is None or self._next_arrival_eta is None:
            self._arrival_ref_state = None
            self._arrival_info = None
            self._arrival_eta = None
            self._arrival_sqrt_info = None
            self._arrival_rhs = None
            self._arrival_mean = np.zeros(self.STATE_DIM)
            return
        self._set_arrival_information(self._next_arrival_ref_state, self._next_arrival_info, self._next_arrival_eta)
        self._next_arrival_ref_state = None
        self._next_arrival_info = None
        self._next_arrival_eta = None

    def _oldest_factor_residual_and_jacobian(self, x):
        node_count = len(self.nodes_)
        if node_count < 2:
            return np.zeros(0), np.zeros((0, 2 * self.STATE_DIM))

        x_use = np.array(x, dtype=float).reshape(-1)
        deltas = [x_use[i * self.STATE_DIM: (i + 1) * self.STATE_DIM] for i in range(node_count)]
        states = [self._apply_delta(self.nominals_[i], deltas[i]) for i in range(node_count)]

        residual_blocks = []
        jac_blocks = []

        if (self._arrival_ref_state is not None) and (self._arrival_sqrt_info is not None):
            prior_res = self._prior_residual_local(deltas[0])
            jac_prior = self._finite_diff_local_jacobian(
                self._prior_residual_local,
                deltas[0],
                base_residual=prior_res,
            )
            jac_full = np.zeros((prior_res.size, 2 * self.STATE_DIM))
            jac_full[:, :self.STATE_DIM] = jac_prior
            residual_blocks.append(prior_res)
            jac_blocks.append(jac_full)

        gnss_res = self._gnss_residual_local(0, deltas[0])
        jac_gnss = self._gnss_jacobian_local(0, deltas[0], base_residual=gnss_res)
        jac_full = np.zeros((gnss_res.size, 2 * self.STATE_DIM))
        jac_full[:, :self.STATE_DIM] = jac_gnss
        residual_blocks.append(gnss_res)
        jac_blocks.append(jac_full)

        imu_segment = self.nodes_[1]["imu"]
        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        if dyn_mode == "linear":
            dyn_res = self._dyn_residual_local(0, deltas[0], deltas[1])
            _, jac_local = self._get_linearized_dyn_block(0, imu_segment)
        else:
            dyn_res = self._dyn_residual_local(0, deltas[0], deltas[1])
            local_x = np.concatenate([deltas[0], deltas[1]])
            jac_local = self._finite_diff_local_jacobian(
                lambda local_delta: self._dyn_residual_local(
                    0,
                    local_delta[:self.STATE_DIM],
                    local_delta[self.STATE_DIM:],
                ),
                local_x,
                base_residual=dyn_res,
            )
        residual_blocks.append(dyn_res)
        jac_blocks.append(jac_local)

        residual = np.concatenate(residual_blocks) if len(residual_blocks) > 0 else np.zeros(0)
        jac = np.vstack(jac_blocks) if len(jac_blocks) > 0 else np.zeros((0, 2 * self.STATE_DIM))
        return residual, jac

    def _prepare_shifted_arrival_prior(self, x_opt, opt_states):
        t0 = time.perf_counter() if self._profile_enabled else None
        self._next_arrival_ref_state = None
        self._next_arrival_info = None
        self._next_arrival_eta = None

        if len(self.nodes_) < 2:
            if self._profile_enabled:
                self._profile["arrival_shift"] += time.perf_counter() - t0
                self._profile["arrival_shift_calls"] += 1
            return

        r0, jac = self._oldest_factor_residual_and_jacobian(x_opt)
        if r0.size == 0:
            if self._profile_enabled:
                self._profile["arrival_shift"] += time.perf_counter() - t0
                self._profile["arrival_shift_calls"] += 1
            return

        h = jac.T @ jac
        g = jac.T @ r0

        h00 = h[0:self.STATE_DIM, 0:self.STATE_DIM]
        h01 = h[0:self.STATE_DIM, self.STATE_DIM:2 * self.STATE_DIM]
        h10 = h[self.STATE_DIM:2 * self.STATE_DIM, 0:self.STATE_DIM]
        h11 = h[self.STATE_DIM:2 * self.STATE_DIM, self.STATE_DIM:2 * self.STATE_DIM]
        g0 = g[0:self.STATE_DIM]
        g1 = g[self.STATE_DIM:2 * self.STATE_DIM]

        h00_inv_h01 = self._solve_with_adaptive_regularization(h00, h01, base_reg=1e-10, max_tries=8)
        if h00_inv_h01 is None:
            if self._profile_enabled:
                self._profile["arrival_shift"] += time.perf_counter() - t0
                self._profile["arrival_shift_calls"] += 1
            return
        h00_inv_g0 = self._solve_with_adaptive_regularization(h00, g0, base_reg=1e-10, max_tries=8)
        if h00_inv_g0 is None:
            if self._profile_enabled:
                self._profile["arrival_shift"] += time.perf_counter() - t0
                self._profile["arrival_shift_calls"] += 1
            return

        h11_m = h11 - h10 @ h00_inv_h01
        g1_m = g1 - h10 @ h00_inv_g0
        if (not np.all(np.isfinite(h11_m))) or (not np.all(np.isfinite(g1_m))):
            if self._profile_enabled:
                self._profile["arrival_shift"] += time.perf_counter() - t0
                self._profile["arrival_shift_calls"] += 1
            return
        h11_m = 0.5 * (h11_m + h11_m.T)
        h11_m = self._project_spd(h11_m, min_eig=1e-10)

        # Re-center prior from old node-1 nominal coordinates (dx1) to the new
        # shifted reference state (opt_states[1]). Without this shift term,
        # the arrival prior injects a constant bias after each window slide.
        x1_ref = x_opt[self.STATE_DIM:2 * self.STATE_DIM]
        hx_ref = h11_m @ x1_ref
        eta_default = -g1_m - hx_ref
        eta1_m = eta_default

        if not np.all(np.isfinite(eta1_m)):
            if self._profile_enabled:
                self._profile["arrival_shift"] += time.perf_counter() - t0
                self._profile["arrival_shift_calls"] += 1
            return

        self._next_arrival_ref_state = self._ensure_attitude(opt_states[1])
        self._next_arrival_info = h11_m
        self._next_arrival_eta = eta1_m
        if self._profile_enabled:
            self._profile["arrival_shift"] += time.perf_counter() - t0
            self._profile["arrival_shift_calls"] += 1

    def _dyn_residual_nonlinear_normalized(self, node_index, delta_i, delta_ip1):
        delta_i_use = np.array(delta_i, dtype=float).reshape(-1)
        delta_ip1_use = np.array(delta_ip1, dtype=float).reshape(-1)
        imu_segment = self.nodes_[node_index + 1]["imu"]
        _, sqrt_info = self._get_dyn_sqrt_info_cached(node_index, self.nominals_[node_index], imu_segment)
        state_i = self._apply_delta(self.nominals_[node_index], delta_i_use)
        state_ip1 = self._apply_delta(self.nominals_[node_index + 1], delta_ip1_use)
        pred_ip1 = self.propagate_nominal(state_i, imu_segment)
        dyn_err = self._state_to_delta(pred_ip1, state_ip1)
        return sqrt_info @ dyn_err

    def _get_linearized_dyn_block(self, node_index, imu_segment):
        if (
            self._window_linear_dyn_blocks is not None
            and 0 <= node_index < len(self._window_linear_dyn_blocks)
            and self._window_linear_dyn_blocks[node_index] is not None
        ):
            return self._window_linear_dyn_blocks[node_index]

        return self._compute_linearized_dyn_block_cached(node_index, imu_segment)

    def _compute_linearized_dyn_block_cached(self, node_index, imu_segment):
        t0 = time.perf_counter() if self._profile_enabled else None
        key = (
            self._segment_signature(imu_segment),
            self._state_signature(self.nominals_[node_index]),
            self._state_signature(self.nominals_[node_index + 1]),
        )
        cached = self._linear_dyn_cache.get(key)
        if cached is not None:
            if self._profile_enabled:
                self._profile["dyn_block"] += time.perf_counter() - t0
                self._profile["dyn_block_calls"] += 1
            return cached["f0"], cached["jac"]

        zero_i = np.zeros(self.STATE_DIM)
        nominal_i = self.nominals_[node_index]
        target_ip1 = self.nominals_[node_index + 1]
        phi, sqrt_info = self._get_dyn_sqrt_info_cached(node_index, nominal_i, imu_segment)
        comp_full = None
        if self._window_comp_imu_segments is not None and 0 <= node_index < len(self._window_comp_imu_segments):
            comp_full = self._window_comp_imu_segments[node_index]
        if comp_full is None:
            comp_full = self._compensate_imu_segment(imu_segment, nominal_i.imuerror)
        comp_f0 = None
        if self._window_comp_f0_imu_segments is not None and 0 <= node_index < len(self._window_comp_f0_imu_segments):
            comp_f0 = self._window_comp_f0_imu_segments[node_index]
        if comp_f0 is None:
            imu_segment_f0 = self._group_imu_segment_for_f0(imu_segment)
            comp_f0 = self._compensate_imu_segment(imu_segment_f0, nominal_i.imuerror)

        def residual_fn_i(delta_i):
            state_i = self._apply_delta(nominal_i, delta_i)
            pred_ip1 = self.propagate_nominal_compensated(state_i, comp_f0)
            dyn_err = self._state_to_delta(pred_ip1, target_ip1)
            return sqrt_info @ dyn_err

        tf0 = time.perf_counter() if self._profile_enabled else None
        f0 = np.array(residual_fn_i(zero_i), dtype=float).reshape(-1)
        if self._profile_enabled:
            self._profile["dyn_f0"] += time.perf_counter() - tf0
            self._profile["dyn_f0_calls"] += 1
        tphi = time.perf_counter() if self._profile_enabled else None
        if self._profile_enabled:
            self._profile["dyn_phi"] += time.perf_counter() - tphi
            self._profile["dyn_phi_calls"] += 1
        jac_i = -sqrt_info @ phi

        att_cols = list(range(self.PHI_ID, self.PHI_ID + 3))
        if len(att_cols) > 0:
            imu_segment_att = self._group_imu_segment_for_att_jacobian(imu_segment)
            _, sqrt_info_att = self._get_dyn_sqrt_info_cached(node_index, nominal_i, imu_segment_att)
            comp_att = None
            if self._window_comp_att_imu_segments is not None and 0 <= node_index < len(self._window_comp_att_imu_segments):
                comp_att = self._window_comp_att_imu_segments[node_index]
            if comp_att is None:
                comp_att = self._compensate_imu_segment(imu_segment_att, nominal_i.imuerror)

            def residual_fn_i_att(delta_att_local):
                state_i_att = self._apply_att_delta_only(nominal_i, delta_att_local)
                pred_ip1_att = self.propagate_nominal_compensated(state_i_att, comp_att)
                dyn_err_att = self._state_to_delta(pred_ip1_att, target_ip1)
                return sqrt_info_att @ dyn_err_att

            zero_att = np.zeros(3)
            tatt = time.perf_counter() if self._profile_enabled else None
            f0_att = np.array(residual_fn_i_att(zero_att), dtype=float).reshape(-1)
            jac_att = self._finite_diff_local_jacobian(
                residual_fn_i_att,
                zero_att,
                base_residual=f0_att,
            )
            if self._profile_enabled:
                self._profile["dyn_att_fd"] += time.perf_counter() - tatt
                self._profile["dyn_att_fd_calls"] += 1
            jac_i[:, att_cols] = jac_att

        jac = np.zeros((self.STATE_DIM, self.STATE_DIM * 2))
        jac[:, :self.STATE_DIM] = jac_i
        jac[:, self.STATE_DIM:] = sqrt_info
        self._linear_dyn_cache[key] = {
            "f0": f0,
            "jac": jac,
        }
        if self._profile_enabled:
            self._profile["dyn_block"] += time.perf_counter() - t0
            self._profile["dyn_block_calls"] += 1
        return f0, jac

    def _group_imu_segment_for_att_jacobian(self, imu_segment):
        if len(imu_segment) <= 2 or self.ATT_JAC_GROUP <= 1:
            return imu_segment
        key = ("attjac", self.ATT_JAC_GROUP, self._segment_signature(imu_segment))
        cached = self._imu_group_cache.get(key)
        if cached is not None:
            return cached

        grouped = [self._clone_imu_like(imu_segment[0])]
        start = 1
        while start < len(imu_segment):
            end = min(start + self.ATT_JAC_GROUP - 1, len(imu_segment) - 1)
            block = imu_segment[start:end + 1]
            agg = self._clone_imu_like(block[-1])
            agg.dt = float(np.sum([float(sample.dt) for sample in block]))
            agg.dtheta = np.sum([np.asarray(sample.dtheta, dtype=float) for sample in block], axis=0)
            agg.dvel = np.sum([np.asarray(sample.dvel, dtype=float) for sample in block], axis=0)
            grouped.append(agg)
            start = end + 1

        self._imu_group_cache[key] = grouped
        return grouped

    def _group_imu_segment_for_phi(self, imu_segment):
        if len(imu_segment) <= 2 or self.PHI_GROUP <= 1:
            return imu_segment
        key = ("phi", self.PHI_GROUP, self._segment_signature(imu_segment))
        cached = self._imu_group_cache.get(key)
        if cached is not None:
            return cached

        grouped = [self._clone_imu_like(imu_segment[0])]
        start = 1
        while start < len(imu_segment):
            end = min(start + self.PHI_GROUP - 1, len(imu_segment) - 1)
            block = imu_segment[start:end + 1]
            agg = self._clone_imu_like(block[-1])
            agg.dt = float(np.sum([float(sample.dt) for sample in block]))
            agg.dtheta = np.sum([np.asarray(sample.dtheta, dtype=float) for sample in block], axis=0)
            agg.dvel = np.sum([np.asarray(sample.dvel, dtype=float) for sample in block], axis=0)
            grouped.append(agg)
            start = end + 1

        self._imu_group_cache[key] = grouped
        return grouped

    def _group_imu_segment_for_f0(self, imu_segment):
        if len(imu_segment) <= 2 or self.F0_GROUP <= 1:
            return imu_segment
        key = ("f0", self.F0_GROUP, self._segment_signature(imu_segment))
        cached = self._imu_group_cache.get(key)
        if cached is not None:
            return cached

        grouped = [self._clone_imu_like(imu_segment[0])]
        start = 1
        while start < len(imu_segment):
            end = min(start + self.F0_GROUP - 1, len(imu_segment) - 1)
            block = imu_segment[start:end + 1]
            agg = self._clone_imu_like(block[-1])
            agg.dt = float(np.sum([float(sample.dt) for sample in block]))
            agg.dtheta = np.sum([np.asarray(sample.dtheta, dtype=float) for sample in block], axis=0)
            agg.dvel = np.sum([np.asarray(sample.dvel, dtype=float) for sample in block], axis=0)
            grouped.append(agg)
            start = end + 1

        self._imu_group_cache[key] = grouped
        return grouped

    def _prepare_window_linear_dyn_blocks(self):
        self._window_linear_dyn_blocks = None
        dyn_mode = str(getattr(self.options_.mhe, "dyn_residual_mode", "nonlinear_defect")).strip().lower()
        if dyn_mode != "linear" or len(self.nodes_) < 2:
            return
        blocks = []
        for i in range(len(self.nodes_) - 1):
            imu_segment = self.nodes_[i + 1]["imu"]
            blocks.append(self._compute_linearized_dyn_block_cached(i, imu_segment))
        self._window_linear_dyn_blocks = blocks

    def _prepare_window_compensated_imu_segments(self):
        self._window_comp_imu_segments = None
        self._window_comp_f0_imu_segments = None
        self._window_comp_att_imu_segments = None
        if len(self.nodes_) < 2:
            return
        comp_segments = []
        comp_f0_segments = []
        comp_att_segments = []
        for i in range(len(self.nodes_) - 1):
            nominal_i = self.nominals_[i]
            imu_segment = self.nodes_[i + 1]["imu"]
            comp_segments.append(self._compensate_imu_segment(imu_segment, nominal_i.imuerror))
            imu_segment_f0 = self._group_imu_segment_for_f0(imu_segment)
            comp_f0_segments.append(self._compensate_imu_segment(imu_segment_f0, nominal_i.imuerror))
            imu_segment_att = self._group_imu_segment_for_att_jacobian(imu_segment)
            comp_att_segments.append(self._compensate_imu_segment(imu_segment_att, nominal_i.imuerror))
        self._window_comp_imu_segments = comp_segments
        self._window_comp_f0_imu_segments = comp_f0_segments
        self._window_comp_att_imu_segments = comp_att_segments

    def _compensate_imu_segment(self, imu_segment, imuerror):
        if imu_segment is None or len(imu_segment) == 0:
            return []
        return [compensate_imu(sample, imuerror) for sample in imu_segment]

    def _get_phi_cached(self, index, state: NavState, imu_segment):
        imu_segment_use = self._group_imu_segment_for_phi(imu_segment)
        key = (
            ("phi", self.PHI_GROUP, self._segment_signature(imu_segment_use)),
            self._state_signature(state),
        )
        cached = self._phi_cache.get(key)
        if cached is not None:
            return cached
        phi = self._phi_over_segment(state, imu_segment_use)
        self._phi_cache[key] = phi
        return phi

    def _get_dyn_sqrt_info_cached(self, index, state: NavState, imu_segment):
        imu_segment_use = self._group_imu_segment_for_phi(imu_segment)
        key = (
            ("qacc", self.PHI_GROUP, self._segment_signature(imu_segment_use)),
            self._state_signature(state),
        )
        cached = self._qacc_cache.get(key)
        if cached is not None:
            return cached["phi"], cached["sqrt_info"]
        phi, qacc = self._phi_qacc_over_segment(state, imu_segment_use)
        sqrt_info = self._sqrt_info_from_cov(qacc, min_eig=1e-18)
        self._qacc_cache[key] = {
            "phi": phi,
            "sqrt_info": sqrt_info,
        }
        return phi, sqrt_info

    def _segment_signature(self, imu_segment):
        if len(imu_segment) == 0:
            return (0, None, None, 0.0)
        first = imu_segment[0]
        last = imu_segment[-1]
        total_dt = self._segment_propagation_dt(imu_segment)
        return (len(imu_segment), float(first.time), float(last.time), float(total_dt))

    def _state_signature(self, state: NavState):
        return (
            tuple(np.round(np.asarray(state.pos, dtype=float), 9)),
            tuple(np.round(np.asarray(state.vel, dtype=float), 4)),
            tuple(np.round(np.asarray(state.euler, dtype=float), 5)),
            tuple(np.round(np.asarray(state.imuerror.gyrbias, dtype=float), 5)),
            tuple(np.round(np.asarray(state.imuerror.accbias, dtype=float), 5)),
            tuple(np.round(np.asarray(state.imuerror.gyrscale, dtype=float), 8)),
            tuple(np.round(np.asarray(state.imuerror.accscale, dtype=float), 8)),
        )

    def _segment_propagation_dt(self, imu_segment):
        if imu_segment is None or len(imu_segment) < 2:
            return 0.0
        dt = 0.0
        for i in range(1, len(imu_segment)):
            dt += float(imu_segment[i].dt)
        return dt

    def _build_nominals(self):
        if len(self.nodes_) == 0:
            return []
        return self._build_nominals_from_start(self.nodes_[0]["guess"])

    def _build_nominals_from_start(self, start_state: NavState):
        nominals = []
        if len(self.nodes_) == 0:
            return nominals
        # node[k]["imu"] 鍚箟锛氫粠鑺傜偣(k-1)鍒拌妭鐐筴鐨処MU娈点€?
        nominals.append(self._ensure_attitude(start_state))
        for i in range(1, len(self.nodes_)):
            imu_segment = self.nodes_[i]["imu"]
            prev = nominals[-1]
            pred = self.propagate_nominal(prev, imu_segment)
            nominals.append(pred)
        return nominals

    def _states_from_solution(self, x):
        node_count = len(self.nodes_)
        deltas = [x[i * self.STATE_DIM: (i + 1) * self.STATE_DIM] for i in range(node_count)]
        return [self._apply_delta(self.nominals_[i], deltas[i]) for i in range(node_count)]

    def _state_delta_norm(self, prev_state: NavState, next_state: NavState) -> float:
        dpos = Earth.DR(prev_state.pos) @ (next_state.pos - prev_state.pos)
        dvel = next_state.vel - prev_state.vel
        c_prev = RU.euler2matrix(prev_state.euler)
        c_next = RU.euler2matrix(next_state.euler)
        datt = Rotation.from_matrix(c_next @ c_prev.T).as_rotvec()
        return float(max(np.linalg.norm(dpos), np.linalg.norm(dvel), np.linalg.norm(datt)))

    def _window_state_delta_norm(self, prev_states, next_states) -> float:
        if len(prev_states) == 0 or len(prev_states) != len(next_states):
            return 0.0
        value = 0.0
        for i in range(len(prev_states)):
            value = max(value, self._state_delta_norm(prev_states[i], next_states[i]))
        return float(value)

    def _build_dyn_std_vec(self, imu_segment):
        options = self.options_.mhe
        dt = self._segment_propagation_dt(imu_segment)
        if dt <= 0:
            dt = 1.0
        rw_bg_std = options.rw_bg_std * np.sqrt(dt)
        rw_ba_std = options.rw_ba_std * np.sqrt(dt)
        rw_scale_std = options.rw_scale_std * np.sqrt(dt)
        std_vec = np.concatenate([
            options.dyn_pos_std,
            options.dyn_vel_std,
            options.dyn_att_std,
            rw_bg_std,
            rw_ba_std,
            rw_scale_std,
            rw_scale_std,
        ])
        return np.maximum(std_vec, 1e-12)

    def _state_to_delta(self, nominal: NavState, target: NavState):
        delta = np.zeros(self.STATE_DIM)
        idx = 0
        delta[idx:idx + 3] = Earth.DR(nominal.pos) @ (target.pos - nominal.pos)
        idx += 3
        delta[idx:idx + 3] = target.vel - nominal.vel
        idx += 3
        c_nom = RU.euler2matrix(nominal.euler)
        c_tgt = RU.euler2matrix(target.euler)
        c_err = c_tgt @ c_nom.T
        delta[idx:idx + 3] = Rotation.from_matrix(c_err).as_rotvec()
        idx += 3
        delta[idx:idx + 3] = target.imuerror.gyrbias - nominal.imuerror.gyrbias
        idx += 3
        delta[idx:idx + 3] = target.imuerror.accbias - nominal.imuerror.accbias
        idx += 3
        delta[idx:idx + 3] = target.imuerror.gyrscale - nominal.imuerror.gyrscale
        idx += 3
        delta[idx:idx + 3] = target.imuerror.accscale - nominal.imuerror.accscale
        return delta

    def _ensure_attitude(self, state: NavState) -> NavState:
        out = NavState()
        out.pos = state.pos.copy()
        out.vel = state.vel.copy()
        out.euler = state.euler.copy()
        imuerror = ImuError()
        imuerror.gyrbias = state.imuerror.gyrbias.copy()
        imuerror.accbias = state.imuerror.accbias.copy()
        imuerror.gyrscale = state.imuerror.gyrscale.copy()
        imuerror.accscale = state.imuerror.accscale.copy()
        out.imuerror = imuerror
        return out

    def propagate_nominal(self, state: NavState, imu_segment):
        if len(imu_segment) < 2:
            return state

        pva = PVA()
        pva.pos = state.pos.copy()
        pva.vel = state.vel.copy()
        pva.att.euler = state.euler.copy()
        pva.att.cbn = RU.euler2matrix(state.euler)
        pva.att.qbn = euler_to_qbn(state.euler)

        imuerror = state.imuerror

        for i in range(1, len(imu_segment)):
            imupre = compensate_imu(imu_segment[i - 1], imuerror)
            imucur = compensate_imu(imu_segment[i], imuerror)
            pva = INS.insMech(pva, imupre, imucur)

        pred = NavState()
        pred.pos = pva.pos
        pred.vel = pva.vel
        pred.euler = pva.att.euler
        pred.imuerror = imuerror
        return pred

    def propagate_nominal_compensated(self, state: NavState, imu_segment_comp):
        if len(imu_segment_comp) < 2:
            return state

        pva = PVA()
        pva.pos = state.pos.copy()
        pva.vel = state.vel.copy()
        pva.att.euler = state.euler.copy()
        pva.att.cbn = RU.euler2matrix(state.euler)
        pva.att.qbn = euler_to_qbn(state.euler)

        for i in range(1, len(imu_segment_comp)):
            imupre = imu_segment_comp[i - 1]
            imucur = imu_segment_comp[i]
            pva = INS.insMech(pva, imupre, imucur)

        pred = NavState()
        pred.pos = pva.pos
        pred.vel = pva.vel
        pred.euler = pva.att.euler
        pred.imuerror = state.imuerror
        return pred

    def _gnss_residual(self, state: NavState, gnss: GNSS):
        res, _ = self._gnss_residual_with_stats(state, gnss, None)
        return res

    def get_gnss_d_raw_for_state(self, state: NavState, gnss: GNSS, node_index=None):
        _, info = self._gnss_residual_with_stats(state, gnss, None)
        return float(info.get("raw_d", float("nan")))

    def _gnss_residual_with_stats(self, state: NavState, gnss: GNSS, imu_segment=None):
        mhe_opt = self.options_.mhe
        lever_b = self.options_.antlever
        Dr_inv = Earth.DRi(state.pos)
        Dr = Earth.DR(state.pos)
        Cbn = state_attitude_matrix(state)
        lever_nav = Cbn @ lever_b
        lever_geo = Dr_inv @ lever_nav
        antenna_pos = state.pos + lever_geo
        raw_diff_geo = antenna_pos - gnss.blh
        dz = Dr @ raw_diff_geo
        res = []
        info = {
            "dim_pos": 0,
            "dim_vel": 0,
            "pos_res": None,
            "vel_res": None,
            "raw_d": float(dz[2]),
            "lever_raw_diff_norm": float(np.linalg.norm(raw_diff_geo)),
            "lever_geo_norm": float(np.linalg.norm(lever_geo)),
            "lever_dz_norm": float(np.linalg.norm(dz)),
        }

        pos_std_eff = np.maximum(np.asarray(gnss.std, dtype=float), 1e-12)
        pos_res = dz / pos_std_eff
        res.append(pos_res)
        info["dim_pos"] = int(pos_res.size)
        info["pos_res"] = pos_res


        if len(res) == 0:
            return np.zeros(0), info
        return np.concatenate(res), info

    def _phi_over_segment(self, state: NavState, imu_segment) -> np.ndarray:
        phi, _ = self._phi_qacc_over_segment(state, imu_segment)
        return phi

    def _phi_qacc_over_segment(self, state: NavState, imu_segment):
        if len(imu_segment) < 2:
            return np.identity(self.STATE_DIM), self._project_spd(1e-18 * np.identity(self.STATE_DIM), min_eig=1e-18)

        phi_total = np.identity(self.STATE_DIM)
        qacc_total = np.zeros((self.STATE_DIM, self.STATE_DIM))

        pva = PVA()
        pva.pos = state.pos.copy()
        pva.vel = state.vel.copy()
        pva.att.euler = state.euler.copy()
        pva.att.cbn = RU.euler2matrix(state.euler)
        pva.att.qbn = euler_to_qbn(state.euler)

        imuerror = state.imuerror

        for i in range(1, len(imu_segment)):
            tcomp = time.perf_counter() if self._profile_enabled else None
            imupre = compensate_imu(imu_segment[i - 1], imuerror)
            imucur = compensate_imu(imu_segment[i], imuerror)
            if self._profile_enabled:
                self._profile["dyn_phi_comp"] += time.perf_counter() - tcomp
                self._profile["dyn_phi_comp_calls"] += 1

            dt = imucur.dt
            if dt <= 0:
                continue

            tfmat = time.perf_counter() if self._profile_enabled else None
            F = np.zeros((self.STATE_DIM, self.STATE_DIM))
            G = np.zeros((self.STATE_DIM, self.NOISE_DIM))
            rmrn = Earth.meridianPrimeVerticalRadius(pva.pos[0])
            gravity = Earth.gravity(pva.pos)
            wie_n = np.array([Earth.WGS84_WIE * np.cos(pva.pos[0]), 0, -Earth.WGS84_WIE * np.sin(pva.pos[0])])
            wen_n = np.array([
                pva.vel[1] / (rmrn[1] + pva.pos[2]),
                -pva.vel[0] / (rmrn[0] + pva.pos[2]),
                -pva.vel[1] * np.tan(pva.pos[0]) / (rmrn[1] + pva.pos[2]),
            ])
            rmh = rmrn[0] + pva.pos[2]
            rnh = rmrn[1] + pva.pos[2]
            accel = imucur.dvel / dt
            omega = imucur.dtheta / dt

            temp = np.zeros((3, 3))
            temp[0, 0] = -pva.vel[2] / rmh
            temp[0, 2] = pva.vel[0] / rmh
            temp[1, 0] = pva.vel[1] * np.tan(pva.pos[0]) / rnh
            temp[1, 1] = -(pva.vel[2] + pva.vel[0] * np.tan(pva.pos[0])) / rnh
            temp[1, 2] = pva.vel[1] / rnh
            F[self.P_ID:self.P_ID + 3, self.P_ID:self.P_ID + 3] = temp
            F[self.P_ID:self.P_ID + 3, self.V_ID:self.V_ID + 3] = np.identity(3)

            temp = np.zeros((3, 3))
            temp[0, 0] = -2 * pva.vel[1] * Earth.WGS84_WIE * np.cos(pva.pos[0]) / rmh - np.power(pva.vel[1], 2) / rmh / rnh / np.power(np.cos(pva.pos[0]), 2)
            temp[0, 2] = pva.vel[0] * pva.vel[2] / rmh / rmh - np.power(pva.vel[1], 2) * np.tan(pva.pos[0]) / rnh / rnh
            temp[1, 0] = 2 * Earth.WGS84_WIE * (pva.vel[0] * np.cos(pva.pos[0]) - pva.vel[2] * np.sin(pva.pos[0])) / rmh + pva.vel[0] * pva.vel[1] / rmh / rnh / np.power(np.cos(pva.pos[0]), 2)
            temp[1, 2] = (pva.vel[1] * pva.vel[2] + pva.vel[0] * pva.vel[1] * np.tan(pva.pos[0])) / rnh / rnh
            temp[2, 0] = 2 * Earth.WGS84_WIE * pva.vel[1] * np.sin(pva.pos[0]) / rmh
            temp[2, 2] = -np.power(pva.vel[1], 2) / rnh / rnh - np.power(pva.vel[0], 2) / rmh / rmh - 2 * gravity / (np.sqrt(rmrn[0] * rmrn[1]) + pva.pos[2])
            F[self.V_ID:self.V_ID + 3, self.P_ID:self.P_ID + 3] = temp
            temp = np.zeros((3, 3))
            temp[0, 0] = pva.vel[2] / rmh
            temp[0, 1] = -2 * (Earth.WGS84_WIE * np.sin(pva.pos[0]) + pva.vel[1] * np.tan(pva.pos[0]) / rnh)
            temp[0, 2] = pva.vel[0] / rmh
            temp[1, 0] = 2 * Earth.WGS84_WIE * np.sin(pva.pos[0]) + pva.vel[1] * np.tan(pva.pos[0]) / rnh
            temp[1, 1] = (pva.vel[2] + pva.vel[0] * np.tan(pva.pos[0])) / rnh
            temp[1, 2] = 2 * Earth.WGS84_WIE * np.cos(pva.pos[0]) + pva.vel[1] / rnh
            temp[2, 0] = -2 * pva.vel[0] / rmh
            temp[2, 1] = -2 * (Earth.WGS84_WIE * np.cos(pva.pos[0]) + pva.vel[1] / rnh)
            F[self.V_ID:self.V_ID + 3, self.V_ID:self.V_ID + 3] = temp
            F[self.V_ID:self.V_ID + 3, self.PHI_ID:self.PHI_ID + 3] = RU.skewSymmetric(pva.att.cbn @ accel)
            F[self.V_ID:self.V_ID + 3, self.BA_ID:self.BA_ID + 3] = pva.att.cbn
            # Scale compensation uses dvel / (1 + sa), so the first-order
            # sensitivity of velocity to accelerometer scale carries a
            # negative sign.
            F[self.V_ID:self.V_ID + 3, self.SA_ID:self.SA_ID + 3] = -pva.att.cbn @ np.diag(accel)

            temp = np.zeros((3, 3))
            temp[0, 0] = -Earth.WGS84_WIE * np.sin(pva.pos[0]) / rmh
            temp[0, 2] = pva.vel[1] / rnh / rnh
            temp[1, 2] = -pva.vel[0] / rmh / rmh
            temp[2, 0] = -Earth.WGS84_WIE * np.cos(pva.pos[0]) / rmh - pva.vel[1] / rmh / rnh / np.power(np.cos(pva.pos[0]), 2)
            temp[2, 2] = -pva.vel[1] * np.tan(pva.pos[0]) / rnh / rnh
            F[self.PHI_ID:self.PHI_ID + 3, self.P_ID:self.P_ID + 3] = temp
            temp = np.zeros((3, 3))
            temp[0, 1] = 1 / rnh
            temp[1, 0] = -1 / rmh
            temp[2, 1] = -np.tan(pva.pos[0]) / rnh
            F[self.PHI_ID:self.PHI_ID + 3, self.V_ID:self.V_ID + 3] = temp
            F[self.PHI_ID:self.PHI_ID + 3, self.PHI_ID:self.PHI_ID + 3] = -RU.skewSymmetric(wie_n + wen_n)
            F[self.PHI_ID:self.PHI_ID + 3, self.BG_ID:self.BG_ID + 3] = -pva.att.cbn
            F[self.PHI_ID:self.PHI_ID + 3, self.SG_ID:self.SG_ID + 3] = -pva.att.cbn @ np.diag(omega)

            corr_time = self.options_.imunoise.corr_time
            F[self.BG_ID:self.BG_ID + 3, self.BG_ID:self.BG_ID + 3] = -1 / corr_time * np.identity(3)
            F[self.BA_ID:self.BA_ID + 3, self.BA_ID:self.BA_ID + 3] = -1 / corr_time * np.identity(3)
            F[self.SG_ID:self.SG_ID + 3, self.SG_ID:self.SG_ID + 3] = -1 / corr_time * np.identity(3)
            F[self.SA_ID:self.SA_ID + 3, self.SA_ID:self.SA_ID + 3] = -1 / corr_time * np.identity(3)

            G[self.V_ID:self.V_ID + 3, self.VRW_ID:self.VRW_ID + 3] = pva.att.cbn
            G[self.PHI_ID:self.PHI_ID + 3, self.ARW_ID:self.ARW_ID + 3] = pva.att.cbn
            G[self.BG_ID:self.BG_ID + 3, self.BGSTD_ID:self.BGSTD_ID + 3] = np.identity(3)
            G[self.BA_ID:self.BA_ID + 3, self.BASTD_ID:self.BASTD_ID + 3] = np.identity(3)
            G[self.SG_ID:self.SG_ID + 3, self.SGSTD_ID:self.SGSTD_ID + 3] = np.identity(3)
            G[self.SA_ID:self.SA_ID + 3, self.SASTD_ID:self.SASTD_ID + 3] = np.identity(3)

            phi_k = np.identity(self.STATE_DIM) + F * dt
            qd = G @ self._Qc @ G.T * dt
            qd = (phi_k @ qd @ phi_k.T + qd) / 2.0
            qacc_total = phi_k @ qacc_total @ phi_k.T + qd
            phi_total = phi_k @ phi_total
            if self._profile_enabled:
                self._profile["dyn_phi_fmat"] += time.perf_counter() - tfmat
                self._profile["dyn_phi_fmat_calls"] += 1

            tmech = time.perf_counter() if self._profile_enabled else None
            pva = INS.insMech(pva, imupre, imucur)
            if self._profile_enabled:
                self._profile["dyn_phi_mech"] += time.perf_counter() - tmech
                self._profile["dyn_phi_mech_calls"] += 1

        qacc_total = self._project_spd(qacc_total, min_eig=1e-18)
        return phi_total, qacc_total

    def _apply_delta(self, nominal: NavState, delta_vec):
        state = NavState()
        idx = 0
        delta_pos = delta_vec[idx:idx + 3]
        state.pos = nominal.pos + Earth.DRi(nominal.pos) @ delta_pos
        idx += 3
        state.vel = nominal.vel + delta_vec[idx:idx + 3]
        idx += 3
        delta_att = delta_vec[idx:idx + 3]
        c_nom = RU.euler2matrix(nominal.euler)
        c_inc = Rotation.from_rotvec(delta_att).as_matrix()
        c_new = c_inc @ c_nom
        state.euler = RU.matrix2euler(c_new)
        idx += 3

        imuerror = ImuError()
        imuerror.gyrbias = nominal.imuerror.gyrbias + delta_vec[idx:idx + 3]
        idx += 3
        imuerror.accbias = nominal.imuerror.accbias + delta_vec[idx:idx + 3]
        idx += 3
        imuerror.gyrscale = nominal.imuerror.gyrscale + delta_vec[idx:idx + 3]
        idx += 3
        imuerror.accscale = nominal.imuerror.accscale + delta_vec[idx:idx + 3]
        state.imuerror = imuerror
        return state

    def _apply_att_delta_only(self, nominal: NavState, delta_att):
        state = NavState()
        state.pos = nominal.pos.copy()
        state.vel = nominal.vel.copy()
        c_nom = RU.euler2matrix(nominal.euler)
        c_inc = Rotation.from_rotvec(np.asarray(delta_att, dtype=float).reshape(-1)).as_matrix()
        c_new = c_inc @ c_nom
        state.euler = RU.matrix2euler(c_new)

        imuerror = ImuError()
        imuerror.gyrbias = nominal.imuerror.gyrbias.copy()
        imuerror.accbias = nominal.imuerror.accbias.copy()
        imuerror.gyrscale = nominal.imuerror.gyrscale.copy()
        imuerror.accscale = nominal.imuerror.accscale.copy()
        state.imuerror = imuerror
        return state

    def _clone_imu_like(self, imu: IMU):
        out = IMU()
        out.time = float(imu.time)
        out.dt = float(imu.dt)
        out.dtheta = np.array(imu.dtheta, dtype=float).copy()
        out.dvel = np.array(imu.dvel, dtype=float).copy()
        if hasattr(imu, "odovel"):
            out.odovel = np.array(imu.odovel, dtype=float).copy()
        if hasattr(imu, "idx"):
            out.idx = getattr(imu, "idx")
        return out


def compensate_imu(imu: IMU, imuerror: ImuError) -> IMU:
    comp = IMU()
    comp.time = imu.time
    comp.dt = imu.dt
    comp.dtheta = imu.dtheta.copy()
    comp.dvel = imu.dvel.copy()

    comp.dtheta -= imuerror.gyrbias * comp.dt
    comp.dvel -= imuerror.accbias * comp.dt

    one = np.ones(3)
    gyrscale = one + imuerror.gyrscale
    accscale = one + imuerror.accscale
    comp.dtheta = np.multiply(comp.dtheta, np.reciprocal(gyrscale))
    comp.dvel = np.multiply(comp.dvel, np.reciprocal(accscale))
    return comp


def state_attitude_matrix(state: NavState):
    # Cbn: body -> nav
    return RU.euler2matrix(state.euler)


def euler_to_qbn(euler: np.ndarray):
    # 褰撳墠 RotationUtils 绾﹀畾涓嬶紝qbn 涓?euler2matrix(euler) 涓€鑷撮渶浣跨敤 ZYX 杈撳叆 [yaw,pitch,roll]锛?
    # 鍥犳杩欓噷鏄惧紡杞崲涓?flip([roll,pitch,yaw])锛岄伩鍏嶉摼璺垎鏁ｅ拰璇敤銆?
    return RU.euler2quaternion(np.flip(euler, axis=0))


def wrap_to_pi(angle: float) -> float:
    wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
    return float(wrapped)
