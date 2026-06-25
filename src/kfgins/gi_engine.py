import os
import sys
from enum import IntEnum
from collections import deque
import numpy as np 
from scipy.spatial.transform import Rotation
cur_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(cur_dir, '..')
sys.path.append(src_dir)

from common.types import IMU, GNSS
from kfgins.kf_gins_types import *
from common.rotation import RotationUtils as RU
from kfgins.insmech import INSMech as INS
from kfgins.mhe_engine import MHEEngine
from common.earth import Earth

class StateID(IntEnum):
    P_ID = 0
    V_ID = 3
    PHI_ID = 6
    BG_ID = 9
    BA_ID = 12
    SG_ID = 15
    SA_ID = 18

class NoiseID(IntEnum):
    VRW_ID = 0
    ARW_ID = 3
    BGSTD_ID = 6
    BASTD_ID = 9
    SGSTD_ID = 12
    SASTD_ID = 15

# ========================== 误差语义表（MHE/KF一致） ==========================
# 1) nominal state (NavState / PVA)
#    - pos: BLH (lat, lon, h), lat/lon in rad, h in meters
#    - vel: NED frame (m/s)
#    - att: euler = [roll, pitch, yaw] (rad)
#      * 欧拉约定：ZYX (yaw-pitch-roll) 生成 Cbn；存储顺序为 RPY
#      * qbn/cbn 表示 body->nav (Cbn)
#
# 2) MHE 优化变量 delta (STATE_DIM=21)
#    - delta_pos: NED meters (local tangent frame), mapped by DR/DRi
#    - delta_vel: NED m/s
#    - delta_att: 小角度误差向量 (rad)，在 nav(NED) frame
#    - delta_bg/ba: IMU bias 增量 (gyr/acc)
#    - delta_sg/sa: IMU scale 增量
#
# 3) 动力学矩阵 phi
#    - 误差状态顺序: [pos(3), vel(3), att(3), bg(3), ba(3), sg(3), sa(3)]
#    - pos/vel 误差在 NED
#    - att 误差为 psi^n (nav frame 小角度)
#    - dyn 约束: delta_{k+1} ≈ phi * delta_k
#
# 4) stateFeedback(dx_)
#    - dx_.pos/vel: NED 误差 (meters / m/s)
#    - dx_.att: nav frame 小角度误差向量 (rad)
#    - 更新方向: state ← state - dx_ (位置/速度/姿态)
#    - 姿态修正: q_new = q(δψ) ⊗ q_old (左乘)
# ==========================================================================
    
class GIEngine:
    #  更新时间对齐误差，IMU状态和观测信息误差小于它则认为两者对齐
    TIME_ALIGN_ERR = 0.001
    
    # Kalman滤波相关
    RANK = 21
    NOISERANK = 18

    def __init__(self, options:GINSOptions):
        self.options_ = GINSOptions()
        self.timestamp_ = 0.0

        # IMU和GNSS原始数据
        self.imupre_ = IMU()
        self.imucur_ = IMU()
        self.gnssdata_ = GNSS()

        # IMU状态（位置、速度、姿态和IMU误差）
        self.pvacur_ = PVA()
        self.pvapre_ = PVA()
        self.imuerror_ = ImuError()

        # Kalman滤波相关
        self.Cov_ = np.zeros((GIEngine.RANK,GIEngine.RANK))
        self.Qc_ = np.zeros((GIEngine.NOISERANK,GIEngine.NOISERANK))
        self.dx_ = np.zeros((GIEngine.RANK,1))
        self.mhe_phiacc_ = np.identity(GIEngine.RANK)
        self.mhe_qacc_ = np.zeros((GIEngine.RANK, GIEngine.RANK))
        self.zupt_window_ = deque(maxlen=max(1, int(options.zupt.window_size)))
        self.zupt_is_stationary_ = False
        self.zupt_last_time_ = -np.inf
        self.zupt_update_count_ = 0
    
        self.options_ = options
        options.print_options()
        self.timestamp_ = 0.0
        imunoise = self.options_.imunoise

        self.mhe_engine_ = None
        self.imu_segment_ = []
        self._dr_height_test_done = False
        self._att_axis_test_done = False
        self._imu_index = 0
        self._gravity_static_test_done = False
        self._last_mhe_end_opt_state = None
        self._last_mhe_end_opt_timestamp = None
        self._last_mhe_end_opt_pending = False
        self._last_mhe_window_opt_states = None
        self._last_mhe_window_opt_states_pending = False
        self._aux_prop_state = None
        self._aux_prop_timestamp = None
        if self.options_.mode.upper() == "MHE":
            self.mhe_engine_ = MHEEngine(self.options_)
        
        # 初始化系统噪声阵
        # initialize noise matrix
        self.Qc_[NoiseID.ARW_ID:NoiseID.ARW_ID+3, NoiseID.ARW_ID:NoiseID.ARW_ID+3] = np.diag(np.square(imunoise.gyr_arw))
        self.Qc_[NoiseID.VRW_ID:NoiseID.VRW_ID+3, NoiseID.VRW_ID:NoiseID.VRW_ID+3] = np.diag(np.square(imunoise.acc_vrw))
        self.Qc_[NoiseID.BGSTD_ID:NoiseID.BGSTD_ID+3, NoiseID.BGSTD_ID:NoiseID.BGSTD_ID+3] = 2/imunoise.corr_time * np.diag(np.square(imunoise.gyrbias_std))
        self.Qc_[NoiseID.BASTD_ID:NoiseID.BASTD_ID+3, NoiseID.BASTD_ID:NoiseID.BASTD_ID+3] = 2/imunoise.corr_time * np.diag(np.square(imunoise.accbias_std))
        self.Qc_[NoiseID.SGSTD_ID:NoiseID.SGSTD_ID+3, NoiseID.SGSTD_ID:NoiseID.SGSTD_ID+3] = 2/imunoise.corr_time * np.diag(np.square(imunoise.gyrscale_std))
        self.Qc_[NoiseID.SASTD_ID:NoiseID.SASTD_ID+3, NoiseID.SASTD_ID:NoiseID.SASTD_ID+3] = 2/imunoise.corr_time * np.diag(np.square(imunoise.accscale_std))
        
        # 设置系统状态(位置、速度、姿态和IMU误差)初值和初始协方差
        # set initial state (position, velocity, attitude and IMU error) and covariance
        initstate = self.options_.initstate
        initstate_std = self.options_.initstate_std
        self.initialize(initstate, initstate_std)

    def initialize(self, initstate:NavState, initstate_std:NavState):
        # 初始化位置、速度、姿态
        # initialize position, velocity and attitude
        self.pvacur_.pos= initstate.pos.copy()
        self.pvacur_.vel= initstate.vel.copy()
        self.pvacur_.att.euler= initstate.euler.copy()
        self.pvacur_.att.cbn = RU.euler2matrix( initstate.euler)
        self.pvacur_.att.qbn = RU.euler2quaternion( np.flip(initstate.euler, axis=0))
        
        # 初始化IMU误差
        # initialize imu error
        imuerror = ImuError()
        imuerror.gyrbias = initstate.imuerror.gyrbias.copy()
        imuerror.accbias = initstate.imuerror.accbias.copy()
        imuerror.gyrscale = initstate.imuerror.gyrscale.copy()
        imuerror.accscale = initstate.imuerror.accscale.copy()
        self.imuerror_ = imuerror
        
        # 给上一时刻状态赋同样的初值
        # set the same value to the previous state
        self.pvapre_ = PVA()
        self.pvapre_.pos = self.pvacur_.pos.copy()
        self.pvapre_.vel = self.pvacur_.vel.copy()
        self.pvapre_.att.euler = self.pvacur_.att.euler.copy()
        self.pvapre_.att.cbn = self.pvacur_.att.cbn.copy()
        self.pvapre_.att.qbn = self.pvacur_.att.qbn.copy()
        
        # 初始化协方差
        # initialize covariance
        imuerror_std = initstate_std.imuerror
        self.Cov_[StateID.P_ID:StateID.P_ID+3,StateID.P_ID:StateID.P_ID+3]= \
        np.diag(np.square(initstate_std.pos))
        self.Cov_[StateID.V_ID:StateID.V_ID+3,StateID.V_ID:StateID.V_ID+3]= \
        np.diag(np.square(initstate_std.vel))
        self.Cov_[StateID.PHI_ID:StateID.PHI_ID+3,StateID.PHI_ID:StateID.PHI_ID+3]= \
        np.diag(np.square(initstate_std.euler))
        self.Cov_[StateID.BG_ID:StateID.BG_ID+3,StateID.BG_ID:StateID.BG_ID+3]= \
        np.diag(np.square(imuerror_std.gyrbias))
        self.Cov_[StateID.BA_ID:StateID.BA_ID+3,StateID.BA_ID:StateID.BA_ID+3]= \
        np.diag(np.square(imuerror_std.accbias))
        self.Cov_[StateID.SG_ID:StateID.SG_ID+3,StateID.SG_ID:StateID.SG_ID+3]= \
        np.diag(np.square(imuerror_std.gyrscale))
        self.Cov_[StateID.SA_ID:StateID.SA_ID+3,StateID.SA_ID:StateID.SA_ID+3]= \
        np.diag(np.square(imuerror_std.accscale))

    def newImuProcess(self):
        # 当前IMU时间作为系统当前状态时间
        # set current IMU time as the current state time
        time = self.imucur_.time
        self.timestamp_ = time
        
        # 如果GNSS有效，则将更新时间设置为GNSS时间
        # set update time as the gnss time if gnssdata is valid
        if self.gnssdata_.isvalid:
            updatetime = self.gnssdata_.time
        else:
            updatetime = -1
        
        # 判断是否需要进行GNSS更新
        # determine if we should do GNSS update
        imupre_ = self.imupre_
        imucur_ = self.imucur_
        gnssdata_ = self.gnssdata_
        pvacur_ = self.pvacur_
        
        res = self.isToUpdate(imupre_.time, imucur_.time, updatetime)
    
        if res == 0:
            # 只传播导航状态
            # only propagate navigation state
            self.insPropagation(imupre_, imucur_)
        elif res == 1:
            # GNSS数据靠近上一历元，先对上一历元进行GNSS更新
            # gnssdata is near to the previous imudata, we should firstly do gnss update
            if self.options_.mode.upper() == "MHE":
                future_imu = None
                if len(self.imu_segment_) > 0:
                    future_imu = GIEngine._clone_imu(self.imu_segment_[-1])
                    self.imu_segment_.pop()
                self.mheUpdate(gnssdata_)
                if future_imu is not None:
                    self.imu_segment_.append(future_imu)
            else:
                self.gnssUpdate(gnssdata_)
                self.stateFeedback()
            self.pvapre_ = self.pvacur_
            self.insPropagation(imupre_, imucur_)
        elif res == 2:
            # GNSS数据靠近当前历元，先对当前IMU进行状态传播
            self.insPropagation(imupre_, imucur_)
            if self.options_.mode.upper() == "MHE":
                self.mheUpdate(gnssdata_)
                self.imu_segment_.append(GIEngine._clone_imu(self.imucur_))
            else:
                self.gnssUpdate(gnssdata_)
                self.stateFeedback()
        else:
            # GNSS数据在两个IMU数据之间(不靠近任何一个), 将当前IMU内插到整秒时刻
            # gnssdata is near current imudata, we should firstly propagate navigation state
            midimu = IMU()
            imucur_, midimu = GIEngine.imuInterpolate(imupre_, imucur_, updatetime, midimu)
            self.imucur_ = imucur_

            # MHE窗口的IMU序列需要与传播时序一致：
            # - 更新前窗口应只包含当前IMU的前半段(midimu)
            # - 更新后新窗口应从后半段(imucur_)开始
            if self.options_.mode.upper() == "MHE" and len(self.imu_segment_) > 0:
                self.imu_segment_[-1] = GIEngine._clone_imu(midimu)
            
            # 对前一半IMU进行状态传播
            # propagate navigation state for the first half imudata
            self.insPropagation(imupre_, midimu)
            
            # 整秒时刻进行GNSS更新，并反馈系统状态
            # do GNSS position update at the whole second and feedback system states
            if self.options_.mode.upper() == "MHE":
                self.mheUpdate(gnssdata_)
            else:
                self.gnssUpdate(gnssdata_)
                self.stateFeedback()
            
            # 对后一半IMU进行状态传播
            # propagate navigation state for the second half imudata
            self.pvapre_ = self.pvacur_
            if self.options_.mode.upper() == "MHE":
                self.imu_segment_.append(GIEngine._clone_imu(imucur_))
            self.insPropagation(midimu, imucur_)

        if self.options_.mode.upper() != "MHE":
            self.tryZeroVelocityUpdate()
            # 检查协方差矩阵对角线元素
            # check diagonal elements of current covariance matrix
            self.checkCov()

        # 更新上一时刻的状态和IMU数据
        # update system state and imudata at the previous epoch
        self.pvapre_ = self.pvacur_
        self.imupre_ = self.imucur_

    def checkCov(self):
        for i in range(GIEngine.RANK):
            if self.Cov_[i, i] < 0:
                print(f"Covariance is negative at {self.timestamp_:.10f} !")
                exit(os.EXIT_FAILURE)

    @staticmethod
    def _clone_imu(imu: IMU) -> IMU:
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

    @staticmethod
    def _clone_navstate(state: NavState) -> NavState:
        out = NavState()
        out.pos = np.array(state.pos, dtype=float).copy()
        out.vel = np.array(state.vel, dtype=float).copy()
        out.euler = np.array(state.euler, dtype=float).copy()
        out.imuerror.gyrbias = np.array(state.imuerror.gyrbias, dtype=float).copy()
        out.imuerror.accbias = np.array(state.imuerror.accbias, dtype=float).copy()
        out.imuerror.gyrscale = np.array(state.imuerror.gyrscale, dtype=float).copy()
        out.imuerror.accscale = np.array(state.imuerror.accscale, dtype=float).copy()
        return out

    @staticmethod
    def _navstate_to_pva(state: NavState) -> PVA:
        pva = PVA()
        pva.pos = np.array(state.pos, dtype=float).copy()
        pva.vel = np.array(state.vel, dtype=float).copy()
        pva.att.euler = np.array(state.euler, dtype=float).copy()
        pva.att.cbn = RU.euler2matrix(pva.att.euler)
        pva.att.qbn = RU.euler2quaternion(np.flip(pva.att.euler, axis=0))
        return pva

    def _build_gnss_measurement_for_state(self, state: NavState, gnssdata: GNSS):
        pva = GIEngine._navstate_to_pva(state)
        Dr_inv = Earth.DRi(pva.pos)
        Dr = Earth.DR(pva.pos)
        antenna_pos = pva.pos + Dr_inv @ pva.att.cbn @ self.options_.antlever
        dz = Dr @ (antenna_pos - gnssdata.blh)

        H_gnsspos = np.zeros((3, self.Cov_.shape[0]))
        H_gnsspos[0:3, StateID.P_ID:StateID.P_ID + 3] = np.identity(3)
        H_gnsspos[0:3, StateID.PHI_ID:StateID.PHI_ID + 3] = RU.skewSymmetric(
            pva.att.cbn @ self.options_.antlever
        )
        R_gnsspos = np.diag(np.multiply(gnssdata.std, gnssdata.std))
        return dz.reshape(3, 1), H_gnsspos, R_gnsspos

    def _set_current_state_from_navstate(self, state: NavState):
        self.pvacur_ = GIEngine._navstate_to_pva(state)
        self.imuerror_.gyrbias = np.array(state.imuerror.gyrbias, dtype=float).copy()
        self.imuerror_.accbias = np.array(state.imuerror.accbias, dtype=float).copy()
        self.imuerror_.gyrscale = np.array(state.imuerror.gyrscale, dtype=float).copy()
        self.imuerror_.accscale = np.array(state.imuerror.accscale, dtype=float).copy()

    def _apply_kf_feedback_to_state(self, state: NavState, dx: np.ndarray) -> NavState:
        out = GIEngine._clone_navstate(state)
        d = np.array(dx, dtype=float).reshape(-1)

        delta_r = d[StateID.P_ID:StateID.P_ID + 3]
        out.pos = out.pos - Earth.DRi(out.pos) @ delta_r

        out.vel = out.vel - d[StateID.V_ID:StateID.V_ID + 3]

        delta_phi = d[StateID.PHI_ID:StateID.PHI_ID + 3]
        pva = GIEngine._navstate_to_pva(out)
        qpn = RU.rotvec2quaternion(delta_phi)
        qqq = Rotation.from_quat(qpn) * Rotation.from_quat(pva.att.qbn)
        out.euler = RU.matrix2euler(RU.quaternion2matrix(qqq.as_quat()))

        out.imuerror.gyrbias = out.imuerror.gyrbias + d[StateID.BG_ID:StateID.BG_ID + 3]
        out.imuerror.accbias = out.imuerror.accbias + d[StateID.BA_ID:StateID.BA_ID + 3]
        out.imuerror.gyrscale = out.imuerror.gyrscale + d[StateID.SG_ID:StateID.SG_ID + 3]
        out.imuerror.accscale = out.imuerror.accscale + d[StateID.SA_ID:StateID.SA_ID + 3]
        return out

    def oosmHistoricalGnssUpdate(self, state: NavState, cov: np.ndarray, gnssdata: GNSS):
        cov = np.array(cov, dtype=float).copy()
        dz, H, R = self._build_gnss_measurement_for_state(state, gnssdata)
        innovation_cov = H @ cov @ H.T + R
        K = cov @ H.T @ np.linalg.inv(innovation_cov)
        dx = K @ dz
        I = np.identity(cov.shape[0]) - K @ H
        cov_updated = I @ cov @ I.T + K @ R @ K.T
        cov_updated = 0.5 * (cov_updated + cov_updated.T)
        state_updated = self._apply_kf_feedback_to_state(state, dx)
        dz_after, _, _ = self._build_gnss_measurement_for_state(state_updated, gnssdata)
        return {
            "state": state_updated,
            "cov": cov_updated,
            "dx": dx,
            "residual_norm_before": float(np.linalg.norm(dz)),
            "residual_norm_after": float(np.linalg.norm(dz_after)),
            "dx_norm": float(np.linalg.norm(dx)),
        }

    def oosmReplayToCurrent(self, state: NavState, cov: np.ndarray, imu_sequence):
        """Replay INS propagation from an updated historical state to current time.

        imu_sequence must contain consecutive IMU samples starting at the
        historical node sample and ending at the current online sample.
        """
        if imu_sequence is None or len(imu_sequence) < 2:
            return {
                "success": False,
                "reason": "not_enough_imu",
                "imu_steps": 0,
                "start_time": np.nan,
                "end_time": np.nan,
            }

        sequence = [GIEngine._clone_imu(imu) for imu in imu_sequence]
        self._set_current_state_from_navstate(state)
        self.Cov_ = 0.5 * (np.array(cov, dtype=float).copy() + np.array(cov, dtype=float).T.copy())
        self.dx_[:, :] = 0
        self.timestamp_ = float(sequence[0].time)
        self.pvapre_ = self.pvacur_

        try:
            for idx in range(1, len(sequence)):
                self.pvapre_ = self.pvacur_
                self.insPropagation(sequence[idx - 1], sequence[idx])
                self.timestamp_ = float(sequence[idx].time)
        except Exception as exc:
            return {
                "success": False,
                "reason": f"exception:{type(exc).__name__}",
                "imu_steps": max(0, len(sequence) - 1),
                "start_time": float(sequence[0].time),
                "end_time": float(sequence[-1].time),
            }

        if not (
            np.all(np.isfinite(self.pvacur_.pos))
            and np.all(np.isfinite(self.pvacur_.vel))
            and np.all(np.isfinite(self.pvacur_.att.euler))
            and np.all(np.isfinite(self.Cov_))
        ):
            return {
                "success": False,
                "reason": "non_finite",
                "imu_steps": max(0, len(sequence) - 1),
                "start_time": float(sequence[0].time),
                "end_time": float(sequence[-1].time),
            }

        self.pvapre_ = self.pvacur_
        self.imupre_ = GIEngine._clone_imu(sequence[-2])
        self.imucur_ = GIEngine._clone_imu(sequence[-1])
        self.dx_[:, :] = 0
        return {
            "success": True,
            "reason": "ok",
            "imu_steps": len(sequence) - 1,
            "start_time": float(sequence[0].time),
            "end_time": float(sequence[-1].time),
        }

    @staticmethod
    def _compensate_imu_with_error(imu: IMU, imuerror: ImuError) -> IMU:
        out = GIEngine._clone_imu(imu)
        out.dtheta = out.dtheta - np.array(imuerror.gyrbias, dtype=float) * out.dt
        out.dvel = out.dvel - np.array(imuerror.accbias, dtype=float) * out.dt
        one = np.ones(3)
        gyrscale = one + np.array(imuerror.gyrscale, dtype=float)
        accscale = one + np.array(imuerror.accscale, dtype=float)
        out.dtheta = np.multiply(out.dtheta, np.reciprocal(gyrscale))
        out.dvel = np.multiply(out.dvel, np.reciprocal(accscale))
        return out

    @staticmethod
    def _propagate_one_step_from_state(state: NavState, imupre: IMU, imucur: IMU) -> NavState:
        pva_pre = GIEngine._navstate_to_pva(state)
        imu_pre_c = GIEngine._compensate_imu_with_error(imupre, state.imuerror)
        imu_cur_c = GIEngine._compensate_imu_with_error(imucur, state.imuerror)
        pva_post = INS.insMech(pva_pre, imu_pre_c, imu_cur_c)
        out = GIEngine._clone_navstate(state)
        out.pos = np.array(pva_post.pos, dtype=float).copy()
        out.vel = np.array(pva_post.vel, dtype=float).copy()
        out.euler = np.array(pva_post.att.euler, dtype=float).copy()
        return out

    def imuCompensate(self, imu:IMU) -> IMU :
        # 补偿IMU零偏和比例因子误差（非原地，避免污染原始数据）
        # compensate imu bias/scale (out-of-place to avoid mutating raw imu data)
        out = GIEngine._clone_imu(imu)
        out.dtheta = out.dtheta - self.imuerror_.gyrbias * out.dt
        out.dvel = out.dvel - self.imuerror_.accbias * out.dt

        one = np.ones(3)
        gyrscale = one + self.imuerror_.gyrscale
        accscale = one + self.imuerror_.accscale
        out.dtheta = np.multiply(out.dtheta, np.reciprocal(gyrscale))
        out.dvel = np.multiply(out.dvel, np.reciprocal(accscale))
        return out
    
    def insPropagation(self, imupre:IMU, imucur:IMU):
        INS.DEBUG = False
        if self._aux_prop_state is not None:
            self._aux_prop_state = GIEngine._propagate_one_step_from_state(self._aux_prop_state, imupre, imucur)
            self._aux_prop_timestamp = float(imucur.time)
        # 对前后两帧IMU都做补偿（非原地）
        # compensate both imu samples out-of-place
        imupre = self.imuCompensate(imupre)
        imucur = self.imuCompensate(imucur)

        # IMU状态更新(机械编排算法)
        # update imustate(mechanization)
        pvapre_ = self.pvapre_
        self.pvacur_ = INS.insMech(pvapre_, imupre, imucur)
        
        # 系统噪声传播，姿态误差采用phi角误差模型，初始化Phi阵(状态转移矩阵)，F阵，Qd阵(传播噪声阵)，G阵(噪声驱动阵)
        # system noise propagate, phi-angle error model for attitude error, initialize Phi (state transition), F matrix, Qd(propagation noise) and G(noise driven) matrix
        Phi = np.identity(GIEngine.RANK)
        F = np.zeros((GIEngine.RANK, GIEngine.RANK))
        Qd = np.zeros((GIEngine.RANK, GIEngine.RANK))
        G = np.zeros((GIEngine.RANK, GIEngine.NOISERANK))
        
        # 使用上一历元状态计算状态转移矩阵
        # compute state transition matrix using the previous state
        rmrn = Earth.meridianPrimeVerticalRadius(pvapre_.pos[0])
        gravity = Earth.gravity(pvapre_.pos)
        wie_n = np.array([Earth.WGS84_WIE * np.cos(pvapre_.pos[0]), 0, -Earth.WGS84_WIE * np.sin(pvapre_.pos[0])])
        wen_n = np.array([pvapre_.vel[1] / (rmrn[1] + pvapre_.pos[2]), -pvapre_.vel[0] / (rmrn[0] + pvapre_.pos[2]),-pvapre_.vel[1] * np.tan(pvapre_.pos[0]) / (rmrn[1] + pvapre_.pos[2])])
        rmh   = rmrn[0] + pvapre_.pos[2]
        rnh   = rmrn[1] + pvapre_.pos[2]
        accel = imucur.dvel / imucur.dt
        omega = imucur.dtheta / imucur.dt

        # 位置误差
        # position error
        temp = np.zeros((3,3))
        temp[0,0] = -pvapre_.vel[2] / rmh
        temp[0,2] =  pvapre_.vel[0] / rmh
        temp[1,0] = pvapre_.vel[1] * np.tan(pvapre_.pos[0]) / rnh
        temp[1,1] = -(pvapre_.vel[2] + pvapre_.vel[0] * np.tan(pvapre_.pos[0])) / rnh
        temp[1,2] = pvapre_.vel[1] / rnh
        F[StateID.P_ID:StateID.P_ID+3,StateID.P_ID:StateID.P_ID+3] = temp
        F[StateID.P_ID:StateID.P_ID+3,StateID.V_ID:StateID.V_ID+3] = np.identity(3)

        # 速度误差
        # velocity error
        temp = np.zeros((3,3))
        temp[0, 0] = -2 * pvapre_.vel[1] * Earth.WGS84_WIE * np.cos(pvapre_.pos[0]) / rmh -np.power(pvapre_.vel[1], 2) / rmh / rnh / np.power(np.cos(pvapre_.pos[0]), 2)
        temp[0, 2] = pvapre_.vel[0] * pvapre_.vel[2] / rmh / rmh - np.power(pvapre_.vel[1], 2) * np.tan(pvapre_.pos[0]) / rnh / rnh
        temp[1, 0] = 2 * Earth.WGS84_WIE * (pvapre_.vel[0] * np.cos(pvapre_.pos[0]) - pvapre_.vel[2] * np.sin(pvapre_.pos[0])) / rmh + pvapre_.vel[0] * pvapre_.vel[1] / rmh / rnh / np.power(np.cos(pvapre_.pos[0]), 2)
        temp[1, 2] = (pvapre_.vel[1] * pvapre_.vel[2] + pvapre_.vel[0] * pvapre_.vel[1] * np.tan(pvapre_.pos[0])) / rnh / rnh
        temp[2, 0] = 2 * Earth.WGS84_WIE * pvapre_.vel[1] * np.sin(pvapre_.pos[0]) / rmh
        temp[2, 2] = -np.power(pvapre_.vel[1], 2) / rnh / rnh - np.power(pvapre_.vel[0], 2) / rmh / rmh - 2 * gravity / (np.sqrt(rmrn[0] * rmrn[1]) + pvapre_.pos[2])
        F[StateID.V_ID:StateID.V_ID+3,StateID.P_ID:StateID.P_ID+3] = temp
        temp = np.zeros((3,3))
        temp[0, 0] = pvapre_.vel[2] / rmh
        temp[0, 1] = -2 * (Earth.WGS84_WIE * np.sin(pvapre_.pos[0]) + pvapre_.vel[1] * np.tan(pvapre_.pos[0]) / rnh)
        temp[0, 2] = pvapre_.vel[0] / rmh
        temp[1, 0] = 2 * Earth.WGS84_WIE * np.sin(pvapre_.pos[0]) + pvapre_.vel[1] * np.tan(pvapre_.pos[0]) / rnh
        temp[1, 1] = (pvapre_.vel[2] + pvapre_.vel[0] * np.tan(pvapre_.pos[0])) / rnh
        temp[1, 2] = 2 * Earth.WGS84_WIE * np.cos(pvapre_.pos[0]) + pvapre_.vel[1] / rnh
        temp[2, 0] = -2 * pvapre_.vel[0] / rmh
        temp[2, 1] = -2 * (Earth.WGS84_WIE * np.cos(pvapre_.pos[0]) + pvapre_.vel[1] / rnh)
        F[StateID.V_ID:StateID.V_ID+3,StateID.V_ID:StateID.V_ID+3] = temp
        F[StateID.V_ID:StateID.V_ID+3,StateID.PHI_ID:StateID.PHI_ID+3] = RU.skewSymmetric(pvapre_.att.cbn @ accel)
        F[StateID.V_ID:StateID.V_ID+3,StateID.BA_ID:StateID.BA_ID+3] = pvapre_.att.cbn
        F[StateID.V_ID:StateID.V_ID+3,StateID.SA_ID:StateID.SA_ID+3] = pvapre_.att.cbn @ np.diag(accel)

        # 姿态误差
        # attitude error
        temp = np.zeros((3,3))
        temp[0, 0] = -Earth.WGS84_WIE * np.sin(pvapre_.pos[0]) / rmh
        temp[0, 2] = pvapre_.vel[1] / rnh / rnh
        temp[1, 2] = -pvapre_.vel[0] / rmh / rmh
        temp[2, 0] = -Earth.WGS84_WIE * np.cos(pvapre_.pos[0]) / rmh - pvapre_.vel[1] / rmh / rnh / np.power(np.cos(pvapre_.pos[0]), 2)
        temp[2, 2] = -pvapre_.vel[1] * np.tan(pvapre_.pos[0]) / rnh / rnh
        F[StateID.PHI_ID:StateID.PHI_ID+3,StateID.P_ID:StateID.P_ID+3] = temp
        temp = np.zeros((3,3))
        temp[0, 1] = 1 / rnh
        temp[1, 0] = -1 / rmh
        temp[2, 1] = -np.tan(pvapre_.pos[0]) / rnh
        F[StateID.PHI_ID:StateID.PHI_ID+3,StateID.V_ID:StateID.V_ID+3] = temp
        F[StateID.PHI_ID:StateID.PHI_ID+3,StateID.PHI_ID:StateID.PHI_ID+3] = -RU.skewSymmetric(wie_n + wen_n)
        F[StateID.PHI_ID:StateID.PHI_ID+3,StateID.BG_ID:StateID.BG_ID+3] = -pvapre_.att.cbn
        F[StateID.PHI_ID:StateID.PHI_ID+3,StateID.SG_ID:StateID.SG_ID+3] = -pvapre_.att.cbn @ np.diag(omega)

        # IMU零偏误差和比例因子误差，建模成一阶高斯-马尔科夫过程
        # imu bias error and scale error, modeled as the first-order Gauss-Markov process
        F[StateID.BG_ID:StateID.BG_ID+3,StateID.BG_ID:StateID.BG_ID+3] = -1 / self.options_.imunoise.corr_time * np.identity(3)
        F[StateID.BA_ID:StateID.BA_ID+3,StateID.BA_ID:StateID.BA_ID+3] = -1 / self.options_.imunoise.corr_time * np.identity(3)
        F[StateID.SG_ID:StateID.SG_ID+3,StateID.SG_ID:StateID.SG_ID+3] = -1 / self.options_.imunoise.corr_time * np.identity(3)
        F[StateID.SA_ID:StateID.SA_ID+3,StateID.SA_ID:StateID.SA_ID+3] = -1 / self.options_.imunoise.corr_time * np.identity(3)

        # 系统噪声驱动矩阵
        # system noise driven matrix
        G[StateID.V_ID:StateID.V_ID+3,NoiseID.VRW_ID:NoiseID.VRW_ID+3] =  pvapre_.att.cbn
        G[StateID.PHI_ID:StateID.PHI_ID+3,NoiseID.ARW_ID:NoiseID.ARW_ID+3] =  pvapre_.att.cbn
        G[StateID.BG_ID:StateID.BG_ID+3,NoiseID.BGSTD_ID:NoiseID.BGSTD_ID+3] = np.identity(3)
        G[StateID.BA_ID:StateID.BA_ID+3,NoiseID.BASTD_ID:NoiseID.BASTD_ID+3] = np.identity(3)
        G[StateID.SG_ID:StateID.SG_ID+3,NoiseID.SGSTD_ID:NoiseID.SGSTD_ID+3] = np.identity(3)
        G[StateID.SA_ID:StateID.SA_ID+3,NoiseID.SASTD_ID:NoiseID.SASTD_ID+3] = np.identity(3)

        # 状态转移矩阵
        # compute the state transition matrix
        Phi = Phi + F * imucur.dt
        
        # 计算系统传播噪声
        # compute system propagation noise
        Qd = G @ self.Qc_ @ G.T * imucur.dt
        Qd = (Phi @ Qd @ Phi.T + Qd) / 2
        self.accumulateMHEPropagation(Phi, Qd)
        
        # EKF预测传播系统协方差和系统误差状态
        # do EKF predict to propagate covariance and error state
        self.EKFPredict(Phi, Qd)

    def gnssUpdate(self, gnssdata:GNSS):
        # IMU位置转到GNSS天线相位中心位置
        # convert IMU position to GNSS antenna phase center position
        Dr_inv = Earth.DRi(self.pvacur_.pos)
        Dr = Earth.DR(self.pvacur_.pos)
        antenna_pos = self.pvacur_.pos + Dr_inv @ self. pvacur_.att.cbn @ self.options_.antlever
        
        # GNSS位置测量新息
        # compute GNSS position innovation
        dz = Dr @ (antenna_pos - gnssdata.blh)
        
        # 构造GNSS位置观测矩阵
        # construct GNSS position measurement matrix
        H_gnsspos = np.zeros((3, self.Cov_.shape[0]))
        H_gnsspos[0:3,StateID.P_ID:StateID.P_ID+3] = np.identity(3)
        H_gnsspos[0:3,StateID.PHI_ID:StateID.PHI_ID+3] = RU.skewSymmetric(self.pvacur_.att.cbn @ self.options_.antlever)
        
        # 位置观测噪声阵
        # construct measurement noise matrix
        R_gnsspos = np.diag(np.multiply(gnssdata.std, gnssdata.std))
        
        # EKF更新协方差和误差状态
        # do EKF update to update covariance and error state
        dz = dz.reshape(3, 1)
        self.EKFUpdate(dz, H_gnsspos, R_gnsspos)

        # GNSS更新之后设置为不可用
        # Set GNSS invalid after update
        self.gnssdata_.isvalid = False

    def mheUpdate(self, gnssdata:GNSS):
        if self.mhe_engine_ is None:
            return
        residual_blocks = []
        jacobian_blocks = []
        noise_blocks = []
        gnss_available = bool(getattr(gnssdata, "available", True))
        if gnss_available:
            dz, H_gnsspos, R_gnsspos = self._build_gnss_measurement_for_state(self.getNavState(), gnssdata)
            residual_blocks.append(dz)
            jacobian_blocks.append(H_gnsspos)
            noise_blocks.append(R_gnsspos)

        has_zupt = self.isZeroVelocityUpdateDue(gnssdata.time)
        if has_zupt:
            dz_zupt, H_zupt, R_zupt = self.buildZeroVelocityMeasurement()
            residual_blocks.append(dz_zupt)
            jacobian_blocks.append(H_zupt)
            noise_blocks.append(R_zupt)
            self.zupt_last_time_ = float(gnssdata.time)
            self.zupt_update_count_ += 1

        if len(residual_blocks) > 0:
            residual = np.vstack(residual_blocks)
            jacobian = np.vstack(jacobian_blocks)
            measurement_noise = np.zeros((residual.shape[0], residual.shape[0]))
            offset = 0
            for block in noise_blocks:
                dim = block.shape[0]
                measurement_noise[offset:offset + dim, offset:offset + dim] = block
                offset += dim
        else:
            residual = None
            jacobian = None
            measurement_noise = None

        delay_placeholder = bool(getattr(gnssdata, "delay_placeholder", False))
        solve_factor = not (delay_placeholder and (not gnss_available) and (not has_zupt))
        success, mhe_dx, mhe_cov = self.mhe_engine_.add_gnss_factor_cpp(
            gnssdata.time,
            self.Cov_.copy(),
            self.mhe_phiacc_.copy(),
            self.mhe_qacc_.copy(),
            residual,
            jacobian,
            measurement_noise,
            has_gnss=gnss_available,
            has_zupt=has_zupt,
            node_state=self.getNavState(),
            imu_segment=self.imu_segment_,
            solve=solve_factor,
        )
        if success:
            self.dx_ = np.array(mhe_dx, dtype=float).reshape(-1, 1)
            if mhe_cov is not None and mhe_cov.shape == self.Cov_.shape and np.all(np.isfinite(mhe_cov)):
                self.Cov_ = 0.5 * (mhe_cov + mhe_cov.T)
            self.stateFeedback()
        elif gnss_available:
            # Fallback only has a meaningful EKF form when GNSS is present.
            Dr_inv = Earth.DRi(self.pvacur_.pos)
            Dr = Earth.DR(self.pvacur_.pos)
            antenna_pos = self.pvacur_.pos + Dr_inv @ self.pvacur_.att.cbn @ self.options_.antlever
            dz = Dr @ (antenna_pos - gnssdata.blh)
            H_gnsspos = np.zeros((3, self.Cov_.shape[0]))
            H_gnsspos[0:3, StateID.P_ID:StateID.P_ID + 3] = np.identity(3)
            H_gnsspos[0:3, StateID.PHI_ID:StateID.PHI_ID + 3] = RU.skewSymmetric(
                self.pvacur_.att.cbn @ self.options_.antlever
            )
            R_gnsspos = np.diag(np.multiply(gnssdata.std, gnssdata.std))
            self.EKFUpdate(dz.reshape(3, 1), H_gnsspos, R_gnsspos)
            self.stateFeedback()
        self.resetMHEPropagation()
        self.imu_segment_ = []
        self.gnssdata_.isvalid = False

    def mheDelayedGnssUpdate(self, gnssdata: GNSS, current_time=None):
        if self.mhe_engine_ is None:
            return "no_engine", None
        measurement_time = float(getattr(gnssdata, "measurement_time", gnssdata.time))
        node_state = self.mhe_engine_.get_cpp_factor_node_state(measurement_time)
        if node_state is None:
            return "dropped_out_of_window", None

        dz, H_gnsspos, R_gnsspos = self._build_gnss_measurement_for_state(node_state, gnssdata)
        success, mhe_dx, mhe_cov, terminal_state, factor_index = self.mhe_engine_.update_delayed_gnss_factor_cpp(
            measurement_time,
            dz,
            H_gnsspos,
            R_gnsspos,
        )
        if not success:
            return "solve_failed", factor_index

        if mhe_cov is not None and mhe_cov.shape == self.Cov_.shape and np.all(np.isfinite(mhe_cov)):
            self.Cov_ = 0.5 * (mhe_cov + mhe_cov.T)
        if terminal_state is not None:
            terminal_time = self.mhe_engine_.get_cpp_terminal_time()
            self._set_current_state_from_navstate(terminal_state)
            if np.isfinite(terminal_time):
                self.timestamp_ = float(terminal_time)
            self.pvapre_ = self.pvacur_
            self.dx_[:, :] = 0
        else:
            self.dx_ = np.array(mhe_dx, dtype=float).reshape(-1, 1)
            self.stateFeedback()
        return "accepted", factor_index

    def _stateFeedbackMHE(self, delta: np.ndarray):
        d = np.array(delta, dtype=float).reshape(-1)

        delta_r = d[StateID.P_ID:StateID.P_ID + 3]
        Dr_inv = Earth.DRi(self.pvacur_.pos)
        self.pvacur_.pos += Dr_inv @ delta_r

        delta_v = d[StateID.V_ID:StateID.V_ID + 3]
        self.pvacur_.vel += delta_v

        delta_phi = d[StateID.PHI_ID:StateID.PHI_ID + 3]
        qpn = RU.rotvec2quaternion(delta_phi)
        qqq = Rotation.from_quat(qpn) * Rotation.from_quat(self.pvacur_.att.qbn)
        self.pvacur_.att.qbn = qqq.as_quat()
        self.pvacur_.att.cbn = RU.quaternion2matrix(self.pvacur_.att.qbn)
        self.pvacur_.att.euler = RU.matrix2euler(self.pvacur_.att.cbn)

        self.imuerror_.gyrbias += d[StateID.BG_ID:StateID.BG_ID + 3]
        self.imuerror_.accbias += d[StateID.BA_ID:StateID.BA_ID + 3]
        self.imuerror_.gyrscale += d[StateID.SG_ID:StateID.SG_ID + 3]
        self.imuerror_.accscale += d[StateID.SA_ID:StateID.SA_ID + 3]

        self.dx_ = d.reshape(-1, 1)
        self.dx_[:, :] = 0

    def resetMHEPropagation(self):
        self.mhe_phiacc_ = np.identity(GIEngine.RANK)
        self.mhe_qacc_ = np.zeros((GIEngine.RANK, GIEngine.RANK))

    def accumulateMHEPropagation(self, Phi, Qd):
        if self.options_.mode.upper() != "MHE":
            return
        self.mhe_qacc_ = Phi @ self.mhe_qacc_ @ Phi.T + Qd
        self.mhe_qacc_ = 0.5 * (self.mhe_qacc_ + self.mhe_qacc_.T)
        self.mhe_phiacc_ = Phi @ self.mhe_phiacc_
          
    def isToUpdate(self, imutime1:float, imutime2:float, updatetime:float) -> int:
        if np.abs(imutime1 - updatetime) < GIEngine.TIME_ALIGN_ERR :
            # 更新时间靠近imutime1
            # updatetime is near to imutime1
            return 1
        elif np.abs(imutime2 - updatetime) <= GIEngine.TIME_ALIGN_ERR :
            # 更新时间靠近imutime2
            # updatetime is near to imutime2
            return 2
        elif imutime1 < updatetime and updatetime < imutime2 :
            # 更新时间在imutime1和imutime2之间, 但不靠近任何一个
            # updatetime is between imutime1 and imutime2, but not near to either
            return 3
        else:
            # 更新时间不在imutimt1和imutime2之间，且不靠近任何一个
            # updatetime is not bewteen imutime1 and imutime2, and not near to either.
            return 0
        
    def EKFPredict(self, Phi, Qd):
        # assert Phi.shape[0] == self.Cov_.shape[0]
        # assert Qd.shape[0] == self.Cov_.shape[0]
        
        # 传播系统协方差和误差状态
        # propagate system covariance and error state
        self.Cov_ = Phi @ self.Cov_ @ Phi.transpose() + Qd
        self.dx_  = Phi @ self.dx_

    def EKFUpdate(self, dz:np.ndarray, H:np.ndarray, R:np.ndarray):
        assert  H.shape[1] == self.Cov_.shape[0]
        assert  dz.shape[0] == H.shape[0]
        assert  dz.shape[0] == R.shape[0]
        # assert  dz.shape[1] == 1

        # 计算Kalman增益
        # compute Kalman Gain
        temp =  H @ self.Cov_ @ H.transpose() + R
        K =  self.Cov_ @ H.transpose() @ np.linalg.inv(temp)

        # 更新系统误差状态和协方差
        # update system error state and covariance
        I = np.identity(self.Cov_.shape[0])
        I = I - K @ H
        
        # 如果每次更新后都进行状态反馈，则更新前dx_一直为0，下式可以简化为：dx_ = K * dz;
        # if state feedback is performed after every update, dx_ is always zero before the update
        # the following formula can be simplified as : dx_ = K * dz;
        self.dx_  = self.dx_ + K @ (dz - H @ self.dx_)
        self.Cov_ = I @ self.Cov_ @ I.transpose() + K @ R @ K.transpose()

    def stateFeedback(self):
        # 位置误差反馈
        # posisiton error feedback
        delta_r = np.concatenate(self.dx_[StateID.P_ID:StateID.P_ID+3,0:1])
        Dr_inv = Earth.DRi(self.pvacur_.pos)
        self.pvacur_.pos -= Dr_inv @ delta_r

        # 速度误差反馈
        # velocity error feedback
        vectemp = np.concatenate(self.dx_[StateID.V_ID:StateID.V_ID+3,0:1])
        self.pvacur_.vel -= vectemp

        # 姿态误差反馈
        # attitude error feedback
        vectemp = np.concatenate(self.dx_[StateID.PHI_ID:StateID.PHI_ID+3,0:1])
        qpn = RU.rotvec2quaternion(vectemp)
        qqq = Rotation.from_quat(qpn) * Rotation.from_quat(self.pvacur_.att.qbn)
        self.pvacur_.att.qbn = qqq.as_quat()
        self.pvacur_.att.cbn = RU.quaternion2matrix(self.pvacur_.att.qbn)
        self.pvacur_.att.euler = RU.matrix2euler(self.pvacur_.att.cbn)

        # IMU零偏误差反馈
        # IMU bias error feedback
        vectemp = np.concatenate(self.dx_[StateID.BG_ID:StateID.BG_ID+3,0:1])
        self.imuerror_.gyrbias += vectemp
        vectemp = np.concatenate(self.dx_[StateID.BA_ID:StateID.BA_ID+3,0:1])
        self.imuerror_.accbias += vectemp

        # IMU比例因子误差反馈
        # IMU sacle error feedback
        vectemp = np.concatenate(self.dx_[StateID.SG_ID:StateID.SG_ID+3,0:1])
        self.imuerror_.gyrscale += vectemp
        vectemp = np.concatenate(self.dx_[StateID.SA_ID:StateID.SA_ID+3,0:1])
        self.imuerror_.accscale += vectemp

        # 误差状态反馈到系统状态后,将误差状态清零
        # set 'dx' to zero after feedback error state to system state
        self.dx_[:, :] = 0

    def updateZeroVelocityDetector(self, imu: IMU):
        if not self.options_.zupt.enable:
            self.zupt_is_stationary_ = False
            return
        dt = float(getattr(imu, "dt", 0.0))
        if dt <= 0.0 or not np.isfinite(dt):
            return
        gyro = np.asarray(imu.dtheta, dtype=float) / dt
        accel = np.asarray(imu.dvel, dtype=float) / dt
        if not (np.all(np.isfinite(gyro)) and np.all(np.isfinite(accel))):
            return

        self.zupt_window_.append((float(imu.time), gyro, accel))
        if len(self.zupt_window_) < self.zupt_window_.maxlen:
            self.zupt_is_stationary_ = False
            return

        gyro_arr = np.vstack([item[1] for item in self.zupt_window_])
        accel_arr = np.vstack([item[2] for item in self.zupt_window_])
        gyro_norm = np.linalg.norm(gyro_arr, axis=1)
        accel_norm = np.linalg.norm(accel_arr, axis=1)
        zupt = self.options_.zupt
        self.zupt_is_stationary_ = bool(
            np.mean(gyro_norm) <= zupt.gyro_mean_threshold
            and np.std(gyro_norm) <= zupt.gyro_std_threshold
            and np.std(accel_norm) <= zupt.acc_norm_std_threshold
            and abs(np.mean(accel_norm) - 9.80665) <= zupt.acc_norm_mean_threshold
        )

    def isZeroVelocityUpdateDue(self, time_value=None):
        if not self.options_.zupt.enable or not self.zupt_is_stationary_:
            return False
        t = float(self.timestamp_ if time_value is None else time_value)
        return (t - self.zupt_last_time_) >= float(self.options_.zupt.min_interval)

    def buildZeroVelocityMeasurement(self):
        dz = np.asarray(self.pvacur_.vel, dtype=float).reshape(3, 1)
        H = np.zeros((3, self.Cov_.shape[0]))
        H[:, StateID.V_ID:StateID.V_ID + 3] = np.identity(3)
        R = np.diag(np.square(np.asarray(self.options_.zupt.vel_std, dtype=float)))
        return dz, H, R

    def tryZeroVelocityUpdate(self):
        if not self.isZeroVelocityUpdateDue():
            return False
        dz, H, R = self.buildZeroVelocityMeasurement()
        self.EKFUpdate(dz, H, R)
        self.stateFeedback()
        self.zupt_last_time_ = float(self.timestamp_)
        self.zupt_update_count_ += 1
        return True

    def addImuData(self, imu:IMU, compensate = False ):
        i = self.imucur_
        self.imupre_ = i
        self.imucur_ = GIEngine._clone_imu(imu)
        self.updateZeroVelocityDetector(self.imucur_)
        self._imu_index += 1
        try:
            self.imucur_.idx = self._imu_index
        except Exception:
            pass
        if self.options_.mode.upper() == "MHE":
            self.imu_segment_.append(GIEngine._clone_imu(self.imucur_))
        if compensate:
            self.imucur_ = self.imuCompensate(self.imucur_)

    def addGnssData(self,gnss:GNSS):
        self._reset_gnss_optional_observations(gnss)
        self.gnssdata_ = gnss
        self.gnssdata_.isvalid = True

    def _reset_gnss_optional_observations(self, gnss: GNSS):
        return

    @staticmethod
    def imuInterpolate(imu1:IMU, imu2:IMU, timestamp:float, midimu:IMU,):
        if imu1.time > timestamp or imu2.time < timestamp:
            return
        lamda = (timestamp - imu1.time) / (imu2.time - imu1.time)
        midimu.time   = timestamp
        midimu.dtheta = imu2.dtheta * lamda
        midimu.dvel   = imu2.dvel * lamda
        midimu.dt     = timestamp - imu1.time
        imu2.dtheta = imu2.dtheta - midimu.dtheta
        imu2.dvel   = imu2.dvel - midimu.dvel
        imu2.dt     = imu2.dt - midimu.dt
        return imu2,midimu

    def timestamp(self) -> float:
        return self.timestamp_
    
    def getNavState(self) ->  NavState:
        state = NavState()
        state.pos = self.pvacur_.pos.copy()
        state.vel  = self.pvacur_.vel.copy()
        state.euler  = self.pvacur_.att.euler.copy()

        imuerror = ImuError()
        imuerror.gyrbias = self.imuerror_.gyrbias.copy()
        imuerror.accbias = self.imuerror_.accbias.copy()
        imuerror.gyrscale = self.imuerror_.gyrscale.copy()
        imuerror.accscale = self.imuerror_.accscale.copy()
        state.imuerror = imuerror
        return state
    
    def getCovariance(self) -> np.ndarray:
        return self.Cov_

    def consumeLastMheOptimizedEndState(self):
        if not self._last_mhe_end_opt_pending or self._last_mhe_end_opt_state is None:
            return None
        self._last_mhe_end_opt_pending = False
        return float(self._last_mhe_end_opt_timestamp), self._last_mhe_end_opt_state

    def consumeLastMheWindowOptStates(self):
        if not self._last_mhe_window_opt_states_pending or self._last_mhe_window_opt_states is None:
            return None
        self._last_mhe_window_opt_states_pending = False
        return [
            (float(t), GIEngine._clone_navstate(state))
            for t, state in self._last_mhe_window_opt_states
        ]

    def setAuxPropState(self, timestamp: float, state: NavState):
        self._aux_prop_timestamp = float(timestamp)
        self._aux_prop_state = GIEngine._clone_navstate(state)

    def clearAuxPropState(self):
        self._aux_prop_timestamp = None
        self._aux_prop_state = None

    def getAuxPropState(self):
        if self._aux_prop_state is None or self._aux_prop_timestamp is None:
            return None
        return float(self._aux_prop_timestamp), GIEngine._clone_navstate(self._aux_prop_state)


