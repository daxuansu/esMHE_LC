import numpy as np
import os
import sys
cur_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(cur_dir, '..')
sys.path.append(src_dir)

from common.angle import Angle

class Attitude:
    def __init__(self):
        self.qbn = np.zeros(4)
        self.cbn = np.zeros((3,3))
        self.euler = np.zeros(3)

class PVA:
    def __init__(self):
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.att = Attitude()

class ImuError:
    def __init__(self):
        self.gyrbias = np.zeros(3)
        self.accbias = np.zeros(3)
        self.gyrscale = np.zeros(3)
        self.accscale=  np.zeros(3)

class NavState:
    def __init__(self):
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.euler = np.zeros(3)
        self.imuerror = ImuError()

class ImuNoise:
    def __init__(self):
        self.gyr_arw = np.zeros(3)
        self.acc_vrw = np.zeros(3)
        self.gyrbias_std = np.zeros(3)
        self.accbias_std = np.zeros(3)
        self.gyrscale_std = np.zeros(3)
        self.accscale_std = np.zeros(3)
        self.corr_time = 0.0

class MHEOptions:
    def __init__(self):
        self.window_size = 5
        self.max_nfev = 5
        self.solver_ftol = 1e-6
        self.solver_xtol = 1e-6
        self.solver_gtol = 1e-6
        self.dyn_residual_mode = "nonlinear_defect"
        self.prior_scale = 1.0
        self.gnss_scale = 1.0
        self.dyn_scale = 1.0
        self.output_node_lag = 0

        self.arrival_cost = True
        self.arrival_min_std = 1e-6

        self.dyn_pos_std = np.array([0.5, 0.5, 1.0])
        self.dyn_vel_std = np.array([0.2, 0.2, 0.2])
        self.dyn_att_std = np.array([0.5, 0.5, 1.0]) * Angle.D2R

        self.prior_pos_std = np.array([1.0, 1.0, 2.0])
        self.prior_vel_std = np.array([0.5, 0.5, 0.5])
        self.prior_att_std = np.array([1.0, 1.0, 2.0]) * Angle.D2R
        self.prior_bg_std = np.array([1.0, 1.0, 1.0]) * Angle.D2R / 3600.0
        self.prior_ba_std = np.array([100.0, 100.0, 100.0]) * 1e-5
        self.prior_scale_std = np.array([100.0, 100.0, 100.0]) * 1e-6

        self.rw_bg_std = np.array([0.02, 0.02, 0.02]) * Angle.D2R / 3600.0
        self.rw_ba_std = np.array([10.0, 10.0, 10.0]) * 1e-5
        self.rw_scale_std = np.array([10.0, 10.0, 10.0]) * 1e-6

        self.gnss_pos_std_scale = np.array([1.0, 1.0, 1.0])
        self.gnss_pos_std_floor = np.array([0.005, 0.005, 0.01])

class ZUPTOptions:
    def __init__(self):
        self.enable = False
        self.window_size = 40
        self.min_interval = 1.0
        self.gyro_mean_threshold = 0.02
        self.gyro_std_threshold = 0.01
        self.acc_norm_std_threshold = 0.25
        self.acc_norm_mean_threshold = 0.5
        self.vel_std = np.array([0.03, 0.03, 0.03])

class GNSSDelayOptions:
    def __init__(self):
        self.enable = False
        self.delay_steps = 0
        self.kf_mode = "naive"

class GINSOptions:
    def __init__(self):
        self.mode = "KF"

        # 鍒濆鐘舵€佸拰鐘舵€佹爣鍑嗗樊
        # initial state and state standard deviation
        self.initstate = NavState()
        self.initstate_std = NavState()

        # IMU鍣０鍙傛暟
        # imu noise parameters
        self.imunoise = ImuNoise()

        # MHE鍙傛暟
        # MHE options
        self.mhe = MHEOptions()

        # Zero velocity update options
        self.zupt = ZUPTOptions()

        # Delayed GNSS input experiment options
        self.gnss_delay = GNSSDelayOptions()
        
        # 瀹夎鍙傛暟
        # install parameters
        self.antlever = np.zeros(3)
    
    def print_options(self):
        print("---------------KF-GINS Options:---------------")
        print(f" - Mode: {self.mode}")

        # 鎵撳嵃鍒濆鐘舵€?        # print initial state
        print(" - Initial State: ")
        print(f"\t- initial position: [{self.initstate.pos[0] * Angle.R2D:.12f}  {self.initstate.pos[1] * Angle.R2D:.12f}  {self.initstate.pos[2]:.6f}] [deg, deg, m]")
        print(f"\t- initial velocity: {self.initstate.vel} [m/s]")
        print(f"\t- initial attitude: {self.initstate.euler * Angle.R2D} [deg]")
        print(f"\t- initial gyrbias : {self.initstate.imuerror.gyrbias * Angle.R2D * 3600} [deg/h]")
        print(f"\t- initial accbias : {self.initstate.imuerror.accbias * 1e5} [mGal]")
        print(f"\t- initial gyrscale: {self.initstate.imuerror.gyrscale * 1e6} [ppm]")
        print(f"\t- initial accscale: {self.initstate.imuerror.accscale * 1e6} [ppm]")

        # 鎵撳嵃鍒濆鐘舵€佹爣鍑嗗樊
        # print initial state STD
        print(" - Initial State STD: ")
        print(f"\t- initial position std: {self.initstate_std.pos} [m]")
        print(f"\t- initial velocity std: {self.initstate_std.vel} [m/s]")
        print(f"\t- initial attitude std: {self.initstate_std.euler * Angle.R2D} [deg]")
        print(f"\t- initial gyrbias std: {self.initstate_std.imuerror.gyrbias * Angle.R2D * 3600} [deg/h]")
        print(f"\t- initial accbias std: {self.initstate_std.imuerror.accbias * 1e5} [mGal]")
        print(f"\t- initial gyrscale std: {self.initstate_std.imuerror.gyrscale * 1e6} [ppm]")
        print(f"\t- initial accscale std: {self.initstate_std.imuerror.accscale * 1e6} [ppm]")

        # 鎵撳嵃IMU鍣０鍙傛暟
        # print IMU noise parameters
        print(" - IMU noise: ")
        print(f"\t- arw: {self.imunoise.gyr_arw * Angle.R2D * 60} [deg/sqrt(h)]")
        print(f"\t- vrw: {self.imunoise.acc_vrw * 60} [m/s/sqrt(h)]")
        print(f"\t- gyrbias  std: {self.imunoise.gyrbias_std * Angle.R2D * 3600} [deg/h]")
        print(f"\t- accbias  std: {self.imunoise.accbias_std * 1e5} [mGal]")
        print(f"\t- gyrscale std: {self.imunoise.gyrscale_std * 1e6} [ppm]")
        print(f"\t- accscale std: {self.imunoise.accscale_std * 1e6} [ppm]")
        print(f"\t- correlation time: {self.imunoise.corr_time / 3600.0} [h]")

        # 鎵撳嵃GNSS澶╃嚎鏉嗚噦
        # print GNSS antenna leverarm
        print(f" - Antenna leverarm: {self.antlever} [m]\n")

        if self.mode.upper() == "MHE":
            print(" - MHE Options: ")
            print(f"\t- window size: {self.mhe.window_size}")
            print(f"\t- max_nfev: {self.mhe.max_nfev}")
            print(f"\t- solver tol(ftol, xtol, gtol): ({self.mhe.solver_ftol}, {self.mhe.solver_xtol}, {self.mhe.solver_gtol})")
            print(f"\t- dyn residual mode: {self.mhe.dyn_residual_mode}")
            print("\t- weighting: covariance-based (prior Cov/Schur, dyn Qacc, GNSS std)")
            print(f"\t- output node lag: {self.mhe.output_node_lag}")
        if self.zupt.enable:
            print(" - ZUPT Options: ")
            print(f"\t- window size: {self.zupt.window_size}")
            print(f"\t- min interval: {self.zupt.min_interval} [s]")
            print(f"\t- vel std: {self.zupt.vel_std} [m/s]")
