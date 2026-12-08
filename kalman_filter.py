"""Sensor noise + steady-state Kalman filter (observer) for the LQR controller"""
import numpy as np
import config as cfg
import control as ct
from lqr_controller import LQRController

# Sensor noise
SIGMA_THETA = np.deg2rad(0.5)  # attitude from sun sensor + magnetometer [rad]
SIGMA_OMEGA = np.deg2rad(0.05)   # gyro (IMU) rotation rate [rad/s]

def kalman_gains(Qn, Rn):
    A = np.array([[0]])  # θ does not change on its own
    B = np.array([[1]])  # u = ω_gyro
    C = np.array([[1]])  # y = θ_meas
    G = np.array([[1]])  # Noise

    # Kalman filter gain
    L_k, P, E = ct.lqe(A, G, C, Qn, Rn)

    return A, B, C, L_k, P, E


class KalmanLQRController:
    def __init__(self, K, int_limit, Qn, Rn, use_filter=True):
        self.lqr = LQRController(K, int_limit)
        self.A, self.B, self.C, self.L_k, self.P, self.E = kalman_gains(Qn, Rn)
        self.rng = np.random.default_rng(42)
        self.use_filter = use_filter
        self.reset()

    def reset(self):
        self.lqr.reset()
        self.theta_hat = np.zeros(3)
        self.hist = dict(true=[], meas=[], est=[])  # saved for plot_estimate()

    def __call__(self, q_err_vec, omega, I_ctrl):
        theta_true = 2 * q_err_vec
        theta_meas = theta_true + SIGMA_THETA * self.rng.standard_normal(3)
        omega_meas = omega + SIGMA_OMEGA * self.rng.standard_normal(3)

        if not self.use_filter:
            theta_used = theta_meas
        else:
            # Kalman filter: θ̂' = A θ̂ + B ω_gyro + L (θ_meas - C θ̂)
            # use equation rather than augmented matrices to output theta directly for LQR controller
            theta_hat_dot = (self.A[0, 0] * self.theta_hat + self.B[0, 0] * omega_meas
                 + self.L_k[0, 0] * (theta_meas - self.C[0, 0] * self.theta_hat))
            self.theta_hat = self.theta_hat + theta_hat_dot * cfg.DT
            
            theta_used = self.theta_hat

        # Saved for plotting (must be in class in order to drop kalman directly into lqr)
        self.hist["true"].append(theta_true)
        self.hist["meas"].append(theta_meas)
        self.hist["est"].append(theta_used.copy())

        return self.lqr(theta_used / 2, omega_meas, I_ctrl)
