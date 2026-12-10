"""State-space LQR attitude controller."""
import numpy as np
import config as cfg
import control as ct
import matplotlib.pyplot as plt
from control.matlab import ss, tf, ctrb, obsv

def lqr_gains(Q, R):
    # --- Define Matrices ---

    # x = [θ, ω], u = τ, y = θ
    # state space: x˙ = Ax + Bu, y = Cx
    # C = [1, 0]
    # ω̇ = I⁻¹ * (τ - ω × Iω) (Euler's equation with quaternion kinematics)
    # equilibrium --> ω = 0 (no rotation)
        # ω̇ = I⁻¹ * τ
        # B = [0, I⁻¹]^T
        # θ̇ = ω
        # A = [[0, 1],[0, 0]]
    A = np.array([[0, 1],
                  [0, 0]])
    B = np.array([[0],
                  [1 / cfg.I[0, 0]]])
    C = np.array([[1, 0]])
    D = 0

    # Eigenvalues
    eigs = np.linalg.eigvals(A)
    # print(eigs)  # Both eigenvalues are 0 --> not asymptopically stable

    # Rank Test Controllability / Observability
    co = ctrb(A, B)
    ob = obsv(A, C)
    # print(np.linalg.matrix_rank(co),
    #       np.linalg.matrix_rank(ob)) # Both = 2: controllable & observable 

    # PBH Test Controllability / Observability
    for lam in eigs:
        PBH_c = np.hstack([lam * np.eye(2) - A, B])
        PBH_o = np.vstack([A - lam * np.eye(2), C])
        # print(np.linalg.matrix_rank(PBH_c), 
        #       np.linalg.matrix_rank(PBH_o))  # Both = 2: controllable & observable 

    # Transfer function
    sys = ss(A, B, C, D)
    G = tf(sys)
    # print(G)  # G = 389.8/s**2
    # There is no native pid function for Python

    # LQR (augmented with integral)
    A = np.array([[0, 1, 0],   # ∫θ̇ = θ
                  [0, 0, 1],   # θ̇
                  [0, 0, 0]])  # ω̇
    B = np.array([[0],
                  [0],
                  [1 / cfg.I[0, 0]]])
    C = np.array([[0, 1, 0]])

    # Compute LQR gain
    K, S, E = ct.lqr(A, B, Q, R)

    # print("Gain K:\n", K)
    # print("Closed-loop poles E:\n", E)

    # print(E)  # [-0.77594506 -4.62872949 -4.85376136]

    # Bode Plot
    L = ct.ss(A, B, K, 0)
    # plt.figure()
    # ct.bode_plot(L, omega=np.logspace(-2, 2, 500), dB=True, display_margins=True,
    #              title="LQR Bode Plot")
    # plt.savefig('bode', dpi=200)

    return A, B, K, S, E


def cascaded_lqr_controller(
    q_err_vec,
    omega,
    integral,
    K,
    omega_max=1,
    int_limit=np.deg2rad(20)
):
    """
    Cascaded LQR attitude controller with outer loop (attitude error -> rate command)
    and inner loop (rate error -> torque), plus integral action.

    """
    Ki, Kp, Kd = np.ravel(K)

    # τ = −(Ki·∫θ + Kp·θ + Kd·ω) = −Kd·(ω − ω_cmd) − Ki·∫θ        
    # ω_cmd = −(Kp/Kd)·θ

    # quaternion error --> angle (small angle approximation)
    theta = 2.0 * q_err_vec

    # OUTER LOOP
    omega_cmd = -(Kp / Kd) * theta

    # Rate saturation
    norm = np.linalg.norm(omega_cmd)
    if norm > omega_max:
        omega_cmd = omega_cmd / norm * omega_max

    # INNER LOOP
    # add integral to running total, only wihtin int_limit of the target (determined by testing)
    if np.linalg.norm(theta) < int_limit:
        integral += theta * cfg.DT

    tau = -Kd * (omega - omega_cmd) - Ki * integral

    return tau, omega_cmd, integral


class LQRController:
    # Must be in a class to keep memory for the integral term
    def __init__(self, K, int_limit):
        self.K = K.ravel()
        self.integral = np.zeros(3)  # running total of θ
        Ki, Kp, Kd = self.K
        self.int_limit = np.deg2rad(int_limit)       # integral turns on inside this angle
        self.omega_max = (Kp / Kd) * self.int_limit  # rate limit turns off inside the same angle

    def reset(self):
        self.integral = np.zeros(3)

    def __call__(self, q_err_vec, omega, I_ctrl):
        tau, omega_cmd, self.integral = cascaded_lqr_controller(q_err_vec, omega, 
                                                                self.integral, self.K, 
                                                                self.omega_max, self.int_limit)
        return tau, omega_cmd


if __name__ == "__main__":
    lqr_gains(Q = np.diag([200, 350, 30]), R=np.array([[1e5]]))
