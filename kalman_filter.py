

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np


# Chi-squared 99th-percentile gate threshold for a 3-DOF innovation.
# Measurements with squared Mahalanobis distance above this are outliers.
_GATE_CHI2_99_3DOF: float = 11.345


class KalmanGimbalTracker:
  

    def __init__(
        self,
        dt: float = 0.02,
        jerk_std: float = 4.0,          
        measure_std: float = 0.3,
        prediction_horizon: float = 0.0,
        alpha: float = 0.05,
        alpha_omega: float = 0.20,
        gate_threshold: float = _GATE_CHI2_99_3DOF,
    ) -> None:
        self.dt                = dt
        self.prediction_horizon = prediction_horizon
        self.alpha             = alpha
        self.alpha_omega       = alpha_omega
        self.gate_threshold    = gate_threshold

        n, m = 9, 3
        dt2  = dt ** 2

        # ── Constant-acceleration state transition ──────────────────────
        self.F = np.eye(n)
        for i in range(3):
            self.F[i,     i + 3] = dt
            self.F[i,     i + 6] = 0.5 * dt2
            self.F[i + 3, i + 6] = dt

        # ── Observation: position only ──────────────────────────────────
        self.H = np.zeros((m, n))
        self.H[:, :3] = np.eye(3)

        # ── DWNA process noise: driven by jerk ─────────────────────────
        q  = jerk_std ** 2
        d  = dt
        d2 = dt ** 2
        d3 = dt ** 3
        d4 = dt ** 4
        d5 = dt ** 5
        Q1 = np.array([
            [d5 / 20, d4 / 8,  d3 / 6],
            [d4 / 8,  d3 / 3,  d2 / 2],
            [d3 / 6,  d2 / 2,  d     ],
        ]) * q
        self.Q_base = np.zeros((n, n))
        for ax in range(3):
            idx = [ax, ax + 3, ax + 6]
            for i, ii in enumerate(idx):
                for j, jj in enumerate(idx):
                    self.Q_base[ii, jj] = Q1[i, j]
        self.Q = self.Q_base.copy()

        self.R = (measure_std ** 2) * np.eye(m)

        self._n = n
        self._x = np.zeros(n)
        self._P = np.eye(n) * 100          
        self._innovation_cov = np.eye(m)

        # ── Turn-rate EMA state — persists across calls ─────────────────
        self._omega_smooth = 0.0

        # ── Diagnostics ─────────────────────────────────────────────────
        self._last_gated: bool  = False    
        self._gate_count:  int  = 0        
        self._total_count: int  = 0        

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, initial_pos=None):
        """Reinitialise filter state."""
        self._x              = np.zeros(self._n)
        if initial_pos is not None:
            self._x[:3] = initial_pos
        self._P              = np.eye(self._n) * 100
        self._innovation_cov = np.eye(3)
        self._omega_smooth   = 0.0
        self._last_gated     = False
        self._gate_count     = 0

    def update(self, obs_pos):
        
        self._total_count += 1

        # ── Predict ────────────────────────────────────────────────────
        x_pred = self.F @ self._x
        P_pred = self.F @ self._P @ self.F.T + self.Q

        # ── Innovation & innovation covariance ─────────────────────────
        innovation = obs_pos - self.H @ x_pred
        S          = self.H @ P_pred @ self.H.T + self.R
        S_inv      = np.linalg.inv(S)

        # ── FIX 3: Mahalanobis gating ──────────────────────────────────
        mahal_sq = float(innovation @ S_inv @ innovation)
        if mahal_sq <= self.gate_threshold:
            # Valid measurement — full EKF update
            K   = P_pred @ self.H.T @ S_inv
            IKH = np.eye(self._n) - K @ self.H

            self._x = x_pred + K @ innovation

           
            self._P = IKH @ P_pred @ IKH.T + K @ self.R @ K.T

            self._last_gated = False

            
            if self.alpha > 0:
                outer = np.outer(innovation, innovation)
                self._innovation_cov = (
                    (1 - self.alpha) * self._innovation_cov + self.alpha * outer
                )
                expected_trace = np.trace(S)
                actual_trace   = np.trace(self._innovation_cov)
                # FIX 2: lower bound 0.5 lets Q shrink during calm flight
                ratio   = np.clip(
                    actual_trace / (expected_trace + 1e-10),
                    0.5,    # was 1.0 — prevented Q from ever relaxing
                    4.0,
                )
                self.Q  = self.Q_base * ratio

        else:
            # Outlier — predict-only (do not corrupt state with bad GPS)
            self._x          = x_pred
            self._P          = P_pred
            self._last_gated = True
            self._gate_count += 1

        # ── Forward predict to compensate for latency ──────────────────
        tau = self.prediction_horizon
        if tau > 0:
            pos_now = self._coordinated_turn_predict(self._x, tau)
        else:
            pos_now = self._x[:3]

        return self._cartesian_to_gimbal(pos_now)

    # ------------------------------------------------------------------
    # Coordinated Turn Forward Prediction (instance method)
    # ------------------------------------------------------------------

    def _coordinated_turn_predict(self, x: np.ndarray, tau: float) -> np.ndarray:
        
        pos = x[:3].copy()
        vel = x[3:6]
        acc = x[6:9]

        vx, vy = vel[0], vel[1]
        ax, ay = acc[0], acc[1]

        speed_sq  = vx ** 2 + vy ** 2
        cross     = vx * ay - vy * ax          # z-component of v × a
        raw_omega = cross / speed_sq if speed_sq > 0.5 else 0.0

        # EMA smoothing — persists via self._omega_smooth
        self._omega_smooth = (
            (1 - self.alpha_omega) * self._omega_smooth
            + self.alpha_omega * raw_omega
        )
        omega = self._omega_smooth

        # Horizontal arc prediction
        if abs(omega) > 5e-3:
            s  = np.sin(omega * tau)
            c  = np.cos(omega * tau)
            so = s         / omega     # sin(ωτ)/ω
            co = (1.0 - c) / omega     # (1−cos(ωτ))/ω
            pos[0] += so * vx - co * vy
            pos[1] += co * vx + so * vy
        else:
            # Near-straight flight: standard quadratic
            pos[0] += vx * tau + 0.5 * ax * tau ** 2
            pos[1] += vy * tau + 0.5 * ay * tau ** 2

        # Vertical: always quadratic (no turn in Z)
        pos[2] += vel[2] * tau + 0.5 * acc[2] * tau ** 2

        return pos

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cartesian_to_gimbal(pos):
        x, y, z = pos[:3]
        dist_xy  = np.sqrt(x ** 2 + y ** 2) + 1e-8
        pan      = np.arctan2(y, x)
        tilt     = np.arctan2(z, dist_xy)
        return float(pan), float(tilt)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> np.ndarray:
        return self._x.copy()

    @property
    def velocity(self) -> np.ndarray:
        return self._x[3:6].copy()

    @property
    def acceleration(self) -> np.ndarray:
       return self._x[6:9].copy()

    @property
    def turn_rate(self) -> float:
        return float(self._omega_smooth)

    @property
    def last_gated(self) -> bool:
        return self._last_gated

    @property
    def gate_count(self) -> int:
        return self._gate_count


    @property
    def lock_pct(self):
        if self._total_count == 0:
            return 100.0
        return 100.0 * (1.0 - self._gate_count / float(self._total_count))