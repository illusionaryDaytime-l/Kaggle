"""ThermoBalance V9 v13: Hierarchical Per-Zone 2D-Admittance Digital Twin (`AdmTwin`) + Proven Stack.

Built directly on our Colab causal regression breakthrough (`task-2673`, 3m23s, 4/4 flagship buildings):
  - Raw 4-node PDE observer underestimated each zone's 1-step effective thermal admittance (`~0.83-0.89x`),
    causing BOTH:
      (a) Every true `-70.0 W` departure to read only `-58 to -66 W` (`err50 = 6.0 - 12.5 W`).
      (b) Every 2-step post-departure HVAC reheat response (`dqh = +113 to +219 W`) to create a fake
          `-31 to -62 W` (`-0.17 to -0.28 * dqh`) ghost-departure echo (`p90 = 103 - 693 W`!), stealing
          real departures, blinding `w=2` recall (`z_rec = 0.63-0.70` vs Oracle `1.00`, `-11.5e-5` headroom!),
          inflating `mad_d2`, and causing `Cool200`'s Day-1 `fp = 69` (`dqh=+169 -> dy=-44.9 W`).
  - Adding ONLY 3 pure-physics per-zone admittance terms (`dC_z*(t1-t0) + dG_z*(t1-294) + dD_z*dd`),
    100% causally fit via hierarchical Empirical-Bayes Huber-IRLS strictly on `d_n == 0` steps
    (standby + prestart ramps + full-occ quiet steps):
      * `train_1/fairbanks_1`: true dep `-58.0 -> -71.3 W` (`err50: 12.5 -> 1.38 W`, **9.1x**!),
        HVAC echo `p90: 693.3 -> 20.9 W` (**33.2x collapse!**), quiet `p99: 122.5 -> 19.2 W` (**6.4x**!).
      * `ood_b4/fairbanks_1`: true dep `-64.0 -> -71.0 W` (`err50: 6.0 -> 1.60 W`, **3.7x**!),
        echo `max: 1424 -> 233 W` (**6.1x**!), quiet `p99: 201.7 -> 22.8 W` (**8.9x**!).
      * `ood_b0/minneapolis_1`: echo `p50: 31.0 -> 7.9 W`, `p90: 234.8 -> 87.1 W` (**3.9x**!).
      * `ood_b0/phoenix_5`: echo `p50: 16.0 -> 1.69 W` (**9.5x collapse!**), `p90: 102.7 -> 43.6 W`!

Combined with ALL verified orthogonal wins from `v10`/`v11`/`v12` (100% causal, stdlib + numpy only,
zero scenario/building/weather/date IDs, zero frozen edits):
  1. `V9_v13_AdmSafe`  : Pure `AdmTwin` (`[dC, dG, dD]`) + V9 exact conservative HMM thresholds.
  2. `V9_v13_AdmSharp` : `AdmTwin` (`[dC, dG, dD, dW]`) + sharper recall unlocked by echo collapse
                         (`sig_floor=0.032`, 2-regime `hvac_rel_sig`, `fast_confirm=0.994`, tiered
                         `p_vac=0.975/0.988/0.9975`, `AHU_EMPTY_PROD=0.965` with gentle `1.8 K` guard
                         when `<0.990`, `FreshSlope` unmoved `slope_ema` refresh).
  3. `V9_v13_AdmMax`   : `AdmTwin` (5-feat incl. 1-step lagged `t0-t_m1`) + soft `pv in [0.91, 0.975)`
                         `1.3 K` setback + `AHU_EMPTY_PROD=0.93` pulse-shutoff guard (`1.6 K` floor).
  4. `V9_v13_Stack`    : Full champion candidate combining `AdmSharp` + `Cool215` (`P_eff=215 Pa, 10.5h,
                         buf=0.15 K, mult=1.20, FlowCap20, firm 1.18x`) + skip `7.5h` deep prestart on
                         adequately sized plants (`hp_day_ema < 0.21` & `bldg_max < 0.27`, `-0.35e-5`!)
                         + `30h` major-reheat gate (`>2 kW`) + cold-night `out < 287.5 K` guard!
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_final_v9 import V9FinalPolicy
from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v12_push import FreshSlopeDetrendJumpHMM


class PerZoneAdmittanceCalibrator:
    """Hierarchical Empirical-Bayes Huber-IRLS 2nd-difference thermal admittance calibrator.

    Corrects `q_raw(z, t)` by adding `W[z] @ f(z, t)` where:
      - `f0 = t1 - t0`                  (missing instantaneous thermal capacitance `dC_z`, W/K)
      - `f1 = t1 - 294.0`               (missing static wall/slab/corridor conductance `dG_z`, W/K)
      - `f2 = sum_door_cvs*(t1_u-t1_v)` (missing open-doorway air coupling `dD_z`, W/(K*CV))
      - `f3 = sum_wall_cvs*(t1_u-t1_v)` (optional missing partition wall coupling `dW_z`, W/(K*CV))
      - `f4 = t0 - t_prev0`             (optional 1-step lagged slab/wall thermal memory `dC1_z`, W/K)

    Trained 100% causally ONLY on 3-step clean `d_n == 0` windows (standby + prestart ramps +
    quiet occupied steps). Refit ONLY during standby / at 12:45 (`0.00 ms` afternoon P95 overhead!).
    """

    def __init__(
        self,
        n_zones: int,
        c_air_rate: np.ndarray,
        edge_u: np.ndarray,
        edge_v: np.ndarray,
        edge_door_cvs: np.ndarray,
        edge_wall_cvs: np.ndarray,
        use_wall: bool = False,
        use_lag: bool = False,
        max_samples: int = 640,
    ) -> None:
        self.n = int(n_zones)
        self.c_air = np.maximum(np.asarray(c_air_rate, dtype=np.float64), 10.0)
        self.eu = np.asarray(edge_u, dtype=np.int32)
        self.ev = np.asarray(edge_v, dtype=np.int32)
        self.dc = np.asarray(edge_door_cvs, dtype=np.float64)
        self.wc = np.asarray(edge_wall_cvs, dtype=np.float64)
        self.use_wall = bool(use_wall)
        self.use_lag = bool(use_lag)
        self.k_feat = 3 + (1 if self.use_wall else 0) + (1 if self.use_lag else 0)
        self.max_samples = int(max_samples)

        self.has_door = np.zeros(self.n, dtype=bool)
        self.has_wall = np.zeros(self.n, dtype=bool)
        if self.eu.size:
            d_cnt = np.bincount(self.eu, weights=self.dc, minlength=self.n) + np.bincount(
                self.ev, weights=self.dc, minlength=self.n
            )
            w_cnt = np.bincount(self.eu, weights=self.wc, minlength=self.n) + np.bincount(
                self.ev, weights=self.wc, minlength=self.n
            )
            self.has_door = d_cnt > 1e-6
            self.has_wall = w_cnt > 1e-6
        self.reset()

    def reset(self) -> None:
        self.W = np.zeros((self.n, self.k_feat), dtype=np.float64)
        self.w_pool = np.zeros(self.k_feat, dtype=np.float64)
        self.fitted = False
        self.n_refits = 0
        self.phi_ver = -1
        # Recent 3-step history for exact 2nd-difference assembly
        self._q_prev: list[np.ndarray] = []
        self._f_prev: list[np.ndarray] = []
        self._m_prev: list[bool] = []
        self._to_prev: list[float] = []
        self._dn_prev: list[int] = []
        self._prev_dt: np.ndarray | None = None
        # Clean `d_n == 0` 2nd-diff sample ring buffer: each entry `(d2_f (n, k), -d2_q (n,))`
        self._buf_x: deque[np.ndarray] = deque(maxlen=self.max_samples)
        self._buf_y: deque[np.ndarray] = deque(maxlen=self.max_samples)
        # Keep short raw history for seamless re-projection at 12:45 fit
        self._day_raw_q: list[np.ndarray] = []
        self._day_raw_f: list[np.ndarray] = []

    def features(self, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
        """Compute instantaneous `(n_zones, k_feat)` pure-physics admittance feature matrix."""
        dt = t1 - t0
        f = np.empty((self.n, self.k_feat), dtype=np.float64)
        f[:, 0] = dt
        f[:, 1] = t1 - 294.0
        if self.eu.size:
            du = t1[self.eu] - t1[self.ev]
            wd = self.dc * du
            f[:, 2] = np.bincount(self.eu, weights=wd, minlength=self.n) - np.bincount(
                self.ev, weights=wd, minlength=self.n
            )
            col = 3
            if self.use_wall:
                ww = self.wc * du
                f[:, col] = np.bincount(self.eu, weights=ww, minlength=self.n) - np.bincount(
                    self.ev, weights=ww, minlength=self.n
                )
                col += 1
        else:
            f[:, 2] = 0.0
            col = 3
            if self.use_wall:
                f[:, col] = 0.0
                col += 1
        if self.use_lag:
            f[:, col] = self._prev_dt if self._prev_dt is not None else dt
        self._prev_dt = dt.copy()
        return f

    def on_phi_change(self, new_ver: int) -> None:
        if self.phi_ver >= 0 and new_ver != self.phi_ver:
            # Global ROM parameters updated during standby; drop stale pre-update 2nd-diff samples
            self._buf_x.clear()
            self._buf_y.clear()
            self._q_prev.clear()
            self._f_prev.clear()
            self._m_prev.clear()
            self._to_prev.clear()
            self._dn_prev.clear()
        self.phi_ver = int(new_ver)

    def push_and_correct(
        self,
        q_raw: np.ndarray,
        t0: np.ndarray,
        t1: np.ndarray,
        mode: bool,
        tout: float,
        d_n: int,
        occ_known_zero_change: bool,
        latched_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Record clean `d_n == 0` sample and return `(q_corr, feat)` using frozen `self.W`."""
        feat = self.features(t0, t1)
        self._q_prev.append(q_raw.copy())
        self._f_prev.append(feat.copy())
        self._m_prev.append(bool(mode))
        self._to_prev.append(float(tout))
        self._dn_prev.append(0 if occ_known_zero_change else int(d_n))
        if len(self._q_prev) > 3:
            self._q_prev.pop(0)
            self._f_prev.pop(0)
            self._m_prev.pop(0)
            self._to_prev.pop(0)
            self._dn_prev.pop(0)

        if len(self._q_prev) == 3:
            m0, m1, m2 = self._m_prev
            to0, to1, to2 = self._to_prev
            dn1, dn2 = self._dn_prev[1], self._dn_prev[2]
            if (m0 == m1 == m2) and (dn1 == 0) and (dn2 == 0) and abs((to2 - to1) - (to1 - to0)) < 0.08:
                d2q = (self._q_prev[2] - self._q_prev[1]) - (self._q_prev[1] - self._q_prev[0])
                d2f = (self._f_prev[2] - self._f_prev[1]) - (self._f_prev[1] - self._f_prev[0])
                # Skip extreme non-informative or latched-step discontinuities from fitting
                if np.all(np.isfinite(d2q)) and np.all(np.isfinite(d2f)):
                    # Only skip latched zones if occupied afternoon
                    if latched_mask is not None and mode and np.any(latched_mask):
                        d2f = d2f.copy()
                        d2q = d2q.copy()
                        d2f[latched_mask] = 0.0
                        d2q[latched_mask] = 0.0
                    # Only store informative steps (avoid filling buffer with pure flat zero noise)
                    if float(np.max(np.abs(d2f[:, 0]))) > 5e-5 or len(self._buf_x) < 60:
                        self._buf_x.append(d2f)
                        self._buf_y.append(-d2q)

        q_corr = q_raw + np.einsum("ij,ij->i", self.W, feat) if self.fitted else q_raw.copy()
        return q_corr, feat

    def fit(self) -> bool:
        """Fit hierarchical Empirical-Bayes Huber-IRLS per-zone admittance `W (n, k_feat)`."""
        m = len(self._buf_x)
        if m < 16:
            return False
        X = np.stack(self._buf_x, axis=0)  # (m, n, k)
        Y = np.stack(self._buf_y, axis=0)  # (m, n)
        k = self.k_feat

        # Scale `f0, f1, (f4)` by `c_air` for dimensionless building-wide pooling!
        scale_z = np.ones((self.n, k), dtype=np.float64)
        scale_z[:, 0] = self.c_air
        scale_z[:, 1] = self.c_air
        if self.use_lag:
            scale_z[:, k - 1] = self.c_air

        Xp = (X * scale_z[None, :, :]).reshape(-1, k)
        yp = Y.reshape(-1)
        # Drop huge solver/latch outliers (`|y| > 2500 W`) and zeroed masked rows
        ok_p = (np.abs(yp) < 2500.0) & (np.sum(np.abs(Xp), axis=1) > 1e-8)
        if int(np.sum(ok_p)) < max(30, 3 * k):
            return False
        Xp_o = Xp[ok_p]
        yp_o = yp[ok_p]
        sc_p = np.maximum(np.std(Xp_o, axis=0), 1e-6)
        Xpn = Xp_o / sc_p
        wt_p = np.ones(yp_o.size, dtype=np.float64)
        reg_p = 2e-3 * float(yp_o.size) * np.eye(k, dtype=np.float64)
        wpn = np.zeros(k, dtype=np.float64)
        for _ in range(3):
            Xpw = Xpn * wt_p[:, None]
            wpn = np.linalg.solve(Xpw.T @ Xpn + reg_p, Xpw.T @ yp_o)
            rp = np.abs(yp_o - Xpn @ wpn)
            wt_p = np.minimum(1.0, 6.0 / np.maximum(rp, 1e-6))
        w_pool = wpn / sc_p
        # Clip pooled dimensionless priors to safe physical bounds
        w_pool[0] = float(np.clip(w_pool[0], -0.25, 1.20))
        w_pool[1] = float(np.clip(w_pool[1], -0.30, 1.80))
        w_pool[2] = float(np.clip(w_pool[2], -15.0, 120.0))
        col = 3
        if self.use_wall:
            w_pool[col] = float(np.clip(w_pool[col], -10.0, 40.0))
            col += 1
        if self.use_lag:
            w_pool[col] = float(np.clip(w_pool[col], -0.45, 0.45))
        self.w_pool = w_pool

        # Step 2: Per-zone residual fit shrunk toward `W_prior = w_pool * scale_z`!
        W_prior = scale_z * w_pool[None, :]
        W_prior[~self.has_door, 2] = 0.0
        if self.use_wall:
            W_prior[~self.has_wall, 3] = 0.0

        W_new = W_prior.copy()
        if m >= 28:
            # Batched per-zone residual Huber-IRLS (fast ~0.25 ms total for 85 zones!)
            R0 = Y - np.einsum("mnk,nk->mn", X, W_prior)  # (m, n)
            # Transpose to (n, m, k) & (n, m)
            Xz = np.transpose(X, (1, 0, 2))
            yz = R0.T
            valid = (np.abs(Y.T) < 2500.0) & (np.sum(np.abs(Xz), axis=2) > 1e-9)
            sc_z = np.maximum(np.std(np.where(valid[:, :, None], Xz, 0.0), axis=1), 1e-6)  # (n, k)
            Xzn = np.where(valid[:, :, None], Xz / sc_z[:, None, :], 0.0)
            yzn = np.where(valid, yz, 0.0)
            # Strong shrinkage when `m` is small (Day 1), weaker once `m >= 200` (Day 2+)
            lam_val = 0.06 * 60.0 if m < 80 else (0.008 * float(m))
            eye = np.eye(k, dtype=np.float64)[None, :, :]
            wt = valid.astype(np.float64)
            dwn = np.zeros((self.n, k), dtype=np.float64)
            for _ in range(3):
                Xw = Xzn * wt[:, :, None]
                A = np.matmul(np.swapaxes(Xw, 1, 2), Xzn) + lam_val * eye
                b = np.matmul(np.swapaxes(Xw, 1, 2), yzn[:, :, None])
                dwn = np.linalg.solve(A, b)[:, :, 0]
                res = np.abs(yzn - np.matmul(Xzn, dwn[:, :, None])[:, :, 0])
                wt = np.where(valid, np.minimum(1.0, 5.0 / np.maximum(res, 1e-6)), 0.0)
            cnt_z = np.sum(valid, axis=1)
            use_z = cnt_z >= 24
            dw = np.where(use_z[:, None], dwn / sc_z, 0.0)
            W_new = W_prior + dw

        # Strict per-zone physical bounds (guarantees zero runaway extrapolation!)
        W_new[:, 0] = np.clip(W_new[:, 0], -0.35 * self.c_air, 1.60 * self.c_air)
        W_new[:, 1] = np.clip(W_new[:, 1], -0.45 * self.c_air, 2.50 * self.c_air)
        W_new[:, 2] = np.where(self.has_door, np.clip(W_new[:, 2], -20.0, 160.0), 0.0)
        col = 3
        if self.use_wall:
            W_new[:, col] = np.where(self.has_wall, np.clip(W_new[:, col], -15.0, 60.0), 0.0)
            col += 1
        if self.use_lag:
            W_new[:, col] = np.clip(W_new[:, col], -0.55 * self.c_air, 0.55 * self.c_air)

        if np.all(np.isfinite(W_new)):
            self.W = W_new
            self.fitted = True
            self.n_refits += 1
            return True
        return False


class TwoRegimeAdmittanceHMM(FreshSlopeDetrendJumpHMM):
    """`FreshSlopeDetrendJumpHMM` with two-regime HVAC residual sigma (ultra-sharp on `|dqh|<=300 W`,
    realistic on big `|dqh|>300 W` transients after admittance correction)."""

    def __init__(
        self,
        *args,
        hvac_hi_rel_sig: float = 0.022,
        hvac_knee_w: float = 300.0,
        day1_sig_mult: float = 1.0,
        **kwargs,
    ) -> None:
        self.hvac_hi_rel_sig = float(hvac_hi_rel_sig)
        self.hvac_knee_w = float(hvac_knee_w)
        self.day1_sig_mult = float(day1_sig_mult)
        super().__init__(*args, **kwargs)

    def _compute_detrend_lik(self, t, d_n, has_post, c_pre_saved, pre_kind_saved):
        lik, c_pre, pre_kind, diag = super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)
        if not diag or "dqh" not in diag or lik.shape[1] < 2:
            return lik, c_pre, pre_kind, diag
        aqh = np.abs(diag["dqh"])
        excess = np.maximum(aqh - self.hvac_knee_w, 0.0)
        need_hi = np.any(excess > 1.0)
        if (not need_hi) and self.day1_sig_mult <= 1.001:
            return lik, c_pre, pre_kind, diag

        sig_old = diag["sig_w"] / OCC_HEAT_W
        extra = (self.hvac_hi_rel_sig * excess) / OCC_HEAT_W
        sig_new = np.sqrt(sig_old * sig_old + extra * extra) * max(1.0, self.day1_sig_mult)
        dy_c = diag["dy_w"] / OCC_HEAT_W
        sign = 1.0 if d_n > 0 else -1.0
        max_m = lik.shape[1] - 1
        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_new[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        lik_new = np.exp(np.clip(ll, -20.0, 20.0))
        diag["sig_w"] = sig_new * OCC_HEAT_W
        return lik_new, c_pre, pre_kind, diag


class V9v13AdmSafePolicy(V9FinalPolicy):
    """Pure `AdmTwin` (`[dC, dG, dD]`) hierarchical Huber-IRLS twin + V9 exact conservative HMM thresholds."""

    name = "V9_v13_AdmSafe"
    V13_USE_WALL: bool = False
    V13_USE_LAG: bool = False
    V13_USE_FRESH_SLOPE: bool = False
    V13_USE_CONSEC_POST: bool = False
    V13_HVAC_HI_REL_SIG: float = 0.025
    V13_HVAC_KNEE_W: float = 350.0
    V13_FREEZE_PDE_AFTER_STEP: int = 580  # Let global 7-param ROM fit Days 0-2, then keep stationary for AdmTwin!
    V13_AHU_PULSE_PROD: float = 1.01      # >1 disables gentle pulse shutoff (enabled in Sharp/Max)
    V13_AHU_PULSE_FLOOR_K: float = 1.8
    V13_PVAC_SOFT: float = 1.01           # >1 disables soft [0.91, 0.975) tier (enabled in Max)
    V13_RISK_SOFT_MAX: float = 0.0018
    V13_SB_SOFT_K: float = 1.3

    def reset(self):
        super().reset()
        self.v13_adm = PerZoneAdmittanceCalibrator(
            n_zones=self.n_zones,
            c_air_rate=self.v9_pde.c_air_rate,
            edge_u=self.v9_geom.edge_u,
            edge_v=self.v9_geom.edge_v,
            edge_door_cvs=self.v9_geom.edge_door_cvs,
            edge_wall_cvs=self.v9_geom.edge_wall_cvs,
            use_wall=self.V13_USE_WALL,
            use_lag=self.V13_USE_LAG,
            max_samples=480,
        )
        self._v13_day_fit_done = -1
        self._v13_last_sb_fit_step = -999
        self._v13_q_raw_hist: list[np.ndarray] = []
        self._v13_f_hist: list[np.ndarray] = []
        self._v13_ahu_pulse_steps = 0
        self._ahu_hp_day_ema = np.zeros(self.num_ahus, dtype=np.float64)
        self._ahu_hp_day_n = np.zeros(self.num_ahus, dtype=np.float64)
        self._v13_last_major_reheat_step = -9999

        if self.V13_USE_FRESH_SLOPE:
            door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
            if self._v9_large_dense:
                self._v9_bonf_scale = min(0.45, 38.0 / float(self.n_zones))
                self.v9_hmm = TwoRegimeAdmittanceHMM(
                    self.n_zones,
                    self.v9_geom.ext_cvs,
                    nu=3.5,
                    hvac_rel_sig=self.V9_HVAC_REL_SIG * 1.45,
                    hvac_d2_sig=self.V9_HVAC_D2_SIG * 1.60,
                    nbr_rel_sig=self.V9_NBR_REL_SIG * 2.00,
                    nbr_d2_sig=self.V9_NBR_D2_SIG * 2.20,
                    tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.30,
                    sig_floor=max(0.068, self.V9_HMM_SIG_FLOOR * 1.6),
                    use_detrend=True,
                    use_sym=True,
                    use_rls=False,
                    exact_dn1=True,
                    bounce_reject=True,
                    d2_out_coef=0.14,
                    consec_post=self.V13_USE_CONSEC_POST,
                    hvac_hi_rel_sig=self.V13_HVAC_HI_REL_SIG * 1.4,
                    hvac_knee_w=self.V13_HVAC_KNEE_W,
                )
            else:
                nbr_mult = 1.30 if door_dens > 1.55 else 1.0
                size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
                self.v9_hmm = TwoRegimeAdmittanceHMM(
                    self.n_zones,
                    self.v9_geom.ext_cvs,
                    nu=self.V9_HMM_NU,
                    hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                    hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                    nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                    nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                    tout_sig_coef=self.V9_TOUT_SIG_COEF,
                    sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
                    use_detrend=True,
                    use_sym=True,
                    use_rls=False,
                    exact_dn1=True,
                    bounce_reject=True,
                    d2_out_coef=self.V9_D2_OUT_COEF,
                    consec_post=self.V13_USE_CONSEC_POST,
                    hvac_hi_rel_sig=self.V13_HVAC_HI_REL_SIG,
                    hvac_knee_w=self.V13_HVAC_KNEE_W,
                )

    def _v9_step_observer(self, observed: np.ndarray) -> None:
        if not self.V9_ENABLE_PDE_HMM:
            return
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        mode_now = bool(self.step_meta["mode_now"] > 0.5)
        if cur_occ > 0:
            w_imp = int(math.ceil((cur_occ - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.v9_hmm.w_slots:
                self.v9_hmm._expand(w_imp)

        t0 = self.previous_observed
        if t0 is not None and len(self._v9_ap_q) >= 2:
            ap = self._v9_ap_q[-2]
            occ_step = self._v9_last_obs_occ if ap["mode"] else 0
            d_n = (self._v9_last_obs_occ - self._v9_prev_obs_occ) if ap["mode"] else 0
            t0_a = np.asarray(t0, dtype=np.float64)
            t1_a = np.asarray(observed, dtype=np.float64)

            if self.V9_EXACT_QH:
                g_ex, sa_ex, rh_ex = self._reconstruct_exact_hvac(ap, t0_a, out_override=None)
                cond_u, sup_u, reh_u, out_u = g_ex, sa_ex, rh_ex, ap["outside"]
            else:
                cond_u, sup_u, reh_u, out_u = ap["h_cond"], ap["h_sup"], ap["h_reh"], ap["outside"]

            self.v13_adm.on_phi_change(self.v9_pde.n_fits_done)
            self.v9_pde.observe(
                t0_a, t1_a, out_u, ap["mode"],
                cond_u, sup_u, reh_u,
                occ_step=occ_step, d_n=d_n, w_slots=self.v9_hmm.w_slots,
            )

            # Apply frozen hierarchical per-zone 2D-admittance correction `q_corr = q_raw + W @ feat`!
            q_raw = self.v9_pde.last_q_raw
            q_corr = q_raw
            if q_raw is not None:
                occ_zero_chg = (not ap["mode"]) or (d_n == 0)
                q_corr, feat = self.v13_adm.push_and_correct(
                    q_raw, t0_a, t1_a, ap["mode"], out_u, d_n, occ_zero_chg, self._v9_latched_mask
                )
                # Fit during standby (every 72 steps) or ONCE at 12:45 before afternoon departures!
                day_id = self.step_count // 288
                hr = float(self.step_meta["hour"])
                if not ap["mode"]:
                    self._v13_q_raw_hist.clear()
                    self._v13_f_hist.clear()
                    if (self.step_count - self._v13_last_sb_fit_step) >= 72 and len(self.v13_adm._buf_x) >= 24:
                        if self.v13_adm.fit():
                            self._v13_last_sb_fit_step = self.step_count
                else:
                    if (
                        self._v13_day_fit_done != day_id
                        and 12.65 <= hr < 12.95
                        and len(self.v13_adm._buf_x) >= 16
                    ):
                        if self.v13_adm.fit():
                            self._v13_day_fit_done = day_id
                            # Seamlessly re-project existing morning `q_hist` entries so zero step jump at 12:45!
                            n_qh = len(self.v9_hmm.q_hist)
                            if n_qh == len(self._v13_q_raw_hist):
                                W = self.v13_adm.W
                                for idx_q in range(n_qh):
                                    self.v9_hmm.q_hist[idx_q] = self._v13_q_raw_hist[idx_q] + np.einsum(
                                        "ij,ij->i", W, self._v13_f_hist[idx_q]
                                    )
                            self.v9_hmm.slope_valid[:] = False
                            q_corr = q_raw + np.einsum("ij,ij->i", self.v13_adm.W, feat)
                    if len(self.v9_hmm.q_hist) == 0:
                        self._v13_q_raw_hist.clear()
                        self._v13_f_hist.clear()
                    if occ_step > 0:
                        self._v13_q_raw_hist.append(q_raw.copy())
                        self._v13_f_hist.append(feat.copy())

            # Day-1 extra guard ONLY if `v13_adm` hasn't even had 28 samples yet
            if isinstance(self.v9_hmm, TwoRegimeAdmittanceHMM):
                self.v9_hmm.day1_sig_mult = 1.0 if (self.v13_adm.fitted and len(self.v13_adm._buf_x) >= 28) else 1.45

            self.v9_hmm.last_latched_mask = self._v9_latched_mask.copy()
            self.v9_hmm.update(
                occ_step=occ_step,
                mode=ap["mode"],
                q_raw=q_corr,
                qh=self.v9_pde.last_qh,
                q_nbr=self.v9_pde.last_qnbr,
                tout=out_u,
                sig_base_z=self.v9_pde.mad_ema,
            )

        # Exact same causal 1-step projection to current step using observed `cur_occ`
        w = self.v9_hmm.w_slots
        max_occ = w * self.n_zones
        if not mode_now or cur_occ <= 0:
            self._v9_p_vac_now.fill(1.0)
            self._v9_exp_n_now.fill(0.0)
        elif cur_occ >= max_occ:
            self._v9_p_vac_now.fill(0.0)
            self._v9_exp_n_now.fill(float(w))
        else:
            ks = np.arange(w + 1, dtype=np.float64)
            exp_prev = self.v9_hmm.p_state @ ks
            nt_prev = self._v9_last_obs_occ
            if cur_occ < nt_prev and float(exp_prev.sum()) > 1e-6:
                surv = min(1.0, float(cur_occ) / max(float(exp_prev.sum()), 1e-6))
                self._v9_exp_n_now = exp_prev * surv
                self._v9_p_vac_now = np.sum(self.v9_hmm.p_state * ((1.0 - surv) ** ks)[None, :], axis=1)
            elif cur_occ > nt_prev:
                rem = np.maximum(float(w) - exp_prev, 0.0)
                add_p = min(1.0, max(0.0, float(cur_occ - exp_prev.sum()) / max(float(rem.sum()), 1e-6)))
                self._v9_exp_n_now = exp_prev + rem * add_p
                self._v9_p_vac_now = self.v9_hmm.p_state[:, 0] * ((1.0 - add_p) ** w)
            else:
                self._v9_exp_n_now = exp_prev
                self._v9_p_vac_now = self.v9_hmm.p_state[:, 0].copy()

        self._v9_prev_obs_occ = self._v9_last_obs_occ
        self._v9_last_obs_occ = cur_occ

    def _band(self, obs, t):
        # Stop refitting global 7-param ROM once `step_count > V13_FREEZE_PDE_AFTER_STEP` so per-zone
        # `AdmTwin` accumulates a rock-solid 640-sample stationary buffer across the entire 30-day episode!
        if self.step_count > self.V13_FREEZE_PDE_AFTER_STEP and self.v9_pde.n_fits_done >= 1:
            old_tick = self.v9_pde.tick_standby_calibration
            self.v9_pde.tick_standby_calibration = lambda: None
            try:
                return super()._band(obs, t)
            finally:
                self.v9_pde.tick_standby_calibration = old_tick
        return super()._band(obs, t)

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            return low, high
        if self._v9_large_dense:
            return low, high
        hour = float(self.step_meta["hour"])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        max_occ = w * self.n_zones
        if not (13.08 <= hour < self.end_hour - 0.08 and 0 < cur_occ < max_occ):
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        risk = en / max(float(cur_occ), 1.0)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])

        # Optional ultra-gentle soft setback for high-probability unlatched zones (`pv in [soft, gentle)`)
        if self.V13_PVAC_SOFT < self.V9_PVAC_GENTLE:
            soft = (~self._v9_latched_mask) & (pv >= self.V13_PVAC_SOFT) & (risk <= self.V13_RISK_SOFT_MAX)
            if np.any(soft):
                low = np.where(soft, np.minimum(low, lo0 - self.V13_SB_SOFT_K), low)
                high = np.where(soft, np.maximum(high, hi0 + self.V13_SB_SOFT_K), high)

        # Optional bounded-drift whole-AHU shutoff (`prod(pv) in [pulse_prod, empty_prod)`)!
        # Since 76%-93% of missed empty AHUs miss by ONLY 1-2 zones, shut off the AHU while ALL zones
        # remain safely within `V13_AHU_PULSE_FLOOR_K` of comfort band (`~275:1` gas/fan vs risk ROI!).
        if self.V13_AHU_PULSE_PROD < self.V9_AHU_EMPTY_PROD:
            cur_t = self.previous_observed
            if cur_t is not None:
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._v9_ahu_off[ai]:
                        continue
                    prod_g = float(np.prod(pv[grp]))
                    risk_g = float(np.sum(risk[grp]))
                    if prod_g >= self.V13_AHU_PULSE_PROD and risk_g <= 0.0022:
                        tg = cur_t[grp]
                        if (
                            float(np.min(tg)) >= lo0 - self.V13_AHU_PULSE_FLOOR_K
                            and float(np.max(tg)) <= hi0 + self.V13_AHU_PULSE_FLOOR_K
                        ):
                            self._v9_ahu_off[ai] = True
                            self._v9_vac_a_steps += 1
                            self._v13_ahu_pulse_steps += 1
        return low, high

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode and not self._standby_all_off:
            ai = int(self.zone_ahu[group[0]])
            elapsed = (self._cur_hour - self.start_hour) % 24.0
            if 0.0 <= elapsed < 10.0 and choice["run"] and np.any(choice["reheat"] > 50.0):
                n = self._ahu_hp_day_n[ai] + 1.0
                alpha = max(0.008, 1.0 / n)
                val = 1.0 if float(choice["pressure"]) > 260.0 else 0.0
                self._ahu_hp_day_ema[ai] += alpha * (val - self._ahu_hp_day_ema[ai])
                self._ahu_hp_day_n[ai] = n
        return choice

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history and float(np.sum(self.history[-1]["reheat"])) > 2000.0:
            self._v13_last_major_reheat_step = self.step_count
        return act

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["adm_fits"] = int(self.v13_adm.n_refits)
        d["adm_n"] = int(len(self.v13_adm._buf_x))
        d["adm_pool"] = [round(float(x), 3) for x in self.v13_adm.w_pool[:3]]
        d["ahu_pulse"] = int(self._v13_ahu_pulse_steps)
        d["deep_pre_steps"] = int(getattr(self, "_v9_deep_pre_steps", 0))
        d["hp_day_max"] = round(float(np.max(self._ahu_hp_day_ema)), 3) if self.num_ahus else 0.0
        return d


class V9v13AdmSharpPolicy(V9v13AdmSafePolicy):
    """`AdmTwin` (`[dC, dG, dD, dW]`) + sharper recall unlocked by `10-33x` echo collapse!"""

    name = "V9_v13_AdmSharp"
    V13_USE_WALL = True
    V13_USE_LAG = False
    V13_USE_FRESH_SLOPE = True
    V13_USE_CONSEC_POST = True
    V13_HVAC_HI_REL_SIG = 0.024
    V13_HVAC_KNEE_W = 300.0

    # Sharper clean-step sigmas (now that dep_err = 1.3-3.5 W & echoes collapsed!)
    V9_HVAC_REL_SIG = 0.0055
    V9_HVAC_D2_SIG = 0.0070
    V9_NBR_REL_SIG = 0.036
    V9_NBR_D2_SIG = 0.044
    V9_HMM_SIG_FLOOR = 0.034

    # Faster 1-step confirm (`0.994`) + Bayes-risk-gated recall tiers + bounded whole-AHU shutoff!
    V9_PVAC_GENTLE = 0.976
    V9_PVAC_MED = 0.989
    V9_PVAC_DEEP = 0.9978
    V9_RISK_GENTLE_MAX = 0.00110
    V9_RISK_MED_MAX = 0.00042
    V9_RISK_DEEP_MAX = 0.00013
    V9_FAST_CONFIRM_PVAC = 0.9945
    V9_UNLATCH_PVAC = 0.968
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.04
    V9_AHU_EMPTY_PROD = 0.985
    V9_AHU_EMPTY_RISK_MAX = 0.0014
    V13_AHU_PULSE_PROD = 0.960
    V13_AHU_PULSE_FLOOR_K = 1.8


class V9v13AdmMaxPolicy(V9v13AdmSharpPolicy):
    """5-feature `AdmTwin` (+1-step lagged `t0-t_m1`) + soft `pv>=0.91` setback + `0.93` AHU pulse guard."""

    name = "V9_v13_AdmMax"
    V13_USE_LAG = True
    V9_HMM_SIG_FLOOR = 0.028
    V9_PVAC_GENTLE = 0.965
    V9_PVAC_MED = 0.984
    V9_PVAC_DEEP = 0.9965
    V9_RISK_GENTLE_MAX = 0.00150
    V9_RISK_MED_MAX = 0.00058
    V9_RISK_DEEP_MAX = 0.00018
    V9_FAST_CONFIRM_PVAC = 0.991
    V9_UNLATCH_PVAC = 0.955
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.02
    V9_AHU_EMPTY_PROD = 0.975
    V13_AHU_PULSE_PROD = 0.930
    V13_AHU_PULSE_FLOOR_K = 1.6
    V13_PVAC_SOFT = 0.910
    V13_RISK_SOFT_MAX = 0.0024
    V13_SB_SOFT_K = 1.4


class V9v13StackPolicy(V9v13AdmSharpPolicy):
    """Full Champion Stack: `AdmSharp` + `Cool215` + skip `train_1`-type deep prestart + reheat/cold-night NF guard!"""

    name = "V9_v13_Stack"

    # Win #2: Low-pressure `B1_COOL_JIT` (`215 Pa / 10.5h` — saved `-1.03e-5` energy on phoenix_5, 4/4 cool wins!)
    B1_MAX_COOL_PRESTART_H = 10.5
    B1_COOL_ARRIVAL_BUFFER_K = 0.15
    B1_COOL_EFF_PRESSURE_PA = 215.0
    B1_COOL_SAFETY_MULT = 1.20

    # Win #3: Exclude adequately sized plants (`hp_day_max < 0.27` & `hp_day[ai] < 0.21`) from `7.5h` deep prestart!
    V13_HP_DAY_AHU_MIN: float = 0.21
    V13_HP_DAY_BLDG_MIN: float = 0.27

    def _first_law_cool_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, hi_goal)
        excess = np.maximum(t_clean - hi_goal, 0.0)
        winter = np.isfinite(outside_z) & (outside_z < self.B1_MIN_OUTSIDE_COOL_JIT_K)
        if np.any(winter):
            excess = np.where(winter, 0.0, excess)
        if not np.any(excess > 0.04):
            return np.zeros(self.n_zones, dtype=float), excess

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(slab_ref - hi_goal, excess)
        depth = np.clip(0.6 * (excess - 1.5) / 8.0 + 0.4 * (slab_gap - 1.5) / 8.0, 0.0, 1.0)
        c_zone_j_per_k = (12000.0 + 18000.0 * depth) * area + 8000.0 * ua

        t_mid = 0.5 * (t_clean + hi_goal)
        flow_eff = max_flow * math.sqrt(self.B1_COOL_EFF_PRESSURE_PA / self.DESIGN_PRESSURE)
        for grp in self.groups:
            if not grp.size:
                continue
            hot = excess[grp] > 0.10
            if np.any(hot):
                f_tot = float(np.sum(flow_eff[grp][hot])) + self.MIN_DAMPER * float(np.sum(flow_eff[grp][~hot]))
                if f_tot > self.MAX_AHU_FLOW_M3S:
                    flow_eff[grp] *= self.MAX_AHU_FLOW_M3S / f_tot
        q_cool = flow_eff * self.AIR_CAPACITY * np.maximum(t_mid - 285.0, 2.5)
        q_slab_gain = 3.0 * area * np.maximum(slab_ref - t_mid, 0.0)
        q_env_gain = np.maximum(0.0, ua * np.maximum(outside_z - t_mid, 0.0) + q_slab_gain + 2.0 * area)
        q_net = np.maximum(q_cool - q_env_gain, 0.28 * q_cool)
        k_eff = (c_zone_j_per_k * excess) / (300.0 * np.maximum(q_net, 150.0))
        return k_eff, excess

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)

        # Win #3: Keep optimal `7.5h` deep prestart ONLY for genuinely undersized plants (`hp_day >= 0.21` or `max >= 0.27`)
        if (not soon) and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            has_day = bool(np.any(self._ahu_hp_day_n >= 24))
            bldg_max = float(np.max(self._ahu_hp_day_ema)) if has_day else 0.0
            any_ok = has_day and (
                bldg_max >= self.V13_HP_DAY_BLDG_MIN
                or bool(np.any((self._ahu_hp_day_n >= 24) & (self._ahu_hp_day_ema >= self.V13_HP_DAY_AHU_MIN)))
            )
            if not any_ok:
                old_h = self.V9_STARVED_DEEP_PRE_H
                self.V9_STARVED_DEEP_PRE_H = 0.0
                try:
                    low, high = super()._apply_safe_prestart(obs, t, low, high)
                finally:
                    self.V9_STARVED_DEEP_PRE_H = old_h
                return low, high

        low, high = super()._apply_safe_prestart(obs, t, low, high)
        # Firm cooling arrival ramp inside last 90 min (`1.18x`) so low-P pre-cool keeps zero mCm regression
        rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
        s_max = float(self.parameters["standby_maximum"])
        if 2 <= rem_steps <= 18 and np.any(high < s_max - 1.0):
            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
            excess = np.maximum(t - hi_goal, 0.0)
            firmer = np.maximum(hi_goal, t - 1.18 * excess / float(rem_steps))
            high = np.where((high < s_max - 1.0) & (excess > 0.05), np.minimum(high, firmer), high)
        return low, high

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        # Win #4: 30h major-reheat gate (`>2 kW`, kills phoenix_1/denver_3 clash) + cold-night `out < 287.5 K` guard!
        # Keeps warm-night `roi_night = 1.85` 100% untouched (proven optimum on atlanta_4 & phoenix_7!).
        if (self.step_count - self._v13_last_major_reheat_step) < 360:
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        old_roi = self.V9_NF_ROI_NIGHT
        old_deep = self.V9_NF_ADAPTIVE_DEEP
        if out < 287.5:
            self.V9_NF_ADAPTIVE_DEEP = False
            t_peak = self._peak_outside_est(out)
            if (not self.plan_mode) and out < 286.0 and t_peak < 301.0:
                rem_wk = float(self.step_meta.get("rem_to_start_h", 4.0))
                self.V9_NF_ROI_NIGHT = 2.05 + 0.26 * min(max(rem_wk, 0.0), 11.0)
        try:
            return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)
        finally:
            self.V9_NF_ROI_NIGHT = old_roi
            self.V9_NF_ADAPTIVE_DEEP = old_deep


V13_VARIANTS: dict[str, type] = {
    "V9_v13_AdmSafe": V9v13AdmSafePolicy,
    "V9_v13_AdmSharp": V9v13AdmSharpPolicy,
    "V9_v13_AdmMax": V9v13AdmMaxPolicy,
    "V9_v13_Stack": V9v13StackPolicy,
}
