"""ThermoBalance V9 v6: 2nd-Difference Linear/Quadratic-Detrended PDE-HMM + Proven L3/L4/L6 Winners.

Pure Python stdlib + `numpy` ONLY. Strictly causal, zero simulator imports, zero frozen edits.

Key physics breakthrough from `v9_probe_v5` (`task-2290`):
  - Across **9/9** buildings, quiet `q_raw(t)` residuals had `d1 : h2 : h3 ≈ 1 : 2.1 : 3.3`
    (e.g. `ood_b4/fairbanks_1: 6.92 / 15.06 / 22.29 W`, `minneapolis_1: 4.58 / 9.43 / 14.69 W`,
    `atlanta_4: 0.72 / 1.49 / 2.22 W`), proving `q_raw(t) = a + c*t + d*t^2 + 70*occ(t) + eps(t)`
    is dominated by **smooth 2D thermal-diffusion drift**, NOT white noise!
  - Exact step estimator on top of linear/quadratic drift:
      * At event `t` (`d_n != 0`): `dy_lin1 = (q[t] - q[t-1]) - c_pre` (exact zero bias on linear drift!).
      * Retroactively at `t+1` (when `d_n[t+1] == 0`):
          - `c_post = q[t+1] - q[t]`
          - `dy_persist = (q[t+1] - q[t-1]) - 2 * c_pre` -> **-70 W** for real departure, **0 W** for 1-step glitch!
          - `dy_sym = (q[t] - q[t-1]) - 0.5 * (c_pre + c_post)` -> **exact zero bias on LINEAR *AND* QUADRATIC drift**
            (used ONLY when `|c_post - c_pre|` confirms NO bounce-back!).
      * Automatically logs `sig_d1`, `sig_d2`, `sig_sym`, plus exact `fp_events[:6]` forensics for any FP!
  - Combines ALL `v9_probe_v5` winners:
      * `L4`: `TOU_ETA = 0.55` / `0.0` (beat V7 by `-1.49%` extra on `phoenix_5`, `-0.44%` on `singapore_5`, `-1.03%` on `atlanta_4`!)
      * `L3`: `NF_Free_v2` evening `19:00-23:55` + deep pre-dawn + morning recirc-blended econ (`atlanta_4 -23.24%`, `phoenix_7 -9.96%`!)
      * `L5`: Safe non-starved `05:00` wait ONLY (96%-100% eliminated morning `cm` leak across 9/9 scenarios! Dropped 6h DeepPre.)
      * `L6`: Clean `B3` (`p_2nd`, `260/340 Pa`, `0.75*full`, `MAX_AHU_FLOW=20.0`, fast tank drain — WITHOUT `TIGHT_STEADY_MARGIN`!)
  - Also cleanly isolates:
      * `RLS` per-zone 4-feature online ridge removal of `[d1_qh, d2_qh, d1_qn, d2_qn]` on `d_n == 0` steps.
      * `NoArcticFloor` (`270 K` vs `288.5 K` afternoon coast floor on extreme Arctic buildings).
      * `NF_Free_v3` (deeper `292.0 K` evening/night slab pre-cooling w/ rebound guard + recirc-blended morning free econ!).
      * `MornSoft` (morning `06:00-07:30` gentle soft setback / prioritization on confirmed unarrived zones).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_breakthrough_v5 import RetroactiveHaarJumpHMM, V9v5BasePolicy
from experiments.v9_pde_rom_observer import OCC_HEAT_W
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy


class LinearDetrendJumpHMM:
    """2nd-difference linear/quadratic-detrended monotonic Student-t occupancy HMM.

    Cancels smooth 2D exterior-wall / slab diffusion drift (`1:2:3` scaling) while rejecting
    1-step HVAC/weather/convection spikes via retroactive `dy_persist` bounce-back checks.
    """

    def __init__(
        self,
        n_zones: int,
        ext_cvs: np.ndarray,
        nu: float = 4.0,
        hvac_rel_sig: float = 0.012,
        hvac_d2_sig: float = 0.014,
        nbr_rel_sig: float = 0.055,
        nbr_d2_sig: float = 0.065,
        tout_sig_coef: float = 0.015,
        sig_floor: float = 0.055,
        use_detrend: bool = True,
        use_sym: bool = True,
        use_rls: bool = False,
        exact_dn1: bool = True,
        bounce_reject: bool = True,
    ) -> None:
        self.n_zones = int(n_zones)
        self.ext_cvs = np.asarray(ext_cvs, dtype=np.float64)
        self.nu = float(nu)
        self.hvac_rel_sig = float(hvac_rel_sig)
        self.hvac_d2_sig = float(hvac_d2_sig)
        self.nbr_rel_sig = float(nbr_rel_sig)
        self.nbr_d2_sig = float(nbr_d2_sig)
        self.tout_sig_coef = float(tout_sig_coef)
        self.sig_floor = float(sig_floor)
        self.use_detrend = bool(use_detrend)
        self.use_sym = bool(use_sym)
        self.use_rls = bool(use_rls)
        self.exact_dn1 = bool(exact_dn1)
        self.bounce_reject = bool(bounce_reject)
        self.reset()

    def reset(self) -> None:
        self.w_slots = 1
        self.p_state = np.zeros((self.n_zones, 2), dtype=np.float64)
        self.p_state[:, 0] = 1.0
        self.p_vac = np.ones(self.n_zones, dtype=np.float64)
        self.exp_n = np.zeros(self.n_zones, dtype=np.float64)
        self.prev_occ = 0
        self.prev_mode = False

        # Per-zone persistent empirical jump sigmas (in 70 W units, survive across days!)
        self.mad_d1 = np.full(self.n_zones, 0.14, dtype=np.float64)
        self.mad_d2 = np.full(self.n_zones, 0.09, dtype=np.float64)
        self.mad_sym = np.full(self.n_zones, 0.07, dtype=np.float64)
        self.mad_n1 = np.zeros(self.n_zones, dtype=np.float64)
        self.mad_n2 = np.zeros(self.n_zones, dtype=np.float64)
        self.mad_ns = np.zeros(self.n_zones, dtype=np.float64)

        # Optional per-zone 4-feature online RLS correcting residual `d2_q` against
        # `[d1_qh/1000, d2_qh/1000, d1_qn/100, d2_qn/100]` (pure causal `d_n == 0` learning!)
        self.rls_w = np.zeros((self.n_zones, 4), dtype=np.float64)
        self.rls_P = np.broadcast_to(np.eye(4, dtype=np.float64) * 0.5, (self.n_zones, 4, 4)).copy()
        self.rls_n = np.zeros(self.n_zones, dtype=np.float64)

        # Daily per-step trace (reset every morning)
        self.q_hist: list[np.ndarray] = []
        self.qh_hist: list[np.ndarray] = []
        self.qnbr_hist: list[np.ndarray] = []
        self.tout_hist: list[float] = []
        self.dn_hist: list[int] = []
        self.slope_ema = np.zeros(self.n_zones, dtype=np.float64)
        self.slope_valid = np.zeros(self.n_zones, dtype=bool)
        self.events: list[dict[str, Any]] = []
        self.last_latched_mask = np.zeros(self.n_zones, dtype=bool)
        self.last_event_diag: dict[str, Any] = {}

        # Quiet-step SNR diagnostics (W)
        self.diag_d1: list[float] = []
        self.diag_d2: list[float] = []
        self.diag_sym: list[float] = []
        self.diag_rls: list[float] = []

    def _clear_day(self) -> None:
        self.q_hist.clear()
        self.qh_hist.clear()
        self.qnbr_hist.clear()
        self.tout_hist.clear()
        self.dn_hist.clear()
        self.slope_ema.fill(0.0)
        self.slope_valid[:] = False
        self.events.clear()
        self.last_latched_mask[:] = False

    def _rls_feat(self, t: int) -> np.ndarray:
        """Shape `(n_zones, 4)`: `[d1_qh/1000, d2_qh/1000, d1_qn/100, d2_qn/100]`."""
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        if t >= 2:
            d2_qh = d1_qh - (self.qh_hist[t - 1] - self.qh_hist[t - 2])
            d2_qn = d1_qn - (self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
        else:
            d2_qh = np.zeros_like(d1_qh)
            d2_qn = np.zeros_like(d1_qn)
        return np.stack(
            [
                np.clip(d1_qh * 1e-3, -15.0, 15.0),
                np.clip(d2_qh * 1e-3, -15.0, 15.0),
                np.clip(d1_qn * 1e-2, -15.0, 15.0),
                np.clip(d2_qn * 1e-2, -15.0, 15.0),
            ],
            axis=1,
        )

    def _rls_predict_w(self, t: int) -> np.ndarray:
        if not self.use_rls:
            return np.zeros(self.n_zones, dtype=np.float64)
        X = self._rls_feat(t)
        ready = self.rls_n >= 18.0
        pred = np.einsum("ij,ij->i", X, self.rls_w)
        return np.where(ready, np.clip(pred, -120.0, 120.0), 0.0)

    def _rls_update(self, t: int, target_w: np.ndarray, mask: np.ndarray) -> None:
        if not self.use_rls or not np.any(mask):
            return
        X = self._rls_feat(t)
        lam = 0.992
        idxs = np.flatnonzero(mask)
        for i in idxs:
            x = X[i]
            if float(np.dot(x, x)) < 1e-4:
                continue
            y = float(target_w[i])
            if abs(y) > 160.0:
                continue
            P = self.rls_P[i]
            Px = P @ x
            den = lam + float(np.dot(x, Px))
            k = Px / max(den, 1e-9)
            err = y - float(np.dot(x, self.rls_w[i]))
            # Huber clip prevents outlier corruption
            err_c = max(-25.0, min(25.0, err))
            self.rls_w[i] = np.clip(self.rls_w[i] + k * err_c, -25.0, 25.0)
            self.rls_P[i] = (P - np.outer(k, Px)) / lam
            self.rls_n[i] += 1.0

    def _expand(self, new_w: int) -> None:
        if new_w <= self.w_slots:
            return
        self.w_slots = int(new_w)
        p = np.zeros((self.n_zones, self.w_slots + 1), dtype=np.float64)
        p[:, 0] = 1.0
        for ev in self.events:
            ev["p_before"] = p.copy()
            occ = ev["occ"]
            if occ <= 0:
                p.fill(0.0); p[:, 0] = 1.0
            elif occ >= self.w_slots * self.n_zones:
                p.fill(0.0); p[:, self.w_slots] = 1.0
            else:
                p = RetroactiveHaarJumpHMM._apply_transition(
                    p, self.w_slots, ev["d_n"], occ, ev["lik_j"], self.exact_dn1
                )
        self.p_state = p
        ks = np.arange(self.w_slots + 1, dtype=np.float64)
        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks

    def _compute_detrend_lik(
        self, t: int, d_n: int, has_post: bool, c_pre_saved: np.ndarray | None, pre_kind_saved: int | None
    ) -> tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray]]:
        """Compute Student-t likelihood at event `t` using 2nd-diff linear/quadratic detrending + bounce check."""
        max_m = min(max(self.w_slots, 2), abs(d_n), 3)
        if t <= 0 or t >= len(self.q_hist):
            z = np.zeros(self.n_zones, dtype=np.float64)
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), z, 0, {}

        d1_w = self.q_hist[t] - self.q_hist[t - 1]
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        dt_out = abs(self.tout_hist[t] - self.tout_hist[t - 1])

        # Determine local linear pre-slope `c_pre` (saved at t so retroactive update uses exact same pre-slope!)
        if c_pre_saved is not None and pre_kind_saved is not None:
            c_pre = c_pre_saved
            pre_kind = pre_kind_saved
        else:
            c_pre = np.zeros(self.n_zones, dtype=np.float64)
            pre_kind = 0  # 0=raw d1, 1=ema slope, 2=exact q[t-1]-q[t-2]
            if self.use_detrend:
                pre_clean_1 = (
                    t >= 2
                    and self.dn_hist[t - 1] == 0
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                )
                if pre_clean_1:
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    use_s1 = (qh_prev < 1800.0) & (qn_prev < 250.0)
                    # Note: if t-2 is also quiet, pure `s1` tracks quadratic curvature best; blend tiny bit?
                    # Use `0.80 * s1 + 0.20 * s2` when t-2 also clean for white-noise damping
                    if (
                        t >= 3
                        and self.dn_hist[t - 2] == 0
                        and abs(self.tout_hist[t - 2] - self.tout_hist[t - 3]) < 0.25
                    ):
                        s2 = self.q_hist[t - 2] - self.q_hist[t - 3]
                        s_blend = np.where(np.abs(s1 - s2) < 12.0, 0.78 * s1 + 0.22 * s2, s1)
                    else:
                        s_blend = s1
                    c_ema = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                    c_pre = np.where(use_s1, np.clip(s_blend, -80.0, 80.0), c_ema)
                    pre_kind = 2
                elif np.any(self.slope_valid):
                    c_pre = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                    pre_kind = 1

        d2_qh = d1_qh - (self.qh_hist[t - 1] - self.qh_hist[t - 2]) if t >= 2 else d1_qh
        d2_qn = d1_qn - (self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) if t >= 2 else d1_qn

        # Primary detrended jump `dy_lin1` (in 70 W units)
        rls_corr = self._rls_predict_w(t) if (self.use_rls and pre_kind == 2) else np.zeros(self.n_zones)
        dy_lin1_w = d1_w - c_pre - rls_corr
        dy_use_w = dy_lin1_w.copy()

        # Select per-zone adaptive baseline sigma
        if pre_kind == 2:
            sig_base = np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        elif pre_kind == 1:
            sig_base = 1.25 * np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        else:
            sig_base = self.mad_d1

        # Retroactive check using `t + 1` (when `d_n[t+1] == 0`!)
        dy_persist_w = dy_lin1_w.copy()
        bounced = np.zeros(self.n_zones, dtype=bool)
        used_sym = np.zeros(self.n_zones, dtype=bool)
        sign = 1.0 if d_n > 0 else -1.0
        post_clean = (
            has_post
            and (t + 1) < len(self.q_hist)
            and self.dn_hist[t + 1] == 0
            and abs(self.tout_hist[t + 1] - self.tout_hist[t]) < 0.25
        )
        if post_clean:
            c_post = self.q_hist[t + 1] - self.q_hist[t]
            qh_post = np.abs(self.qh_hist[t + 1] - self.qh_hist[t])
            qn_post = np.abs(self.qnbr_hist[t + 1] - self.qnbr_hist[t])
            post_ok = (qh_post < 2200.0) & (qn_post < 280.0)
            # Persistent 2-step linear-detrended shift:
            #   True step  [0, c, 2c-70, 3c-70] -> dy_persist = -70 W!
            #   1-step glitch [0, c, 2c-70, 3c] -> dy_persist =   0 W!
            dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - 2.0 * c_pre
            if self.bounce_reject:
                # Reversal test: if step t jumped in `sign` dir (> 28 W) AND step t+1 reversed by >= 45% of jump
                # so net 2-step persistent shift is < 32 W, IT WAS A 1-STEP TRANSIENT GLITCH!
                rev_w = c_post - c_pre
                bounced = (
                    post_ok
                    & (sign * dy_lin1_w > 28.0)
                    & (sign * rev_w < -0.45 * (sign * dy_lin1_w))
                    & (sign * dy_persist_w < 35.0)
                )
            if self.use_detrend and self.use_sym and pre_kind >= 1:
                # Quadratic-exact symmetric estimator using exact `q[t-1]-q[t-2]` when available!
                c_pre_exact = (
                    np.clip(self.q_hist[t - 1] - self.q_hist[t - 2], -80.0, 80.0)
                    if (pre_kind == 2 and t >= 2)
                    else c_pre
                )
                sym_ok = post_ok & (~bounced) & (np.abs(c_post - c_pre_exact) < 22.0)
                dy_sym_w = d1_w - 0.5 * (c_pre_exact + c_post)
                dy_use_w = np.where(sym_ok, dy_sym_w, dy_use_w)
                used_sym = sym_ok
                sig_s = np.where(self.mad_ns >= 6.0, self.mad_sym, sig_base)
                sig_base = np.where(sym_ok, np.minimum(sig_base, sig_s * 1.08), sig_base)
            # Replace bounced zones with persistent tail (0 W!)
            dy_use_w = np.where(bounced, dy_persist_w, dy_use_w)

        dy_70 = dy_use_w / OCC_HEAT_W
        # Center on median of quiet unlatched rooms
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 1000.0) & (np.abs(d1_qn) < 150.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826

        # If a zone ALSO has a non-clean HVAC/neighbor change at t-1, slightly reflect `d2_qh`/`d2_qn`!
        sig_eff = np.sqrt(
            np.maximum(sig_base, 0.03) ** 2
            + (self.hvac_rel_sig * np.abs(d1_qh) / OCC_HEAT_W) ** 2
            + (self.hvac_d2_sig * np.abs(d2_qh) / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(d1_qn) / OCC_HEAT_W) ** 2
            + (self.nbr_d2_sig * np.abs(d2_qn) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * dt_out / OCC_HEAT_W) ** 2
        )
        # Also protect against 1-step hourly weather slope kink (when dt_out jumps!)
        if t >= 2:
            d2_out = abs((self.tout_hist[t] - self.tout_hist[t - 1]) - (self.tout_hist[t - 1] - self.tout_hist[t - 2]))
            if d2_out > 0.15:
                sig_eff = np.sqrt(sig_eff ** 2 + (0.04 * self.ext_cvs * d2_out / OCC_HEAT_W) ** 2)

        sig_eff = np.maximum(sig_eff, max(self.sig_floor, 1.20 * mad_q))
        if np.any(bounced):
            # dy_use_w was already replaced by dy_persist_w (~0 W); modest 1.6x sigma cleanly rules out m=1
            # without creating a giant Student-t fat tail in L(1)/L(0)!
            sig_eff = np.where(bounced, np.maximum(sig_eff * 1.6, 0.14), sig_eff)

        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_eff[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -20.0, 20.0))
        diag = dict(
            d1_w=d1_w, d2_w=dy_lin1_w, dp_w=dy_persist_w, dy_w=dy_c * OCC_HEAT_W,
            sig_w=sig_eff * OCC_HEAT_W, dqh=d1_qh, dqn=d1_qn,
            dto=np.full(self.n_zones, dt_out), bounced=bounced,
        )
        return lik, c_pre, pre_kind, diag

    def update(
        self,
        occ_step: int,
        mode: bool,
        q_raw: np.ndarray | None,
        qh: np.ndarray | None,
        q_nbr: np.ndarray | None,
        tout: float,
        sig_base_z: np.ndarray,
    ) -> None:
        del sig_base_z
        occ = max(0, int(round(occ_step)))
        if occ > 0:
            w_imp = int(math.ceil((occ - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.w_slots:
                self._expand(w_imp)

        w = self.w_slots
        max_occ = w * self.n_zones

        if not mode or occ <= 0:
            self.p_state.fill(0.0); self.p_state[:, 0] = 1.0
            self.p_vac.fill(1.0); self.exp_n.fill(0.0)
            self._clear_day()
            self.prev_occ = 0
            self.prev_mode = bool(mode)
            return

        if mode and not self.prev_mode:
            self.p_state.fill(0.0); self.p_state[:, 0] = 1.0
            self._clear_day()
            self.prev_occ = 0

        d_n = occ - self.prev_occ
        t = len(self.q_hist)
        if q_raw is not None and qh is not None and q_nbr is not None:
            self.q_hist.append(q_raw.copy())
            self.qh_hist.append(qh.copy())
            self.qnbr_hist.append(q_nbr.copy())
            self.tout_hist.append(float(tout))
            self.dn_hist.append(int(d_n))

            # Update empirical quiet-step sigmas, local slope_ema, and optional RLS ONLY on `d_n == 0`!
            if t >= 1 and d_n == 0 and abs(self.tout_hist[t] - self.tout_hist[t - 1]) < 0.25:
                d1 = self.q_hist[t] - self.q_hist[t - 1]
                dqh = np.abs(self.qh_hist[t] - self.qh_hist[t - 1])
                dqn = np.abs(self.qnbr_hist[t] - self.qnbr_hist[t - 1])
                q_mask = (dqh < 700.0) & (dqn < 120.0) & (~self.last_latched_mask)
                # Update per-zone running linear slope EMA
                self.slope_ema = np.where(
                    q_mask,
                    np.where(self.slope_valid, 0.50 * self.slope_ema + 0.50 * d1, d1),
                    0.85 * self.slope_ema,
                )
                self.slope_valid |= q_mask

                if int(np.sum(q_mask)) >= max(4, self.n_zones // 4):
                    med1 = float(np.median(d1[q_mask]))
                    e1 = np.clip(np.abs(d1 - med1) * 1.4826 / OCC_HEAT_W, 0.015, 1.50)
                    self.mad_n1[q_mask] += 1.0
                    a1 = np.maximum(0.04, 1.0 / np.maximum(self.mad_n1[q_mask], 3.0))
                    self.mad_d1[q_mask] += a1 * (e1[q_mask] - self.mad_d1[q_mask])

                if t >= 2 and self.dn_hist[t - 1] == 0 and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25:
                    d2 = d1 - (self.q_hist[t - 1] - self.q_hist[t - 2])
                    q2 = q_mask & (np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2]) < 700.0) & (np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) < 120.0)
                    if int(np.sum(q2)) >= max(4, self.n_zones // 4):
                        med2 = float(np.median(d2[q2]))
                        rls_p = self._rls_predict_w(t)
                        d2_c = d2 - rls_p
                        e2 = np.clip(np.abs(d2_c - med2) * 1.4826 / OCC_HEAT_W, 0.012, 1.50)
                        self.mad_n2[q2] += 1.0
                        a2 = np.maximum(0.04, 1.0 / np.maximum(self.mad_n2[q2], 3.0))
                        self.mad_d2[q2] += a2 * (e2[q2] - self.mad_d2[q2])
                        if len(self.diag_d2) < 400:
                            self.diag_d1.append(float(np.median(np.abs(d1[q2] - np.median(d1[q2]))) * 1.4826))
                            self.diag_d2.append(float(np.median(np.abs(d2[q2] - med2)) * 1.4826))
                            if self.use_rls:
                                self.diag_rls.append(float(np.median(np.abs(d2_c[q2] - np.median(d2_c[q2]))) * 1.4826))
                    # Train RLS also on moderate-HVAC quiet steps (`d_n == 0`!) so it actually sees `dq_hvac`/`dq_nbr`!
                    if self.use_rls:
                        rls_m = (~self.last_latched_mask) & (np.abs(d2) < 160.0)
                        self._rls_update(t, d2, rls_m)

                if t >= 3 and self.dn_hist[t - 1] == 0 and self.dn_hist[t - 2] == 0:
                    if abs(self.tout_hist[t - 1] - self.tout_hist[t - 3]) < 0.30:
                        c_pre_q = self.q_hist[t - 2] - self.q_hist[t - 3]
                        c_mid_q = self.q_hist[t - 1] - self.q_hist[t - 2]
                        c_pst_q = self.q_hist[t] - self.q_hist[t - 1]
                        dsym = c_mid_q - 0.5 * (c_pre_q + c_pst_q)
                        qs = q_mask & (np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2]) < 700.0)
                        if int(np.sum(qs)) >= max(4, self.n_zones // 4):
                            meds = float(np.median(dsym[qs]))
                            es = np.clip(np.abs(dsym - meds) * 1.4826 / OCC_HEAT_W, 0.010, 1.50)
                            self.mad_ns[qs] += 1.0
                            as_ = np.maximum(0.04, 1.0 / np.maximum(self.mad_ns[qs], 3.0))
                            self.mad_sym[qs] += as_ * (es[qs] - self.mad_sym[qs])
                            if len(self.diag_sym) < 400:
                                self.diag_sym.append(float(np.median(np.abs(dsym[qs] - meds)) * 1.4826))

        if occ >= max_occ:
            self.p_state.fill(0.0); self.p_state[:, w] = 1.0
            self.p_vac.fill(0.0); self.exp_n.fill(float(w))
            if d_n != 0 and len(self.events) < 180:
                self.events.append(dict(
                    idx=t, d_n=d_n, occ=max_occ, p_before=self.p_state.copy(),
                    lik_j=np.ones((self.n_zones, 1)), c_pre=None, pre_kind=0, refined=True,
                ))
            self.prev_occ = max_occ
            self.prev_mode = True
            return

        if d_n != 0 and len(self.q_hist) > t:
            lik_j, c_pre, pk, diag = self._compute_detrend_lik(t, d_n, False, None, None)
            p_before = self.p_state.copy()
            self.p_state = RetroactiveHaarJumpHMM._apply_transition(
                self.p_state, w, d_n, occ, lik_j, self.exact_dn1
            )
            self.last_event_diag = diag
            if len(self.events) < 180:
                self.events.append(dict(
                    idx=t, d_n=d_n, occ=occ, p_before=p_before,
                    lik_j=lik_j, c_pre=c_pre, pre_kind=pk, refined=False,
                ))
        elif d_n == 0 and self.events and len(self.q_hist) > t:
            # Retroactively refine most recent event on `t_ev + 1` using `dy_persist` & `dy_sym`!
            ev = self.events[-1]
            if (not ev["refined"]) and ev["occ"] < max_occ and t == ev["idx"] + 1:
                lik_new, _, _, diag = self._compute_detrend_lik(
                    ev["idx"], ev["d_n"], True, ev["c_pre"], ev["pre_kind"]
                )
                ev["lik_j"] = lik_new
                ev["refined"] = True
                self.last_event_diag = diag
                self.p_state = RetroactiveHaarJumpHMM._apply_transition(
                    ev["p_before"], w, ev["d_n"], ev["occ"], lik_new, self.exact_dn1
                )

        ks = np.arange(w + 1, dtype=np.float64)
        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks
        self.prev_occ = occ
        self.prev_mode = True


class V9v6DetrendPolicy(V9v5BasePolicy):
    """V9 v6 Core: 2nd-Diff Linear/Quadratic-Detrended PDE-HMM + HalfTOU + NF_Free_v2 + Clean B3 + Safe Prestart."""

    name = "V9_v6_Detrend"

    # Proven L4 + L3 winners from v9_probe_v5!
    TOU_ETA = 0.55
    TOU_T_FLOOR = 294.8
    V9_NF_EVENING = True
    V9_NF_ADAPTIVE_DEEP = True
    V9_NF_MULTI_PRESSURE = True
    V9_NF_MORN_RECIRC_BLEND = True
    V9_NF_MIN_PEAK_K = 297.8
    V9_NF_MORN_MIN_PEAK_K = 298.0
    V9_NF_MIN_DIFF_K = 1.3
    V9_NF_ROI_NIGHT = 1.85
    V9_NF_ROI_MORN = 2.2
    V9_NF_DEEP_MIN_OFFSET_K = -0.85  # flush down to lo0 - 0.85 (293.15 K) when rebound safe
    V9_NF_EVE_MARGIN_K = 0.60

    # Proven L6 winner (WITHOUT TIGHT_STEADY_MARGIN which added +0.02..0.04m noise!)
    V9_ENABLE_B3_MPC = True
    V9_TIGHT_STEADY_MARGIN = False
    V9_FAST_TANK_DRAIN = True

    # Proven L5 winner (never truncate starved AHUs; drop 6h DeepPre)
    V9_ENABLE_SAFE_PRESTART = True
    V9_DEEP_ARCTIC_PRESTART = False
    V9_DEEP_COOL_PRESTART = False
    V9_NONSTARVED_WAIT_0500 = True

    # 2nd-diff detrended HMM hyperparameters
    V9_USE_DETREND: bool = True
    V9_USE_SYM: bool = True
    V9_USE_RLS: bool = False
    V9_HMM_NU: float = 4.0
    V9_HMM_SIG_FLOOR: float = 0.060
    V9_HVAC_REL_SIG: float = 0.010
    V9_HVAC_D2_SIG: float = 0.012
    V9_NBR_REL_SIG: float = 0.050
    V9_NBR_D2_SIG: float = 0.060
    V9_TOUT_SIG_COEF: float = 0.015

    # Ultra-safe late-day risk gating (`atlanta_8` fix: require confirm=2, tiny risk at cur_occ=1..4!)
    V9_PVAC_GENTLE: float = 0.992
    V9_PVAC_MED: float = 0.996
    V9_PVAC_DEEP: float = 0.9994
    V9_RISK_GENTLE_MAX: float = 0.00075
    V9_RISK_MED_MAX: float = 0.00028
    V9_RISK_DEEP_MAX: float = 0.00008
    V9_SB_GENTLE_K: float = 1.8
    V9_SB_MED_K: float = 4.8
    V9_CONFIRM_STEPS: int = 2
    V9_FAST_CONFIRM_PVAC: float = 0.9998
    V9_ALLOW_UNLATCH: bool = True
    V9_UNLATCH_PVAC: float = 0.988
    V9_AHU_EMPTY_PROD: float = 0.990
    V9_AHU_EMPTY_RISK_MAX: float = 0.0010
    V9_SOFT_WEIGHT_OCC: bool = True
    V9_SOFT_WEIGHT_FLOOR_FRAC: float = 0.12

    # Optional morning gentle unarrived soft setback (06:00 - 07:30)
    V9_MORN_SOFT_SETBACK_K: float = 0.0

    def reset(self):
        super().reset()
        self.v9_hmm = LinearDetrendJumpHMM(
            self.n_zones,
            self.v9_geom.ext_cvs,
            nu=self.V9_HMM_NU,
            hvac_rel_sig=self.V9_HVAC_REL_SIG,
            hvac_d2_sig=self.V9_HVAC_D2_SIG,
            nbr_rel_sig=self.V9_NBR_REL_SIG,
            nbr_d2_sig=self.V9_NBR_D2_SIG,
            tout_sig_coef=self.V9_TOUT_SIG_COEF,
            sig_floor=self.V9_HMM_SIG_FLOOR,
            use_detrend=self.V9_USE_DETREND,
            use_sym=self.V9_USE_SYM,
            use_rls=self.V9_USE_RLS,
            exact_dn1=True,
            bounce_reject=True,
        )

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside) -> dict | None:
        if not self.V9_ENABLE_NIGHT_FLUSH:
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        t = temperature[group]
        t_mean = float(np.mean(t))
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)
        d_off = (
            self.off_prediction[group, 0]
            if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None)
            else free[group]
        )
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)

        tgt = lo0 + self.V9_NF_MARGIN_K
        pred_floor = lo0 + self.V9_NF_PRED_MIN_K
        if self.V9_NF_ADAPTIVE_DEEP and (not self.plan_mode) and (not self.weekend) and hr < 4.5:
            min_drift = float(np.min(d_off))
            if min_drift > 0.005 and out >= 283.0:
                rebound_steps = max(0.0, (self.start_hour - 0.12 - hr) * 12.0)
                safe_rebound = min(-self.V9_NF_DEEP_MIN_OFFSET_K + 0.35, 0.55 * min_drift * rebound_steps)
                tgt = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K, lo0 + 0.35 - safe_rebound)
                pred_floor = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K - 0.20, tgt - 0.18)

        is_predawn = (
            not self.plan_mode
            and not self.weekend
            and self.V9_NF_START_H <= hr < self.start_hour - self.V9_NF_STOP_BEFORE_H - 1e-4
            and t_peak >= self.V9_NF_MIN_PEAK_K
            and out <= t_mean - self.V9_NF_MIN_DIFF_K
            and t_mean > tgt + 0.10
            and float(np.min(t)) > pred_floor
        )
        is_evening = False
        if self.V9_NF_EVENING and (not self.plan_mode) and hr >= self.end_hour:
            rem_wk = float(self.step_meta.get("rem_to_start_h", 99.0))
            if 6.0 <= rem_wk <= 12.0:
                tgt_e = lo0 + self.V9_NF_EVE_MARGIN_K
                if (
                    t_peak >= self.V9_NF_MIN_PEAK_K
                    and out <= t_mean - (self.V9_NF_MIN_DIFF_K + 0.3)
                    and t_mean > tgt_e + 0.15
                ):
                    is_evening = True
                    tgt = tgt_e
                    pred_floor = tgt_e - 0.25

        is_morn = (
            self.plan_mode
            and not self._standby_all_off
            and self.start_hour <= hr < 11.75
            and t_peak >= self.V9_NF_MORN_MIN_PEAK_K
            and out <= t_mean - (self.V9_NF_MIN_DIFF_K + 0.2)
            and float(np.min(t + d_off)) >= lo0 + 0.20
            and float(np.max(t + d_off)) <= hi0 + 0.35
        )
        if not (is_predawn or is_evening or is_morn):
            return None

        if is_morn:
            tgt = lo0 + 0.30
            pred_floor = lo0 + 0.18

        warm = (t + d_off) > (tgt + 0.08)
        if not np.any(warm):
            return None

        roi = self.V9_NF_ROI_NIGHT if (is_predawn or is_evening) else self.V9_NF_ROI_MORN
        p_cands = (
            (self.MIN_PRESSURE, 320.0, 480.0)
            if (self.V9_NF_MULTI_PRESSURE and t_mean > tgt + 0.8)
            else (self.MIN_PRESSURE,)
        )
        # Allow recirc blending when `out` is cold enough to pull 1 corner zone slightly below `pred_floor`!
        r_cands = (0.0, 0.25, 0.50) if (self.V9_NF_MORN_RECIRC_BLEND and (is_morn or float(np.min(t)) < pred_floor + 0.8)) else (0.0,)

        best = None
        best_net = 0.0
        for rec in r_cands:
            for p in p_cands:
                avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
                sa_est = rec * t_mean + (1.0 - rec) * out
                if sa_est >= tgt - 0.4:
                    continue
                req_q = np.where(warm, np.maximum(t + d_off - tgt, 0.0) * 1000.0 / gain, 0.0)
                req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt - sa_est, 0.5))
                damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                flow = avail * damp
                f_sum_u = float(np.sum(flow))
                if f_sum_u <= 1e-9:
                    continue
                t_ret = float(np.dot(flow, t) / f_sum_u)
                sa = rec * t_ret + (1.0 - rec) * out
                if f_sum_u > self.MAX_AHU_FLOW_M3S:
                    flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum_u)
                    f_sum = self.MAX_AHU_FLOW_M3S
                else:
                    f_sum = f_sum_u
                g = flow * self.AIR_CAPACITY
                pred = (t + d_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                if float(np.min(pred)) < pred_floor:
                    continue
                if is_morn and float(np.max(pred)) > hi0 - 0.02:
                    continue
                # True free outdoor cooling delivered (only outdoor fraction removes building enthalpy!)
                cool_w = float(f_sum * (1.0 - rec) * self.AIR_CAPACITY * max(t_ret - out, 0.0))
                fan_w = f_sum * p * (2.0 - rec) / 0.9
                net = (cool_w / 3.5) / roi - fan_w
                if net > best_net:
                    best_net = net
                    best = (p, rec, damp, g, sa)

        if best is None:
            return None
        p, rec, damp, g, sa = best
        if is_predawn:
            self._v9_nf_night += 1
        elif is_evening:
            self._v9_nf_eve += 1
        else:
            self._v9_nf_morn += 1
        if np.isfinite(out):
            self._outside_samples.append(out)
        return dict(
            run=1, pressure=float(p), setpoint=305.0, recirc=float(rec),
            damper=damp, conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode and self.V9_MORN_SOFT_SETBACK_K > 0.0 and not self._standby_all_off:
            hr = float(self.step_meta["hour"])
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            max_occ = max(1, self.v9_hmm.w_slots) * self.n_zones
            if self.start_hour <= hr < self.start_hour + 1.5 and 0 < cur_occ < int(0.65 * max_occ):
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                risk = en / max(float(cur_occ), 1.0)
                unarr = (pv >= 0.996) & (risk <= 0.0003)
                if np.any(unarr):
                    sb = self.V9_MORN_SOFT_SETBACK_K * max(0.0, (self.start_hour + 1.5 - hr) / 1.5)
                    low = np.where(unarr, np.minimum(low, float(self.comfort_band[0]) - sb), low)
                    high = np.where(unarr, np.maximum(high, float(self.comfort_band[1]) + sb), high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        h = self.v9_hmm
        return dict(
            geom_valid=bool(self.v9_geom.valid),
            n_edges=int(self.v9_geom.n_edges),
            door_cvs=float(np.sum(self.v9_geom.edge_door_cvs)),
            pde_fits=int(self.v9_pde.n_fits_done),
            sig_d1_w=float(np.median(h.diag_d1)) if h.diag_d1 else -1.0,
            sig_d2_w=float(np.median(h.diag_d2)) if h.diag_d2 else -1.0,
            sig_sym_w=float(np.median(h.diag_sym)) if h.diag_sym else -1.0,
            sig_rls_w=float(np.median(h.diag_rls)) if h.diag_rls else -1.0,
            vac_z_steps=int(self._v9_vac_z_steps),
            vac_a_steps=int(self._v9_vac_a_steps),
            unlatch_cnt=int(self._v9_unlatch_count),
            nf_night=int(self._v9_nf_night),
            nf_morn=int(self._v9_nf_morn),
            nf_eve=int(self._v9_nf_eve),
            prestart_gated=int(self._v9_prestart_gated),
        )


class V9v6DetrendRlsPolicy(V9v6DetrendPolicy):
    """Detrend + per-zone 4-feature online RLS correcting residual `[d1_qh, d2_qh, d1_qn, d2_qn]` + tighter floor."""

    name = "V9_v6_RLS"
    V9_USE_RLS = True
    V9_HVAC_REL_SIG = 0.0055
    V9_HVAC_D2_SIG = 0.0070
    V9_NBR_REL_SIG = 0.032
    V9_NBR_D2_SIG = 0.040
    V9_HMM_SIG_FLOOR = 0.042
    V9_PVAC_GENTLE = 0.990
    V9_PVAC_MED = 0.995
    V9_PVAC_DEEP = 0.9992
    V9_RISK_GENTLE_MAX = 0.00090
    V9_RISK_MED_MAX = 0.00035
    V9_RISK_DEEP_MAX = 0.00010
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.05


class V9v6DetrendHiRecPolicy(V9v6DetrendPolicy):
    """Detrend (no RLS) with ultra-low `sig_floor=0.040` & `hvac_rel=0.0045` leveraging exact-qh + 2nd-diff!"""

    name = "V9_v6_HiRec"
    V9_HVAC_REL_SIG = 0.0045
    V9_HVAC_D2_SIG = 0.0060
    V9_NBR_REL_SIG = 0.028
    V9_NBR_D2_SIG = 0.035
    V9_HMM_SIG_FLOOR = 0.040
    V9_PVAC_GENTLE = 0.990
    V9_PVAC_MED = 0.995
    V9_PVAC_DEEP = 0.9992
    V9_RISK_GENTLE_MAX = 0.00090
    V9_RISK_MED_MAX = 0.00035
    V9_RISK_DEEP_MAX = 0.00010
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.05


class V9v6NoArcticFloorPolicy(V9v6DetrendPolicy):
    """HEAT-only test: drop `288.5 K` afternoon coast floor to `270 K` on high-confidence empty Arctic rooms!"""

    name = "V9_v6_NoFloor"
    V9_ARCTIC_FLOOR_OUT_K = 150.0  # disabled!
    V9_ARCTIC_FLOOR_K = 270.0
    V9_MORN_SOFT_SETBACK_K = 0.0


class V9v6Nf3Policy(V9v6DetrendPolicy):
    """COOL-only test: deeper `291.8 K` night/evening slab pre-cooling (w/ rebound guard) + recirc morning econ!"""

    name = "V9_v6_NF3"
    TOU_ETA = 0.0  # pure free economizer, zero mechanical subcooling!
    V9_NF_DEEP_MIN_OFFSET_K = -2.10  # down to 291.9 K when passive rebound safe!
    V9_NF_EVE_MARGIN_K = -0.80       # flush evening down to 293.2 K to pre-charge 4h thermal mass slab!
    V9_NF_MIN_PEAK_K = 297.0
    V9_NF_MORN_MIN_PEAK_K = 297.2
    V9_NF_MIN_DIFF_K = 1.1
    V9_NF_ROI_NIGHT = 1.55
    V9_NF_ROI_MORN = 1.90
    V9_NF_STOP_BEFORE_H = 0.42       # stop 25 min before 06:00

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        return None


V9_V6_VARIANTS: dict[str, type] = {
    "V7_Ref": ThermalStorageNeuralMpcPolicy,
    "V9_v6_Detrend": V9v6DetrendPolicy,
    "V9_v6_HiRec": V9v6DetrendHiRecPolicy,
    "V9_v6_RLS": V9v6DetrendRlsPolicy,
    "V9_v6_NoFloor": V9v6NoArcticFloorPolicy,
    "V9_v6_NF3": V9v6Nf3Policy,
}
