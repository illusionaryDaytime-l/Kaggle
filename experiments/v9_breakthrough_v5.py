"""ThermoBalance V9 Breakthrough v5: Exact-HVAC Retroactive Haar PDE-HMM + Orthogonal Savings Levers.

Pure Python stdlib + `numpy` ONLY. Strictly causal, zero simulator imports, zero edits to frozen policies.

Diagnosed root causes fixed from 14-day Gate-16 `V9_v4` (`-1.26%`, `ec = -3.29%`):
  1. **Afternoon comfort leak (`+0.93%` on `atlanta_8`, `denver_1`, `fairbanks_2`, `minneapolis_1`)**:
     - `V9_v4` used a single-step jump `dy(t)` with `confirm=1` and irreversible `latched_vac |= ...`.
       One 1-step HVAC/weather glitch falsely latched 1 room at ~15:30 and left it drifting cold/hot
       for 3.5 hours until 18:50 when `cur_occ = 1..3` (carrying 33%-100% comfort weight!).
     - `V9_v4` computed `q_hvac` from V7's approximate predicted `T_hat` and unquantized `float64`
       commands, requiring `hvac_rel_sig = 0.020` (`60 W` inflation on Arctic `3000 W` ramps!),
       which crushed Arctic recall to `0.47 - 0.50` despite `sigJ = 2.5 - 4.4 W` (`16-28 sigma`!).
     - Fix:
       (a) **Exact-Simulator HVAC Reconstructor**: decodes actual `float32`-clipped actions (`run`,
           `pressure`, `setpoint`, `recirc`, `damper`, `valve`, `dp_water`, `pump_run`) with
           exact raw start-of-step `t0 = T_{k-2}` flow-weighted return air, `MAX_AHU_FLOW=20.0`,
           exact `water_obs`, and exact `vav._reheat_effectiveness` saturation & `308.15 K` cap!
       (b) **Retroactive Multi-Step Haar Jump-HMM (`K=3`)**: stores daily `q_raw` ring buffer; on
           every subsequent step `s = t_e + 1, t_e + 2` (even when `d_n == 0`!), recomputes
           `dy_haar = (mean(q_raw[post]) - mean(q_raw[pre])) / 70.0` (with explicit 1-step
           bounce-back rejection!) and replays `p_state` from cached pre-event snapshot (~0.02 ms).
           Kills 1-step glitches, allows unlatching if a spike bounces back, and cuts white
           convection noise variance by up to `3x` (`1.73x` higher SNR)!
       (c) **Exact `|d_n| == 1` Joint Posterior** (exact `O(N)` vectorized normalization when 1
           occupant arrives/departs — no binomial-tilting error!).
       (d) **Exact Bayes-Optimal Risk-Scaled Setback** + optional unlatched soft `exp_n / cur_occ`
           comfort pricing (removing `V9_v4`'s artificial `0.25 / n_zones` floor).
  2. **Morning comfort leak (`+1.04%` on `ood_b4/fairbanks_1`, `minneapolis_1`, `train_1/fairbanks_1`, `phoenix_5`)**:
     - `V9_v4` capped starved Arctic early prestart at `2.85h` (`03:15`), losing `+8.06` (`+4.1%`!)
       net on `ood_b4/fairbanks_1` alone!
     - Fix: NEVER gate starved AHUs shorter than V7; only wait-until-`05:00` on non-starved AHUs
       (skipping holiday prestart with zero morning hit). Also test **Deep Arctic Prestart** (up to
       `6.0h` when `cold_delta >= 33 K & deficit >= 12 K`) to cut V7's own `4.2%`/`5.7%` Arctic cm!
  3. **Additive Energy Levers to break Kaggle LB `<= 0.00900` (`-5.06%`)**:
     - `L3` (`NF_Free_v2`): evening `19:00-23:55` free flush + deeper adaptive pre-dawn `293.1 K`
       with passive rebound safety + fixed occupied morning `06:00-11:30` free econ subcooling +
       multi-pressure (`200/320/480 Pa`) marginal-ROI economizer.
     - `L4` (`TOU_ETA` retuning): V7 mechanically subcooled ALL rooms to `294.2 K` assuming 100%
       afternoon occupancy (`TOU_ETA = 1.08`). With V9's afternoon empty-room coasting, test
       `TOU_ETA = 0.0` (free econ only) and `TOU_ETA = 0.55`.
     - `L6` (`B3Mpc`): `p_2nd` (2nd-max zone pressure), `250/320 Pa`, `0.75*full`, exact
       `MAX_AHU_FLOW=20.0` flow cap inside `_candidate_objectives`, `dp=4.5 bar` pump throttle,
       aggressive boiler tank drain (`0.82/0.72`), tighter neural steady margin (`0.006 K`).
     - `L7` (`MornOcc`): Morning arrival (`06:00-10:30`) PDE-HMM prioritization on capacity-starved
       AHUs — send limited heating/cooling capacity to ALREADY-ARRIVED occupants first!
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import (
    AIR_SIDE_RHO_CP,
    OCC_HEAT_W,
    ZoneGraphGeometry,
)
from experiments.v9_synthesis import FastIncrementalPdeJumpObserver
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy, _expected_regret_k


def _decode_f32_action(val: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    """Match V7's `float32` normalized `[-1, 1]` action round-trip exactly."""
    span = max(hi - lo, 1e-12)
    norm = np.clip((np.asarray(val, dtype=np.float64) - lo) / span * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
    return lo + 0.5 * (norm.astype(np.float64) + 1.0) * span


class RetroactiveHaarJumpHMM:
    """Monotonic discrete occupancy HMM with retroactive multi-step Haar step-change likelihood.

    Also supports exact `O(N)` joint normalization for `|d_n| == 1` events and explicit 1-step
    glitch bounce-back rejection, allowing safe unlatching if a spike reverses at `t+1`.
    """

    def __init__(
        self,
        n_zones: int,
        ext_cvs: np.ndarray,
        nu: float = 4.5,
        hvac_rel_sig: float = 0.008,
        nbr_rel_sig: float = 0.045,
        tout_sig_coef: float = 0.012,
        sig_floor: float = 0.085,
        haar_max_k: int = 3,
        drift_sig_per_step: float = 0.018,
        exact_dn1: bool = True,
        bounce_reject: bool = True,
    ) -> None:
        self.n_zones = int(n_zones)
        self.ext_cvs = np.asarray(ext_cvs, dtype=np.float64)
        self.nu = float(nu)
        self.hvac_rel_sig = float(hvac_rel_sig)
        self.nbr_rel_sig = float(nbr_rel_sig)
        self.tout_sig_coef = float(tout_sig_coef)
        self.sig_floor = float(sig_floor)
        self.haar_max_k = max(1, int(haar_max_k))
        self.drift_sig_per_step = float(drift_sig_per_step)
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

        # Daily per-step trace (only while `mode == True`, reset every morning, <= 160 steps!)
        self.q_hist: list[np.ndarray] = []
        self.qh_hist: list[np.ndarray] = []
        self.qnbr_hist: list[np.ndarray] = []
        self.tout_hist: list[float] = []
        self.dn_hist: list[int] = []
        self.sig_hist: list[np.ndarray] = []
        # Events: dict(idx, d_n, occ, p_before, lik_j, post_len)
        self.events: list[dict[str, Any]] = []
        self.last_latched_mask = np.zeros(self.n_zones, dtype=bool)
        # Diagnostics for 1-step vs Haar-2 vs Haar-3 white noise reduction on quiet steps
        self.diag_d1: list[float] = []
        self.diag_h2: list[float] = []
        self.diag_h3: list[float] = []

    def _clear_day(self) -> None:
        self.q_hist.clear()
        self.qh_hist.clear()
        self.qnbr_hist.clear()
        self.tout_hist.clear()
        self.dn_hist.clear()
        self.sig_hist.clear()
        self.events.clear()
        self.last_latched_mask[:] = False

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
                p = self._apply_transition(p, self.w_slots, ev["d_n"], occ, ev["lik_j"], self.exact_dn1)
        self.p_state = p
        ks = np.arange(self.w_slots + 1, dtype=np.float64)
        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks

    @staticmethod
    def _apply_transition(
        p_mat: np.ndarray, w: int, d_n: int, target_occ: int, lik_j: np.ndarray, exact_dn1: bool = True
    ) -> np.ndarray:
        n_zones = p_mat.shape[0]
        is_arr = d_n > 0
        ks = np.arange(w + 1, dtype=np.float64)

        # Exact O(N) joint posterior when |d_n| == 1 (most afternoon departures!)
        if exact_dn1 and abs(d_n) == 1 and lik_j.shape[1] >= 2:
            av = (w - ks) if is_arr else ks  # shape (w+1,)
            # Prior slot probability that zone i produces the single transition
            prior_w = p_mat @ av  # shape (n_zones,)
            l1 = lik_j[:, 1]
            # Unnormalized P(zone i moved | data) = prior_w[i] * L_i(1) / L_i(0) (lik_j[:,0]==1)
            scores = np.maximum(prior_w * l1, 0.0)
            s_tot = float(scores.sum())
            if s_tot > 1e-30:
                p_move = scores / s_tot  # sum(p_move) == 1.0 exact!
                pn = np.zeros_like(p_mat)
                inv_pw = np.where(prior_w > 1e-30, 1.0 / np.maximum(prior_w, 1e-30), 0.0)
                for k in range(w + 1):
                    ak = av[k]
                    pk = p_mat[:, k]
                    # If zone i did NOT move: stays at k with prob (1 - p_move[i]) * pk
                    # Wait: conditional on i moving, P(K_i = k | i moved) = pk * ak / prior_w[i]
                    # Conditional on i NOT moving, P(K_i = k | i did not move) = pk (mean-field across others)
                    stay = pk * (1.0 - p_move)
                    pn[:, k] += stay
                    if ak > 0:
                        dest = (k + 1) if is_arr else (k - 1)
                        pn[:, dest] += p_move * (pk * ak * inv_pw)
                # Guard normalization
                rs = np.maximum(pn.sum(axis=1, keepdims=True), 1e-30)
                pn /= rs
                # Tiny expectation drift only if prior sum(exp_n) != target_occ - d_n; fall through only if big gap
                if abs(float((pn @ ks).sum()) - float(target_occ)) <= 0.15:
                    return pn

        max_m = min(w, abs(d_n), lik_j.shape[1] - 1)
        combs = [[math.comb(av_i, m) for m in range(min(av_i, max_m) + 1)] for av_i in range(w + 1)]

        def _post(lq: float) -> tuple[np.ndarray, float]:
            q = 1.0 / (1.0 + math.exp(-max(-22.0, min(22.0, lq))))
            omq = 1.0 - q
            pn = np.zeros_like(p_mat)
            for k in range(w + 1):
                av_i = (w - k) if is_arr else k
                if av_i == 0:
                    pn[:, k] += p_mat[:, k]
                    continue
                mm = min(av_i, max_m)
                pk = p_mat[:, k]
                un = np.empty((n_zones, mm + 1), dtype=np.float64)
                for m in range(mm + 1):
                    un[:, m] = (combs[av_i][m] * (q ** m) * (omq ** (av_i - m))) * lik_j[:, m]
                inv_s = 1.0 / np.maximum(un.sum(axis=1), 1e-30)
                for m in range(mm + 1):
                    dest = (k + m) if is_arr else (k - m)
                    pn[:, dest] += pk * (un[:, m] * inv_s)
            return pn, float((pn @ ks).sum())

        lo, hi = -18.0, 18.0
        for _ in range(15):
            mid = 0.5 * (lo + hi)
            _, s = _post(mid)
            if (s < target_occ) if is_arr else (s > target_occ):
                lo = mid
            else:
                hi = mid
        return _post(0.5 * (lo + hi))[0]

    def _compute_haar_lik(self, t_idx: int, d_n: int, now_idx: int) -> tuple[np.ndarray, int]:
        """Compute Student-t likelihood for transition at `t_idx` using clean Haar window up to `now_idx`."""
        max_m = min(max(self.w_slots, 2), abs(d_n), 3)
        if t_idx <= 0 or t_idx >= len(self.q_hist):
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), 1

        kmax = self.haar_max_k
        # Clean pre-window: t_idx-1 backwards while dn == 0 at upper boundary (so no occ change inside pre!)
        pre_start = t_idx - 1
        while pre_start > 0 and (t_idx - pre_start) < kmax and self.dn_hist[pre_start] == 0:
            # Stop if hourly outdoor step separates pre points
            if abs(self.tout_hist[pre_start] - self.tout_hist[pre_start - 1]) > 0.35:
                break
            pre_start -= 1
        n_pre = t_idx - pre_start

        # Clean post-window: t_idx forwards up to now_idx while dn[j] == 0 for j > t_idx
        post_end = t_idx
        while post_end < now_idx and (post_end - t_idx + 1) < kmax and self.dn_hist[post_end + 1] == 0:
            if abs(self.tout_hist[post_end + 1] - self.tout_hist[post_end]) > 0.35:
                break
            post_end += 1
        n_post = post_end - t_idx + 1

        q_pre = np.mean(self.q_hist[pre_start:t_idx], axis=0)
        q_post = np.mean(self.q_hist[t_idx : post_end + 1], axis=0)
        dy_70 = (q_post - q_pre) / OCC_HEAT_W

        qh_pre = np.mean(self.qh_hist[pre_start:t_idx], axis=0)
        qh_post = np.mean(self.qh_hist[t_idx : post_end + 1], axis=0)
        dq_hvac = qh_post - qh_pre

        qn_pre = np.mean(self.qnbr_hist[pre_start:t_idx], axis=0)
        qn_post = np.mean(self.qnbr_hist[t_idx : post_end + 1], axis=0)
        dq_nbr = qn_post - qn_pre

        dt_out = float(np.mean(self.tout_hist[t_idx : post_end + 1]) - np.mean(self.tout_hist[pre_start:t_idx]))
        sig_base_z = self.sig_hist[t_idx]

        # Center on median of quiet unlatched rooms
        quiet = (~self.last_latched_mask) & (np.abs(dq_hvac) < 1200.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826

        # White-noise variance shrinks by 0.5 * (1/n_pre + 1/n_post); add small slow-drift variance
        white_scale = 0.5 * (1.0 / n_pre + 1.0 / n_post)
        span = 0.5 * (n_pre + n_post)
        sig_white = np.maximum(sig_base_z, 0.04)
        sig_eff = np.sqrt(
            white_scale * (sig_white ** 2)
            + (self.drift_sig_per_step * max(0.0, span - 1.0)) ** 2
            + (self.hvac_rel_sig * np.abs(dq_hvac) / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(dq_nbr) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * abs(dt_out) / OCC_HEAT_W) ** 2
        )
        eff_floor = self.sig_floor * math.sqrt(max(0.45, white_scale))
        sig_eff = np.maximum(sig_eff, max(eff_floor, 1.15 * mad_q))

        sign = 1.0 if d_n > 0 else -1.0

        # Explicit 1-step spike bounce-back protection!
        # If q_raw jumped sharply in `sign` direction at t_idx AND bounced back >= 55% at t_idx+1,
        # it was a transient glitch (`[0, -70, 0]`), NOT a persistent occupant departure (`[0, -70, -70]`)!
        if self.bounce_reject and n_post >= 2:
            d0 = (self.q_hist[t_idx] - q_pre) / OCC_HEAT_W - med_q
            d_rev = (self.q_hist[t_idx + 1] - self.q_hist[t_idx]) / OCC_HEAT_W
            d_tail = (self.q_hist[t_idx + 1] - q_pre) / OCC_HEAT_W - med_q
            bounced = (sign * d0 > 0.45) & (sign * d_rev < -0.50 * (sign * d0)) & (sign * d_tail < 0.45)
            if np.any(bounced):
                sig_eff = np.where(bounced, np.maximum(sig_eff * 3.5, 0.45), sig_eff)
                dy_c = np.where(bounced, d_tail, dy_c)

        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_eff[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        return np.exp(np.clip(ll, -20.0, 20.0)), n_post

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
        now_idx = len(self.q_hist)
        if q_raw is not None and qh is not None and q_nbr is not None:
            self.q_hist.append(q_raw.copy())
            self.qh_hist.append(qh.copy())
            self.qnbr_hist.append(q_nbr.copy())
            self.tout_hist.append(float(tout))
            self.dn_hist.append(int(d_n))
            self.sig_hist.append(sig_base_z.copy())

            # Sample quiet Haar noise diagnostics (max 400 samples/ep)
            if len(self.diag_d1) < 400 and now_idx >= 5 and d_n == 0:
                if all(self.dn_hist[now_idx - j] == 0 for j in range(5)):
                    if abs(self.tout_hist[now_idx] - self.tout_hist[now_idx - 5]) < 0.2:
                        e1 = self.q_hist[now_idx] - self.q_hist[now_idx - 1]
                        e2 = 0.5 * (self.q_hist[now_idx] + self.q_hist[now_idx - 1]) - 0.5 * (self.q_hist[now_idx - 2] + self.q_hist[now_idx - 3])
                        e3 = (self.q_hist[now_idx] + self.q_hist[now_idx - 1] + self.q_hist[now_idx - 2]) / 3.0 - (self.q_hist[now_idx - 3] + self.q_hist[now_idx - 4] + self.q_hist[now_idx - 5]) / 3.0
                        self.diag_d1.append(float(np.median(np.abs(e1 - np.median(e1))) * 1.4826))
                        self.diag_h2.append(float(np.median(np.abs(e2 - np.median(e2))) * 1.4826))
                        self.diag_h3.append(float(np.median(np.abs(e3 - np.median(e3))) * 1.4826))

        if occ >= max_occ:
            self.p_state.fill(0.0); self.p_state[:, w] = 1.0
            self.p_vac.fill(0.0); self.exp_n.fill(float(w))
            if d_n != 0 and len(self.events) < 180:
                self.events.append(dict(idx=now_idx, d_n=d_n, occ=max_occ, p_before=self.p_state.copy(), lik_j=np.ones((self.n_zones, 1)), post_len=1))
            self.prev_occ = max_occ
            self.prev_mode = True
            return

        # 1) If a new transition happened at `now_idx`, append event & update `p_state`
        if d_n != 0 and len(self.q_hist) > now_idx:
            lik_j, plen = self._compute_haar_lik(now_idx, d_n, now_idx)
            p_before = self.p_state.copy()
            self.p_state = self._apply_transition(self.p_state, w, d_n, occ, lik_j, self.exact_dn1)
            if len(self.events) < 180:
                self.events.append(dict(idx=now_idx, d_n=d_n, occ=occ, p_before=p_before, lik_j=lik_j, post_len=plen))
        elif d_n == 0 and self.haar_max_k > 1 and self.events and len(self.q_hist) > now_idx:
            # 2) Retroactively refine the MOST RECENT event if still inside its clean Haar post-window!
            ev = self.events[-1]
            if ev["occ"] < max_occ and ev["post_len"] < self.haar_max_k and (now_idx - ev["idx"]) < self.haar_max_k:
                lik_new, plen_new = self._compute_haar_lik(ev["idx"], ev["d_n"], now_idx)
                if plen_new > ev["post_len"]:
                    ev["lik_j"] = lik_new
                    ev["post_len"] = plen_new
                    self.p_state = self._apply_transition(ev["p_before"], w, ev["d_n"], ev["occ"], lik_new, self.exact_dn1)

        ks = np.arange(w + 1, dtype=np.float64)
        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks
        self.prev_occ = occ
        self.prev_mode = True


class V9v5BasePolicy(ThermalStorageNeuralMpcPolicy):
    """V9 v5 Clean Base: Exact-HVAC reconstruction + Retroactive Haar PDE-HMM + Safe Prestart + NF_Free."""

    name = "V9_BaseClean"

    # Toggle exact float32-action + raw-t0 HVAC reconstruction
    V9_EXACT_QH: bool = True
    V9_OUT_LAG_USE_NEXT: bool = False  # tested dynamically in diag too!
    MAX_AHU_FLOW_M3S: float = 20.0

    # Retroactive Haar Jump-HMM settings
    V9_ENABLE_PDE_HMM: bool = True
    V9_HMM_NU: float = 4.5
    V9_HMM_SIG_FLOOR: float = 0.085
    V9_HVAC_REL_SIG: float = 0.009
    V9_NBR_REL_SIG: float = 0.045
    V9_TOUT_SIG_COEF: float = 0.012
    V9_HAAR_MAX_K: int = 3
    V9_DRIFT_SIG_STEP: float = 0.016
    V9_EXACT_DN1: bool = True
    V9_BOUNCE_REJECT: bool = True

    # Unlatchable risk-tiered afternoon setback (prevents single-room 3.5h cold drift on atlanta_8/denver_1!)
    V9_PVAC_GENTLE: float = 0.990
    V9_PVAC_MED: float = 0.994
    V9_PVAC_DEEP: float = 0.9990
    V9_RISK_GENTLE_MAX: float = 0.0010   # exp_n / cur_occ <= 0.0010 -> gentle 1.8 K setback
    V9_RISK_MED_MAX: float = 0.00040     # exp_n / cur_occ <= 0.00040 -> 4.8 K linear-knee setback
    V9_RISK_DEEP_MAX: float = 0.00012    # exp_n / cur_occ <= 0.00012 -> deep 270/320 K coast
    V9_SB_GENTLE_K: float = 1.8
    V9_SB_MED_K: float = 4.8
    V9_CONFIRM_STEPS: int = 2            # 2 consecutive steps (waits 1 step for Haar-2 bounce check!)
    V9_FAST_CONFIRM_PVAC: float = 0.9996 # ultra-clean >= 10 sigma can latch immediately if risk tiny
    V9_ALLOW_UNLATCH: bool = True
    V9_UNLATCH_PVAC: float = 0.985
    V9_ARCTIC_FLOOR_OUT_K: float = 266.0
    V9_ARCTIC_FLOOR_K: float = 288.5
    V9_AHU_EMPTY_PROD: float = 0.988
    V9_AHU_EMPTY_RISK_MAX: float = 0.0015  # sum(exp_n[grp]) / cur_occ <= 0.0015

    # Soft Bayesian comfort weighting on unlatched afternoon rooms
    V9_SOFT_WEIGHT_OCC: bool = True
    V9_SOFT_WEIGHT_FLOOR_FRAC: float = 0.15  # fraction of 1/n_zones (0.02 = exact Bayes!)

    # Free Economizer Night-Flush (`NF_Free` v1 vs v2)
    V9_ENABLE_NIGHT_FLUSH: bool = True
    V9_NF_EVENING: bool = False          # L3: 19:00-23:55 evening free flush before weekday
    V9_NF_ADAPTIVE_DEEP: bool = False    # L3: flush down to 293.1 K before 04:00 when rebound safe
    V9_NF_MULTI_PRESSURE: bool = False   # L3: evaluate 200/320/480 Pa marginal ROI
    V9_NF_START_H: float = 0.0
    V9_NF_STOP_BEFORE_H: float = 0.50
    V9_NF_MIN_PEAK_K: float = 299.2
    V9_NF_MORN_MIN_PEAK_K: float = 299.5
    V9_NF_MARGIN_K: float = 0.40
    V9_NF_PRED_MIN_K: float = 0.25
    V9_NF_MIN_DIFF_K: float = 1.5
    V9_NF_ROI_NIGHT: float = 2.2
    V9_NF_ROI_MORN: float = 2.6

    # L5: Safe Prestart (NEVER truncate starved Arctic AHUs shorter than V7!)
    V9_ENABLE_SAFE_PRESTART: bool = True
    V9_DEEP_ARCTIC_PRESTART: bool = False
    V9_DEEP_ARCTIC_MAX_H: float = 6.0
    V9_DEEP_ARCTIC_COLD_DELTA_K: float = 33.0
    V9_DEEP_ARCTIC_MIN_DEFICIT_K: float = 12.0
    V9_DEEP_COOL_PRESTART: bool = False
    V9_DEEP_COOL_MAX_H: float = 4.0
    V9_NONSTARVED_WAIT_0500: bool = True
    V9_PRESTART_STARVED_HP: float = 0.16
    V9_PRESTART_REQ_MULT: float = 0.88   # keep V7 prestart if req_steps >= 0.88 * rem_steps!
    V9_PRESTART_MIN_DEFICIT_K: float = 3.5

    # L6: B3 Light MPC upgrades
    V9_ENABLE_B3_MPC: bool = False
    V9_TIGHT_STEADY_MARGIN: bool = False
    V9_FAST_TANK_DRAIN: bool = False

    # L7: Morning arrival PDE-HMM prioritization on starved AHUs (06:00-10:30)
    V9_ENABLE_MORN_OCC_PRIO: bool = False
    V9_MORN_OCC_BLEND: float = 0.80      # 0.20 uniform + 0.80 * (exp_n / cur_occ) when starved

    def __init__(self, building_meta_data, action_spec=None, parameters=None):
        self._v9_fp = building_meta_data.get("floor_plan")
        self._v9_zm = building_meta_data.get("zone_map")
        super().__init__(building_meta_data, action_spec, parameters)

    def reset(self):
        super().reset()
        self.v9_geom = ZoneGraphGeometry.from_maps(
            self._v9_fp, self._v9_zm, self.n_zones, fallback_area=self.zone_area
        )
        self.v9_pde = FastIncrementalPdeJumpObserver(self.v9_geom, max_buf=288)
        self.v9_hmm = RetroactiveHaarJumpHMM(
            self.n_zones,
            self.v9_geom.ext_cvs,
            nu=self.V9_HMM_NU,
            hvac_rel_sig=self.V9_HVAC_REL_SIG,
            nbr_rel_sig=self.V9_NBR_REL_SIG,
            tout_sig_coef=self.V9_TOUT_SIG_COEF,
            sig_floor=self.V9_HMM_SIG_FLOOR,
            haar_max_k=self.V9_HAAR_MAX_K,
            drift_sig_per_step=self.V9_DRIFT_SIG_STEP,
            exact_dn1=self.V9_EXACT_DN1,
            bounce_reject=self.V9_BOUNCE_REJECT,
        )
        self._v9_ap_q: deque[dict[str, Any]] = deque(maxlen=4)
        self._v9_last_obs_occ: int = 0
        self._v9_prev_obs_occ: int = 0
        self._v9_p_vac_now = np.ones(self.n_zones, dtype=np.float64)
        self._v9_exp_n_now = np.zeros(self.n_zones, dtype=np.float64)
        self._v9_pvac_streak = np.zeros(self.n_zones, dtype=np.int32)
        self._v9_latched_mask = np.zeros(self.n_zones, dtype=bool)
        self._v9_ahu_off = np.zeros(self.num_ahus, dtype=bool)
        self._v9_last_obs_raw: np.ndarray | None = None
        self._v9_nf_night = 0
        self._v9_nf_morn = 0
        self._v9_nf_eve = 0
        self._v9_vac_z_steps = 0
        self._v9_vac_a_steps = 0
        self._v9_prestart_gated = 0
        self._v9_deep_pre_steps = 0
        self._v9_unlatch_count = 0
        self._v9_morn_prio_steps = 0
        self._v9_qh_diff_samples: list[float] = []
        self._v9_out_jump_err_prev: list[float] = []
        self._v9_out_jump_err_next: list[float] = []

    def _reconstruct_exact_hvac(
        self, ap: dict[str, Any], t0: np.ndarray, out_override: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reconstruct exact simulator `(conductance, supply_temp, reheat_w)` for step `t0 -> t1`."""
        run = ap["run"]            # (num_ahus,) int
        p_ahu = ap["p_ahu"]        # (num_ahus,) float64 decoded from f32
        sp = ap["sp"]              # (num_ahus,) float64 decoded from f32
        rec = ap["rec"]            # (num_ahus,) float64 decoded from f32
        damp = ap["damp"]          # (n_zones,)  float64 decoded from f32
        valves = ap["valves"]      # (n_zones,)  float64 decoded from f32
        p_water = ap["p_water"]    # scalar float64 decoded from f32
        pump_run = ap["pump_run"]  # int 0/1
        max_flow = ap["max_flow"]  # (n_zones,)
        water_k = ap["water_k"]    # scalar water sensor at start of step
        out_ahu = ap["out_ahu"] if out_override is None else np.full(self.num_ahus, float(out_override), dtype=np.float64)

        g = np.zeros(self.n_zones, dtype=np.float64)
        sa = np.empty(self.n_zones, dtype=np.float64)
        reheat = np.zeros(self.n_zones, dtype=np.float64)

        # Clamp recirculation to simulator max_recirculation = 0.7 (config.gin), min_damper = 0.1 if > 0
        for ai, grp in enumerate(self.groups):
            if not grp.size:
                continue
            oa = float(out_ahu[ai])
            if run[ai] <= 0 or p_ahu[ai] <= 0.0:
                sa[grp] = oa
                continue
            d_g = np.clip(damp[grp], 0.0, 1.0)
            # In vav.py damper_setting is clamped to [min_damper=0.1, 1.0] or 0.0 if off
            d_g = np.where(d_g > 0.0, np.maximum(d_g, self.MIN_DAMPER), 0.0)
            mf = np.maximum(max_flow[grp], 0.0)
            p_ratio = math.sqrt(max(0.0, float(p_ahu[ai])) / self.DESIGN_PRESSURE)
            f_unr = d_g * mf * p_ratio
            f_sum = float(np.sum(f_unr))
            if f_sum <= 1e-12:
                sa[grp] = oa
                continue
            # Flow-weighted start-of-step recirculation temperature (`simulator_flexible_floor_plan.py:693`)
            t_ret = float(np.dot(f_unr, t0[grp]) / f_sum)
            r_eff = min(max(float(rec[ai]), 0.0), self.MAX_RECIRCULATION)
            t_mix = r_eff * t_ret + (1.0 - r_eff) * oa
            t_sa = min(t_mix, float(sp[ai]))
            sa[grp] = t_sa
            scale = min(1.0, self.MAX_AHU_FLOW_M3S / f_sum)
            flow = f_unr * scale
            g_grp = flow * AIR_SIDE_RHO_CP
            g[grp] = g_grp

            if pump_run > 0 and p_water > 0.0:
                v_g = np.clip(valves[grp], 0.0, 1.0)
                w_cap = self.WATER_VALVE_CAPACITY * math.sqrt(p_water) * v_g
                eff = np.where(g_grp > 0.0, np.minimum(1.0, w_cap / np.maximum(g_grp, 1e-12)), 0.0)
                gap = water_k - t_sa
                if gap > 0.0:
                    headroom = self.MAX_DISCHARGE_K - t_sa
                    if headroom <= 0.0:
                        eff = np.zeros_like(eff)
                    else:
                        eff = np.minimum(eff, headroom / gap)
                reheat[grp] = eff * g_grp * gap
        return g, sa, reheat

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
            ap_next = self._v9_ap_q[-1]
            occ_step = self._v9_last_obs_occ if ap["mode"] else 0
            d_n = (self._v9_last_obs_occ - self._v9_prev_obs_occ) if ap["mode"] else 0
            t0_a = np.asarray(t0, dtype=np.float64)
            t1_a = np.asarray(observed, dtype=np.float64)

            if self.V9_EXACT_QH:
                out_used = float(np.mean(ap_next["out_ahu"])) if self.V9_OUT_LAG_USE_NEXT else ap["outside"]
                g_ex, sa_ex, rh_ex = self._reconstruct_exact_hvac(
                    ap, t0_a, out_override=out_used if self.V9_OUT_LAG_USE_NEXT else None
                )
                if len(self._v9_qh_diff_samples) < 300 and ap["mode"]:
                    qh_old = ap["h_cond"] * (ap["h_sup"] - t1_a) + ap["h_reh"]
                    qh_new = g_ex * (sa_ex - t1_a) + rh_ex
                    self._v9_qh_diff_samples.append(float(np.mean(np.abs(qh_new - qh_old))))
                # Diagnostic on hourly T_out jumps when d_n == 0: check whether ap["outside"] or ap_next["outside"] fits better!
                if ap["mode"] and d_n == 0 and abs(ap_next["outside"] - ap["outside"]) > 0.4 and self.v9_pde.last_q_raw is not None:
                    if len(self._v9_out_jump_err_prev) < 60:
                        (g_m_eff, _, _, g_ew_in, g_ew_out, c_ew_r, inv_ew,
                         g_iw, c_iw_r, inv_iw, g_door) = self.v9_pde._rates
                        def _cand_q(out_val, g_c, sa_c, rh_c):
                            qs = g_m_eff * (t1_a - self.v9_pde.t_m)
                            tew = (c_ew_r * self.v9_pde.t_ew + g_ew_in * t1_a + g_ew_out * out_val) * inv_ew
                            if self.v9_pde.e > 0:
                                eu, ev = self.v9_geom.edge_u, self.v9_geom.edge_v
                                tu, tv = t1_a[eu], t1_a[ev]
                                tiw = (c_iw_r * self.v9_pde.t_iw + g_iw * (tu + tv)) * inv_iw
                                qd = g_door * (tu - tv)
                                qn = self.v9_pde._fast_edge_sum(eu, ev, g_iw * (tu - tiw) + qd, g_iw * (tv - tiw) - qd)
                            else:
                                qn = 0.0
                            qh_c = g_c * (sa_c - t1_a) + rh_c
                            return self.v9_pde.c_air_rate * (t1_a - t0_a) + qs + g_ew_in * (t1_a - tew) + qn - qh_c - self.v9_pde.q_int_on
                        g_n, sa_n, rh_n = self._reconstruct_exact_hvac(ap, t0_a, out_override=ap_next["outside"])
                        qp = _cand_q(ap["outside"], g_ex, sa_ex, rh_ex) - self.v9_pde.last_q_raw
                        qn = _cand_q(ap_next["outside"], g_n, sa_n, rh_n) - self.v9_pde.last_q_raw
                        self._v9_out_jump_err_prev.append(float(np.median(np.abs(qp))))
                        self._v9_out_jump_err_next.append(float(np.median(np.abs(qn))))
                cond_u, sup_u, reh_u, out_u = g_ex, sa_ex, rh_ex, out_used
            else:
                cond_u, sup_u, reh_u, out_u = ap["h_cond"], ap["h_sup"], ap["h_reh"], ap["outside"]

            self.v9_pde.observe(
                t0_a, t1_a, out_u, ap["mode"],
                cond_u, sup_u, reh_u,
                occ_step=occ_step, d_n=d_n, w_slots=self.v9_hmm.w_slots,
            )
            self.v9_hmm.last_latched_mask = self._v9_latched_mask.copy()
            self.v9_hmm.update(
                occ_step=occ_step,
                mode=ap["mode"],
                q_raw=self.v9_pde.last_q_raw,
                qh=self.v9_pde.last_qh,
                q_nbr=self.v9_pde.last_qnbr,
                tout=out_u,
                sig_base_z=self.v9_pde.mad_ema,
            )

        # Strictly causal 1-step projection to current step using observed `cur_occ`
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

    def _v9_record_applied(self, obs: np.ndarray, act: dict[str, Any]) -> None:
        if not self.V9_ENABLE_PDE_HMM or not self.history:
            return
        h = self.history[-1]
        cont = np.asarray(act["continuous_action"], dtype=np.float32).astype(np.float64)
        disc = np.asarray(act["discrete_action"], dtype=np.int32)

        def _inv(name: str, norm_v, lo: float, hi: float):
            # Exact inverse of V7 `_native_action` using `_action_norm_cache` / `action_norm`
            cache = getattr(self, "_action_norm_cache", {})
            params = cache.get((name, lo, hi))
            if params is not None:
                lo_n, out_lo, _, span, denom = params
                return lo_n + (np.asarray(norm_v, dtype=np.float64) - out_lo) * denom / max(span, 1e-12)
            an = getattr(self, "action_norm", {}) or {}
            spec = an.get(name) or next((v for k, v in an.items() if str(k).endswith(name)), None)
            if spec:
                lo_n = float(spec.get("min_native_value", lo))
                hi_n = float(spec.get("max_native_value", hi))
                out_lo = float(spec.get("min_normalized_value", -1.0))
                out_hi = float(spec.get("max_normalized_value", 1.0))
                return lo_n + (np.asarray(norm_v, dtype=np.float64) - out_lo) * (hi_n - lo_n) / max(out_hi - out_lo, 1e-12)
            return lo + 0.5 * (np.asarray(norm_v, dtype=np.float64) + 1.0) * (hi - lo)

        sp = np.array([
            _inv(f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", cont[self.temp_indices[i]], 285.0, 305.0)
            for i in range(self.num_ahus)
        ], dtype=np.float64)
        p_ahu = np.array([
            _inv(f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", cont[self.pressure_indices[i]], 0.0, 2000.0)
            for i in range(self.num_ahus)
        ], dtype=np.float64)
        rec = np.array([
            _inv(f"{self.ahu_ids[i]}_recirculation_percentage_command", cont[self.recirculation_indices[i]], 0.0, 1.0)
            for i in range(self.num_ahus)
        ], dtype=np.float64)
        damp = _inv("supply_air_damper_percentage_command", cont[self.damper_indices], 0.0, 1.0)
        valves = _inv("reheat_valve_percentage_command", cont[self.valve_indices], 0.0, 1.0)
        if len(self.pressure_indices) > self.num_ahus:
            p_water = float(_inv("differential_pressure_setpoint", cont[self.pressure_indices[-1]], 0.0, 20.0))
        else:
            p_water = 0.0
        pump_run = int(disc[-1]) if disc.size > self.num_ahus else 0
        run = disc[: self.num_ahus].copy()

        max_flow = np.full(self.n_zones, 2.0, dtype=np.float64)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            fr = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(fr) & (fr > 0.0), fr, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        water_k = float(self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0))
        out_ahu = np.array([
            self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
            for idx in self.outside_obs
        ], dtype=np.float64)

        g_old = np.asarray(h["conductance"], dtype=np.float64).copy()
        for grp in self.groups:
            if grp.size:
                fs = float(np.sum(g_old[grp])) / self.AIR_CAPACITY
                if fs > self.MAX_AHU_FLOW_M3S:
                    g_old[grp] *= self.MAX_AHU_FLOW_M3S / fs

        self._v9_ap_q.append(dict(
            run=run, p_ahu=p_ahu, sp=sp, rec=rec, damp=damp, valves=valves,
            p_water=p_water, pump_run=pump_run, max_flow=max_flow,
            water_k=water_k, out_ahu=out_ahu, outside=float(np.mean(out_ahu)),
            mode=bool(h["mode"]), hour=float(self.step_meta["hour"]),
            h_cond=g_old,
            h_sup=np.asarray(h["supply"], dtype=np.float64).copy(),
            h_reh=np.asarray(h["reheat"], dtype=np.float64).copy(),
        ))

    def _learn(self, observed):
        self._v9_step_observer(observed)
        super()._learn(observed)

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        prev_latch = self._v9_latched_mask.copy()
        self._v9_ahu_off[:] = False
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            self._v9_latched_mask[:] = False
            self._v9_pvac_streak.fill(0)
            return low, high
        hour = float(self.step_meta["hour"])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        max_occ = w * self.n_zones
        if not (13.08 <= hour < self.end_hour - 0.08 and 0 < cur_occ < max_occ):
            self._v9_latched_mask[:] = False
            self._v9_pvac_streak.fill(0)
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        # Expected comfort penalty weight per K deviation if we relax zone z right now!
        risk = en / max(float(cur_occ), 1.0)

        above_gentle = pv >= self.V9_PVAC_GENTLE
        self._v9_pvac_streak = np.where(above_gentle, self._v9_pvac_streak + 1, 0)
        confirmed = (self._v9_pvac_streak >= self.V9_CONFIRM_STEPS) | (
            (pv >= self.V9_FAST_CONFIRM_PVAC) & (risk <= self.V9_RISK_DEEP_MAX)
        )
        if self.V9_ALLOW_UNLATCH:
            # Keep previous latch only if pv stayed >= V9_UNLATCH_PVAC (rescues retroactive Haar bounce-backs!)
            unlatched = prev_latch & (pv < self.V9_UNLATCH_PVAC)
            if np.any(unlatched):
                self._v9_unlatch_count += int(np.sum(unlatched))
            cand_vac = (prev_latch & (~unlatched)) | confirmed
        else:
            cand_vac = prev_latch | confirmed

        # Apply risk gate: NEVER relax a zone whose expected comfort cost per K exceeds V9_RISK_GENTLE_MAX!
        cand_vac = cand_vac & (risk <= self.V9_RISK_GENTLE_MAX)

        # Strict cardinality bound
        max_empty = max(0, self.n_zones - int(math.ceil(cur_occ / float(w))))
        if int(np.sum(cand_vac)) > max_empty:
            order = np.argsort(-pv)
            mask = np.zeros(self.n_zones, dtype=bool)
            if max_empty > 0:
                mask[order[:max_empty]] = cand_vac[order[:max_empty]]
            cand_vac = mask

        self._v9_latched_mask = cand_vac.copy()
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        arctic_hold = (out_now < self.V9_ARCTIC_FLOOR_OUT_K) and (hour < self.end_hour - 1.50)

        if np.any(cand_vac):
            self._v9_vac_z_steps += int(np.sum(cand_vac))
            med_ok = cand_vac & (pv >= self.V9_PVAC_MED) & (risk <= self.V9_RISK_MED_MAX)
            deep_ok = (
                cand_vac
                & (self._v9_pvac_streak >= self.V9_CONFIRM_STEPS)
                & (pv >= self.V9_PVAC_DEEP)
                & (risk <= self.V9_RISK_DEEP_MAX)
            )
            sb = np.where(med_ok, self.V9_SB_MED_K, self.V9_SB_GENTLE_K)
            lo_floor = self.V9_ARCTIC_FLOOR_K if arctic_hold else 270.0
            lo_std = np.maximum(lo0 - sb, lo_floor)
            low = np.where(deep_ok, lo_floor, np.where(cand_vac, lo_std, low))
            high = np.where(deep_ok, 320.0, np.where(cand_vac, hi0 + sb, high))

        # Whole-AHU empty shutoff: strict joint product AND joint risk gate!
        for ai, grp in enumerate(self.groups):
            if (
                grp.size
                and bool(np.all(cand_vac[grp]))
                and float(np.prod(pv[grp])) >= self.V9_AHU_EMPTY_PROD
                and float(np.sum(risk[grp])) <= self.V9_AHU_EMPTY_RISK_MAX
            ):
                if not arctic_hold:
                    self._v9_ahu_off[ai] = True
                    self._v9_vac_a_steps += 1
                    low[grp] = 270.0
                    high[grp] = 320.0
                else:
                    cur_t = self.current_air
                    if cur_t is None or float(np.min(cur_t[grp])) >= self.V9_ARCTIC_FLOOR_K + 0.2:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
        return low, high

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

        rem_to_start = (self.start_hour - hr) % 24.0
        # Adaptive pre-dawn target: before 04:00, if passive drift is positive (warm night / slab / internal gain),
        # flush deeper (`293.1 K`) while guaranteeing passive rebound >= `lo0 + 0.35 K` by `05:55`!
        tgt = lo0 + self.V9_NF_MARGIN_K
        pred_floor = lo0 + self.V9_NF_PRED_MIN_K
        if self.V9_NF_ADAPTIVE_DEEP and (not self.plan_mode) and (not self.weekend) and hr < 4.25:
            min_drift = float(np.min(d_off))
            if min_drift > 0.008 and out >= 285.0:
                rebound_steps = max(0.0, (self.start_hour - 0.15 - hr) * 12.0)
                safe_rebound = min(1.05, 0.45 * min_drift * rebound_steps)
                tgt = max(lo0 - 0.85, lo0 + 0.38 - safe_rebound)
                pred_floor = max(lo0 - 1.00, tgt - 0.18)

        # Case 1: Pre-dawn upcoming weekday (00:00 - 05:30)
        is_predawn = (
            not self.plan_mode
            and not self.weekend
            and self.V9_NF_START_H <= hr < self.start_hour - self.V9_NF_STOP_BEFORE_H - 1e-4
            and t_peak >= self.V9_NF_MIN_PEAK_K
            and out <= t_mean - self.V9_NF_MIN_DIFF_K
            and t_mean > tgt + 0.10
            and float(np.min(t)) > pred_floor
        )
        # Case 2: Evening free flush (19:00 - 23:55) before upcoming weekday (L3!)
        is_evening = False
        if self.V9_NF_EVENING and (not self.plan_mode) and hr >= self.end_hour:
            rem_wk = float(self.step_meta.get("rem_to_start_h", 99.0))
            if 6.0 <= rem_wk <= 12.0:  # upcoming weekday morning (Mon-Fri, i.e. Sun-Thu evening!)
                tgt_e = lo0 + 0.65
                if t_peak >= self.V9_NF_MIN_PEAK_K and out <= t_mean - (self.V9_NF_MIN_DIFF_K + 0.5) and t_mean > tgt_e + 0.20:
                    is_evening = True
                    tgt = tgt_e
                    pred_floor = lo0 + 0.40

        # Case 3: Occupied morning (06:00 - 11:30) free economizer subcooling strictly inside [294.2, 297.0]
        is_morn = (
            self.plan_mode
            and not self._standby_all_off
            and self.start_hour <= hr < 11.5
            and t_peak >= self.V9_NF_MORN_MIN_PEAK_K
            and out <= t_mean - (self.V9_NF_MIN_DIFF_K + 0.3)
            and float(np.min(t + d_off)) >= lo0 + 0.25
            and float(np.max(t + d_off)) <= hi0 + 0.25  # allow firing when warm room approaches 297 K!
        )
        if not (is_predawn or is_evening or is_morn):
            return None

        if is_morn:
            tgt = lo0 + 0.35
            pred_floor = lo0 + 0.22

        warm = (t + d_off) > (tgt + 0.08)
        if not np.any(warm):
            return None

        roi = self.V9_NF_ROI_NIGHT if (is_predawn or is_evening) else self.V9_NF_ROI_MORN
        p_cands = (self.MIN_PRESSURE, 320.0, 480.0) if (self.V9_NF_MULTI_PRESSURE and not is_evening and t_mean > tgt + 1.0) else (self.MIN_PRESSURE,)
        sa = out
        best = None
        best_net = 0.0
        for p in p_cands:
            avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
            req_q = np.where(warm, np.maximum(t + d_off - tgt, 0.0) * 1000.0 / gain, 0.0)
            req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt - sa, 0.5))
            damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
            flow = avail * damp
            f_sum = float(np.sum(flow))
            if f_sum > self.MAX_AHU_FLOW_M3S:
                flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum)
                f_sum = self.MAX_AHU_FLOW_M3S
            g = flow * self.AIR_CAPACITY
            pred = (t + d_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
            if float(np.min(pred)) < pred_floor:
                continue
            if is_morn and float(np.max(pred)) > hi0 - 0.02:
                continue
            cool_w = float(np.sum(g * np.maximum(pred - sa, 0.0)))
            fan_w = f_sum * p * 2.0 / 0.9
            # Net economic benefit: displaced chiller elec (discounted by 1/roi) minus fan elec
            net = (cool_w / 3.5) / roi - fan_w
            if net > best_net:
                best_net = net
                best = (p, damp, g)

        if best is None:
            return None
        p, damp, g = best
        if is_predawn:
            self._v9_nf_night += 1
        elif is_evening:
            self._v9_nf_eve += 1
        else:
            self._v9_nf_morn += 1
        if np.isfinite(out):
            self._outside_samples.append(out)
        return dict(
            run=1, pressure=float(p), setpoint=305.0, recirc=0.0,
            damper=damp, conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        if not self.V9_ENABLE_SAFE_PRESTART:
            return low, high
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        if soon:
            return low, high
        hr = float(self.step_meta["hour"])
        rem_h = self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])

        # L5a: Optional Deep Arctic Prestart (`00:00 - 02:00`, rem_h in (4.0, 6.0]) on extreme cold snaps!
        # Targets V7's own 4.2% (ood_b4/fairbanks_1) and 5.7% (ood_b0/minneapolis_1) morning comfort loss!
        if self.V9_DEEP_ARCTIC_PRESTART and (0.0 < rem_h <= self.V9_DEEP_ARCTIC_MAX_H):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = float(self.comfort_band[0]) + 0.08
            if rem_h > 4.0:
                deep_urg = np.zeros(self.n_zones, dtype=bool)
                for ai, grp in enumerate(self.groups):
                    if not grp.size:
                        continue
                    hp_s = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.25
                    ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.30
                    c_mask = (cold_delta[grp] >= self.V9_DEEP_ARCTIC_COLD_DELTA_K) & (deficit[grp] >= self.V9_DEEP_ARCTIC_MIN_DEFICIT_K)
                    if np.any(c_mask) and (hp_s or ld_s or float(np.mean(req_raw[grp] >= rem_steps)) >= 0.30):
                        # Only start when required recovery steps exceed rem_steps (first-law urgency!)
                        u_g = c_mask & (req_raw[grp] >= 0.90 * rem_steps)
                        if np.any(u_g):
                            deep_urg[grp] = u_g
                if np.any(deep_urg):
                    if self._standby_all_off:
                        self._standby_all_off = False
                        fd = self._free_drift(t, out_z, False)
                        self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                        self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                    self._early_preheat_active = True
                    self._early_tank_preheat = True
                    self._v9_deep_pre_steps += 1
                    step_tgt = t + deficit / rem_steps
                    low = np.where(deep_urg, np.maximum(low, np.minimum(target_lo, step_tgt + 0.15)), low)
                elif np.any(cold_delta >= self.V9_DEEP_ARCTIC_COLD_DELTA_K) and np.any(deficit >= self.V9_DEEP_ARCTIC_MIN_DEFICIT_K):
                    if np.any(req_raw >= max(1, rem_steps - self.TANK_LEAD_STEPS)):
                        self._early_tank_preheat = True
                return low, high

        # L5b: Optional Deep Desert Cool Prestart (02:00-05:00) on starved hot giant buildings (ood_b0/phoenix_5!)
        if self.V9_DEEP_COOL_PRESTART and (1.0 < rem_h <= self.V9_DEEP_COOL_MAX_H):
            hi0 = float(self.comfort_band[1])
            cool_def = np.maximum(t - hi0, 0.0)
            if float(np.max(cool_def)) >= 2.0:
                gain = np.maximum(self.theta[:, 5], 1e-6)
                cap = np.maximum(self.step_meta["max_flow"], 0.01)
                # Conservative P=280Pa cooling rate so we avoid 1500Pa morning fan spikes + hot cm!
                f_low = cap * math.sqrt(280.0 / self.DESIGN_PRESSURE) * 0.90
                drop = np.maximum(
                    (gain * f_low * self.AIR_CAPACITY * np.maximum(hi0 - 285.0, 2.0) / 1000.0)
                    / (1.0 + gain * f_low * self.AIR_CAPACITY / 1000.0) - 0.04,
                    0.03,
                )
                rem_steps = max(1, int(round(rem_h * 12.0)))
                c_urg = (cool_def >= 2.0) & (cool_def / drop >= 0.85 * rem_steps)
                if np.any(c_urg):
                    if self._standby_all_off:
                        self._standby_all_off = False
                        out_z_c = np.array([
                            self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                            for i in self.outside_obs
                        ])[self.zone_ahu]
                        fd = self._free_drift(t, out_z_c, False)
                        self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                        self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                    step_hi = t - cool_def / rem_steps
                    high = np.where(c_urg, np.minimum(high, np.maximum(hi0 - 0.08, step_hi - 0.10)), high)

        # L5c: Gate early heating prestart ONLY on clearly NON-starved AHUs (saves holidays + mild days, ZERO starved cm!)
        if self.V9_NONSTARVED_WAIT_0500 and (1.0 < rem_h <= 4.0) and np.any(low > s_min + 1.0):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            rem_steps = max(1, int(round(rem_h * 12.0)))
            allow = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                hp_s = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= self.V9_PRESTART_STARVED_HP
                ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.12
                req_s = float(np.max(req_raw[grp])) >= self.V9_PRESTART_REQ_MULT * rem_steps
                if (hp_s or ld_s or req_s) and float(np.max(deficit[grp])) >= self.V9_PRESTART_MIN_DEFICIT_K:
                    allow[grp] = True
            if np.any((~allow) & (low > s_min + 1.0)):
                self._v9_prestart_gated += 1
            low = np.where(allow, low, s_min)
            if not np.any(allow):
                self._early_tank_preheat = False
                self._early_preheat_active = False
        return low, high

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not mode:
            low, high = self._apply_safe_prestart(obs, t, low, high)
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            s_min = float(self.parameters["standby_minimum"])
            if self._standby_all_off or float(np.max(low)) <= s_min + 1.0:
                self.v9_pde.tick_standby_calibration()
        else:
            if self.V9_TIGHT_STEADY_MARGIN and self.step_count >= 12:
                hr = float(self.step_meta["hour"])
                if hr >= self.start_hour + 1.0 and float(np.min(low)) > self.comfort_band[0] + 0.008:
                    tight_ok = (self.prefit_err + 1.5 * self.prefit_std) < 0.035
                    low = np.where(tight_ok, np.minimum(low, float(self.comfort_band[0]) + 0.006), low)
                    high = np.where(tight_ok, np.maximum(high, float(self.comfort_band[1]) - 0.006), high)
            low, high = self._apply_afternoon_hmm_band(low, high, mode)
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _water_target(self):
        if self.V9_FAST_TANK_DRAIN:
            old_r = self.DRAIN_ENERGY_RATIO
            is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
            self.DRAIN_ENERGY_RATIO = 0.72 if is_fri else 0.82
            try:
                return super()._water_target()
            finally:
                self.DRAIN_ENERGY_RATIO = old_r
        return super()._water_target()

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        """Enhanced V7 `_candidate_objectives` with `p_2nd`, `250/320 Pa`, `0.75*full`, `MAX_AHU_FLOW=20`, `dp=4.5`."""
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5))
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if storage_v is not None:
            hi_gen = np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP))
            cooling = np.maximum(t + d - hi_gen, 0.0) * 1000.0 / gain
        else:
            hi_gen = hi
            cooling = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        has_cool = bool(np.any(cooling > 0.0))

        def _needed(sa):
            cf = None
            if has_cool:
                cg = hi_gen - sa
                cf = np.where(cg > 0.10, cooling / (self.AIR_CAPACITY * np.maximum(cg, 0.10)), 0.0)
            hf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)))
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            return cf if cf is not None else (hf if hf is not None else np.zeros((sa.shape[0], group.size), dtype=float))

        def _p2_from_ratio(ratio_arr):
            if group.size < 2:
                return np.clip(self.DESIGN_PRESSURE * np.max(ratio_arr, axis=1) ** 2, 200.0, 2000.0)
            ratios = np.partition(ratio_arr, -2, axis=1)[:, -2]
            return np.clip(self.DESIGN_PRESSURE * ratios ** 2, 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        ratio0 = needed0 / cap
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(ratio0, axis=1) ** 2, 200.0, 2000.0)
        p2_0 = _p2_from_ratio(ratio0)

        # Modes: 0=full, 1=0.55*full, 2=200, 3=0.30*full, 4=p_2nd, 5=0.75*full, 6=260, 7=340
        n0 = len(sp)
        idx_l = [np.arange(n0)]
        slices: list[tuple[int, int, int]] = []
        off = n0
        has_m4 = False
        for cond, mc in (
            (full0 > 350.0, 1),
            (full0 > 240.0, 2),
            (full0 > 450.0, 3),
            ((full0 - p2_0) > 60.0, 4),
            (full0 > 400.0, 5),
            (full0 > 310.0, 6),
            (full0 > 460.0, 7),
        ):
            ii = np.flatnonzero(cond)
            if ii.size:
                idx_l.append(ii)
                nxt = off + ii.size
                slices.append((mc, off, nxt))
                off = nxt
                if mc == 4:
                    has_m4 = True
        idx = np.concatenate(idx_l) if slices else idx_l[0]
        sp, rec = sp[idx], rec[idx]

        def _pm(f, p2):
            out_p = f.copy()
            for mc, s, e in slices:
                if mc == 1:
                    out_p[s:e] = np.maximum(200.0, 0.55 * f[s:e])
                elif mc == 2:
                    out_p[s:e] = 200.0
                elif mc == 3:
                    out_p[s:e] = np.maximum(200.0, 0.30 * f[s:e])
                elif mc == 4:
                    out_p[s:e] = p2[s:e]
                elif mc == 5:
                    out_p[s:e] = np.maximum(200.0, 0.75 * f[s:e])
                elif mc == 6:
                    out_p[s:e] = 260.0
                elif mc == 7:
                    out_p[s:e] = 340.0
            return out_p

        p = _pm(full0[idx], p2_0[idx] if has_m4 else None)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed0[idx] / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        ratio1 = needed / cap
        full = np.clip(self.DESIGN_PRESSURE * np.max(ratio1, axis=1) ** 2, 200.0, 2000.0)
        p = _pm(full, _p2_from_ratio(ratio1) if has_m4 else None)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        f_sum_unr = flow.sum(axis=1)
        ret = np.dot(flow, t) / np.maximum(f_sum_unr, 1e-9)
        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        # Exact AHU max_air_flow_rate = 20.0 m^3/s scaling!
        f_scale = np.minimum(1.0, self.MAX_AHU_FLOW_M3S / np.maximum(f_sum_unr, 1e-9))
        flow_eff = flow * f_scale[:, None]
        g = flow_eff * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        # Pump dp throttle candidates: 10.0 bar and 4.5 bar
        vs_max = np.max(q / kv, axis=1)
        th10 = np.flatnonzero(vs_max > math.sqrt(10.0))
        th45 = np.flatnonzero(vs_max > math.sqrt(4.5))
        if th10.size or th45.size:
            parts_i = [np.arange(len(p))]
            parts_q = [q]
            if th10.size:
                parts_i.append(th10)
                parts_q.append(np.minimum(q[th10], math.sqrt(10.0) * kv[th10]))
            if th45.size:
                parts_i.append(th45)
                parts_q.append(np.minimum(q[th45], math.sqrt(4.5) * kv[th45]))
            ii = np.concatenate(parts_i)
            q = np.vstack(parts_q)
            sp, rec, mixed, sa, p, damp, g, kv = (v[ii] for v in (sp, rec, mixed, sa, p, damp, g, kv))

        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr * q.sum(axis=1)
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        credit_on = None
        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            cool_stored_k = np.maximum(np.maximum(t + d, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * storage_v).sum(axis=1)

        s_min = float(self.parameters["standby_minimum"])
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > s_min + 1.0
        )
        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], 0.015, 0.25)
            shadow = self.phys_kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
            obj = power + shadow * _expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            off_objective = float(shadow * _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum())
        else:
            shadow = self.parameters["comfort_cost"]
            viol = np.maximum(lo - predicted, 0.0) + np.maximum(predicted - hi, 0.0)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo = np.minimum(lo, self.comfort_band[0] + reserve)
                hi = np.maximum(hi, self.comfort_band[1] - reserve)
            tp = t + self.off_prediction[group, 0]
            off_v = np.maximum(lo - tp, 0.0) + np.maximum(tp - hi, 0.0)
            off_objective = float(shadow * (off_v + 2.0 * off_v ** 2).sum())

        return dict(
            power=power, objective=obj, off_objective=off_objective,
            setpoint=sp, recirc=rec, pressure=p, dampers=damp,
            supply=sa[:, 0], mixed=mixed, conductance=g, reheat=q, predicted=predicted,
        )

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if self.V9_ENABLE_B3_MPC:
            res = self._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        else:
            res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        s_min = float(self.parameters["standby_minimum"])
        has_active = float(np.max(low[group])) > s_min + 1.0
        has_relaxed = float(np.min(low[group])) < float(self.comfort_band[0]) - 0.5
        hr = float(self._cur_hour)
        cur_occ = float(self.step_meta["occ_total"])
        max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
        t = temperature[group]
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])

        # Check morning capacity-starved arrival prioritization (L7!)
        morn_prio = (
            self.V9_ENABLE_MORN_OCC_PRIO
            and self.plan_mode
            and self.start_hour <= hr < 10.5
            and 0.5 < cur_occ < max_occ - 0.5
            and has_active
            and (float(np.min(t)) < lo0 - 0.30 or float(np.max(t)) > hi0 + 0.30)
        )
        aft_reweight = (
            self.plan_mode
            and hr < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and has_active
            and (has_relaxed or (self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5))
        )
        if aft_reweight or morn_prio:
            active_z = ~self._v9_latched_mask[group]
            c_lo = np.where(active_z, lo0 + np.maximum(low[group] - self._base_band_low[group], 0.0), low[group])
            c_hi = np.where(active_z, hi0 - np.maximum(self._base_band_high[group] - high[group], 0.0), high[group])
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * off_sig, 0.015, 0.25)

            occ_den = max(1.0, cur_occ)
            if morn_prio and not aft_reweight:
                self._v9_morn_prio_steps += 1
                b = self.V9_MORN_OCC_BLEND
                u = 1.0 / max(1, self.n_zones)
                wz = (1.0 - b) * u + b * (self._v9_exp_n_now[group] / occ_den)
                # Preserve V7's quadratic urgency when dev > 5 K
                kappa_eff = float(self.phys_kappa)
            elif self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
                fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
                wz = np.where(active_z, np.maximum(fl, self._v9_exp_n_now[group] / occ_den), 0.50 / max(1, self.n_zones))
                rem_steps = max(1.0, (self.end_hour - hr) * 12.0 - 1.0)
                kappa_eff = min(float(self.phys_kappa), max(1.0, 0.55 * rem_steps))
            else:
                wz = np.where(active_z, 1.0 / max(1, self.n_zones), 0.50 / max(1, self.n_zones))
                rem_steps = max(1.0, (self.end_hour - hr) * 12.0 - 1.0)
                kappa_eff = min(float(self.phys_kappa), max(1.0, 0.55 * rem_steps))

            sw = kappa_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz
            pred = res["predicted"]
            reg = _expected_regret_k(pred, c_lo[None, :], c_hi[None, :], scale[None, :])
            # Add exact quadratic knee (> 5.0 K) weighting on starved mornings/afternoons!
            over5 = np.maximum(np.maximum(c_lo[None, :] - pred, pred - c_hi[None, :]) - 5.0, 0.0)
            if np.any(over5 > 0.0):
                reg = reg + 0.4 * (over5 ** 2)
            obj = res["power"] + reg @ sw
            d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
            tp = t + d_off
            reg_off = _expected_regret_k(tp, c_lo, c_hi, scale_off)
            o5_off = np.maximum(np.maximum(c_lo - tp, tp - c_hi) - 5.0, 0.0)
            if np.any(o5_off > 0.0):
                reg_off = reg_off + 0.4 * (o5_off ** 2)
            res["objective"] = obj
            res["off_objective"] = float(reg_off @ sw)
        return res

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if self.plan_mode and np.any(self._v9_latched_mask[group]):
            return choice
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        if self.plan_mode and self._v9_ahu_off[ai]:
            if np.isfinite(outside):
                self._outside_samples.append(float(outside))
            return dict(
                run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
                damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
                conductance=np.zeros(group.size, dtype=float),
                supply=np.full(group.size, float(outside), dtype=float),
                reheat=np.zeros(group.size, dtype=float),
            )
        nf = self._v9_try_night_flush(group, temperature, free, max_flow, outside)
        if nf is not None:
            return nf
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def get_action(self, obs):
        act = super().get_action(obs)
        self._v9_record_applied(obs, act)
        return act

    def v9_diagnostics(self) -> dict[str, Any]:
        h = self.v9_hmm
        return dict(
            geom_valid=bool(self.v9_geom.valid),
            n_edges=int(self.v9_geom.n_edges),
            door_cvs=float(np.sum(self.v9_geom.edge_door_cvs)),
            pde_fits=int(self.v9_pde.n_fits_done),
            sig_jump_med_w=float(np.median(self.v9_pde.mad_ema) * OCC_HEAT_W),
            sig_d1_w=float(np.median(h.diag_d1)) if h.diag_d1 else -1.0,
            sig_h2_w=float(np.median(h.diag_h2)) if h.diag_h2 else -1.0,
            sig_h3_w=float(np.median(h.diag_h3)) if h.diag_h3 else -1.0,
            qh_mae_w=float(np.mean(self._v9_qh_diff_samples)) if self._v9_qh_diff_samples else -1.0,
            out_err_prev=float(np.mean(self._v9_out_jump_err_prev)) if self._v9_out_jump_err_prev else -1.0,
            out_err_next=float(np.mean(self._v9_out_jump_err_next)) if self._v9_out_jump_err_next else -1.0,
            vac_z_steps=int(self._v9_vac_z_steps),
            vac_a_steps=int(self._v9_vac_a_steps),
            unlatch_cnt=int(self._v9_unlatch_count),
            nf_night=int(self._v9_nf_night),
            nf_morn=int(self._v9_nf_morn),
            nf_eve=int(self._v9_nf_eve),
            prestart_gated=int(self._v9_prestart_gated),
            deep_pre_steps=int(self._v9_deep_pre_steps),
            morn_prio_steps=int(self._v9_morn_prio_steps),
        )


class V9HighRecPolicy(V9v5BasePolicy):
    """L2 + L10: Tight exact-qh noise model (`hvac_rel=0.0035, floor=0.060`) + exact Bayes soft weighting."""

    name = "V9_HighRec"
    V9_HVAC_REL_SIG = 0.0035
    V9_NBR_REL_SIG = 0.032
    V9_HMM_SIG_FLOOR = 0.060
    V9_HAAR_MAX_K = 4
    V9_PVAC_GENTLE = 0.982
    V9_PVAC_MED = 0.991
    V9_PVAC_DEEP = 0.9985
    V9_RISK_GENTLE_MAX = 0.0014
    V9_RISK_MED_MAX = 0.00055
    V9_RISK_DEEP_MAX = 0.00018
    V9_SB_GENTLE_K = 2.2
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.02   # virtually exact Bayesian exp_n / cur_occ!
    V9_AHU_EMPTY_PROD = 0.980
    V9_AHU_EMPTY_RISK_MAX = 0.0022


class V9NoTouPolicy(V9v5BasePolicy):
    """L4: Disable V7 mechanical cooling subcooling (`TOU_ETA = 0.0`) — only FREE economizer!"""

    name = "V9_NoTOU"
    TOU_ETA = 0.0

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        return None


class V9HalfTouNf2Policy(V9v5BasePolicy):
    """L3 + L4(0.55): Upgraded NF_Free_v2 (evening + deep adaptive rebound + morning + multi-P) + TOU_ETA=0.55."""

    name = "V9_HalfTOU_NF2"
    TOU_ETA = 0.55
    TOU_T_FLOOR = 294.8
    V9_NF_EVENING = True
    V9_NF_ADAPTIVE_DEEP = True
    V9_NF_MULTI_PRESSURE = True
    V9_NF_MIN_PEAK_K = 297.8
    V9_NF_MORN_MIN_PEAK_K = 298.0
    V9_NF_MIN_DIFF_K = 1.3
    V9_NF_ROI_NIGHT = 1.85
    V9_NF_ROI_MORN = 2.2


class V9DeepPrePolicy(V9v5BasePolicy):
    """L5: Deep Arctic Prestart (up to 6h when cold_delta>=33K & def>=12K) + Deep Desert Cool Prestart."""

    name = "V9_DeepPre"
    V9_DEEP_ARCTIC_PRESTART = True
    V9_DEEP_ARCTIC_MAX_H = 6.0
    V9_DEEP_ARCTIC_COLD_DELTA_K = 33.0
    V9_DEEP_ARCTIC_MIN_DEFICIT_K = 12.0
    V9_DEEP_COOL_PRESTART = True
    V9_DEEP_COOL_MAX_H = 4.0


class V9B3MpcPolicy(V9v5BasePolicy):
    """L6: B3 Light MPC (`p_2nd`, `260/340 Pa`, `0.75*full`, flow cap 20.0, `dp=4.5`, fast tank drain, tight margin)."""

    name = "V9_B3Mpc"
    V9_ENABLE_B3_MPC = True
    V9_TIGHT_STEADY_MARGIN = True
    V9_FAST_TANK_DRAIN = True


class V9MornOccAllPolicy(V9HighRecPolicy):
    """Full Stack: HighRec + Exact Bayes + NF_Free_v2 + HalfTOU + DeepPre + B3Mpc + Morning Arrival Prio!"""

    name = "V9_MornOcc_All"
    TOU_ETA = 0.55
    TOU_T_FLOOR = 294.8
    V9_NF_EVENING = True
    V9_NF_ADAPTIVE_DEEP = True
    V9_NF_MULTI_PRESSURE = True
    V9_NF_MIN_PEAK_K = 297.8
    V9_NF_MORN_MIN_PEAK_K = 298.0
    V9_NF_MIN_DIFF_K = 1.3
    V9_NF_ROI_NIGHT = 1.85
    V9_NF_ROI_MORN = 2.2
    V9_DEEP_ARCTIC_PRESTART = True
    V9_DEEP_COOL_PRESTART = True
    V9_ENABLE_B3_MPC = True
    V9_TIGHT_STEADY_MARGIN = True
    V9_FAST_TANK_DRAIN = True
    V9_ENABLE_MORN_OCC_PRIO = True
    V9_MORN_OCC_BLEND = 0.80


V9_V5_VARIANTS: dict[str, type] = {
    "V7_Ref": ThermalStorageNeuralMpcPolicy,
    "V9_BaseClean": V9v5BasePolicy,
    "V9_HighRec": V9HighRecPolicy,
    "V9_NoTOU": V9NoTouPolicy,
    "V9_HalfTOU_NF2": V9HalfTouNf2Policy,
    "V9_DeepPre": V9DeepPrePolicy,
    "V9_B3Mpc": V9B3MpcPolicy,
    "V9_MornOcc_All": V9MornOccAllPolicy,
}
