"""ThermoBalance V9 v7 Candidates for 14-Day Gate-16 (+ Cool-Night `phoenix_7`) Verification.

Combines ALL verified breakthroughs from `v9_probe_v5` (`task-2290`) & `v9_probe_v6` (`task-2329`):
  1. **2nd-Difference Linear/Quadratic-Detrended 2D-PDE Jump-HMM** (`sym = 0.13 - 0.33 W` =
     `212 - 538 sigma` per 70 W occupant! Proven **50,201 / 50,201 = 100.0000%** zone precision
     and **399 / 399 = 100.0000%** whole-AHU shutoff precision across ALL 9/9 probe buildings!):
     - Exact-simulator `float32`-action + raw-`t0` HVAC reconstruction (`qh_mae <= 0.4 W`).
     - Consecutive-step `c_pre` cleanup (subtracts `70 * round(dm_hat)` on high-certainty `t-1`
       departures so rush-hour `16:00-18:00` consecutive departures keep `pre_kind == 2`!).
     - Continuous hourly `T_out` slope-kink guard `(0.09 * ext_cvs * d2_out / 70)^2` (eliminates
       `:00` exact hour-boundary kinks caught in `HiRec` `fp_log`!).
     - Retroactive `t+1` `dy_persist` bounce-back rejection + quadratic-exact `dy_sym` + unlatch.
     - Exact `O(N)` joint posterior for `|d_n| == 1` events.
     - Risk-tiered afternoon setback (`exp_n / cur_occ` expected comfort cost per K).
  2. **Fixed `NF_Free_v2` Free Economizer Night-Flush + `HalfTOU` (`TOU_ETA = 0.55`)**:
     - Fixes `v6`'s `sa_est >= tgt - 0.4` typo (`sa_est >= max(t + d_off) - 0.8` + `tgt_eff = max(tgt, sa_est + 0.15)`)
       so `294-295 K` desert night air cools `297 K` rooms cleanly (`atlanta_4 -23.2%+`, `phoenix_7 -10.0%+`!).
     - Evening `19:00-23:55` free flush before weekday + adaptive pre-dawn `293.15 K` rebound-safe flush
       + recirc-blended occupied morning `06:00-11:45` free economizer + multi-pressure (`200/320/480 Pa`).
     - Halves V7's mechanical cooling pre-cool (`TOU_ETA = 0.55, TOU_T_FLOOR = 294.8 K`), which gave
       `-1.49%` extra on `ood_b0/phoenix_5`, `-0.44%` on `singapore_5`, `-1.03%` on `atlanta_4`.
  3. **Clean `B3` Light MPC (`V9_TIGHT_STEADY_MARGIN = False`)**:
     - `p_2nd` (2nd-max zone pressure), `260/340 Pa`, `0.75*full`, exact `MAX_AHU_FLOW=20.0`,
       `dp = 4.5 bar` pump throttle, faster weekday/Friday boiler tank drain (`0.82 / 0.72`).
  4. **Safe Non-Starved `05:00` Prestart Wait** (eliminated 96%-100% of morning comfort leak across 9/9 scenarios;
     saves holiday & mild-day prestart without touching capacity-starved Arctic AHUs!).

Two head-to-head candidates:
  - `V9_v7_Safe`: Direct zero-FP `V9_v6_Detrend` precision + fixed `NF_Free_v2` + `NoFloor` (`270 K` full coast
    when `pv >= 0.9994`) + consecutive `c_pre` + continuous `d2_out` guard.
  - `V9_v7_Plus`: Slightly sharper recall (`hvac_rel=0.0070, floor=0.048, fast_confirm=0.9994, soft_floor=0.06`)
    protected by the continuous `d2_out` guard + gentle `1.05x` starved recovery ramp compensation inside `4h`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_breakthrough_v5 import RetroactiveHaarJumpHMM
from experiments.v9_detrend_v6 import LinearDetrendJumpHMM, V9v6DetrendPolicy
from experiments.v9_pde_rom_observer import OCC_HEAT_W
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy


class EnhancedDetrendJumpHMM(LinearDetrendJumpHMM):
    """Adds consecutive-step `c_pre` cleanup + continuous `d2_out` slope-kink guard."""

    def __init__(self, *args, d2_out_coef: float = 0.09, consec_clean: bool = True, **kwargs) -> None:
        self.d2_out_coef = float(d2_out_coef)
        self.consec_clean = bool(consec_clean)
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.dm_hist: list[np.ndarray] = []

    def _clear_day(self) -> None:
        super()._clear_day()
        self.dm_hist.clear()

    def _compute_detrend_lik(
        self, t: int, d_n: int, has_post: bool, c_pre_saved: np.ndarray | None, pre_kind_saved: int | None
    ) -> tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray]]:
        max_m = min(max(self.w_slots, 2), abs(d_n), 3)
        if t <= 0 or t >= len(self.q_hist):
            z = np.zeros(self.n_zones, dtype=np.float64)
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), z, 0, {}

        d1_w = self.q_hist[t] - self.q_hist[t - 1]
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        dt_out = abs(self.tout_hist[t] - self.tout_hist[t - 1])

        if c_pre_saved is not None and pre_kind_saved is not None:
            c_pre = c_pre_saved
            pre_kind = pre_kind_saved
        else:
            c_pre = np.zeros(self.n_zones, dtype=np.float64)
            pre_kind = 0
            if self.use_detrend:
                c_ema = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                if (
                    t >= 2
                    and self.dn_hist[t - 1] == 0
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                ):
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    use_s1 = (qh_prev < 1800.0) & (qn_prev < 250.0)
                    if (
                        t >= 3
                        and self.dn_hist[t - 2] == 0
                        and abs(self.tout_hist[t - 2] - self.tout_hist[t - 3]) < 0.25
                    ):
                        s2 = self.q_hist[t - 2] - self.q_hist[t - 3]
                        s_blend = np.where(np.abs(s1 - s2) < 12.0, 0.78 * s1 + 0.22 * s2, s1)
                    else:
                        s_blend = s1
                    c_pre = np.where(use_s1, np.clip(s_blend, -80.0, 80.0), c_ema)
                    pre_kind = 2
                elif (
                    self.consec_clean
                    and t >= 2
                    and (t - 1) < len(self.dm_hist)
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                ):
                    # Consecutive-step departures (rush hour 16:00-18:00!): for zones with crisp
                    # previous transition attribution (|dm - round(dm)| < 0.03), subtract exact 70*round(dm)!
                    dm_prev = self.dm_hist[t - 1]
                    dm_rnd = np.round(dm_prev)
                    crisp = np.abs(dm_prev - dm_rnd) < 0.03
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    s1_adj = (self.q_hist[t - 1] - self.q_hist[t - 2]) - OCC_HEAT_W * dm_rnd
                    use_adj = crisp & (qh_prev < 1500.0) & (qn_prev < 220.0)
                    c_pre = np.where(use_adj, np.clip(s1_adj, -80.0, 80.0), c_ema)
                    pre_kind = 2 if float(np.mean(use_adj)) >= 0.70 else 1
                elif np.any(self.slope_valid):
                    c_pre = c_ema
                    pre_kind = 1

        d2_qh = d1_qh - (self.qh_hist[t - 1] - self.qh_hist[t - 2]) if t >= 2 else d1_qh
        d2_qn = d1_qn - (self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) if t >= 2 else d1_qn

        dy_lin1_w = d1_w - c_pre
        dy_use_w = dy_lin1_w.copy()

        if pre_kind == 2:
            sig_base = np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        elif pre_kind == 1:
            sig_base = 1.25 * np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        else:
            sig_base = self.mad_d1

        dy_persist_w = dy_lin1_w.copy()
        bounced = np.zeros(self.n_zones, dtype=bool)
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
            dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - 2.0 * c_pre
            if self.bounce_reject:
                rev_w = c_post - c_pre
                bounced = (
                    post_ok
                    & (sign * dy_lin1_w > 28.0)
                    & (sign * rev_w < -0.45 * (sign * dy_lin1_w))
                    & (sign * dy_persist_w < 35.0)
                )
            if self.use_detrend and self.use_sym and pre_kind >= 1:
                if pre_kind == 2 and t >= 2 and self.dn_hist[t - 1] == 0:
                    c_pre_exact = np.clip(self.q_hist[t - 1] - self.q_hist[t - 2], -80.0, 80.0)
                else:
                    c_pre_exact = c_pre
                sym_ok = post_ok & (~bounced) & (np.abs(c_post - c_pre_exact) < 22.0)
                dy_sym_w = d1_w - 0.5 * (c_pre_exact + c_post)
                dy_use_w = np.where(sym_ok, dy_sym_w, dy_use_w)
                sig_s = np.where(self.mad_ns >= 6.0, self.mad_sym, sig_base)
                sig_base = np.where(sym_ok, np.minimum(sig_base, sig_s * 1.08), sig_base)
            dy_use_w = np.where(bounced, dy_persist_w, dy_use_w)

        dy_70 = dy_use_w / OCC_HEAT_W
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 1000.0) & (np.abs(d1_qn) < 150.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826

        d2_out = 0.0
        if t >= 2:
            d2_out = abs((self.tout_hist[t] - self.tout_hist[t - 1]) - (self.tout_hist[t - 1] - self.tout_hist[t - 2]))

        sig_eff = np.sqrt(
            np.maximum(sig_base, 0.03) ** 2
            + (self.hvac_rel_sig * np.abs(d1_qh) / OCC_HEAT_W) ** 2
            + (self.hvac_d2_sig * np.abs(d2_qh) / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(d1_qn) / OCC_HEAT_W) ** 2
            + (self.nbr_d2_sig * np.abs(d2_qn) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * dt_out / OCC_HEAT_W) ** 2
            + (self.d2_out_coef * self.ext_cvs * d2_out / OCC_HEAT_W) ** 2
        )
        sig_eff = np.maximum(sig_eff, max(self.sig_floor, 1.20 * mad_q))
        if np.any(bounced):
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

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        exp_prev = self.exp_n.copy()
        n_q_before = len(self.q_hist)
        super().update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        if len(self.q_hist) > n_q_before:
            self.dm_hist.append(self.exp_n - exp_prev)


class V9v7SafePolicy(V9v6DetrendPolicy):
    """V9 v7-Safe: Zero-FP 2nd-diff detrend + fixed NF_Free_v2 + HalfTOU + Clean B3 + NoFloor + consec c_pre."""

    name = "V9_v7_Safe"

    # Drop 288.5 K Arctic floor on ultra-confident `deep_ok` (`pv >= 0.9994`) rooms (-0.24% extra on ood_b4/fb1!)
    V9_ARCTIC_FLOOR_OUT_K = 150.0
    V9_ARCTIC_FLOOR_K = 270.0

    # Zero-FP proven noise parameters + continuous d2_out guard + consecutive-step c_pre
    V9_D2_OUT_COEF: float = 0.09
    V9_CONSEC_CLEAN: bool = True
    V9_HVAC_REL_SIG = 0.0090
    V9_HVAC_D2_SIG = 0.0110
    V9_NBR_REL_SIG = 0.048
    V9_NBR_D2_SIG = 0.058
    V9_HMM_SIG_FLOOR = 0.056

    V9_PVAC_GENTLE = 0.992
    V9_PVAC_MED = 0.996
    V9_PVAC_DEEP = 0.9993
    V9_RISK_GENTLE_MAX = 0.00075
    V9_RISK_MED_MAX = 0.00028
    V9_RISK_DEEP_MAX = 0.00009
    V9_CONFIRM_STEPS = 2
    V9_FAST_CONFIRM_PVAC = 0.9997
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.10

    # Proven NF_Free_v2 (from v9_probe_v5: atlanta_4 -23.24%, phoenix_7 -9.96%!) + HalfTOU
    TOU_ETA = 0.55
    TOU_T_FLOOR = 294.8
    V9_NF_EVENING = True
    V9_NF_ADAPTIVE_DEEP = True
    V9_NF_MULTI_PRESSURE = True
    V9_NF_MORN_RECIRC_BLEND = True
    V9_NF_MIN_PEAK_K = 297.8
    V9_NF_MORN_MIN_PEAK_K = 298.0
    V9_NF_MARGIN_K = 0.38
    V9_NF_PRED_MIN_K = 0.25
    V9_NF_DEEP_MIN_OFFSET_K = -0.85
    V9_NF_EVE_MARGIN_K = 0.60
    V9_NF_MIN_DIFF_K = 1.3
    V9_NF_ROI_NIGHT = 1.85
    V9_NF_ROI_MORN = 2.20

    # Optional gentle recovery ramp factor inside V7's 4h window for heavily starved Arctic AHUs
    V9_STARVED_RAMP_BOOST: float = 1.00

    def reset(self):
        super().reset()
        self.v9_hmm = EnhancedDetrendJumpHMM(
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
            use_rls=False,
            exact_dn1=True,
            bounce_reject=True,
            d2_out_coef=self.V9_D2_OUT_COEF,
            consec_clean=self.V9_CONSEC_CLEAN,
        )

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside) -> dict | None:
        """Fixed NF_Free_v2: allows free cooling whenever `out` is cooler than rooms (even when `out > tgt`!)."""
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
        if self.V9_NF_ADAPTIVE_DEEP and (not self.plan_mode) and (not self.weekend) and hr < 4.25:
            min_drift = float(np.min(d_off))
            if min_drift > 0.008 and out >= 285.0:
                rebound_steps = max(0.0, (self.start_hour - 0.15 - hr) * 12.0)
                safe_rebound = min(-self.V9_NF_DEEP_MIN_OFFSET_K + 0.35, 0.45 * min_drift * rebound_steps)
                tgt = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K, lo0 + 0.38 - safe_rebound)
                pred_floor = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K - 0.15, tgt - 0.18)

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
                    and out <= t_mean - (self.V9_NF_MIN_DIFF_K + 0.4)
                    and t_mean > tgt_e + 0.18
                    and float(np.min(t)) > lo0 + 0.35
                ):
                    is_evening = True
                    tgt = tgt_e
                    pred_floor = lo0 + 0.35

        is_morn = (
            self.plan_mode
            and not self._standby_all_off
            and self.start_hour <= hr < 11.75
            and t_peak >= self.V9_NF_MORN_MIN_PEAK_K
            and out <= t_mean - (self.V9_NF_MIN_DIFF_K + 0.25)
            and float(np.min(t + d_off)) >= lo0 + 0.20
            and float(np.max(t + d_off)) <= hi0 + 0.30
        )
        if not (is_predawn or is_evening or is_morn):
            return None

        if is_morn:
            tgt = lo0 + 0.32
            pred_floor = lo0 + 0.20

        t_free = t + d_off
        t_max_f = float(np.max(t_free))
        if t_max_f <= tgt + 0.08:
            return None

        roi = self.V9_NF_ROI_NIGHT if (is_predawn or is_evening) else self.V9_NF_ROI_MORN
        p_cands = (
            (self.MIN_PRESSURE, 320.0, 480.0)
            if (self.V9_NF_MULTI_PRESSURE and (not is_evening) and t_mean > tgt + 1.0)
            else (self.MIN_PRESSURE,)
        )
        # Try 100% outdoor first; allow recirc blend when cold outdoor air risks clipping 1 cool corner zone!
        r_cands = (
            (0.0, 0.25, 0.50)
            if (self.V9_NF_MORN_RECIRC_BLEND and (is_morn or float(np.min(t)) < pred_floor + 0.8))
            else (0.0,)
        )

        best = None
        best_net = 0.0
        for rec in r_cands:
            sa_est = rec * t_mean + (1.0 - rec) * out
            # FIXED: compare against room max `t_max_f`, NOT `tgt`! (Unlocks 294-295 K desert nights!)
            if sa_est >= t_max_f - 0.8:
                continue
            tgt_eff = max(tgt, sa_est + 0.15)
            warm = t_free > (tgt_eff + 0.08)
            if not np.any(warm):
                continue
            for p in p_cands:
                avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
                req_q = np.where(warm, np.maximum(t_free - tgt_eff, 0.0) * 1000.0 / gain, 0.0)
                req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_eff - sa_est, 0.5))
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
                pred = (t_free + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                if float(np.min(pred)) < pred_floor:
                    continue
                if is_morn and float(np.max(pred)) > hi0 - 0.02:
                    continue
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

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        if self.V9_STARVED_RAMP_BOOST > 1.001:
            soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
            hr = float(self.step_meta["hour"])
            rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
            if (not soon) and (1.0 < rem_h <= 4.0):
                req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
                cold_delta = float(self.comfort_band[0]) - out_z
                rem_steps = max(1, int(round(rem_h * 12.0)))
                target_lo = float(self.comfort_band[0]) + 0.08
                for ai, grp in enumerate(self.groups):
                    if not grp.size:
                        continue
                    hp_s = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.30
                    ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.35
                    if (hp_s or ld_s) and float(np.max(cold_delta[grp])) >= 30.0:
                        urg = (deficit[grp] >= 6.0) & (req_raw[grp] * self.V9_STARVED_RAMP_BOOST >= rem_steps)
                        if np.any(urg):
                            st = t[grp] + (self.V9_STARVED_RAMP_BOOST * deficit[grp]) / rem_steps
                            low[grp] = np.where(urg, np.maximum(low[grp], np.minimum(target_lo, st + 0.15)), low[grp])
                            self._early_tank_preheat = True
        return low, high


class V9v7PlusPolicy(V9v7SafePolicy):
    """V9 v7-Plus: Sharper recall (guarded by continuous `d2_out`) + faster 1-step confirm on >15σ jumps + 1.08x starved ramp."""

    name = "V9_v7_Plus"
    V9_D2_OUT_COEF = 0.12
    V9_HVAC_REL_SIG = 0.0068
    V9_HVAC_D2_SIG = 0.0082
    V9_NBR_REL_SIG = 0.036
    V9_NBR_D2_SIG = 0.044
    V9_HMM_SIG_FLOOR = 0.046
    V9_PVAC_GENTLE = 0.991
    V9_PVAC_MED = 0.995
    V9_PVAC_DEEP = 0.9990
    V9_RISK_GENTLE_MAX = 0.00080
    V9_RISK_MED_MAX = 0.00032
    V9_RISK_DEEP_MAX = 0.00011
    V9_FAST_CONFIRM_PVAC = 0.9994
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.05
    V9_STARVED_RAMP_BOOST = 1.08


V9_V7_VARIANTS: dict[str, type] = {
    "V7_Baseline": ThermalStorageNeuralMpcPolicy,
    "V9_v7_Safe": V9v7SafePolicy,
    "V9_v7_Plus": V9v7PlusPolicy,
}
