"""ThermoBalance V9 -> v12 Push: Clean Targeted Follow-up + Exact Oracle-Occupancy Ceiling Probe.

Built directly on exact 30-day evidence from `v9_v11_probe30d` (`task-2545`):
  - `CoolLowP` won **4 / 4 (100%)** cooling scenarios (`ood_b0/phoenix_5` blower **`-1.33e-5`**, net `-0.66e-5`
    excl. the `glitch_margin` FP bug; `train_1/phoenix_5 -0.31%`; `singapore_5 -0.11%`; `singapore_2 -0.15%`!).
  - `V9_v11_Deep14` proved `hp_day_ema` cleanly separates `train_1/fb1` (`0.14`, **`-0.34e-5` proven twice!**)
    and `ood_b3/mp2` (`0.15`) from `ood_b4/fb1` (`0.38`) & `ood_b0/mp1` (`0.62`), BUT our threshold `0.33`
    accidentally blocked `ood_b4/fb1` (`dpS 203 -> 113`, `wk+ni = -3.73e-5`!), so `>7.5h` was never actually tested!
  - `V9_v11_NFTime` showed `30h` reheat cooldown (`phoenix_1 -2.48%`, `denver_3 -0.38%`) and cold-night guard
    `out < 287.5 K` (`denver_6 -2.82%`) are pure wins, WHILE evening `19:00-23:55` flush on warm nights had
    **1.06:1 (`atlanta_4`) to 1.36:1 (`phoenix_7`) POSITIVE ROI** — so lowering `roi_night` on warm nights
    (`out >= 288 K`) and tightening only on cold nights (`out < 287 K`) captures BOTH regimes!
  - `StandbySeedDetrendJumpHMM`'s two-sided `glitch_margin` fired `989-3,214` times/ep and spiked FPs —
    **REMOVED completely**; restored exact zero-FP `SafeConsecDetrendJumpHMM` (`99.9643%` precision!).
  - **NEW ROOT-CAUSE HMM FINDING (`w = 2` = `60.9%` of proxy, `z_rec = 0.650` vs `w = 1`'s `0.787`!)**:
    `LinearDetrendJumpHMM.update` ONLY updates `slope_ema` when `d_n == 0`! On 80-170 occupant `w = 2`
    buildings (`P(d_n == 0) = 3.7%` during 13:00-17:30 rush hour!), `slope_ema` froze at `12:55` and went
    stale for 3 hours straight! `FreshSlopeDetrendJumpHMM` updates `slope_ema` on EVERY step for the `95%+`
    unmoved zones (`|d_exp_n| < 0.02 & |d1 - c_ema| < 18 W`) + enables rush-hour uninvolved `dy_sym`!

Six clean variants (zero frozen edits, stdlib + numpy only; `OracleOcc` is pure white-box diagnostic ONLY!):
  1. `V9_v12_OracleOcc`  : Diagnostic upper bound — exact ground-truth afternoon occupancy fed to `V9FinalPolicy`.
  2. `V9_v12_FreshSlope` : Fixes frozen-at-12:55 `slope_ema` on `w=2` rush hour + uninvolved `dy_sym` + crisp `hvac_rel=0.0068`.
  3. `V9_v12_RealDeep13` : True `13.0 h` convex deep prestart (`hp_day >= 0.20` or `bldg_max >= 0.28`, `350 K` tank, excludes `train_1`!).
  4. `V9_v12_RealDeep20` : True `20.0 h` deep prestart (`1.65x` urgency, `gamma=0.92`, incl. Sunday daytime recovery!).
  5. `V9_v12_Cool200`    : Clean `CoolLowP` pushed to hard min `200 Pa`, `12.0 h`, `buf=0.16 K`, `mult=1.22`, `step_hi` `1.16x`.
  6. `V9_v12_NFPlus`     : Dual-regime `NF_Free`: aggressive warm-night (`roi=1.28, min_diff=0.85 K, deep=-1.35 K, Sun 18h`)
                           + smart cold-night (`out < 286.5 K`: `roi = 2.6 + 0.25*rem_wk`, no deep) + `30h` major-reheat gate (`>2 kW`).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_breakthrough_v5 import RetroactiveHaarJumpHMM
from experiments.v9_final_v9 import V9FinalPolicy
from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v8_candidates import SafeConsecDetrendJumpHMM


class FreshSlopeDetrendJumpHMM(SafeConsecDetrendJumpHMM):
    """Fixes the `slope_ema` frozen-at-12:55 bug during `w=2` rush hours (`d_n != 0` on 96% of steps!)."""

    def __init__(self, *args, consec_post: bool = True, **kwargs) -> None:
        self.consec_post = bool(consec_post)
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.fresh_slope_updates = 0
        self.consec_sym_refines = 0

    def _compute_detrend_lik(
        self, t: int, d_n: int, has_post: bool, c_pre_saved: np.ndarray | None, pre_kind_saved: int | None
    ) -> tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray]]:
        # Reuse SafeConsec logic, adding safe uninvolved `dy_sym` when `has_post` and `d_n[t+1] != 0`!
        if (
            not self.consec_post
            or not has_post
            or (t + 1) >= len(self.q_hist)
            or self.dn_hist[t + 1] == 0
        ):
            return super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)

        # Temporarily evaluate with `dn_hist[t+1] == 0` ONLY for zones strictly uninvolved at `t+1`
        # (`|c_post - c_pre_exact| < 15 W` and same-sign consecutive transition so no opposite-sign arrival mask).
        lik_base, c_pre, pre_kind, diag_b = super()._compute_detrend_lik(t, d_n, False, c_pre_saved, pre_kind_saved)
        if pre_kind < 1 or abs(self.tout_hist[t + 1] - self.tout_hist[t]) >= 0.25:
            return lik_base, c_pre, pre_kind, diag_b

        c_post = self.q_hist[t + 1] - self.q_hist[t]
        qh_post = np.abs(self.qh_hist[t + 1] - self.qh_hist[t])
        qn_post = np.abs(self.qnbr_hist[t + 1] - self.qnbr_hist[t])
        c_pre_ex = (
            np.clip(self.q_hist[t - 1] - self.q_hist[t - 2], -80.0, 80.0)
            if (pre_kind == 2 and t >= 2 and self.dn_hist[t - 1] == 0)
            else c_pre
        )
        post_ok = (qh_post < 1800.0) & (qn_post < 240.0)
        uninv_post = post_ok & (np.abs(c_post - c_pre_ex) < 15.0)
        # Also detect same-sign 1-step bounce-back (`dy_lin1` jumped -70 W then bounced +70 W while d_n[t+1] < 0!)
        sign = 1.0 if d_n > 0 else -1.0
        same_sign = (self.dn_hist[t + 1] > 0) == (d_n > 0)
        dy_lin1_w = diag_b["d2_w"]
        dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - 2.0 * c_pre
        bounced = np.zeros(self.n_zones, dtype=bool)
        if self.bounce_reject and same_sign:
            rev_w = c_post - c_pre
            bounced = (
                post_ok
                & (sign * dy_lin1_w > 28.0)
                & (sign * rev_w < -0.50 * (sign * dy_lin1_w))
                & (sign * dy_persist_w < 32.0)
            )
        if not (np.any(uninv_post) or np.any(bounced)):
            return lik_base, c_pre, pre_kind, diag_b

        d1_w = diag_b["d1_w"]
        dy_sym_w = d1_w - 0.5 * (c_pre_ex + c_post)
        dy_use_w = np.where(bounced, dy_persist_w, np.where(uninv_post, dy_sym_w, dy_lin1_w))
        d1_qh = diag_b["dqh"]
        d1_qn = diag_b["dqn"]
        dy_70 = dy_use_w / OCC_HEAT_W
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 1000.0) & (np.abs(d1_qn) < 150.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826
        sig_eff = np.maximum(diag_b["sig_w"] / OCC_HEAT_W, max(self.sig_floor, 1.22 * mad_q))
        if np.any(bounced):
            sig_eff = np.where(bounced, np.maximum(sig_eff * 1.6, 0.14), sig_eff)
        max_m = lik_base.shape[1] - 1
        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_eff[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -20.0, 20.0))
        diag_b["dy_w"] = dy_c * OCC_HEAT_W
        diag_b["dp_w"] = dy_persist_w
        diag_b["bounced"] = bounced
        self.consec_sym_refines += 1
        return lik, c_pre, pre_kind, diag_b

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        exp_prev = self.exp_n.copy()
        n_before = len(self.q_hist)
        super().update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        if not mode or len(self.q_hist) <= n_before:
            return
        t = len(self.q_hist) - 1
        d_n = self.dn_hist[t]

        # 1. CRITICAL FIX: Keep `slope_ema` FRESH on the ~95% UNMOVED zones even when `d_n != 0`!
        if t >= 1 and d_n != 0 and abs(self.tout_hist[t] - self.tout_hist[t - 1]) < 0.25:
            d1 = self.q_hist[t] - self.q_hist[t - 1]
            dqh = np.abs(self.qh_hist[t] - self.qh_hist[t - 1])
            dqn = np.abs(self.qnbr_hist[t] - self.qnbr_hist[t - 1])
            c_ref = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
            tol = np.where(self.slope_valid, 18.0, 32.0)
            unmoved = (
                (np.abs(self.exp_n - exp_prev) < 0.025)
                & (np.abs(d1 - c_ref) < tol)
                & (dqh < 800.0)
                & (dqn < 140.0)
                & (~self.last_latched_mask)
            )
            if np.any(unmoved):
                self.slope_ema = np.where(
                    unmoved,
                    np.where(self.slope_valid, 0.55 * self.slope_ema + 0.45 * d1, d1),
                    self.slope_ema,
                )
                self.slope_valid |= unmoved
                self.fresh_slope_updates += 1

        # 2. Retroactively refine `events[-2]` during consecutive-step rush-hour departures!
        if self.consec_post and d_n != 0 and len(self.events) >= 2:
            ev_prev = self.events[-2]
            ev_curr = self.events[-1]
            w = self.w_slots
            max_occ = w * self.n_zones
            if (
                (not ev_prev["refined"])
                and ev_curr["idx"] == ev_prev["idx"] + 1
                and ev_curr["idx"] == t
                and ev_prev["occ"] < max_occ
                and ev_curr["occ"] < max_occ
            ):
                lik_p, _, _, _ = self._compute_detrend_lik(
                    ev_prev["idx"], ev_prev["d_n"], True, ev_prev["c_pre"], ev_prev["pre_kind"]
                )
                ev_prev["lik_j"] = lik_p
                ev_prev["refined"] = True
                p_mid = RetroactiveHaarJumpHMM._apply_transition(
                    ev_prev["p_before"], w, ev_prev["d_n"], ev_prev["occ"], lik_p, self.exact_dn1
                )
                ev_curr["p_before"] = p_mid
                self.p_state = RetroactiveHaarJumpHMM._apply_transition(
                    p_mid, w, ev_curr["d_n"], ev_curr["occ"], ev_curr["lik_j"], self.exact_dn1
                )
                ks = np.arange(w + 1, dtype=np.float64)
                self.p_vac = self.p_state[:, 0].copy()
                self.exp_n = self.p_state @ ks


class V9v12DiagMixin(V9FinalPolicy):
    """Adds causal all-day heating pressurization EMA & last-reheat step (exact zero-FP HMM untouched!)."""

    def reset(self):
        super().reset()
        self._ahu_hp_day_ema = np.zeros(self.num_ahus, dtype=np.float64)
        self._ahu_hp_day_n = np.zeros(self.num_ahus, dtype=np.float64)
        self._v12_last_major_reheat_step = -9999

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
            self._v12_last_major_reheat_step = self.step_count
        return act

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["deep_pre_steps"] = int(getattr(self, "_v9_deep_pre_steps", 0))
        d["hp_day_max"] = round(float(np.max(self._ahu_hp_day_ema)), 3) if self.num_ahus else 0.0
        d["fresh_sl"] = int(getattr(self.v9_hmm, "fresh_slope_updates", 0))
        d["csym"] = int(getattr(self.v9_hmm, "consec_sym_refines", 0))
        return d


class V9v12OracleOccPolicy(V9v12DiagMixin):
    """PURE WHITE-BOX DIAGNOSTIC ONLY (NEVER submitted!): exact afternoon zone occupancy ceiling."""

    name = "V9_v12_OracleOcc"

    def reset(self):
        super().reset()
        self._v12_oracle_zone_occ: np.ndarray | None = None

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        occ = self._v12_oracle_zone_occ
        if occ is not None and mode and 13.00 <= float(self.step_meta["hour"]) < self.end_hour - 0.08:
            occ_a = np.asarray(occ, dtype=np.float64)
            self._v9_exp_n_now = occ_a.copy()
            self._v9_p_vac_now = np.where(occ_a <= 0.5, 1.0, 0.0)
            self._v9_pvac_streak = np.where(occ_a <= 0.5, 10, 0).astype(np.int32)
            oc = self.V9_CONFIRM_STEPS
            self.V9_CONFIRM_STEPS = 1
            try:
                return super()._apply_afternoon_hmm_band(low, high, mode)
            finally:
                self.V9_CONFIRM_STEPS = oc
        return super()._apply_afternoon_hmm_band(low, high, mode)


class V9v12FreshSlopePolicy(V9v12DiagMixin):
    """Fixes frozen-at-12:55 `slope_ema` during `w=2` rush hours + uninvolved `dy_sym` + crisp `hvac_rel`."""

    name = "V9_v12_FreshSlope"
    V9_HVAC_REL_SIG = 0.0068
    V9_HVAC_D2_SIG = 0.0082
    V9_NBR_REL_SIG = 0.044
    V9_NBR_D2_SIG = 0.052
    V9_HMM_SIG_FLOOR = 0.048
    V9_FAST_CONFIRM_PVAC = 0.9995

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        if self._v9_large_dense:
            self._v9_bonf_scale = min(0.45, 38.0 / float(self.n_zones))
            self.v9_hmm = FreshSlopeDetrendJumpHMM(
                self.n_zones,
                self.v9_geom.ext_cvs,
                nu=3.5,
                hvac_rel_sig=0.010 * 1.40,
                hvac_d2_sig=0.012 * 1.55,
                nbr_rel_sig=0.052 * 2.00,
                nbr_d2_sig=0.062 * 2.20,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.30,
                sig_floor=0.082,
                use_detrend=True,
                use_sym=True,
                use_rls=False,
                exact_dn1=True,
                bounce_reject=True,
                d2_out_coef=0.14,
                consec_post=True,
            )
        else:
            nbr_mult = 1.35 if door_dens > 1.55 else 1.0
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            self.v9_hmm = FreshSlopeDetrendJumpHMM(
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
                consec_post=True,
            )


class V9v12RealDeep13Policy(V9v12DiagMixin):
    """TRUE `13.0 h` deep convex prestart (`hp_day >= 0.20` OR `bldg_max >= 0.28` -> skips `train_1` `0.14`,
    fires 100% on `ood_b4` `0.38` & `ood_b0` `0.62`!), exact `350 K` tank, ZERO `glitch_margin`!"""

    name = "V9_v12_RealDeep13"
    PREHEAT_TANK_TARGET_K = 350.0
    V9_STARVED_DEEP_PRE_H = 13.0
    V9_STARVED_DEEP_COLD_DELTA_K = 28.0
    V9_STARVED_DEEP_DEFICIT_K = 10.5
    V9_STARVED_RAMP_BOOST = 1.15
    V12_HP_DAY_AHU_MIN: float = 0.20
    V12_HP_DAY_BLDG_MIN: float = 0.27
    V12_DEEP_REQ_MULT: float = 1.35
    V12_DEEP_GAMMA: float = 0.85

    def _deep_req_steps(self, obs: np.ndarray, t: np.ndarray):
        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        if not np.any(deficit > 0.5):
            return req_raw, req_raw, deficit, out_z
        max_flow = np.full(self.n_zones, 2.0, dtype=np.float64)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            fr = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(fr) & (fr > 0.0), fr, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        req_cap = req_raw.copy()
        for grp in self.groups:
            if not grp.size:
                continue
            cold = deficit[grp] > 2.0
            if np.any(cold):
                f_tot = float(np.sum(max_flow[grp][cold])) + self.MIN_DAMPER * float(np.sum(max_flow[grp][~cold]))
                if f_tot > self.MAX_AHU_FLOW_M3S:
                    req_cap[grp] *= f_tot / self.MAX_AHU_FLOW_M3S
        return req_raw, req_cap, deficit, out_z

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)

        if (not soon) and self.V9_STARVED_DEEP_PRE_H > 4.0 and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            req_raw, req_cap, deficit, out_z = self._deep_req_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = float(self.comfort_band[0]) + 0.12
            has_day_hist = bool(np.any(self._ahu_hp_day_n >= 24))
            bldg_hp_max = float(np.max(self._ahu_hp_day_ema)) if has_day_hist else 0.0
            deep_urg = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.30
                hp_s = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.35
                if not (ld_s or hp_s):
                    continue
                # Once 1 full day (`>= 24` heating steps) is observed, strictly require genuinely undersized plant!
                if has_day_hist:
                    ahu_ok = self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= self.V12_HP_DAY_AHU_MIN
                    if not (ahu_ok or bldg_hp_max >= self.V12_HP_DAY_BLDG_MIN):
                        continue
                cm = (
                    (cold_delta[grp] >= self.V9_STARVED_DEEP_COLD_DELTA_K)
                    & (deficit[grp] >= self.V9_STARVED_DEEP_DEFICIT_K)
                )
                u_g = cm & (self.V12_DEEP_REQ_MULT * req_cap[grp] >= rem_steps)
                if np.any(u_g):
                    deep_urg[grp] = u_g
            if np.any(deep_urg):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                self._v9_deep_pre_steps += 1
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V12_DEEP_GAMMA)
                # Use unscaled `req_raw` for `max_lift` floor (so we don't flatten the ramp!)
                max_lift = deficit / np.maximum(req_raw, 0.5)
                cap_floor = target_lo - 0.80 * max_lift * (rem_steps - 1.0)
                step_tgt = np.minimum(target_lo, np.maximum(t + 1.15 * alpha_h * deficit, cap_floor))
                low = np.where(deep_urg, np.maximum(low, step_tgt), low)
            # Keep `B1_COOL_JIT` active in `4.0 < rem_h <= B1_MAX_COOL_PRESTART_H`
            old_h = self.V9_STARVED_DEEP_PRE_H
            self.V9_STARVED_DEEP_PRE_H = 0.0
            try:
                _, high = super()._apply_safe_prestart(obs, t, low.copy(), high)
            finally:
                self.V9_STARVED_DEEP_PRE_H = old_h
            return low, high

        old_h = self.V9_STARVED_DEEP_PRE_H
        self.V9_STARVED_DEEP_PRE_H = 0.0
        try:
            low, high = super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_h
        return low, high


class V9v12RealDeep20Policy(V9v12RealDeep13Policy):
    """TRUE `20.0 h` deep prestart (incl. Sunday daytime recovery on deep freezes!) — brackets `7.5 -> 13 -> 20 h`."""

    name = "V9_v12_RealDeep20"
    V9_STARVED_DEEP_PRE_H = 20.0
    V9_STARVED_DEEP_COLD_DELTA_K = 22.0
    V9_STARVED_DEEP_DEFICIT_K = 7.5
    V9_STARVED_RAMP_BOOST = 1.25
    V12_DEEP_REQ_MULT = 1.75
    V12_DEEP_GAMMA = 0.94


class V9v12Cool200Policy(V9v12DiagMixin):
    """Proven `CoolLowP` winner CLEANED of `glitch_margin` FP bug + pushed to hard minimum `200 Pa / 12h`!"""

    name = "V9_v12_Cool200"
    B1_MAX_COOL_PRESTART_H = 12.0
    B1_COOL_ARRIVAL_BUFFER_K = 0.16
    B1_COOL_EFF_PRESSURE_PA = 200.0
    B1_COOL_SAFETY_MULT = 1.24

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
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        # Slightly firmer arrival ramp inside last 90 min (`1.18x`) so 200 Pa never leaves residual mCm!
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
        s_max = float(self.parameters["standby_maximum"])
        if 2 <= rem_steps <= 18 and np.any(high < s_max - 1.0):
            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
            excess = np.maximum(t - hi_goal, 0.0)
            firmer = np.maximum(hi_goal, t - 1.20 * excess / float(rem_steps))
            high = np.where((high < s_max - 1.0) & (excess > 0.05), np.minimum(high, firmer), high)
        return low, high


class V9v12NFPlusPolicy(V9v12DiagMixin):
    """Dual-regime `NF_Free`: aggressive warm-night slab flush (`roi=1.28, deep=-1.35 K, min_diff=0.85 K, Sun 18h`)
    + crisp cold-night protection (`out < 286.5 K`: time-discounted `roi`, no deep) + `30h` major-reheat gate (`>2 kW`)."""

    name = "V9_v12_NFPlus"
    V9_NF_STOP_BEFORE_H = 0.42  # Keep 25 min safe rebound buffer before 06:00 (fixes phoenix_7 +0.39 mCm!)
    V9_NF_MIN_DIFF_K = 0.85
    V9_NF_DEEP_MIN_OFFSET_K = -1.35
    V9_NF_EVE_MARGIN_K = 0.25

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        out = float(outside)
        if not math.isfinite(out):
            return None
        # Block free night-flush for 30h after MAJOR boiler heating (>2 kW -> saves phoenix_1 -2.5%, never hits phoenix_7!)
        if (self.step_count - self._v12_last_major_reheat_step) < 360:
            return None

        old_roi = self.V9_NF_ROI_NIGHT
        old_rm = self.V9_NF_ROI_MORN
        old_deep = self.V9_NF_ADAPTIVE_DEEP
        old_diff = self.V9_NF_MIN_DIFF_K
        rem_wk = float(self.step_meta.get("rem_to_start_h", 4.0))
        t_peak = self._peak_outside_est(out)
        if not self.plan_mode:
            if out < 286.5 and t_peak < 301.5:
                # Crisp Denver-style cold night: time-discount ROI so fan doesn't waste power at 20:00!
                self.V9_NF_ROI_NIGHT = 2.40 + 0.26 * min(max(rem_wk, 0.0), 11.0)
                self.V9_NF_ADAPTIVE_DEEP = False
                self.V9_NF_MIN_DIFF_K = 1.5
            else:
                # Warm night (`atlanta_4`, `phoenix_7`, `phoenix_5`): evening+night slab cooling has 1.1-1.4x+ ROI!
                self.V9_NF_ROI_NIGHT = 1.28
                self.V9_NF_ADAPTIVE_DEEP = True
                self.V9_NF_MIN_DIFF_K = 0.85
        else:
            self.V9_NF_ROI_MORN = 1.55

        try:
            res = super()._v9_try_night_flush(group, temperature, free, max_flow, outside)
            if res is not None:
                return res
            # Extra: Sunday daytime/afternoon (`12.0 < rem_wk <= 20.0`, i.e., Sun 10:00-18:00) free slab flush
            # when hot weekend building can dump heat cheaply before Monday (`out <= t_mean - 2.2 K`, `t_peak >= 300 K`)!
            if (not self.plan_mode) and self.weekend and (12.0 < rem_wk <= 20.0) and t_peak >= 300.0 and out >= 285.5:
                t = temperature[group]
                t_mean = float(np.mean(t))
                lo0 = float(self.comfort_band[0])
                tgt = lo0 + 0.45
                if out <= t_mean - 2.2 and t_mean > tgt + 0.4 and float(np.min(t)) > lo0 + 0.25:
                    gain = np.maximum(self.theta[group, 5], 1e-6)
                    cap = np.maximum(max_flow[group], 0.01)
                    d_off = free[group]
                    t_free = t + d_off
                    tgt_eff = max(tgt, out + 0.20)
                    warm = t_free > tgt_eff + 0.10
                    if np.any(warm):
                        p = self.MIN_PRESSURE
                        avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
                        req_q = np.where(warm, np.maximum(t_free - tgt_eff, 0.0) * 1000.0 / gain, 0.0)
                        req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_eff - out, 0.5))
                        damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                        flow = avail * damp
                        fs_u = float(np.sum(flow))
                        if fs_u > 1e-9:
                            t_ret = float(np.dot(flow, t) / fs_u)
                            fs = min(fs_u, self.MAX_AHU_FLOW_M3S)
                            if fs_u > self.MAX_AHU_FLOW_M3S:
                                flow = flow * (fs / fs_u)
                            g = flow * self.AIR_CAPACITY
                            pred = (t_free + gain * g * out / 1000.0) / (1.0 + gain * g / 1000.0)
                            if float(np.min(pred)) >= lo0 + 0.20:
                                cool_w = fs * self.AIR_CAPACITY * max(t_ret - out, 0.0)
                                fan_w = fs * p * 2.0 / 0.9
                                if (cool_w / 3.5) / 2.20 > fan_w:
                                    self._v9_nf_eve += 1
                                    self._outside_samples.append(out)
                                    return dict(
                                        run=1, pressure=float(p), setpoint=305.0, recirc=0.0,
                                        damper=damp, conductance=g,
                                        supply=np.full(group.size, out, dtype=float),
                                        reheat=np.zeros(group.size, dtype=float),
                                    )
            return None
        finally:
            self.V9_NF_ROI_NIGHT = old_roi
            self.V9_NF_ROI_MORN = old_rm
            self.V9_NF_ADAPTIVE_DEEP = old_deep
            self.V9_NF_MIN_DIFF_K = old_diff


V12_VARIANTS: dict[str, type] = {
    "V9_v12_OracleOcc": V9v12OracleOccPolicy,
    "V9_v12_FreshSlope": V9v12FreshSlopePolicy,
    "V9_v12_RealDeep13": V9v12RealDeep13Policy,
    "V9_v12_RealDeep20": V9v12RealDeep20Policy,
    "V9_v12_Cool200": V9v12Cool200Policy,
    "V9_v12_NFPlus": V9v12NFPlusPolicy,
}
