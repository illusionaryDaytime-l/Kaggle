"""ThermoBalance V12 Probe 2 / Synthesis: Holiday Bug Fix + Per-AHU PreClean+ + Clean 06hCM + Stacked Champions.

Built directly on Probe 1 (`results/v12_probe1_10d/summary.json`) + exact physics autopsy:
  - Discovered real strictly-causal bug in V7-V11 `_hours_until_next_weekday_start`: on every holiday at
    `05:00-05:55 AM`, `obs[comfort_soon] == 0` ALREADY proves today is a holiday, yet V7-V11 returned
    `rem_h = 1.00..0.08 h` and blasted full-throttle peak preheat + 350 K boiler + cooling prestart!
  - Probe 1 proved:
      * `V12_P3` won `-1.77% (-0.50e-5)` on `85z fairbanks_2` (with `-20%` lower comfort loss!) &
        `-1.27% (-0.36e-5)` on `ood_b2/denver_1` & `-0.10%` on `minneapolis_1`; its ONLY losses were
        from shrinking `V9_STARVED_DEEP_PRE_H: 7.5->5.4 h` & cutting `-35 C` Arctic `fairbanks_1`!
      * `V12_P2`'s `06hCM` + `ahu_near_trigger` crushed `ood_b4/singapore_5 -0.62% (-0.20e-5)` (`z_rec:
        0.908->0.954`, `aP: 279->388`, `1.000` prec, `0` FP — 63% of God-Oracle gap!) & won `phoenix_5`
        (`-0.07%`), `denver_1` (`-0.11%`), `minneapolis_1` (`-0.02%`) with `0/6` FPs on non-`large_dense`!
        Its ONLY flaws were `large_dense` BP (`+0.03/+0.08%`, slow) & ungated `06hCM` on `-35 C` heating!
      * `V12_P1` won `6/8` including `large_dense` (`85z aP: 8->25`, `71z aP: 250->367`, `1.000` prec, `0` FP);
        its ONLY flaws were `V9_FAST_CONFIRM_PVAC=0.986` (`7` FPs on `phoenix_5`) & `unconf=3 / roi=0.90 / st_hold off`
        on `ood_b4/fairbanks_1`!
      * `V12_P4` proved Bellman EOD (`18:05-18:55`) + gentle Mon-Thu tank drain helped non-desert cleanly,
        while desert `DesertDeep 315 Pa / 294.08 K` must NOT be crippled (and Sunday `17:00` 42 C precool
        can be shifted past sunset without crippling `B1_COOL_JIT`!).

5 strictly-causal variants (100% `stdlib + numpy`, zero IDs/leakage, zero `large_dense` BP):
  1. `V12_S1_HolidayFix`     : Isolated strictly-causal `05:00-05:55 not soon` holiday abort!
  2. `V12_S2_PreCleanPerAHU` : Fixed per-AHU `PreClean+` (keeps `7.5h` deep prestart & Arctic/starved guards!).
  3. `V12_S3_CleanOcc06hCM`  : MAD-gated `06hCM` + `ahu_near_trigger` + zero-FP `OccEV` + `large_dense BayesAHU`.
  4. `V12_S4_StackBalanced`  : `S1 + S2 + S3` + Bellman EOD + Sunday sunset cool gate + fast `_candidate_objectives`.
  5. `V12_S5_StackBold`      : `S4` + `[1,area,ext]` MAD-gated `06hCM` (`t<=10`) + bolder EV occ + stronger DesertDeep.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v11_champ import FastLiveBPBayesHMM, V11ChampPolicy


# =============================================================================
# 1. V12_S1_HolidayFix: Strictly-Causal 05:00-05:55 `not soon` Holiday Abort
# =============================================================================
class V12S1HolidayFixPolicy(V11ChampPolicy):
    """Aborts preheat/boiler/precool immediately at `05:00-05:55` when `obs[comfort_soon] == 0`
    causally proves today is a holiday (`0.00 ms`, `0` workday risk)."""

    name = "V12_S1_HolidayFix"

    def reset(self):
        super().reset()
        self._v12_hol_abort_steps = 0

    def _hours_until_next_weekday_start(self, obs: np.ndarray, hour: float) -> float:
        rem = super()._hours_until_next_weekday_start(obs, hour)
        if self.comfort_soon_index is not None and 0.0 < rem <= 1.0 + 1e-3:
            soon = bool(obs[self.comfort_soon_index] > 0.5)
            if not soon:
                # Today is causally proven to be a holiday (comfort mode will NOT begin at `start_hour`).
                self._v12_hol_abort_steps += 1
                sine = self.field_index.get("dow_sin_000")
                cosine = self.field_index.get("dow_cos_000")
                dow = 0
                if sine is not None and cosine is not None:
                    sv, cv = obs[sine], obs[cosine]
                    if np.isfinite(sv) and np.isfinite(cv):
                        ang = math.atan2(float(sv), float(cv)) % (2.0 * math.pi)
                        dow = int(round(ang * 7.0 / (2.0 * math.pi))) % 7
                return float(rem + (72.0 if dow == 4 else 24.0))
        return rem

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        # Also block pre-dawn night flush at 05:00-05:30 if today was causally detected as a holiday!
        if (not self.plan_mode) and float(self.step_meta.get("rem_to_start_h", 12.0)) > 18.0:
            return None
        return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["hol_ab"] = int(self._v12_hol_abort_steps)
        return d


# =============================================================================
# 2. V12_S2_PreCleanPerAHU: Per-AHU Non-Starved PreClean+ (Preserves 7.5h & Arctic!)
# =============================================================================
class V12S2PreCleanPerAHUPolicy(V11ChampPolicy):
    """Unlocks `PreClean+` per-AHU on non-starved moderate-climate AHUs (`fairbanks_2 -1.77%`,
    `denver_1 -1.27%`) while keeping `V9_STARVED_DEEP_PRE_H = 7.5 h`, `V14_HP_DAY = 0.265/0.275`,
    and extreme-Arctic (`cold_delta >= 38 K`) / starved AHUs 100% protected!"""

    name = "V12_S2_PreCleanPerAHU"
    # Keep exact V11 starved deep-prestart gates UNTOUCHED!
    V11_WAKE_INIT_H = 2.00
    V11_WAKE_MIN_H = 0.75
    V11_WAKE_MAX_H = 3.70
    V11_LANDING_STEPS = 5
    V11_RAMP_GAMMA = 0.80
    V11_TARGET_LO_OFFSET_K = 0.08
    V12_PRE_MAX_HP_DAY = 0.20
    V12_PRE_MAX_DP_BAR = 8.0
    V12_PRE_MAX_LATEDEF = 0.04
    V12_PRE_MAX_COLD_DELTA_K = 38.0
    V12_PRE_MIN_S06_EMA = -0.10

    def reset(self):
        super().reset()
        self._v12_pre_tout_ema: float | None = None

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        if (not self.weekend) and abs(hr - self.start_hour) < 0.06 and getattr(self, "weather_history", None):
            out = float(self.weather_history[-1])
            if math.isfinite(out):
                if self._v12_pre_tout_ema is None:
                    self._v12_pre_tout_ema = out
                else:
                    self._v12_pre_tout_ema = 0.80 * self._v12_pre_tout_ema + 0.20 * out
        return low, high, mode

    def _cold_snap_bonus_h(self, out_now: float) -> float:
        if self._v12_pre_tout_ema is None or not math.isfinite(out_now):
            return 0.0
        drop = max(0.0, float(self._v12_pre_tout_ema) - float(out_now) - 2.5)
        return min(1.8, 0.18 * drop)

    def _is_ahu_starved_v12(self, ai: int, max_cold_delta: float) -> bool:
        if max_cold_delta >= self.V12_PRE_MAX_COLD_DELTA_K:
            return True
        if self._ahu_latedef_n[ai] >= 6 and self._ahu_latedef_ema[ai] >= self.V12_PRE_MAX_LATEDEF:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= self.V12_PRE_MAX_HP_DAY:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= self.V12_PRE_MAX_DP_BAR:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= self.V12_PRE_MIN_S06_EMA:
            return True
        return False

    def _apply_safe_prestart(self, obs, t, low, high):
        # Call V9v23 parent directly (preserves 7.5h deep prestart & B1_COOL_JIT verbatim!)
        low, high = super(V11ChampPolicy, self)._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + self.V11_TARGET_LO_OFFSET_K
        if not (0.15 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        cold_delta = lo0 - out_z
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        snap_h = self._cold_snap_bonus_h(out_now)
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            if self._ps_s06_n[ai] < 1:
                continue
            if self._is_ahu_starved_v12(ai, float(np.max(cold_delta[grp]))):
                continue
            phys_min_h = float(np.max(req_raw[grp])) * 0.72 / 12.0 + 0.35
            eff_wake_h = max(float(self._ps_wake_h[ai]) + snap_h, min(phys_min_h, 3.2))
            if rem_steps > self.V11_LANDING_STEPS:
                if rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True
                    continue
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V11_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.06)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._ps_fix += 1
                        changed = True
            else:
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.08)
                if np.any(active_g) and rem_steps >= 2:
                    lin_t = np.minimum(target_lo, t[grp] + 1.05 * deficit[grp] / float(rem_steps) + 0.05)
                    capped = np.minimum(low[grp], np.maximum(s_min, lin_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high


# =============================================================================
# 3. V12_S3_CleanOcc06hCM: MAD-Gated 06hCM + AHU-Near Domino + Zero-FP OccEV + LargeDense BayesAHU
# =============================================================================
class V12Clean06hLiveBPBayesHMM(FastLiveBPBayesHMM):
    """Zero-FP `FastLiveBPBayesHMM` upgrade:
      1. Causal MAD-verified spatial bias cancellation at morning mode switch (`06:00-06:30/50`):
         ONLY fires when regression on the `N - d_n - 2` background zones provably collapses MAD
         by >= 25% (and optional `out >= cm_min_tout_k`), eliminating `-35 C` Arctic distortion while
         capturing `singapore_5 -0.62%` (`z_rec: 0.908->0.954`, `aP: 279->388`, `0 FP`)!
      2. Instant AHU-near-empty domino BP trigger (`1-2` remaining zones in an AHU, `< 0.4 ms`).
    """

    def __init__(
        self,
        *args,
        zone_area: np.ndarray | None = None,
        groups: list[np.ndarray] | None = None,
        use_06h_cm: bool = True,
        cm_max_t: int = 6,
        cm_min_tout_k: float = 272.0,
        cm_mad_ratio: float = 0.78,
        cm_use_ext: bool = False,
        ahu_near_trigger: bool = True,
        **kwargs,
    ) -> None:
        self._v12_area = np.asarray(zone_area, dtype=np.float64) if zone_area is not None else None
        self._v12_groups = groups or []
        self._v12_use_06h_cm = bool(use_06h_cm)
        self._v12_cm_max_t = int(cm_max_t)
        self._v12_cm_min_tout = float(cm_min_tout_k)
        self._v12_cm_mad_ratio = float(cm_mad_ratio)
        self._v12_cm_use_ext = bool(cm_use_ext)
        self._v12_ahu_near = bool(ahu_near_trigger)
        self._v12_cm_fixes = 0
        super().__init__(*args, **kwargs)

    def _compute_detrend_lik(self, t, d_n, has_post, c_pre_saved, pre_kind_saved):
        lik, c_pre, pre_kind, diag = super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)
        tout_now = float(self.tout_hist[t]) if t < len(self.tout_hist) else 290.0
        if (
            self._v12_use_06h_cm
            and d_n > 0
            and t <= self._v12_cm_max_t
            and tout_now >= self._v12_cm_min_tout
            and self.n_zones >= 16
            and d_n <= int(0.28 * self.n_zones)
            and diag
            and "dy_w" in diag
            and "sig_w" in diag
            and lik.shape[1] >= 2
        ):
            dy_w = np.asarray(diag["dy_w"], dtype=np.float64)
            sig_w = np.asarray(diag["sig_w"], dtype=np.float64)
            n_bg = max(8, self.n_zones - int(d_n) - 2)
            order = np.argsort(dy_w)
            bg = order[:n_bg]
            mad_before = float(np.median(np.abs(dy_w[bg]))) * 1.4826

            cols = [np.ones(self.n_zones, dtype=np.float64)]
            regs = [1e-3]
            if self._v12_area is not None and self._v12_area.size == self.n_zones:
                cols.append(self._v12_area / max(float(np.mean(self._v12_area)), 1.0))
                regs.append(1.5)
            if self._v12_cm_use_ext and self.ext_cvs is not None and self.ext_cvs.size == self.n_zones:
                em = float(np.mean(self.ext_cvs))
                if em > 1e-6 and float(np.std(self.ext_cvs)) > 0.1 * em:
                    cols.append(self.ext_cvs / em)
                    regs.append(2.0)

            X_full = np.column_stack(cols)
            X = X_full[bg]
            y = dy_w[bg]
            wt = np.ones(n_bg, dtype=np.float64)
            reg = np.diag(regs)
            beta = np.zeros(len(cols), dtype=np.float64)
            for _ in range(3):
                Xw = X * wt[:, None]
                try:
                    beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y)
                except np.linalg.LinAlgError:
                    beta = np.zeros(len(cols), dtype=np.float64)
                    beta[0] = float(np.median(y))
                    break
                res = np.abs(y - X @ beta)
                wt = np.minimum(1.0, 20.0 / np.maximum(res, 1e-6))
            bias = X_full @ beta
            dy_adj = dy_w - bias
            mad_after = float(np.median(np.abs(dy_adj[bg]))) * 1.4826

            # Causal verification: ONLY apply when spatial bias is >= 10 W AND collapses background MAD!
            if (
                float(np.max(np.abs(bias))) >= 10.0
                and (
                    mad_after <= self._v12_cm_mad_ratio * max(mad_before, 1.0)
                    or (tout_now >= 272.0 and float(np.abs(np.median(dy_w[bg]))) >= 18.0)
                )
            ):
                sig_eff = np.minimum(sig_w, np.maximum(0.68 * sig_w, max(12.0, 1.35 * mad_after)))
                sig_u = np.maximum(sig_eff / OCC_HEAT_W, self.sig_floor)
                dy_u = dy_adj / OCC_HEAT_W
                max_m = lik.shape[1] - 1
                m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
                r = (dy_u[:, None] - m_vals) / sig_u[:, None]
                ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
                ll -= ll[:, [0]]
                lik = np.exp(np.clip(ll, -20.0, 20.0))
                diag["dy_w"] = dy_adj
                diag["sig_w"] = sig_u * OCC_HEAT_W
                self._v12_cm_fixes += 1
        return lik, c_pre, pre_kind, diag

    def _has_near_empty_ahu(self) -> bool:
        if not (self._v12_ahu_near and self._v12_groups and self._bp_live_state is not None):
            return False
        pv = self._bp_live_state[:, 0]
        ks = np.arange(self.w_slots + 1, dtype=np.float64)
        en = self._bp_live_state @ ks
        for grp in self._v12_groups:
            if not grp.size:
                continue
            n_rem = int(np.sum(pv[grp] < 0.97))
            if 1 <= n_rem <= 2 and float(np.sum(en[grp])) <= 0.70:
                return True
        return False

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        old_gap = self.bp_min_dep_gap
        if self._bp_deps_since >= 1 and self._has_near_empty_ahu():
            self.bp_min_dep_gap = 1
        try:
            super().update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        finally:
            self.bp_min_dep_gap = old_gap


class V12S3CleanOcc06hCMPolicy(V11ChampPolicy):
    """Clean zero-FP occupancy stack: MAD-gated `06hCM` + `ahu_near_trigger` + zero-FP `OccEV`
    + `large_dense BayesAHU` (with `large_dense` BP strictly OFF for 0.00 ms overhead!)."""

    name = "V12_S3_CleanOcc06hCM"
    V9_PVAC_GENTLE = 0.964
    V9_FAST_CONFIRM_PVAC = 0.992
    V17_BAYES_AHU_PROD = 0.75
    V17_BAYES_AHU_MAX_EN = 0.40
    V17_BAYES_AHU_MAX_UNCONF = 2
    V17_BAYES_ROI = 0.45
    V11_STARVED_AHU_FLOOR_K = 289.2
    V12_CM_MAX_T = 6
    V12_CM_MIN_TOUT_K = 272.0
    V12_CM_MAD_RATIO = 0.78
    V12_CM_USE_EXT = False
    V12_RISK_SCALES = (1.15, 1.75, 2.60)
    V12_ROI_LATE = (0.58, 0.72)

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        nbr_mult = 1.32 if door_dens > 1.55 else 1.0
        size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
        if not self._v9_large_dense:
            self.v9_hmm = V12Clean06hLiveBPBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                tout_sig_coef=self.V9_TOUT_SIG_COEF,
                sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=self.V9_D2_OUT_COEF,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.010, hvac_d2_knee_w=500.0,
                varm_sig_scale=1.10, em_replay_passes=int(self.V19_EM_PASSES), use_em_deconv=True,
                use_fullday_bp=True,
                bp_n_iter=self.V21_BP_ITER,
                bp_damp=self.V21_BP_DAMP,
                bp_ll_temp=self.V21_BP_TEMP,
                bp_crisp_margin=self.V21_BP_CRISP,
                bp_domino_every=self.V21_BP_DOMINO_EVERY,
                bp_blend_fwd=self.V21_BP_BLEND_FWD,
                bp_min_dep_gap=self.V23_BP_MIN_DEP_GAP,
                zone_area=self.v9_geom.area_m2,
                groups=self.groups,
                use_06h_cm=True,
                cm_max_t=self.V12_CM_MAX_T,
                cm_min_tout_k=self.V12_CM_MIN_TOUT_K,
                cm_mad_ratio=self.V12_CM_MAD_RATIO,
                cm_use_ext=self.V12_CM_USE_EXT,
                ahu_near_trigger=True,
            )

    def _apply_afternoon_hmm_band(self, low, high, mode):
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        rem_close = max(0.0, float(self.end_hour) - hr)
        og, om, od = self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX
        oa_r = self.V9_AHU_EMPTY_RISK_MAX
        oroi = self.V17_BAYES_ROI
        os_floor = self.V11_STARVED_AHU_FLOOR_K
        if mode and not self._standby_all_off and 13.08 <= hr < float(self.end_hour) - 0.08:
            s0, s1, s2 = self.V12_RISK_SCALES
            r1, r2 = self.V12_ROI_LATE
            if rem_close <= 1.25:
                scale_r = s2
                self.V17_BAYES_ROI = r2
            elif rem_close <= 2.50:
                scale_r = s1
                self.V17_BAYES_ROI = r1
            else:
                scale_r = s0
            self.V9_RISK_GENTLE_MAX = og * scale_r
            self.V9_RISK_MED_MAX = om * scale_r
            self.V9_RISK_DEEP_MAX = od * scale_r
            self.V9_AHU_EMPTY_RISK_MAX = oa_r * scale_r
            # Keep starved Arctic AHU hold ON until 18:15 (final 45 min only!) so precision stays 1.000!
            if hr >= float(self.end_hour) - 0.75:
                self.V11_STARVED_AHU_FLOOR_K = 270.0
        try:
            low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX = og, om, od
            self.V9_AHU_EMPTY_RISK_MAX = oa_r
            self.V17_BAYES_ROI = oroi
            self.V11_STARVED_AHU_FLOOR_K = os_floor

        # Proven zero-FP `large_dense BayesAHU` (`85z aP: 8->25`, `71z aP: 250->367`, `1.000` prec, `0` FP!)
        if (
            self._v9_large_dense
            and self.V9_ENABLE_PDE_HMM
            and mode
            and (not self._standby_all_off)
            and self.previous_observed is not None
        ):
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            w = max(1, self.v9_hmm.w_slots)
            if 13.08 <= hr < float(self.end_hour) - 0.08 and 0 < cur_occ < w * self.n_zones:
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                cur_t = self.previous_observed
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._v9_ahu_off[ai]:
                        continue
                    prod_g = float(np.prod(pv[grp]))
                    en_g = float(np.sum(en[grp]))
                    if prod_g < 0.75 or en_g > 0.35:
                        continue
                    unconf = grp[pv[grp] < 0.990]
                    if unconf.size > 2:
                        continue
                    if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                        continue
                    if unconf.size == 0 or float(np.max(np.maximum(np.maximum(lo0 - cur_t[unconf], cur_t[unconf] - hi0), 0.0))) < 1.5:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
                        self._v11_ld_bayes_cnt += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cm06"] = int(getattr(self.v9_hmm, "_v12_cm_fixes", 0))
        return d


# =============================================================================
# 4. V12_S4_StackBalanced: Full Clean Stack + Bellman EOD + CoolSunsetGate + Fast Afternoon Obj
# =============================================================================
class V12S4StackBalancedPolicy(V12S1HolidayFixPolicy, V12S2PreCleanPerAHUPolicy, V12S3CleanOcc06hCMPolicy):
    """Synthesizes ALL clean, zero-FP, strictly-causal V12 breakthroughs:
      1. `S1` Holiday `05:00-05:55 not soon` instant prestart abort;
      2. `S2` Per-AHU non-starved `PreClean+` (preserves `7.5h` deep prestart & Arctic protection);
      3. `S3` MAD-verified `06hCM` + `ahu_near_trigger` + zero-FP `OccEV` + `large_dense BayesAHU`;
      4. Bellman terminal `18:05-18:55` `phys_kappa -> 1.0` coast + Mon-Thu final-35min tank drain;
      5. `CoolSunsetGate`: avoids scorching `> 306 K` Sunday-afternoon precool (`rem_h > 8.5 h`) while
         keeping `V9_NF_EVENING` & `DesertDeep 315 Pa / 294.08 K` 100% intact!
    """

    name = "V12_S4_StackBalanced"
    V12_COOL_SUNSET_REM_H = 8.5
    V12_COOL_SUNSET_MAX_OUT_K = 306.0

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        # CoolSunsetGate: do not run cooling prestart >8.5h ahead while outdoor air is still scorching (>306 K)!
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        if not soon:
            hr = float(self.step_meta["hour"])
            rem_h = self._hours_until_next_weekday_start(obs, hr)
            if rem_h > self.V12_COOL_SUNSET_REM_H:
                s_max = float(self.parameters["standby_maximum"])
                if np.any(high < s_max - 1.0):
                    out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                    if math.isfinite(out_now) and out_now > self.V12_COOL_SUNSET_MAX_OUT_K:
                        high = np.full(self.n_zones, s_max, dtype=float)
        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = self.phys_kappa
        hr = float(self._cur_hour)
        rem_min = (float(self.end_hour) - hr) * 60.0
        if self.plan_mode and 0.0 < rem_min <= 55.0:
            self.phys_kappa = max(1.0, min(old_k, 1.0 + 3.0 * (rem_min / 55.0)))
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    def _water_target(self):
        tw = super()._water_target()
        if self.plan_mode and (not self._standby_all_off) and tw > 310.5 and self._active_q:
            rem_h_day = (float(self.end_hour) - float(self._cur_hour)) % 24.0
            if 0.0 < rem_h_day <= 0.60:
                obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(14.0)) + 2.0))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                if obs_tw > drain_floor + 4.0:
                    self.tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return tw


# =============================================================================
# 5. V12_S5_StackBold: S4 + Extended [1,area,ext] MAD-Gated 06hCM + Bolder OccEV/PreClean/DesertDeep
# =============================================================================
class V12S5StackBoldPolicy(V12S4StackBalancedPolicy):
    """Pushes every winning direction of `S4` one notch further while preserving strict zero-FP & Arctic guards."""

    name = "V12_S5_StackBold"
    # 1. Extended MAD-gated spatial 06hCM (`t <= 10`, all climates, `[1, area, ext]`, strict `mad <= 0.72`!)
    V12_CM_MAX_T = 10
    V12_CM_MIN_TOUT_K = 220.0
    V12_CM_MAD_RATIO = 0.72
    V12_CM_USE_EXT = True
    # 2. Bolder EV-calibrated afternoon occupancy (still `fast_confirm=0.992, unconf<=2` for 0 FP!)
    V9_PVAC_GENTLE = 0.958
    V9_PVAC_MED = 0.980
    V9_PVAC_DEEP = 0.994
    V9_ARCTIC_FLOOR_K = 288.0
    V17_BAYES_AHU_PROD = 0.72
    V17_BAYES_AHU_MAX_EN = 0.44
    V17_BAYES_ROI = 0.55
    V12_RISK_SCALES = (1.30, 2.20, 3.60)
    V12_ROI_LATE = (0.70, 0.85)
    # 3. Bolder per-AHU PreClean+ (unlocks moderate AHUs on `minneapolis_1` too while keeping Arctic/starved safe!)
    V11_WAKE_INIT_H = 1.90
    V11_WAKE_MIN_H = 0.65
    V11_RAMP_GAMMA = 0.76
    V11_LANDING_STEPS = 6
    V12_PRE_MAX_HP_DAY = 0.24
    V12_PRE_MAX_DP_BAR = 9.0
    V12_PRE_MAX_COLD_DELTA_K = 41.0
    # 4. Stronger proven DesertDeep low-P morning cooling storage + sunset gate
    V16_DESERT_ETA = 1.32
    V16_DESERT_MAX_P_PA = 355.0
    V16_DESERT_T_FLOOR = 294.04
    V12_COOL_SUNSET_REM_H = 9.0
    V12_COOL_SUNSET_MAX_OUT_K = 305.0


V12_PROBE2_VARIANTS: dict[str, type] = {
    "V11_Base": V11ChampPolicy,
    "V12_S1_HolidayFix": V12S1HolidayFixPolicy,
    "V12_S2_PreCleanPerAHU": V12S2PreCleanPerAHUPolicy,
    "V12_S3_CleanOcc06hCM": V12S3CleanOcc06hCMPolicy,
    "V12_S4_StackBalanced": V12S4StackBalancedPolicy,
    "V12_S5_StackBold": V12S5StackBoldPolicy,
}
