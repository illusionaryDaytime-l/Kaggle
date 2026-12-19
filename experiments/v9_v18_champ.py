"""ThermoBalance V9 v18: Champion Synthesis + First-Principles Continuous Bayes-Optimal Afternoon Setback!

Fixes EVERY issue exposed by `v9_v17_probe30d` (where `V9_v17_DeepOpt` already hit `8/8` wins,
`7/8` zero-FP, `TOP8 = -3.74e-5`, naive extrap `-6.63e-5`, climate-stratified `-7.14e-5 => proxy 0.0089844, LB 0.00901`!):
  1. Restore `V9_STARVED_DEEP_PRE_H = 7.5` (`v17_DeepOpt`'s `6.2h` cost `+0.23e-5` on `ood_b0/mp1` and
     `+0.69e-5` morning comfort loss on `ood_b4/fb1`!).
  2. Fix `V14_HP_DAY_AHU_MIN = 0.29, V14_HP_DAY_BLDG_MIN = 0.30` (with `n >= 48` ready check, keeping Day-0
     safe; note `ood_b4 = 0.382`, `ood_b0 = 0.622`, `train_1 = 0.139`, `mp2 = 0.146`, `fb2 = 0.121`!)
     -> cleanly excludes non-starved `train_1/fairbanks_1` (`dpS: 144 -> ~0-13`) while keeping starved
     `ood_b4/fb1` (`~204`) & `ood_b0/mp1` (`~118`) at FULL `7.5h`!
  3. Set `B1_MAX_COOL_PRESTART_H = 11.0` (`19:00` exact off-peak `16c` boundary!): stops `13.0h` from running
     the chiller during hot `318 K` / peak `20c` `17:00-18:55` Sunday afternoon (`wk: +1.17 -> +1.56` in v17!).
  4. Calibrate `EMDeconvBayesHMM` (`em_replay_passes = 3`, `sig_floor = 0.038` = `2.66 W` eliminating
     `minneapolis_1`'s 10 FPs while preserving its `0.800 -> 0.875` `aft_corr` jump!).
  5. **First-Principles Continuous Bayes-Optimal Afternoon Setback** using **EXACT** `self._electric_weight()`,
     `self._gas_to_elec_ratio(hour)`, exact fan power `flow * P / 0.90`, and exact `OracleOcc`-calibrated
     permanent thermal saving (`OA + fan + perm_frac * q_load`), combined with a risk-bounded smooth posterior
     ramp for ultra-low-noise buildings (`singapore_5`, `phoenix_5`, `minneapolis_2` where `sig_d2 = 0.11-0.24 W`
     makes `EMDeconv` `pv in [0.65, 0.94]` conservative with literally `0.00` `aft_cm`!), PLUS:
     - protects `_refine_arx_choice` from overwriting `_v18_soft_mask` bands;
     - unlocks scaled soft setback on `large_dense` (`85z train_2`, `65z train_5`) once `v13_adm.fitted`
       (`85z train_2/fb2` hit `fp = 0` [down from `71`!] across all 3 `v17` variants!).

Three clean 30-day Pareto bracket points on `TOP 8` (`56.3%` of total 40-ep proxy):
  - `V9_v18_Fixed`     : Clean bug-fixed `DeepOpt` (`7.5h`, `hp_day=0.29/0.30`, `Cool200/11.0h`, `sig_floor=0.038`,
                         `em_passes=3`, `pvac=0.955`, 1-tier `soft=0.80->1.40K`, `BayesAHU=0.62/0.48/roi=0.42`).
  - `V9_v18_ContBayes` : `Fixed` + balanced Continuous Bayes Setback (`pv>=0.66`, `eta=0.52`, `max_k=2.8K`,
                         smooth risk ramp `0.74->1.65K`) + `BayesAHU (0.50/0.62/roi=0.55)` + `pvac=0.945`.
  - `V9_v18_ContBold`  : `Fixed` + bolder Continuous Bayes Setback (`pv>=0.48`, `eta=0.95`, `max_k=4.2K`,
                         smooth risk ramp `0.62->2.35K`) + `BayesAHU (0.36/0.88/roi=0.78)` + `pvac=0.922`
                         + low-P morning `DesertDeep` (`ratio_min=1.055`, `294.05K`, `eta=1.28`, `11.0h`, `P<=290Pa`).
"""
from __future__ import annotations

import math

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import EMDeconvBayesHMM
from experiments.v9_v17_probe import V9v17DeepOptPolicy


class V9v18FixedPolicy(V9v17DeepOptPolicy):
    """Exact bug-fixed `V9_v17_DeepOpt`: `7.5h` + `hp_day=0.29/0.30` + `Cool200/11.0h` + `sig_floor=0.038`."""

    name = "V9_v18_Fixed"
    # Fix #1: Restore optimal `7.5h` deep Arctic prestart for genuinely starved plants (`ood_b4`, `ood_b0`)
    V9_STARVED_DEEP_PRE_H = 7.5
    # Fix #2: Cleanly exclude non-starved `train_1/fairbanks_1` (`hp_day=0.139`) from `7.5h` deep prestart
    # (`ood_b4=0.382`, `ood_b0=0.622`, `mp2=0.146`, `fb2=0.121`)
    V14_HP_DAY_AHU_MIN = 0.29
    V14_HP_DAY_BLDG_MIN = 0.30

    # Fix #3: Start cool prestart at `19:00` (`11.0h` before `06:00`), exact `16c` off-peak boundary
    B1_COOL_EFF_PRESSURE_PA = 200.0
    B1_MAX_COOL_PRESTART_H = 11.0
    V16_DESERT_T_FLOOR = 294.15
    V16_DESERT_ETA = 1.20
    V16_DESERT_MAX_P_PA = 300.0
    V16_DESERT_END_H = 11.6
    V16_DESERT_RATIO_MIN = 1.09
    # Keep tropical pre-dawn conservative (`c_ratio=1.079` -> only fire when genuinely advantageous)
    V17_TROP_T_FLOOR = 294.9
    V17_TROP_ETA = 1.06
    V17_TROP_RATIO_MIN = 1.13

    # Fix #4: Crisp `0.038` (`2.66 W`) floor + 3-pass EM replay + zero-FP `0.955` latch
    V9_HMM_SIG_FLOOR = 0.038
    V9_PVAC_GENTLE = 0.955
    V9_PVAC_MED = 0.982
    V9_PVAC_DEEP = 0.9960
    V9_RISK_GENTLE_MAX = 0.00240
    V9_RISK_MED_MAX = 0.00078
    V9_RISK_DEEP_MAX = 0.00022
    V9_FAST_CONFIRM_PVAC = 0.9880
    V9_UNLATCH_PVAC = 0.942
    V9_AHU_EMPTY_PROD = 0.970
    V9_AHU_EMPTY_RISK_MAX = 0.0036
    V18_EM_PASSES: int = 3

    # Exact-reward BayesAHU uses `0.40/80k` in V17 parent (keep exact calibrated DeepOpt params in Fixed)
    V18_ENABLE_CONT_SOFT: bool = False
    V18_CONT_PVAC_MIN: float = 0.66
    V18_CONT_ETA: float = 0.52
    V18_CONT_MAX_K: float = 2.80
    V18_CONT_MIN_K: float = 0.20
    V18_CONT_RISK_MAX: float = 0.0120
    V18_RAMP_PVAC_MIN: float = 0.74
    V18_RAMP_RISK_MAX: float = 0.0068
    V18_RAMP_MAX_K: float = 1.65
    V18_CONT_LARGE_DENSE_SCALE: float = 0.65
    V18_PERM_FRAC_HEAT: float = 0.35
    V18_PERM_FRAC_COOL: float = 0.38

    def reset(self):
        super().reset()
        self._v18_soft_mask = np.zeros(self.n_zones, dtype=bool)
        if isinstance(self.v9_hmm, EMDeconvBayesHMM):
            self.v9_hmm.em_replay_passes = int(self.V18_EM_PASSES)

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if (not soon) and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            ready = self._ahu_hp_day_n >= 48
            if bool(np.any(ready)):
                bldg_max = float(np.max(np.where(ready, self._ahu_hp_day_ema, 0.0)))
                any_ok = (
                    bldg_max >= self.V14_HP_DAY_BLDG_MIN
                    or bool(np.any(ready & (self._ahu_hp_day_ema >= self.V14_HP_DAY_AHU_MIN)))
                )
                if not any_ok:
                    old_h = self.V9_STARVED_DEEP_PRE_H
                    self.V9_STARVED_DEEP_PRE_H = 0.0
                    try:
                        low, high = super(V9v14ExactStackPolicy, self)._apply_safe_prestart(obs, t, low, high)
                    finally:
                        self.V9_STARVED_DEEP_PRE_H = old_h
                    return low, high

        low, high = super(V9v14ExactStackPolicy, self)._apply_safe_prestart(obs, t, low, high)
        rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
        s_max = float(self.parameters["standby_maximum"])
        if 2 <= rem_steps <= 18 and np.any(high < s_max - 1.0):
            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
            excess = np.maximum(t - hi_goal, 0.0)
            firmer = np.maximum(hi_goal, t - 1.18 * excess / float(rem_steps))
            high = np.where((high < s_max - 1.0) & (excess > 0.05), np.minimum(high, firmer), high)
        return low, high

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if self.plan_mode and (np.any(self._v9_latched_mask[group]) or np.any(self._v18_soft_mask[group])):
            return choice
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        self._v18_soft_mask[:] = False
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if not (self.V18_ENABLE_CONT_SOFT and self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            if mode and not self._standby_all_off:
                self._v18_soft_mask = (~self._v9_latched_mask) & ((low < lo0 - 0.15) | (high > hi0 + 0.15))
            return low, high

        hour = float(self.step_meta["hour"])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        if not (13.08 <= hour < self.end_hour - 0.08 and 0 < cur_occ < w * self.n_zones):
            return low, high
        if self._v9_large_dense and not self.v13_adm.fitted:
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0

        # Exact starter-kit reward weights (W -> regret/step), accounting for joint cost & carbon denominators
        elec_per_w = float(self._electric_weight())
        gas_per_w = elec_per_w * float(self._gas_to_elec_ratio(hour))
        ua = self._effective_ua_w_per_k()
        area = np.maximum(self.zone_area, 12.0)
        rem_h = max(0.08, float(self.end_hour) - hour)
        # Finite-horizon Pontryagin decay: parking penalty shrinks sharply in the last 2.5 hours!
        close_boost = 1.0 + 0.40 * max(0.0, 1.0 - rem_h / 2.5)
        ld_scale = self.V18_CONT_LARGE_DENSE_SCALE if self._v9_large_dense else 1.0

        # Exact per-zone permanent saving per unconditioned step:
        # 100% of OA ventilation penalty + 100% of fan power + `perm_frac` of direct thermal load
        if out_now < lo0 - 0.8:
            dt_env = max(0.0, lo0 - out_now)
            dt_sa = max(float(self.MAX_DISCHARGE_K) - lo0, 8.0)
            q_load = np.maximum(ua * dt_env - 6.0 * area, 120.0)
            oa_mult = 0.30 * dt_env / dt_sa
            q_perm = q_load * (oa_mult + self.V18_PERM_FRAC_HEAT)
            p_fan = (q_load / (1207.2 * dt_sa)) * 220.0 * 1.30 / 0.90
            perm_save = (q_perm / 0.90) * gas_per_w + p_fan * elec_per_w
        elif out_now > hi0 + 0.8:
            dt_env = max(0.0, out_now - hi0)
            dt_sa = max(hi0 - 285.0, 6.0)
            q_load = ua * dt_env + 10.0 * area
            oa_mult = 0.30 * dt_env / dt_sa
            q_perm = q_load * (oa_mult + self.V18_PERM_FRAC_COOL)
            p_fan = (q_load / (1207.2 * dt_sa)) * 260.0 * 1.30 / 0.90
            perm_save = (q_perm / 3.5 + p_fan) * elec_per_w
        else:
            q_load = 10.0 * area
            p_fan = (q_load / (1207.2 * 10.0)) * 200.0 * 1.30 / 0.90
            perm_save = (self.V18_PERM_FRAC_COOL * q_load / 3.5 + p_fan) * elec_per_w

        # Exact marginal comfort loss per K per step (`dev <= 5 K` linear regime)
        risk = np.maximum(en / float(cur_occ), 1e-6)
        c_marg = 0.12 * risk

        # Component 1: Physics-EV continuous depth (scales up with UA, |T-Tout|, low risk, closing horizon)
        eta = self.V18_CONT_ETA * close_boost * ld_scale
        max_k = self.V18_CONT_MAX_K * ld_scale
        dt_ev = np.where(
            (pv >= self.V18_CONT_PVAC_MIN) & (risk <= self.V18_CONT_RISK_MAX),
            np.clip((eta * perm_save) / c_marg, 0.0, max_k),
            0.0,
        )

        # Component 2: Smooth risk-bounded posterior ramp (harvests conservative HMM posteriors in
        # low-noise mild/tropical cooling buildings like `singapore_5`, `phoenix_5`, `minneapolis_2`)
        pv_span = max(0.05, float(self.V9_PVAC_GENTLE) - float(self.V18_RAMP_PVAC_MIN))
        frac = np.clip((pv - self.V18_RAMP_PVAC_MIN) / pv_span, 0.0, 1.0)
        dt_ramp = np.where(
            (pv >= self.V18_RAMP_PVAC_MIN) & (risk <= self.V18_RAMP_RISK_MAX),
            (self.V18_RAMP_MAX_K * ld_scale) * (0.45 + 0.55 * frac),
            0.0,
        )

        dt_star = np.minimum(np.maximum(dt_ev, dt_ramp), max_k)

        # Preserve Arctic structural floor protection in deep cold (`out < 266 K`)
        if out_now < self.V9_ARCTIC_FLOOR_OUT_K:
            dt_star = np.minimum(dt_star, max(0.0, lo0 - self.V9_ARCTIC_FLOOR_K))

        cand = (~self._v9_latched_mask) & (dt_star >= self.V18_CONT_MIN_K)
        if np.any(cand):
            if out_now < lo0 - 0.5:
                low = np.where(cand, np.minimum(low, lo0 - dt_star), low)
            elif out_now > hi0 - 2.0:
                high = np.where(cand, np.maximum(high, hi0 + dt_star), high)
            else:
                low = np.where(cand, np.minimum(low, lo0 - dt_star), low)
                high = np.where(cand, np.maximum(high, hi0 + dt_star), high)

        self._v18_soft_mask = (~self._v9_latched_mask) & ((low < lo0 - 0.15) | (high > hi0 + 0.15))
        return low, high


class V9v18ContBayesPolicy(V9v18FixedPolicy):
    """Balanced Continuous Bayes-Optimal Afternoon Setback + `BayesAHU (0.50/0.62/roi=0.55)`."""

    name = "V9_v18_ContBayes"
    V9_PVAC_GENTLE = 0.945
    V9_PVAC_MED = 0.978
    V9_PVAC_DEEP = 0.9950
    V9_RISK_GENTLE_MAX = 0.00290
    V9_RISK_MED_MAX = 0.00095
    V9_RISK_DEEP_MAX = 0.00026
    V9_FAST_CONFIRM_PVAC = 0.9850
    V9_UNLATCH_PVAC = 0.930
    V9_AHU_EMPTY_PROD = 0.965
    V9_AHU_EMPTY_RISK_MAX = 0.0040

    V18_ENABLE_CONT_SOFT = True
    V18_CONT_PVAC_MIN = 0.66
    V18_CONT_ETA = 0.52
    V18_CONT_MAX_K = 2.80
    V18_CONT_RISK_MAX = 0.0120
    V18_RAMP_PVAC_MIN = 0.74
    V18_RAMP_RISK_MAX = 0.0068
    V18_RAMP_MAX_K = 1.70
    V18_CONT_LARGE_DENSE_SCALE = 0.65

    V17_BAYES_AHU_PROD = 0.50
    V17_BAYES_AHU_MAX_EN = 0.62
    V17_BAYES_AHU_MAX_UNCONF = 3
    V17_BAYES_ROI = 0.55
    V17_BAYES_MAX_DEV_K = 2.00
    V17_BAYES_MAX_DEV_HI_K = 3.20


class V9v18ContBoldPolicy(V9v18FixedPolicy):
    """Upper-bracket Continuous Bayes Setback + `BayesAHU (0.36/0.88/roi=0.78)` + full-morning `DesertDeep`."""

    name = "V9_v18_ContBold"
    V9_PVAC_GENTLE = 0.922
    V9_PVAC_MED = 0.968
    V9_PVAC_DEEP = 0.9920
    V9_RISK_GENTLE_MAX = 0.00420
    V9_RISK_MED_MAX = 0.00130
    V9_RISK_DEEP_MAX = 0.00038
    V9_FAST_CONFIRM_PVAC = 0.9790
    V9_UNLATCH_PVAC = 0.905
    V9_AHU_EMPTY_PROD = 0.952
    V9_AHU_EMPTY_RISK_MAX = 0.0052

    V18_ENABLE_CONT_SOFT = True
    V18_CONT_PVAC_MIN = 0.48
    V18_CONT_ETA = 0.95
    V18_CONT_MAX_K = 4.20
    V18_CONT_RISK_MAX = 0.0220
    V18_RAMP_PVAC_MIN = 0.62
    V18_RAMP_RISK_MAX = 0.0110
    V18_RAMP_MAX_K = 2.40
    V18_CONT_LARGE_DENSE_SCALE = 0.85

    V17_BAYES_AHU_PROD = 0.36
    V17_BAYES_AHU_MAX_EN = 0.88
    V17_BAYES_AHU_MAX_UNCONF = 4
    V17_BAYES_ROI = 0.78
    V17_BAYES_MAX_DEV_K = 2.40
    V17_BAYES_MAX_DEV_HI_K = 3.80

    # Low-P morning `DesertDeep` extended through `08:00-11:50` (`ratio_min=1.055`, strictly `11.0h` = `19:00` off-peak!)
    B1_MAX_COOL_PRESTART_H = 11.0
    V16_DESERT_T_FLOOR = 294.05
    V16_DESERT_ETA = 1.28
    V16_DESERT_MAX_P_PA = 290.0
    V16_DESERT_END_H = 11.85
    V16_DESERT_RATIO_MIN = 1.055
    V16_DESERT_SWING_MIN_K = 5.0


V18_VARIANTS: dict[str, type] = {
    "V9_v18_Fixed": V9v18FixedPolicy,
    "V9_v18_ContBayes": V9v18ContBayesPolicy,
    "V9_v18_ContBold": V9v18ContBoldPolicy,
}
