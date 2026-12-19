"""ThermoBalance V9 v17: 3-Point Full-30-Day Pareto Probe (`Clean` / `Bayes` / `DeepOpt`) targeting Kaggle LB <= 0.00900!

Synthesizes EVERY verified winner from our fast 7-day screens (`v14`, `v15`, `v16` — 41/41 zero-FP!):
  - Exact hard-cardinality `sum(M_i) == |d_n|` forward-backward Poisson-binomial DP + 1D `lambda` tilt
    (eliminates mean-field `sqrt(eps)` posterior error penalty: `+10 to +15 pp` real recall, `fp -> 0`!).
  - Outlier-proof online Robbins-Monro quantile `MAD` tracker (`mad2_max: 60.3 W -> 1.5-2.4 W`).
  - Standby 4-step pre-seed + aligned `12:45` morning replay + `PerZoneAdmittanceCalibrator` (`AdmTwin`).
  - `Cool205 / 11.5h` + `FlowCap20` + diurnal-swing-gated low-P `DesertDeep` slab pre-cooling
    (proven **`-2.80%` vs V9 / `-10.3%` vs V7** on `ood_b0/phoenix_5`, `-0.02%` on `singapore_5`, `0` FP!).
  - Fixed `has_day` `hp_day >= 48` skip of `7.5h` deep prestart on non-starved plants (`train_1/fb1 -0.35e-5`).
  - Clean `30h >2kW` major-reheat gate on `NF_Free` (`phoenix_1 -2.48%`, `denver_3 -0.38%`), keeping `roi=1.85`.

Three clean bracket points tested on 8 heaviest full-30-day (`8,640`-step) episodes (`56.3%` of proxy):
  1. `V9_v17_Clean`   : Ultra-safe zero-FP floor (`v16_DesertDeep` + strict precision `0.986/0.994/0.9988`).
  2. `V9_v17_Bayes`   : Calibrated exact-DP recall (`0.968/0.986/0.997`, `fast=0.991`, `soft=0.88->1.1K`)
                        + exact permanent-OA/fan `BayesAHU` (`prod>=0.72`, drift checked ONLY on unconfirmed zones!)
                        + Universal hot-night pre-dawn off-peak (`16c`, `00-06h`) low-P Cool-TOU (`singapore` + `phoenix`,
                          strictly `outside >= hi0 - 1.5 K` so free economizer `NF_Free` is never displaced!)
                        + `RichAdmittanceCalibrator` (`max_samples=720`, `d2_tout<0.25`, freeze ROM at step 260)
                        + relaxed 85z cap (`2.4 -> 4.2 K`) once `adm.fitted`.
  3. `V9_v17_DeepOpt` : `V9_v17_Bayes` + EM-deconvolved consecutive slopes (`v15`, crisp `hi_d2=0.010`)
                        + bolder Bayes recall (`0.945/0.978/0.995`, `soft=0.80->1.4K`, `BayesAHU prod>=0.62, roi=0.42`)
                        + `6.2h` Arctic deep prestart (brackets between `4.0h` and `7.5h`!)
                        + deeper `294.05 K` / `eta=1.26` / `Cool200 (13h)` desert pre-cooling!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v15_emdeconv import EMDeconvBayesHMM, RichAdmittanceCalibrator
from experiments.v9_v16_plant import V9v16DesertDeepPolicy, V9v16DesertTOUPolicy


class V9v17CleanPolicy(V9v16DesertDeepPolicy):
    """Rock-solid zero-FP V17 floor (`ExactDP + QuantileMAD + Replay + AdmTwin + Cool205 + DesertDeep + hp_day + 30h`)."""

    name = "V9_v17_Clean"
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.04
    # Disable V13's buggy all-zone pulse floor inside Clean (keep pure 0.988 AHU shutoff for ~100% precision)
    V13_AHU_PULSE_PROD = 0.988

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        # Never mechanically pre-cool when free outdoor air economizer (`NF_Free`) is available!
        if np.isfinite(outside) and float(outside) < float(self.comfort_band[1]) - 1.5:
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)


class V9v17BayesPolicy(V9v17CleanPolicy):
    """Calibrated EV-optimal Exact-DP recall + BayesAHU + hot-night pre-dawn TOU + RichAdmTwin."""

    name = "V9_v17_Bayes"
    V13_FREEZE_PDE_AFTER_STEP = 260
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.02

    # Calibrated recall thresholds leveraging 41/41 zero-FP exact Poisson-binomial DP calibration
    V9_HMM_SIG_FLOOR = 0.036
    V9_PVAC_GENTLE = 0.968
    V9_PVAC_MED = 0.986
    V9_PVAC_DEEP = 0.9970
    V9_RISK_GENTLE_MAX = 0.00180
    V9_RISK_MED_MAX = 0.00060
    V9_RISK_DEEP_MAX = 0.00018
    V9_FAST_CONFIRM_PVAC = 0.9910
    V9_UNLATCH_PVAC = 0.955
    V9_AHU_EMPTY_PROD = 0.978
    V9_AHU_EMPTY_RISK_MAX = 0.0028

    # Gentle bounded soft setback on high-probability unlatched zones (`pv in [0.88, 0.968)`)
    V13_PVAC_SOFT = 0.880
    V13_RISK_SOFT_MAX = 0.0032
    V13_SB_SOFT_K = 1.10

    # Exact permanent-OA/fan-loss Bayes-optimal bounded-drift AHU shutoff (unconfirmed zones only!)
    V17_BAYES_AHU_PROD: float = 0.72
    V17_BAYES_AHU_MAX_EN: float = 0.36
    V17_BAYES_AHU_MAX_UNCONF: int = 2
    V17_BAYES_ROI: float = 0.32
    V17_BAYES_MAX_DEV_K: float = 1.60
    V17_BAYES_MAX_DEV_HI_K: float = 2.60

    # Universal hot-night pre-dawn off-peak (`16c`, `00:00-05:55`) low-P Cool-TOU (unlocks Singapore too!)
    V17_TROP_PEAK_MIN_K: float = 302.5
    V17_TROP_T_FLOOR: float = 294.9
    V17_TROP_MAX_P_PA: float = 230.0
    V17_TROP_ETA: float = 1.06
    V17_TROP_RATIO_MIN: float = 1.13

    # Lift 85-zone dense-graph cap slightly once AdmTwin is fitted (v14 got fp=0 vs V9 fp=71!)
    V9_LARGE_DENSE_SB_CAP_K = 4.2

    def reset(self):
        super().reset()
        self.v13_adm = RichAdmittanceCalibrator(
            self.n_zones,
            self.v9_pde.c_air_rate,
            self.v9_geom.edge_u,
            self.v9_geom.edge_v,
            self.v9_geom.edge_door_cvs,
            self.v9_geom.edge_wall_cvs,
            use_wall=self.V13_USE_WALL,
            use_lag=self.V13_USE_LAG,
            max_samples=720,
            d2_tout_max=0.25,
        )
        self._v17_active_tou_pmax = self.V16_DESERT_MAX_P_PA
        self._v17_active_tou_floor = self.V16_DESERT_T_FLOOR

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if has_heat or not np.isfinite(outside):
            return None
        hi0 = float(self.comfort_band[1])
        # Never burn chiller when free outdoor air cooling (`NF_Free`) is usable!
        if float(outside) < hi0 - 1.5:
            return None
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None:
            self._v17_active_tou_pmax = self.V16_DESERT_MAX_P_PA
            self._v17_active_tou_floor = self.V16_DESERT_T_FLOOR
            return sv
        # Pre-dawn hot-night off-peak (`16c`, `00:00-05:55`) arbitrage for tropical humid buildings (`singapore_*`)
        if self.plan_mode:
            return None
        hour = float(self._cur_hour)
        if not (0.5 <= hour < self.start_hour - 0.01):
            return None
        rem_h = float(self.step_meta.get("rem_to_start_h", 48.0))
        if self.weekend and rem_h > 6.0:
            return None
        t_peak = self._peak_outside_est(float(outside))
        if t_peak < self.V17_TROP_PEAK_MIN_K:
            return None
        if np.any(t + d < float(self.comfort_band[0]) + 0.50):
            return None
        t_fl = self.V17_TROP_T_FLOOR
        t_fut = 0.25 * float(outside) + 0.75 * t_peak
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(float(outside) - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V17_TROP_RATIO_MIN:
            return None
        v_per_w = self.V17_TROP_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.010)
        if v_per_w <= (phi_now / 3.5) * 1.03:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.V17_TROP_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        return v_per_w * (1000.0 / gain)

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        t_peak = self._peak_outside_est(float(outside)) if np.isfinite(outside) else 290.0
        use_fl = self.V16_DESERT_T_FLOOR if t_peak >= self.V16_DESERT_PEAK_MIN_K else self.V17_TROP_T_FLOOR
        self.TOU_T_FLOOR = use_fl
        self._v16_desert_active = False
        try:
            res = super(V9v16DesertTOUPolicy, self)._b3_candidate_objectives(
                group, temperature, free, low, high, max_flow, outside, water
            )
        finally:
            self.TOU_T_FLOOR = old_fl
        if self._v16_desert_active:
            p = res["pressure"]
            hi_p = p > self._v17_active_tou_pmax
            if np.any(hi_p) and np.any(~hi_p):
                t, d = temperature[group], free[group]
                gain = np.maximum(self.theta[group, 5], 1e-6)
                sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
                if sv is not None:
                    t_fl = use_fl
                    pred = res["predicted"][hi_p]
                    csk = np.maximum(np.maximum(t + d, t_fl) - np.maximum(pred, t_fl), 0.0)
                    res["objective"] = res["objective"].copy()
                    res["objective"][hi_p] += (csk * sv).sum(axis=1)
        return res

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            return low, high
        if self._v9_large_dense:
            return low, high
        hour = float(self.step_meta["hour"])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        if not (13.08 <= hour < self.end_hour - 0.08 and 0 < cur_occ < w * self.n_zones):
            return low, high
        cur_t = self.previous_observed
        if cur_t is None:
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        n_ahu = max(1, int(self.num_ahus))
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)
        max_fl = self._v9_ap_q[-1]["max_flow"] if self._v9_ap_q else None
        p_ratio_min = math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        oa_frac = 1.0 - float(self.MAX_RECIRCULATION)
        rem_close = max(0.0, float(self.end_hour) - hour)
        roi_use = self.V17_BAYES_ROI * (0.80 if rem_close > 2.5 else 1.0)

        for ai, grp in enumerate(self.groups):
            if not grp.size or self._v9_ahu_off[ai]:
                continue
            prod_g = float(np.prod(pv[grp]))
            en_g = float(np.sum(en[grp]))
            if prod_g < self.V17_BAYES_AHU_PROD or en_g > self.V17_BAYES_AHU_MAX_EN:
                continue
            unconf = grp[pv[grp] < 0.994]
            if unconf.size > self.V17_BAYES_AHU_MAX_UNCONF:
                continue
            if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                continue
            if unconf.size == 0:
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
                self._v13_ahu_pulse_steps += 1
                continue
            tu = cur_t[unconf]
            dev_u = np.maximum(np.maximum(lo0 - tu, tu - hi0), 0.0)
            dev_cap = self.V17_BAYES_MAX_DEV_HI_K if prod_g >= 0.92 else self.V17_BAYES_MAX_DEV_K
            if float(np.max(dev_u)) >= dev_cap:
                continue
            f_idle = (
                float(np.sum(max_fl[grp])) * float(self.MIN_DAMPER) * p_ratio_min
                if max_fl is not None
                else 0.12 * float(grp.size) * p_ratio_min
            )
            f_idle = min(f_idle, float(self.MAX_AHU_FLOW_M3S))
            t_ret = float(np.mean(cur_t[grp]))
            p_fan_w = f_idle * 200.0 / 0.60
            q_oa_w = f_idle * oa_frac * 1207.2 * abs(t_ret - out_now)
            if out_now < lo0 - 0.5:
                perm_loss = p_fan_w * elec_per_w + (q_oa_w / 0.85) * gas_per_w
            elif out_now > hi0 + 0.5:
                perm_loss = (p_fan_w + q_oa_w / 3.5) * elec_per_w
            else:
                perm_loss = p_fan_w * elec_per_w
            c_exp = float(np.sum(0.12 * (en[unconf] / float(cur_occ)) * (dev_u + 0.12)))
            if c_exp <= roi_use * perm_loss:
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
                self._v13_ahu_pulse_steps += 1
        return low, high


class V9v17DeepOptPolicy(V9v17BayesPolicy):
    """Upper-bracket V17: EM-Deconv (`hi_d2=0.010`) + bolder Bayes recall/AHU + `6.2h` Arctic prestart + `294.05 K` desert!"""

    name = "V9_v17_DeepOpt"
    # Test intermediate Arctic deep-prestart duration (brackets between 4.0h and 7.5h!)
    V9_STARVED_DEEP_PRE_H = 6.2

    # Deeper desert + tropical off-peak cooling at 200 Pa
    B1_COOL_EFF_PRESSURE_PA = 200.0
    B1_MAX_COOL_PRESTART_H = 13.0
    V16_DESERT_T_FLOOR = 294.05
    V16_DESERT_ETA = 1.26
    V16_DESERT_MAX_P_PA = 320.0
    V16_DESERT_END_H = 11.9
    V17_TROP_T_FLOOR = 294.4
    V17_TROP_ETA = 1.15
    V17_TROP_RATIO_MIN = 1.09

    # Bolder EV-optimal recall + BayesAHU
    V9_HMM_SIG_FLOOR = 0.032
    V9_PVAC_GENTLE = 0.945
    V9_PVAC_MED = 0.978
    V9_PVAC_DEEP = 0.9950
    V9_RISK_GENTLE_MAX = 0.00280
    V9_RISK_MED_MAX = 0.00090
    V9_RISK_DEEP_MAX = 0.00026
    V9_FAST_CONFIRM_PVAC = 0.9850
    V9_UNLATCH_PVAC = 0.930
    V9_AHU_EMPTY_PROD = 0.965
    V9_AHU_EMPTY_RISK_MAX = 0.0040
    V13_PVAC_SOFT = 0.800
    V13_RISK_SOFT_MAX = 0.0050
    V13_SB_SOFT_K = 1.40
    V17_BAYES_AHU_PROD = 0.62
    V17_BAYES_AHU_MAX_EN = 0.48
    V17_BAYES_AHU_MAX_UNCONF = 3
    V17_BAYES_ROI = 0.42
    V17_BAYES_MAX_DEV_K = 1.80
    V17_BAYES_MAX_DEV_HI_K = 3.00
    V9_LARGE_DENSE_SB_CAP_K = 5.0

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        if self._v9_large_dense:
            self._v9_bonf_scale = min(0.45, 38.0 / float(self.n_zones))
            self.v9_hmm = EMDeconvBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=3.5,
                hvac_rel_sig=0.010 * 1.45, hvac_d2_sig=0.012 * 1.60,
                nbr_rel_sig=0.052 * 2.05, nbr_d2_sig=0.062 * 2.25,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.30,
                sig_floor=0.080,
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=0.14,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.3,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.4,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.014, hvac_d2_knee_w=500.0,
                varm_sig_scale=1.20, em_replay_passes=2, use_em_deconv=True,
            )
        else:
            nbr_mult = 1.32 if door_dens > 1.55 else 1.0
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            self.v9_hmm = EMDeconvBayesHMM(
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
                varm_sig_scale=1.10, em_replay_passes=2, use_em_deconv=True,
            )


V17_VARIANTS: dict[str, type] = {
    "V9_v17_Clean": V9v17CleanPolicy,
    "V9_v17_Bayes": V9v17BayesPolicy,
    "V9_v17_DeepOpt": V9v17DeepOptPolicy,
}
