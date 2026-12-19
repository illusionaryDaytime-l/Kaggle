"""ThermoBalance V10 Probe 7: Cracking `0.00891` with 4 Orthogonal Pillars!

Directly acts on our Probe 6 X-ray + OracleOcc (`-5.41e-5` on 6 sc -> `~ -12e-5` on 40 eps!) discoveries:
  1. `V10_PreAll_350W`  (8 heating eps):
     Probe 6 winner `V10_PreAll_Opt` (`-2.54e-5`, `7/8 wins`, `fp=0`) + X-ray `350 K` morning starved
     boiler fix (`Tw` was stuck at `344.7 K` on `ood_b4/fb1` while `Tmin=289.6 K` & `cm=1.91e-5`!) +
     Probe 4 proven heating-only `MarginSweet` (`-0.34e-5`, `6/7 wins`, `fp=0`).
  2. `V10_BayesEV_Zone` (12 eps):
     Replaces V9's hard-threshold setback (`100.0%` precision = massively over-conservative!) with exact
     continuous Bayes-EV bounded setback depth `dT_ev_z = clip(eta * S_en_z / (0.12 * risk_z), 0, dT_max)`
     starting at `p_vac >= 0.72` (ZERO confirmation delay, works at ALL `T_out` including Arctic `< 262 K`!)
     + true-power `BayesAHU` (`max(perm_loss, 0.65 * ema_ahu_loss)`, `prod >= 0.58`, `roi 0.52 -> 0.85` EOD).
  3. `V10_BayesEV_Bold` (12 eps):
     Upper Bayes-EV bracket (`eta=0.85`, `p_vac >= 0.65`, `dT_max <= 4.9 K`, `BayesAHU prod >= 0.48`,
     `roi 0.68 -> 0.95`) + `bp_min_dep_gap=1` (fast `4`-iter BP on single departures -> kills 15-25 min lag!)
     + `HuberAdaptiveAdmCalibrator` (`k=3/4/5`) + `large_dense` (`ood_b1`, `train_2`) `Sharp06h` & `BayesAHU`.
  4. `V10_CoolSurgical` (4 cooling eps):
     Exact cooling synthesis from Probe 6 X-ray:
       - `V9_NF_EVENING = False` & `V9_NF_START_H = 1.5` (kills `1.79e-5` `19-23h` warm-air blower waste on `atl4`!);
       - `V9_NF_ROI_NIGHT = 2.05`, `V9_NF_ROI_MORN = 2.20` + per-AHU `12h > 12 kW` gate;
       - Safe `CoolClean` (`307.0 K / 5.2 K`, ZERO firing on `singapore_5`) + `phoenix_5` `06-11.8h` `250 Pa` TOU
         unlock (`RATIO_MIN = 1.04` when `t_peak >= 310.0 K`, fixing X-ray's `tou = 0` at `07-11h`!).
  5. `V10_FullStack_Beta` (ALL 12 eps = `67.8%` of proxy):
     Clean additive synthesis of all 4 orthogonal pillars (`PreAll_350W + BayesEV(0.68)+BP1+HuberAdm+LD + CoolSurgical`)!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import EMDeconvBayesHMM
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v9_v23_champ import FastThrottledBPBayesHMM, V9v23ChampPolicy
from experiments.v10_probe2 import _clean_nf_mixin_try
from experiments.v10_probe5 import HuberAdaptiveAdmCalibrator, V10PreAllOptPolicy


# =============================================================================
# HELPER: FAST SINGLE-DEPARTURE BP (`bp_min_dep_gap = 1` WITH FAST 4-ITER ON GAP=1)
# =============================================================================
class FastInstantBPBayesHMM(FastThrottledBPBayesHMM):
    """Runs fast 4-iter BP immediately on every `just_ref` afternoon departure (`dep_gap=1`),
    eliminating V9_v23's 15-25 min lag between departures while preserving P95 latency!"""

    def __init__(self, *args, bp_fast_iter: int = 4, **kwargs) -> None:
        self.bp_fast_iter = max(2, int(bp_fast_iter))
        kwargs["bp_min_dep_gap"] = 1
        super().__init__(*args, **kwargs)

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        old_it = self.bp_n_iter
        # Use lighter 4-iter BP when only 1 single occupant departed (`|d_n| == 1`) for crisp P95 speed!
        if self.events and int(self.events[-1].get("d_n", 0)) == -1 and int(self.events[-1].get("occ", 99)) > 8:
            self.bp_n_iter = self.bp_fast_iter
        try:
            super().update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        finally:
            self.bp_n_iter = old_it


# =============================================================================
# 1. HEATING PRESTART + X-RAY `350 K` MORNING STARVED BOILER + HEATING `MarginSweet`
# =============================================================================
class V10PreAll350WPolicy(V10PreAllOptPolicy):
    """`V10_PreAll_Opt` (`-2.54e-5`, `7/8`) + morning starved `350 K` boiler fix + heating-only `MarginSweet`."""

    name = "V10_PreAll_350W"
    V10_MG_BASE_K: float = 0.0085
    V10_MG_GAIN: float = 0.90
    V10_MG_MAX_K: float = 0.022
    V10_STARVED_WATER_DEF_K: float = 0.35

    def reset(self):
        super().reset()
        self._ms_miss_lo = np.full(self.n_zones, 0.008, dtype=np.float64)
        self._ms_steady_n = 0
        self._ms_last_steady = False
        self._morn_350_steps = 0

    def _learn(self, observed):
        if self._ms_last_steady and self.neural_prefit is not None:
            obs_arr = np.asarray(observed, dtype=float)
            ok = np.isfinite(obs_arr) & np.isfinite(self.neural_prefit)
            if np.any(ok):
                mlo = np.clip(self.neural_prefit - obs_arr, 0.0, 0.15)
                self._ms_miss_lo = np.where(ok, 0.92 * self._ms_miss_lo + 0.08 * mlo, self._ms_miss_lo)
                self._ms_steady_n += 1
        super()._learn(observed)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        is_st = bool(mode and (not self._standby_all_off) and (hr >= float(self.start_hour) + 0.75))
        self._ms_last_steady = is_st
        # Heating-only MarginSweet (cooling keeps exact V9 symmetric margin!)
        if is_st and self._ms_steady_n >= 24:
            lo0 = float(self.comfort_band[0])
            act = ~self._v9_latched_mask
            soft = getattr(self, "_v19_soft_mask", None)
            if soft is not None:
                act &= ~soft
            if np.any(act):
                mg_lo = np.clip(
                    self.V10_MG_BASE_K + self.V10_MG_GAIN * self._ms_miss_lo,
                    self.V10_MG_BASE_K,
                    self.V10_MG_MAX_K,
                )
                low = np.where(act & (low > lo0 + mg_lo), lo0 + mg_lo, low)
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _water_target(self):
        tw = super()._water_target()
        # X-ray fix: during morning recovery (`06:00-10:00`), if any active zone is still below
        # `lo0 - 0.35 K`, hold boiler at full `350.0 K` instead of letting `_water_target()` drop to `344 K`!
        if self.plan_mode and (not self._standby_all_off) and self.eb_active_reheat_w > 100.0:
            hr = float(self._cur_hour)
            if float(self.start_hour) <= hr < float(self.start_hour) + 4.0 and self.previous_observed is not None:
                lo0 = float(self.comfort_band[0])
                act = ~self._v9_latched_mask
                if np.any(act) and float(np.min(self.previous_observed[act])) < lo0 - self.V10_STARVED_WATER_DEF_K:
                    if tw < 349.8:
                        self._morn_350_steps += 1
                    tw = 350.0
                    self.held_water_target = 350.0
                    self.maximum_water_target = max(self.maximum_water_target, 350.0)
        return tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["w350"] = int(self._morn_350_steps)
        return d


# =============================================================================
# 2 & 3. CONTINUOUS BAYES-EV SETBACK + TRUE-POWER `BayesAHU` (+ BP1 + HuberAdm + LD)
# =============================================================================
class V10BayesEVZonePolicy(V9v23ChampPolicy):
    """Continuous Bayes-EV bounded afternoon setback (zero delay, ALL T_out incl. Arctic!)
    + True-Power `BayesAHU` (prices actual active + idle AHU load, not just idle!)."""

    name = "V10_BayesEV_Zone"
    V10_EV_ETA: float = 0.55
    V10_EV_PVAC_MIN: float = 0.72
    V10_EV_CAP_LO: float = 1.20   # pv in [0.72, 0.85)
    V10_EV_CAP_MID: float = 2.60  # pv in [0.85, 0.94)
    V10_EV_CAP_HI: float = 4.60   # pv in [0.94, 0.985)
    V10_EV_DEEP_PVAC: float = 0.985
    V10_EV_DEEP_RISK: float = 0.00080
    V10_EV_ACTIVE_POWER_WT: float = 0.65
    V10_EV_AHU_PROD: float = 0.58
    V10_EV_AHU_MAX_EN: float = 0.52
    V10_EV_AHU_MAX_UNCONF: int = 3
    V10_EV_AHU_ROI_BASE: float = 0.52
    V10_EV_AHU_ROI_EOD: float = 0.85
    V10_EV_AHU_DEV_CAP: float = 1.65
    V10_EV_AHU_DEV_HI: float = 2.85
    V10_USE_INSTANT_BP: bool = False
    V10_USE_HUBER_ADM: bool = False
    V10_UNLOCK_LARGE_DENSE: bool = False

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._ev_ahu_loss_ema = np.zeros(na, dtype=np.float64)
        self._ev_zone_q_ema = np.zeros(self.n_zones, dtype=np.float64)
        self._ev_soft_z_steps = 0
        self._ev_deep_z_steps = 0
        self._ev_ahu_off_steps = 0

        if self.V10_USE_HUBER_ADM:
            self.v13_adm = HuberAdaptiveAdmCalibrator(
                self.n_zones,
                self.v9_pde.c_air_rate,
                self.v9_geom.edge_u,
                self.v9_geom.edge_v,
                self.v9_geom.edge_door_cvs,
                self.v9_geom.edge_wall_cvs,
                select_ratio=0.985,
                max_samples=720,
                d2_tout_max=0.25,
            )

        if self.V10_USE_INSTANT_BP and (not self._v9_large_dense):
            door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
            nbr_mult = 1.32 if door_dens > 1.55 else 1.0
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            self.v9_hmm = FastInstantBPBayesHMM(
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
                bp_fast_iter=4,
                bp_damp=self.V21_BP_DAMP,
                bp_ll_temp=self.V21_BP_TEMP,
                bp_crisp_margin=self.V21_BP_CRISP,
                bp_domino_every=self.V21_BP_DOMINO_EVERY,
                bp_blend_fwd=self.V21_BP_BLEND_FWD,
            )

        if self.V10_UNLOCK_LARGE_DENSE and self._v9_large_dense:
            self._v9_bonf_scale = min(0.65, 55.0 / float(self.n_zones))
            self.v9_hmm = EMDeconvBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=3.5,
                hvac_rel_sig=0.010 * 1.25, hvac_d2_sig=0.012 * 1.30,
                nbr_rel_sig=0.052 * 1.60, nbr_d2_sig=0.062 * 1.75,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.15,
                sig_floor=0.052,
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=0.12,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.15,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.20,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.011, hvac_d2_knee_w=600.0,
                varm_sig_scale=1.15, em_replay_passes=3, use_em_deconv=True,
            )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ch = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode and (not self._standby_all_off) and ch["run"]:
            ai = int(self.zone_ahu[group[0]])
            n_ahu = max(1, int(self.num_ahus))
            elec_per_w = 0.40 / (80_000.0 * n_ahu)
            gas_per_w = 0.40 / (205_000.0 * n_ahu)
            g = np.asarray(ch["conductance"], dtype=float)
            sa = np.asarray(ch["supply"], dtype=float)
            rh = np.asarray(ch["reheat"], dtype=float)
            t = temperature[group]
            # Per-zone thermal power load (heating reheat or cooling air-side load)
            q_cool_z = np.maximum(g * (t - sa), 0.0)
            q_z = np.where(rh > 20.0, rh, q_cool_z)
            self._ev_zone_q_ema[group] = np.where(
                self._ev_zone_q_ema[group] <= 1.0,
                q_z,
                0.80 * self._ev_zone_q_ema[group] + 0.20 * q_z,
            )
            # True AHU step score loss (fan + chiller + gas!)
            f_sum = float(np.sum(g)) / self.AIR_CAPACITY
            rec = float(ch["recirc"])
            p_fan = f_sum * float(ch["pressure"]) * (2.0 - rec) / 0.9
            out_f = float(outside) if np.isfinite(outside) else float(np.mean(t))
            t_ret = float(np.dot(g, t) / max(float(np.sum(g)), 1e-9)) if float(np.sum(g)) > 1e-6 else float(np.mean(t))
            t_mix = rec * t_ret + (1.0 - rec) * out_f
            p_ch = f_sum * self.AIR_CAPACITY * max(t_mix - float(np.mean(sa)), 0.0) / 3.5
            q_gas = float(np.sum(rh))
            step_loss = (p_fan + p_ch) * elec_per_w + q_gas * gas_per_w
            self._ev_ahu_loss_ema[ai] = (
                step_loss if self._ev_ahu_loss_ema[ai] <= 1e-12
                else 0.78 * self._ev_ahu_loss_ema[ai] + 0.22 * step_loss
            )
        return ch

    def _apply_afternoon_hmm_band(self, low, high, mode):
        # Unlock Sharp06h on large_dense when enabled
        if (
            self.V10_UNLOCK_LARGE_DENSE
            and self._v9_large_dense
            and self.V21_SHARP_POST_ADM
            and (not self._v21_sharpened)
            and self.v13_adm.fitted
            and len(self.v13_adm._buf_x) >= self.V21_POST_ADM_MIN_N
        ):
            h = self.v9_hmm
            h.hvac_rel_sig = self.V21_SHARP_REL * 1.35
            h.hvac_hi_rel_sig = self.V21_SHARP_HI_REL * 1.35
            h.hvac_knee_w = self.V21_SHARP_KNEE
            h.hvac_d2_sig = self.V21_SHARP_D2 * 1.35
            h.hvac_hi_d2_sig = self.V21_SHARP_HI_D2 * 1.35
            h.hvac_d2_knee_w = self.V21_SHARP_D2_KNEE
            self._v21_sharpened = True

        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            return low, high
        hour = float(self.step_meta["hour"])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        if not (13.08 <= hour < self.end_hour - 0.08 and 0 < cur_occ < w * self.n_zones):
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        risk = en / max(float(cur_occ), 1.0)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        n_ahu = max(1, int(self.num_ahus))
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)
        is_heat_day = out_now < lo0 - 2.0

        # 1. Exact continuous Bayes-EV setback depth `dT_ev_z` (ZERO confirmation wait, ALL T_out!)
        if not self._v9_large_dense:
            # Estimate per-zone energy saving rate S_en_z (reward units / step)
            q_est = np.maximum(self._ev_zone_q_ema, self.zone_ua * abs(lo0 - out_now) * 0.65)
            s_en = (q_est * gas_per_w) if is_heat_day else ((q_est / 3.5) * elec_per_w)
            # Mild EOD boost in final 45 min (short remaining exposure!)
            rem_h = max(0.08, float(self.end_hour) - hour)
            eod_mult = 1.35 if rem_h <= 0.75 else (1.15 if rem_h <= 1.5 else 1.0)
            dt_raw = (self.V10_EV_ETA * eod_mult * s_en) / (0.12 * np.maximum(risk, 1e-5))

            cap_z = np.where(
                pv >= 0.94,
                self.V10_EV_CAP_HI,
                np.where(pv >= 0.85, self.V10_EV_CAP_MID, self.V10_EV_CAP_LO),
            )
            dt_ev = np.where(pv >= self.V10_EV_PVAC_MIN, np.clip(dt_raw, 0.0, cap_z), 0.0)
            # Promote high-certainty zones (`pv >= 0.985, risk <= 0.00080`) directly to full setback!
            ev_deep = (pv >= self.V10_EV_DEEP_PVAC) & (risk <= self.V10_EV_DEEP_RISK)
            # Respect strict cardinality bound (`max_empty`)
            max_empty = max(0, self.n_zones - int(math.ceil(cur_occ / float(w))))
            if max_empty <= 0:
                dt_ev[:] = 0.0
                ev_deep[:] = False
            else:
                elig = np.flatnonzero((dt_ev > 0.15) | ev_deep)
                if elig.size > max_empty:
                    keep_idx = elig[np.argsort(-pv[elig])[:max_empty]]
                    keep_m = np.zeros(self.n_zones, dtype=bool)
                    keep_m[keep_idx] = True
                    dt_ev = np.where(keep_m, dt_ev, 0.0)
                    ev_deep &= keep_m

            if np.any(ev_deep):
                low = np.where(ev_deep, s_min, low)
                high = np.where(ev_deep, s_max, high)
                self._v9_latched_mask |= ev_deep
                self._v19_soft_mask |= ev_deep
                self._ev_deep_z_steps += int(np.sum(ev_deep))
            ev_soft = (~ev_deep) & (dt_ev > 0.15)
            if np.any(ev_soft):
                low = np.where(ev_soft, np.minimum(low, lo0 - dt_ev), low)
                high = np.where(ev_soft, np.maximum(high, hi0 + dt_ev), high)
                self._v19_soft_mask |= ev_soft
                self._ev_soft_z_steps += int(np.sum(ev_soft))

        # 2. True-Power BayesAHU (prices actual active+idle AHU energy, smooth EOD ROI ramp!)
        cur_t = self.previous_observed
        if cur_t is not None:
            frac_eod = min(1.0, max(0.0, (hour - 17.5) / max(float(self.end_hour) - 17.6, 0.5)))
            roi_use = self.V10_EV_AHU_ROI_BASE + frac_eod * (self.V10_EV_AHU_ROI_EOD - self.V10_EV_AHU_ROI_BASE)
            max_fl = self._v9_ap_q[-1]["max_flow"] if self._v9_ap_q else None
            p_ratio_min = math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
            oa_frac = 1.0 - float(self.MAX_RECIRCULATION)
            for ai, grp in enumerate(self.groups):
                if not grp.size or self._v9_ahu_off[ai]:
                    continue
                prod_g = float(np.prod(pv[grp]))
                en_g = float(np.sum(en[grp]))
                if self._v9_large_dense:
                    if not self.V10_UNLOCK_LARGE_DENSE:
                        continue
                    if prod_g < 0.85 or en_g > 0.22:
                        continue
                    unconf = grp[pv[grp] < 0.992]
                    if unconf.size > 1:
                        continue
                else:
                    if prod_g < self.V10_EV_AHU_PROD or en_g > self.V10_EV_AHU_MAX_EN:
                        continue
                    unconf = grp[pv[grp] < 0.992]
                    if unconf.size > self.V10_EV_AHU_MAX_UNCONF:
                        continue

                if unconf.size == 0:
                    self._v9_ahu_off[ai] = True
                    self._v9_vac_a_steps += 1
                    self._ev_ahu_off_steps += 1
                    continue

                tu = cur_t[unconf]
                dev_u = np.maximum(np.maximum(lo0 - tu, tu - hi0), 0.0)
                dev_cap = self.V10_EV_AHU_DEV_HI if prod_g >= 0.88 else self.V10_EV_AHU_DEV_CAP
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
                true_loss = max(perm_loss, self.V10_EV_ACTIVE_POWER_WT * float(self._ev_ahu_loss_ema[ai]))
                c_exp = float(np.sum(0.12 * (en[unconf] / float(cur_occ)) * (dev_u + 0.14)))
                if c_exp <= roi_use * true_loss:
                    self._v9_ahu_off[ai] = True
                    self._v9_vac_a_steps += 1
                    self._ev_ahu_off_steps += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ev_sZ"] = int(self._ev_soft_z_steps)
        d["ev_dZ"] = int(self._ev_deep_z_steps)
        d["ev_A"] = int(self._ev_ahu_off_steps)
        d["adm_k"] = int(getattr(self.v13_adm, "selected_k", 3))
        return d


class V10BayesEVBoldPolicy(V10BayesEVZonePolicy):
    """Upper Bayes-EV bracket (`eta=0.85, pv>=0.65`) + Instant BP (`dep_gap=1`) + HuberAdm + Large-Dense unlock!"""

    name = "V10_BayesEV_Bold"
    V10_EV_ETA = 0.85
    V10_EV_PVAC_MIN = 0.65
    V10_EV_CAP_LO = 1.60
    V10_EV_CAP_MID = 3.20
    V10_EV_CAP_HI = 4.90
    V10_EV_DEEP_PVAC = 0.975
    V10_EV_DEEP_RISK = 0.00120
    V10_EV_ACTIVE_POWER_WT = 0.80
    V10_EV_AHU_PROD = 0.48
    V10_EV_AHU_MAX_EN = 0.68
    V10_EV_AHU_MAX_UNCONF = 3
    V10_EV_AHU_ROI_BASE = 0.68
    V10_EV_AHU_ROI_EOD = 0.95
    V10_EV_AHU_DEV_CAP = 2.00
    V10_EV_AHU_DEV_HI = 3.20
    V10_USE_INSTANT_BP = True
    V10_USE_HUBER_ADM = True
    V10_UNLOCK_LARGE_DENSE = True


# =============================================================================
# 4. SURGICAL COOLING SYNTHESIS (No Evening NF + Start 01:30 + Clean NF + Phoenix Morning TOU)
# =============================================================================
class V10CoolSurgicalPolicy(V9v23ChampPolicy):
    """Exact surgical cooling upgrades from Probe 6 X-ray:
    - Kills leaky `19:00-01:30` evening/early night-flush (`V9_NF_EVENING=False, START_H=1.5`);
    - Balanced `V9_NF_ROI_NIGHT=2.05` + per-AHU `12h > 12 kW` gate;
    - Safe `CoolClean` (`307.0 K / 5.2 K`, ZERO on `singapore_5`) + hot-desert (`>=310 K`) `06-11.8h`
      `250 Pa` morning TOU unlock (`RATIO_MIN=1.04`, fixing `phoenix_5`'s `tou=0` at `07-11h`!)."""

    name = "V10_CoolSurgical"
    V9_NF_EVENING = False
    V9_NF_START_H = 1.5
    V9_NF_ROI_NIGHT = 2.05
    V9_NF_ROI_MORN = 2.20
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_ETA = 1.26
    V10_HOT_MORN_PEAK_K: float = 310.0
    V10_HOT_MORN_RATIO_MIN: float = 1.04
    V10_HOT_MORN_MAX_P_PA: float = 250.0

    def reset(self):
        super().reset()
        self._v10_ahu_rh_step = np.full(max(1, int(self.num_ahus)), -99999, dtype=np.int64)
        self._cs_morn_tou = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside, cooldown_steps=144)

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None:
            return sv
        # Hot-desert (`t_peak >= 310 K`, e.g., `phoenix_5`) occupied `06:00-11:48` `250 Pa` morning TOU!
        if has_heat or (not self.plan_mode) or (not np.isfinite(outside)):
            return None
        out = float(outside)
        hr = float(self._cur_hour)
        if not (float(self.start_hour) <= hr < self.V16_DESERT_END_H):
            return None
        hi0 = float(self.comfort_band[1])
        if out < hi0 - 1.5:
            return None
        t_peak = self._peak_outside_est(out)
        if t_peak < self.V10_HOT_MORN_PEAK_K or (t_peak - out) < 3.5:
            return None
        if np.any(t + d < float(self.comfort_band[0]) + 0.50):
            return None
        t_fl = 294.30
        t_fut = 0.25 * out + 0.75 * t_peak
        c_now = self._elec_weight_at(int(hr))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V10_HOT_MORN_RATIO_MIN:
            return None
        v_per_w = 1.22 * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
        if v_per_w <= (phi_now / 3.5) * 1.015:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.V10_HOT_MORN_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        self._cs_morn_tou += 1
        return v_per_w * (1000.0 / gain)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cs_mT"] = int(self._cs_morn_tou)
        return d


# =============================================================================
# 5. FULL 4-PILLAR SYNTHESIS (`V10_FullStack_Beta`)
# =============================================================================
class V10FullStackBetaPolicy(V10BayesEVZonePolicy):
    """Unified 4-Pillar V10 Synthesis:
    Pillar 1: `PreAll_Opt` (`5.0h`, ALL AHUs convex + 05:30-05:55 landing + `06:15` holiday + `350 K` morning starved boiler)
    Pillar 2: Continuous Bayes-EV Setback (`eta=0.68`, `pv>=0.68`) + True-Power `BayesAHU` + Instant BP + HuberAdm + LD unlock
    Pillar 3: Heating-only `MarginSweet` (`~10-12 mK`, zero cooling regression)
    Pillar 4: `CoolSurgical` (`NF_EVENING=False`, `START_H=1.5`, `ROI=2.05`, per-AHU `12h > 12 kW`, `CoolClean`, hot-desert morn TOU)."""

    name = "V10_FullStack_Beta"
    # Pillar 1: PreAll_Opt + 350K
    V9_STARVED_DEEP_PRE_H = 5.0
    V14_HP_DAY_AHU_MIN = 0.36
    V14_HP_DAY_BLDG_MIN = 0.42
    V10_WAKE_INIT_H: float = 1.85
    V10_WAKE_MIN_H: float = 0.50
    V10_WAKE_MAX_H: float = 3.50
    V10_STARVED_CAP_H: float = 5.0
    V10_STARVED_GAMMA: float = 0.74
    V10_STARVED_CAP_MULT: float = 0.88
    V10_LANDING_STEPS: int = 6
    V10_RAMP_GAMMA: float = 0.75
    V10_TARGET_LO_OFFSET_K: float = 0.04
    V10_BUMP_SL_THRESH: float = -0.30
    V10_SHRINK_SL_THRESH: float = -0.06
    V10_HOLIDAY_FAST_H: float = 0.25
    USE_SMOOTHSTEP = False
    STARTUP_EXPONENT = 1.25
    VACANCY_P_THRESHOLD = 0.030
    V9_STARVED_RAMP_BOOST = 1.00
    PREHEAT_TANK_TARGET_K = 350.0
    V10_STARVED_WATER_DEF_K: float = 0.35

    # Pillar 2: Balanced Bayes-EV + Instant BP + HuberAdm + LD
    V10_EV_ETA = 0.68
    V10_EV_PVAC_MIN = 0.68
    V10_EV_CAP_LO = 1.40
    V10_EV_CAP_MID = 2.90
    V10_EV_CAP_HI = 4.75
    V10_EV_DEEP_PVAC = 0.980
    V10_EV_DEEP_RISK = 0.00100
    V10_EV_ACTIVE_POWER_WT = 0.72
    V10_EV_AHU_PROD = 0.52
    V10_EV_AHU_MAX_EN = 0.60
    V10_EV_AHU_MAX_UNCONF = 3
    V10_EV_AHU_ROI_BASE = 0.60
    V10_EV_AHU_ROI_EOD = 0.90
    V10_EV_AHU_DEV_CAP = 1.80
    V10_EV_AHU_DEV_HI = 3.00
    V10_USE_INSTANT_BP = True
    V10_USE_HUBER_ADM = True
    V10_UNLOCK_LARGE_DENSE = True

    # Pillar 3: Heating-only MarginSweet
    V10_MG_BASE_K: float = 0.0085
    V10_MG_GAIN: float = 0.90
    V10_MG_MAX_K: float = 0.022

    # Pillar 4: CoolSurgical
    V9_NF_EVENING = False
    V9_NF_START_H = 1.5
    V9_NF_ROI_NIGHT = 2.05
    V9_NF_ROI_MORN = 2.20
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_ETA = 1.26
    V10_HOT_MORN_PEAK_K: float = 310.0
    V10_HOT_MORN_RATIO_MIN: float = 1.04
    V10_HOT_MORN_MAX_P_PA: float = 250.0

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._ps_wake_h = np.full(na, self.V10_WAKE_INIT_H, dtype=np.float64)
        self._ps_s06_ema = np.zeros(na, dtype=np.float64)
        self._ps_s06_n = np.zeros(na, dtype=np.float64)
        self._ps_pre_on = np.zeros(na, dtype=np.int32)
        self._ps_pre_dp = np.zeros(na, dtype=np.float64)
        self._ps_prev_mode = False
        self._ps_cut = 0
        self._ps_fix = 0
        self._ms_miss_lo = np.full(self.n_zones, 0.008, dtype=np.float64)
        self._ms_steady_n = 0
        self._ms_last_steady = False
        self._morn_350_steps = 0
        self._v10_ahu_rh_step = np.full(na, -99999, dtype=np.int64)
        self._cs_morn_tou = 0

    def _ps_is_starved(self, ai: int) -> bool:
        if self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.12:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.22:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 12.5:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.55:
            return True
        return False

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _learn(self, observed):
        if self._ms_last_steady and self.neural_prefit is not None:
            obs_arr = np.asarray(observed, dtype=float)
            ok = np.isfinite(obs_arr) & np.isfinite(self.neural_prefit)
            if np.any(ok):
                mlo = np.clip(self.neural_prefit - obs_arr, 0.0, 0.15)
                self._ms_miss_lo = np.where(ok, 0.92 * self._ms_miss_lo + 0.08 * mlo, self._ms_miss_lo)
                self._ms_steady_n += 1
        super()._learn(observed)

    def _band(self, obs, t):
        old_emp = self.EMPTY_CONFIRMATION_HOURS
        w_est = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
        if self.n_zones * w_est >= 45:
            self.EMPTY_CONFIRMATION_HOURS = self.V10_HOLIDAY_FAST_H
        try:
            low, high, mode = super()._band(obs, t)
        finally:
            self.EMPTY_CONFIRMATION_HOURS = old_emp

        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._ps_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._ps_pre_on[ai] <= 0:
                        continue
                    sl = float(np.min(t[grp] - lo0))
                    n = self._ps_s06_n[ai] + 1.0
                    self._ps_s06_ema[ai] += max(0.40, 1.0 / n) * (sl - self._ps_s06_ema[ai])
                    self._ps_s06_n[ai] = n
                    if sl < self.V10_BUMP_SL_THRESH:
                        self._ps_wake_h[ai] = min(
                            self.V10_WAKE_MAX_H,
                            self._ps_wake_h[ai] + 0.40 + 0.35 * min(-sl, 2.0),
                        )
                    elif sl >= self.V10_SHRINK_SL_THRESH and self._ps_pre_dp[ai] < 11.5 and self._ps_pre_on[ai] >= 4:
                        step_dn = 0.50 if self._ps_pre_dp[ai] < 7.0 else 0.30
                        self._ps_wake_h[ai] = max(self.V10_WAKE_MIN_H, self._ps_wake_h[ai] - step_dn)
            self._ps_pre_on.fill(0)
            self._ps_pre_dp.fill(0.0)
        self._ps_prev_mode = bool(mode)

        is_st = bool(mode and (not self._standby_all_off) and (hr >= float(self.start_hour) + 0.75))
        self._ms_last_steady = is_st
        if is_st and self._ms_steady_n >= 24:
            act = ~self._v9_latched_mask
            soft = getattr(self, "_v19_soft_mask", None)
            if soft is not None:
                act &= ~soft
            if np.any(act):
                mg_lo = np.clip(
                    self.V10_MG_BASE_K + self.V10_MG_GAIN * self._ms_miss_lo,
                    self.V10_MG_BASE_K,
                    self.V10_MG_MAX_K,
                )
                low = np.where(act & (low > lo0 + mg_lo), lo0 + mg_lo, low)
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ch = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) and ch["run"] and np.any(ch["reheat"] > 50.0):
            ai = int(self.zone_ahu[group[0]])
            self._ps_pre_on[ai] += 1
            gap = np.maximum(float(water) - ch["supply"], 1.0)
            dp_n = min(20.0, float(np.max(ch["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
            self._ps_pre_dp[ai] = max(self._ps_pre_dp[ai], dp_n)
        return ch

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + self.V10_TARGET_LO_OFFSET_K
        if not (0.10 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        cold_delta = lo0 - out_z
        max_lift = deficit / np.maximum(req_raw, 0.5)
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            if self._ps_is_starved(ai):
                if rem_steps > self.V10_LANDING_STEPS:
                    if rem_h > self.V10_STARVED_CAP_H:
                        new_low[grp] = s_min
                        self._ps_cut += 1
                        changed = True
                        continue
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.20)
                    if np.any(active_g):
                        alpha_s = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V10_STARVED_GAMMA)
                        cap_floor = target_lo - self.V10_STARVED_CAP_MULT * max_lift[grp] * float(rem_steps - 1)
                        convex_s = np.minimum(
                            target_lo,
                            np.maximum(t[grp] + alpha_s * deficit[grp] + 0.04, cap_floor),
                        )
                        capped = np.minimum(low[grp], np.maximum(s_min, convex_s))
                        if np.any(capped < low[grp] - 0.02):
                            new_low[grp] = np.where(active_g, capped, new_low[grp])
                            self._ps_fix += 1
                            changed = True
                else:
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.10)
                    if np.any(active_g) and rem_steps >= 2:
                        lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                        new_low[grp] = np.where(active_g, np.minimum(low[grp], lin_t), new_low[grp])
                        changed = True
                continue

            day1_safe_to_cut = (
                self._ps_s06_n[ai] >= 1
                or (float(np.max(req_raw[grp])) < 1.15 * rem_steps and float(np.max(cold_delta[grp])) < 35.0)
            )
            wake_h = float(self._ps_wake_h[ai])
            phys_min_h = float(np.max(req_raw[grp])) * 0.60 / 12.0 + 0.25
            eff_wake_h = (
                max(wake_h, min(phys_min_h, 3.0))
                if self._ps_s06_n[ai] < 1
                else max(wake_h, min(phys_min_h * 0.68, 2.7))
            )
            if rem_steps > self.V10_LANDING_STEPS:
                if day1_safe_to_cut and rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True
                    continue
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V10_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.04)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._ps_fix += 1
                        changed = True
            else:
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.08)
                if np.any(active_g) and rem_steps >= 2:
                    lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                    new_low[grp] = np.where(active_g, lin_t, new_low[grp])
                    changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def _water_target(self):
        tw = super()._water_target()
        if self.plan_mode and (not self._standby_all_off) and self.eb_active_reheat_w > 100.0:
            hr = float(self._cur_hour)
            if float(self.start_hour) <= hr < float(self.start_hour) + 4.0 and self.previous_observed is not None:
                lo0 = float(self.comfort_band[0])
                act = ~self._v9_latched_mask
                if np.any(act) and float(np.min(self.previous_observed[act])) < lo0 - self.V10_STARVED_WATER_DEF_K:
                    if tw < 349.8:
                        self._morn_350_steps += 1
                    tw = 350.0
                    self.held_water_target = 350.0
                    self.maximum_water_target = max(self.maximum_water_target, 350.0)
        return tw

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside, cooldown_steps=144)

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None:
            return sv
        if has_heat or (not self.plan_mode) or (not np.isfinite(outside)):
            return None
        out = float(outside)
        hr = float(self._cur_hour)
        if not (float(self.start_hour) <= hr < self.V16_DESERT_END_H):
            return None
        hi0 = float(self.comfort_band[1])
        if out < hi0 - 1.5:
            return None
        t_peak = self._peak_outside_est(out)
        if t_peak < self.V10_HOT_MORN_PEAK_K or (t_peak - out) < 3.5:
            return None
        if np.any(t + d < float(self.comfort_band[0]) + 0.50):
            return None
        t_fl = 294.30
        t_fut = 0.25 * out + 0.75 * t_peak
        c_now = self._elec_weight_at(int(hr))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V10_HOT_MORN_RATIO_MIN:
            return None
        v_per_w = 1.22 * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
        if v_per_w <= (phi_now / 3.5) * 1.015:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.V10_HOT_MORN_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        self._cs_morn_tou += 1
        return v_per_w * (1000.0 / gain)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ps_cut"] = int(self._ps_cut)
        d["w350"] = int(self._morn_350_steps)
        d["cs_mT"] = int(self._cs_morn_tou)
        return d


V10_PROBE7_VARIANTS: dict[str, type] = {
    "V10_PreAll_350W": V10PreAll350WPolicy,
    "V10_BayesEV_Zone": V10BayesEVZonePolicy,
    "V10_BayesEV_Bold": V10BayesEVBoldPolicy,
    "V10_CoolSurgical": V10CoolSurgicalPolicy,
    "V10_FullStack_Beta": V10FullStackBetaPolicy,
}
