"""ThermoBalance V10 Probe 3: Fast 7-Day Screen of 6 Structural Multi-Step & Observer Breakthroughs.

Directly exploits the exact code-level & physics discoveries from Probe 1 + Probe 2 + full-40 audit:
  1. `V10_PreCompress`    : Kills V9's THREE stacked heating prestart over-heating relics (`211.6e-5` budget!):
                            (a) Neural `_advisor_band` `zl > 0` firing unchecked at `02:00-04:55` (`tick < 60`);
                            (b) `ArcticWaterBalancedPolicy._band` `+0.15 / +0.20 K` PER-STEP over-ramping bug;
                            (c) `7.5h` deep prestart (past optimum per `v17` `6.2h` win & Probe 2 `9.0h` loss!).
                            Replaces with `V9_STARVED_DEEP_PRE_H = 5.8h`, non-starved `EARLY_MAX_HOURS = 2.2h`,
                            true late convex `gamma = 0.72` / `STARTUP_EXPONENT = 1.60` (no smoothstep!),
                            `target_lo = 294.02`, and 1-step faster US holiday shutoff (`p_thresh = 0.030`).
  2. `V10_PreUltra`       : Bold prestart compression bracket (`4.5h` starved / `1.35h` non-starved /
                            `STARTUP_EXPONENT = 2.0` / `PREHEAT_TANK_TARGET_K = 350.0` / `target_lo = 293.98`)
                            to map the EXACT U-shaped `bu` vs `cm` prestart optimum in one shot!
  3. `V10_OccWallLagOnly` : Clean zero-threshold-change occupancy upgrade:
                            (a) Enables `V13_USE_WALL = True` + `V13_USE_LAG = True` in `RichAdmittanceCalibrator`
                                (both were accidentally `False` in `V9_v23`! Directly targets `d1 = 9.6-15.9 W`
                                on giant `350 m2` `w=2` OOD buildings `ood_b0` & `ood_b3`!);
                            (b) Unlocks `85z` (`building_train_2/*`, `60.44e-5`): `EMDeconv + throttled BP (gap=4) +
                                Sharp06h + BayesAHU + Soft` with dense-doorway `nbr_mult=1.55` safety guard!
  4. `V10_OccSuper`       : `V10_OccWallLagOnly` + crisp `w=2` (`n_zones <= 36`, zero impact on `40z denver_2` P95!)
                            `bp_min_dep_gap = 1, bp_n_iter = 8, domino_every = 2` + calibrated `w >= 2`
                            `Soft (0.85 -> 1.50 K)` & `BayesAHU (prod >= 0.68, unconf <= 3)` targeting
                            `ood_b0/mp1 (-1.45e-5 OracleOcc gap!)`, `ood_b0/phx5`, `ood_b3/mp2`, `ood_b3/phx7`!
  5. `V10_CoolClean`      : Pure verified cooling upgrades (ZERO `trp`, ZERO `480 Pa` fan bloat, ZERO `14.5h`!):
                            (a) Clean per-AHU `12h > 12 kW` `NF_Free` gate (`200 Pa, roi=1.85` -> fixes all 6 `v23` reg!);
                            (b) Safe per-zone sub-294K Desert (`293.55 K, reb_coef=0.35`, keeps `phoenix_7 -0.44%`
                                while fixing `phoenix_5` `cm=+0.11`!);
                            (c) Tropical pre-cool compression: cap `B1_MAX_COOL_PRESTART_H = 1.25h` on low-swing
                                oversized tropical buildings (`t_peak < 306 K & cool_hp < 0.08`, cuts leaky
                                `pre=231` pre-dawn cooling on `singapore_5` & `atlanta_4`!).
  6. `V10_MPC_EOD_Tank`   : Clean zero-overhead MPC + plant stack across ALL 10 scenarios:
                            (a) Heating-only mild `phys_kappa: 4.0 -> 2.4` (keeps `4.0` on cooling & recovery ->
                                preserves Probe 2's 4/7 heating wins with ZERO `phoenix_5` regression!);
                            (b) Universal EOD `17:30-18:55` (`24.6e-5`!) Bellman `kappa` & margin decay on ALL AHUs;
                            (c) Clean intra-day `TankTOU` (`dp <= 7.0 bar`, NO `9.0h` deep prestart!);
                            (d) Tighter `05:55` arrival margin (`0.06 -> 0.03 K` when `err < 0.04`).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_final_v9 import V9FinalPolicy
from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import RichAdmittanceCalibrator
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v9_v23_champ import FastThrottledBPBayesHMM, V9v23ChampPolicy
from experiments.v10_probe1 import _gas_weight_hour
from experiments.v10_probe2 import _clean_nf_mixin_try


# =============================================================================
# 1 & 2. CLEAN HEATING PRESTART COMPRESSION (`V10_PreCompress` & `V10_PreUltra`)
# =============================================================================
class V10PreCompressPolicy(V9v23ChampPolicy):
    """Eliminates V9's 3 stacked heating prestart over-heating relics (advisor zl, +0.15/+0.20, 7.5h)."""

    name = "V10_PreCompress"
    V9_STARVED_DEEP_PRE_H = 5.8
    V10_NONSTARVED_MAX_H: float = 2.2
    V10_RAMP_GAMMA: float = 0.72  # true convex late-loaded ramp (`alpha = 1 - ((r-1)/r)^gamma < 1/r`)
    V10_TARGET_LO_OFFSET_K: float = 0.02
    USE_SMOOTHSTEP = False
    STARTUP_EXPONENT = 1.60  # convex late startup inside 05:00-05:55 (`p^1.60` vs front-loaded smoothstep!)
    VACANCY_P_THRESHOLD = 0.030  # 1-step faster US holiday shutoff (causal, immediate resume if occ>0)
    V9_STARVED_RAMP_BOOST = 1.00  # drop legacy 1.06 extra boost

    def reset(self):
        super().reset()
        self._pc_adv_sup = 0
        self._pc_early_cut = 0
        self._pc_ramp_fix = 0

    def _is_ahu_starved_causal(self, ai: int) -> bool:
        ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.25
        hp_s = self._ahu_hp_day_n[ai] >= 36 and self._ahu_hp_day_ema[ai] >= self.V14_HP_DAY_AHU_MIN
        return bool(ld_s or hp_s)

    def _advisor_band(self, t, outside, low, high, mode):
        # Run parent neural advisor, then suppress its unchecked `02:00-04:55` (`tick < 60`) heating over-push!
        low_in = low.copy()
        low_out, high_out = super()._advisor_band(t, outside, low, high, mode)
        hr = float(self.step_meta["hour"])
        tick = round(hr * 12.0)
        rem_h = float(self.step_meta.get("rem_to_start_h", 4.0))
        if (not mode) and tick < 60:
            # Suppress `zl > 0` before `V10_NONSTARVED_MAX_H` on non-starved AHUs (and gently dampen even inside!)
            new_low = low_out.copy()
            sup = False
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if self._is_ahu_starved_causal(ai):
                    continue
                if rem_h > self.V10_NONSTARVED_MAX_H:
                    if np.any(low_out[grp] > low_in[grp] + 1e-4):
                        new_low[grp] = low_in[grp]
                        sup = True
                else:
                    # Inside `[1.0, max_h]`, dampen neural advisor push by 50% so convex ramp governs!
                    add = np.maximum(low_out[grp] - low_in[grp], 0.0)
                    if np.any(add > 1e-4):
                        new_low[grp] = low_in[grp] + 0.45 * add
                        sup = True
            if sup:
                self._pc_adv_sup += 1
                low_out = new_low
                s_min = float(self.parameters["standby_minimum"])
                if not np.any(low_out > s_min + 1.0):
                    self._early_tank_preheat = False
        return self._ordered_band(low_out, high_out)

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
        deficit = np.maximum(target_lo - np.where(np.isfinite(t), t, target_lo), 0.0)
        new_low = low.copy()
        changed = False
        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            starved = self._is_ahu_starved_causal(ai)
            # (1) Compress non-starved early prestart window (`4.0h -> V10_NONSTARVED_MAX_H`)!
            if (not soon) and (not starved) and rem_h > self.V10_NONSTARVED_MAX_H:
                new_low[grp] = s_min
                self._pc_early_cut += 1
                changed = True
                continue
            # (2) Replace `ArcticWaterBalancedPolicy`'s `+0.15 / +0.20 K` per-step over-ramp with
            #     exact late-loaded convex ramp (`gamma = V10_RAMP_GAMMA < 1.0`)!
            if rem_steps >= 2 and (not starved):
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V10_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.03)
                    # Cap any over-ramped target down to the true convex trajectory (never raise it!)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._pc_ramp_fix += 1
                        changed = True
        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["pc_adv"] = int(self._pc_adv_sup)
        d["pc_cut"] = int(self._pc_early_cut)
        d["pc_fix"] = int(self._pc_ramp_fix)
        return d


class V10PreUltraPolicy(V10PreCompressPolicy):
    """Bold heating prestart compression bracket (`4.5h` starved / `1.35h` non-starved / `350 K` tank)."""

    name = "V10_PreUltra"
    V9_STARVED_DEEP_PRE_H = 4.5
    V10_NONSTARVED_MAX_H = 1.35
    V10_RAMP_GAMMA = 0.60
    V10_TARGET_LO_OFFSET_K = -0.02
    STARTUP_EXPONENT = 2.00
    PREHEAT_TANK_TARGET_K = 350.0


# =============================================================================
# 3 & 4. OCCUPANCY UPGRADE (`Wall+Lag` + `85z` Unlock + `w=2` Crisp BP)
# =============================================================================
class V10OccWallLagOnlyPolicy(V9v23ChampPolicy):
    """Enables `V13_USE_WALL=True, V13_USE_LAG=True` + unlocks `85z` (`EMDeconv + throttled BP + Sharp + BayesAHU`)."""

    name = "V10_OccWallLagOnly"
    V13_USE_WALL = True
    V13_USE_LAG = True
    # Keep `85z` latency ultra-fast (`gap=4, iter=4, no domino` -> <0.25 ms mean on `85z denver_8`!)
    V10_85Z_BP_GAP: int = 4
    V10_85Z_BP_ITER: int = 4
    V10_85Z_SIG_MULT: float = 1.28

    def reset(self):
        super().reset()
        # Remember whether this building was originally flagged `large_dense` (`85z` dense doorway)
        self._v10_was_85z = bool(self._v9_large_dense)
        if self._v10_was_85z:
            # Unlock `EMDeconv + FastThrottledBP + Sharp06h + BayesAHU + SoftSetback` on 85z!
            # Keep `_v9_large_dense = False` so downstream hooks fire cleanly, while protecting
            # dense doorways with calibrated `nbr_mult = 1.55` & `sz_m = V10_85Z_SIG_MULT`!
            self._v9_large_dense = False
            self._v9_bonf_scale = min(0.55, 42.0 / float(self.n_zones))
            door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
            nbr_mult = 1.55 if door_dens >= 1.55 else 1.25
            sz_m = self.V10_85Z_SIG_MULT
            self.v9_hmm = FastThrottledBPBayesHMM(
                self.n_zones,
                self.v9_geom.ext_cvs,
                nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG * sz_m,
                hvac_d2_sig=self.V9_HVAC_D2_SIG * sz_m,
                nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.15,
                sig_floor=self.V9_HMM_SIG_FLOOR * 1.35,
                use_detrend=True,
                use_sym=True,
                use_rls=False,
                exact_dn1=True,
                bounce_reject=True,
                d2_out_coef=self.V9_D2_OUT_COEF,
                use_survival=True,
                seed_standby=True,
                fresh_slope=True,
                consec_post=True,
                mad_cap=self.V14_MAD_CAP,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * sz_m,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.011 * sz_m,
                hvac_d2_knee_w=500.0,
                varm_sig_scale=1.15,
                em_replay_passes=2,
                use_em_deconv=True,
                use_fullday_bp=True,
                bp_n_iter=self.V10_85Z_BP_ITER,
                bp_damp=0.40,
                bp_ll_temp=0.92,
                bp_crisp_margin=13.5,
                bp_domino_every=0,
                bp_blend_fwd=0.0,
                bp_min_dep_gap=self.V10_85Z_BP_GAP,
            )
        # Rebuild `RichAdmittanceCalibrator` with `use_wall=True, use_lag=True` (720 samples)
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

    def _learn(self, observed):
        # Slightly more conservative post-AdmTwin sharpening on 85z dense-doorway buildings
        if self._v10_was_85z and (not self._v21_sharpened) and self.v13_adm.fitted and len(self.v13_adm._buf_x) >= self.V21_POST_ADM_MIN_N:
            h = self.v9_hmm
            sz_m = self.V10_85Z_SIG_MULT
            h.hvac_rel_sig = self.V21_SHARP_REL * sz_m
            h.hvac_hi_rel_sig = self.V21_SHARP_HI_REL * sz_m
            h.hvac_knee_w = self.V21_SHARP_KNEE
            h.hvac_d2_sig = self.V21_SHARP_D2 * sz_m
            h.hvac_hi_d2_sig = self.V21_SHARP_HI_D2 * sz_m
            h.hvac_d2_knee_w = self.V21_SHARP_D2_KNEE
            h.nu = self.V21_SHARP_NU
            self._v21_sharpened = True
        super()._learn(observed)


class V10OccSuperPolicy(V10OccWallLagOnlyPolicy):
    """`Wall+Lag + 85z unlock` + crisp `w=2` (`Z <= 36`, zero impact on `40z denver_2`!) BP + calibrated `w>=2` BayesAHU/Soft."""

    name = "V10_OccSuper"
    V10_W2_PVAC_GENTLE: float = 0.945
    V10_W2_PVAC_MED: float = 0.978
    V10_W2_PVAC_DEEP: float = 0.9950
    V10_W2_PVAC_SOFT: float = 0.850
    V10_W2_RISK_SOFT_MAX: float = 0.0040
    V10_W2_SB_SOFT_K: float = 1.50
    V10_W2_BAYES_PROD: float = 0.68
    V10_W2_BAYES_MAX_EN: float = 0.42
    V10_W2_BAYES_MAX_UNCONF: int = 3

    def reset(self):
        super().reset()
        # Small-zone (`<= 36z`, e.g. `ood_b0` & `ood_b3` = 32z, NEVER touches `40z denver_2` or `85z denver_8`!):
        # run exact every-departure BP (`gap=1, iter=8, domino=2`)!
        if self.n_zones <= 36 and isinstance(self.v9_hmm, FastThrottledBPBayesHMM):
            self.v9_hmm.bp_min_dep_gap = 1
            self.v9_hmm.bp_n_iter = 8
            self.v9_hmm.bp_domino_every = 2

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        is_w2 = bool(getattr(self.v9_hmm, "w_slots", 1) >= 2 and (not self._v10_was_85z))
        if not is_w2:
            return super()._apply_afternoon_hmm_band(low, high, mode)
        saved = (
            self.V9_PVAC_GENTLE, self.V9_PVAC_MED, self.V9_PVAC_DEEP,
            self.V13_PVAC_SOFT, self.V13_RISK_SOFT_MAX, self.V13_SB_SOFT_K,
            self.V17_BAYES_AHU_PROD, self.V17_BAYES_AHU_MAX_EN, self.V17_BAYES_AHU_MAX_UNCONF,
        )
        self.V9_PVAC_GENTLE = self.V10_W2_PVAC_GENTLE
        self.V9_PVAC_MED = self.V10_W2_PVAC_MED
        self.V9_PVAC_DEEP = self.V10_W2_PVAC_DEEP
        self.V13_PVAC_SOFT = self.V10_W2_PVAC_SOFT
        self.V13_RISK_SOFT_MAX = self.V10_W2_RISK_SOFT_MAX
        self.V13_SB_SOFT_K = self.V10_W2_SB_SOFT_K
        self.V17_BAYES_AHU_PROD = self.V10_W2_BAYES_PROD
        self.V17_BAYES_AHU_MAX_EN = self.V10_W2_BAYES_MAX_EN
        self.V17_BAYES_AHU_MAX_UNCONF = self.V10_W2_BAYES_MAX_UNCONF
        try:
            return super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            (
                self.V9_PVAC_GENTLE, self.V9_PVAC_MED, self.V9_PVAC_DEEP,
                self.V13_PVAC_SOFT, self.V13_RISK_SOFT_MAX, self.V13_SB_SOFT_K,
                self.V17_BAYES_AHU_PROD, self.V17_BAYES_AHU_MAX_EN, self.V17_BAYES_AHU_MAX_UNCONF,
            ) = saved


# =============================================================================
# 5. PURE COOLING CLEANUP + TROPICAL PRE-COOL COMPRESSION (`V10_CoolClean`)
# =============================================================================
class V10CoolCleanPolicy(V9v23ChampPolicy):
    """Per-AHU `NF_Free` fix + safe sub-294K Desert (`293.55 K`) + tropical pre-cool compression (`singapore_*`)."""

    name = "V10_CoolClean"
    # Keep proven `13.0h` on desert (`phoenix_5`), compress to `1.25h` on low-swing oversized tropical (`singapore_5`)!
    B1_MAX_COOL_PRESTART_H = 13.0
    V10_TROP_COOL_PRE_MAX_H: float = 1.25
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_T_FLOOR = 294.08
    V16_DESERT_MAX_P_PA = 315.0
    V16_DESERT_ETA = 1.26
    V10_SUB_FLOOR_K: float = 293.55  # gentler than 292.9 K -> fixes phoenix_5 `cm=+0.11`, keeps phoenix_7 `-0.44%`!
    V10_SUB_END_H: float = 4.75
    V10_SUB_REB_COEF: float = 0.35
    V17_TROP_RATIO_MIN = 1.50  # hard OFF tropical pre-dawn mechanical storage

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._v10_ahu_rh_step = np.full(na, -99999, dtype=np.int64)
        self._cc_cool_hp_ema = np.zeros(na, dtype=np.float64)
        self._cc_cool_hp_n = np.zeros(na, dtype=np.float64)
        self._cc_tou_active = False
        self._cc_floor_vec: np.ndarray | None = None
        self._cc_safe_vec: np.ndarray | None = None
        self._cc_sub_steps = 0
        self._cc_trop_cut = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode and (not self._standby_all_off) and choice["run"] and (not np.any(choice["reheat"] > 20.0)):
            ai = int(self.zone_ahu[group[0]])
            n = self._cc_cool_hp_n[ai] + 1.0
            val = 1.0 if float(choice["pressure"]) > 260.0 else 0.0
            self._cc_cool_hp_ema[ai] += max(0.01, 1.0 / n) * (val - self._cc_cool_hp_ema[ai])
            self._cc_cool_hp_n[ai] = n
        return choice

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside)

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        # Compress leaky pre-dawn cool prestart ONLY on low-swing oversized tropical buildings (`singapore_*`)!
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        t_peak = self._peak_outside_est(out_now) if math.isfinite(out_now) else 290.0
        max_chp = float(np.max(self._cc_cool_hp_ema)) if np.any(self._cc_cool_hp_n >= 24) else 0.0
        is_trop_oversized = (
            (not soon)
            and (rem_h > self.V10_TROP_COOL_PRE_MAX_H)
            and (296.0 <= t_peak < 306.0)
            and (out_now >= 295.0)
            and (max_chp < 0.08)
        )
        if is_trop_oversized:
            old_h = self.B1_MAX_COOL_PRESTART_H
            self.B1_MAX_COOL_PRESTART_H = self.V10_TROP_COOL_PRE_MAX_H
            self._cc_trop_cut += 1
            try:
                return super()._apply_safe_prestart(obs, t, low, high)
            finally:
                self.B1_MAX_COOL_PRESTART_H = old_h
        return super()._apply_safe_prestart(obs, t, low, high)

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        self._cc_tou_active = False
        self._cc_floor_vec = None
        self._cc_safe_vec = None
        if has_heat or not np.isfinite(outside):
            return None
        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if out_f < hi0 - 1.5:
            return None
        hour = float(self._cur_hour)
        if not (self.V16_DESERT_START_H <= hour < self.V16_DESERT_END_H):
            return None
        if self.weekend and (not self.plan_mode) and float(self.step_meta.get("rem_to_start_h", 48.0)) > 6.0:
            return None
        t_peak = self._peak_outside_est(out_f)
        if t_peak < self.V16_DESERT_PEAK_MIN_K or (t_peak - out_f) < self.V16_DESERT_SWING_MIN_K:
            return None
        t_ref = float(self.V16_DESERT_T_FLOOR)
        t_fut = 0.30 * out_f + 0.70 * t_peak
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(out_f - t_ref, 0.0) / max(t_ref - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V16_DESERT_RATIO_MIN:
            return None
        v_per_w = self.V16_DESERT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
        if v_per_w <= (phi_now / 3.5) * 1.02:
            return None

        d_off = self.off_prediction[group, 0] if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None) else d
        is_sub = (not self.plan_mode) and (hour < self.V10_SUB_END_H)
        if is_sub:
            reb_steps = max(0.0, (float(self.start_hour) - 0.30 - hour) * 12.0)
            safe_reb = np.clip(self.V10_SUB_REB_COEF * np.maximum(d_off, 0.0) * reb_steps, 0.0, 0.65)
            t_fl_vec = np.where(d_off > 0.008, np.maximum(self.V10_SUB_FLOOR_K, lo0 + 0.16 - safe_reb), lo0 + 0.25)
            safe_vec = np.maximum(self.V10_SUB_FLOOR_K - 0.05, t_fl_vec - 0.06)
        else:
            t_fl_vec = np.full(group.size, t_ref, dtype=float)
            safe_vec = np.full(group.size, lo0 + 0.08, dtype=float)

        elig = (t + d) > (t_fl_vec + 0.06)
        if not np.any(elig):
            return None
        sv = np.where(elig, v_per_w * (1000.0 / gain), 0.0)
        self.TOU_T_FLOOR = t_fl_vec
        self._cc_tou_active = True
        self._cc_floor_vec = t_fl_vec
        self._cc_safe_vec = safe_vec
        if is_sub and float(np.min(t_fl_vec[elig])) < lo0 - 0.05:
            self._cc_sub_steps += 1
        return sv

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        self._cc_tou_active = False
        self._cc_floor_vec = None
        self._cc_safe_vec = None
        try:
            res = super(V9v16DesertTOUPolicy, self)._b3_candidate_objectives(
                group, temperature, free, low, high, max_flow, outside, water
            )
            if self._cc_tou_active and self._cc_floor_vec is not None:
                p = res["pressure"]
                pred = res["predicted"]
                strip = (p > self.V16_DESERT_MAX_P_PA) | (
                    np.any(pred < self._cc_safe_vec[None, :] - 0.04, axis=1)
                    if self._cc_safe_vec is not None
                    else np.zeros(p.shape, dtype=bool)
                )
                if np.any(strip):
                    t, d = temperature[group], free[group]
                    gain = np.maximum(self.theta[group, 5], 1e-6)
                    s0 = self._cc_sub_steps
                    sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
                    self._cc_sub_steps = s0
                    if sv is not None:
                        csk = np.maximum(np.maximum(t + d, self._cc_floor_vec) - np.maximum(pred[strip], self._cc_floor_vec), 0.0)
                        obj = res["objective"].copy()
                        obj[strip] += (csk * sv).sum(axis=1)
                        res["objective"] = obj
            return res
        finally:
            self.TOU_T_FLOOR = old_fl

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cc_sub"] = int(self._cc_sub_steps)
        d["cc_trpC"] = int(self._cc_trop_cut)
        return d


# =============================================================================
# 6. ZERO-OVERHEAD MPC + EOD BELLMAN DECAY + CLEAN TANK TOU (`V10_MPC_EOD_Tank`)
# =============================================================================
class V10MpcEodTankPolicy(V9v23ChampPolicy):
    """Heating-only `phys_kappa=2.4` + universal EOD `17:30-18:55` Bellman decay + clean `TankTOU` (`dp<=7 bar`)."""

    name = "V10_MPC_EOD_Tank"
    V10_HEAT_KAPPA: float = 2.4
    V10_DRAIN_DP_CAP: float = 7.0
    V10_DRAIN_RATIO_WK: float = 0.72
    V10_DRAIN_RATIO_FRI: float = 0.58
    DRAIN_WINDOW_HOURS = 4.2
    PREHEAT_TANK_TARGET_K = 350.0

    def reset(self):
        super().reset()
        self._et_tk_chg = 0
        self._et_tk_pre = 0
        self._et_eod_steps = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._standby_all_off):
            rem_steps = (float(self.end_hour) - hr) * 12.0
            # Taper steady deadband margin smoothly to 0.000 K in final 30 min (`18:25-18:50`)!
            if 0.5 < rem_steps <= 6.5:
                frac = max(0.0, (rem_steps - 1.0) / 5.5)
                act = ~self._v9_latched_mask
                if np.any(act):
                    mg_lo = np.maximum(low - lo0, 0.0)
                    mg_hi = np.maximum(hi0 - high, 0.0)
                    low = np.where(act & (mg_lo > 0.0), lo0 + frac * mg_lo, low)
                    high = np.where(act & (mg_hi > 0.0), hi0 - frac * mg_hi, high)
                    low, high = self._ordered_band(low, high)
                    self._et_eod_steps += 1
        elif (not mode) and self.is_arrival_step:
            # Trim excess `05:55` margin (`0.06 -> 0.028 K`) when `model_error < 0.04`
            err = np.where(np.isfinite(self.model_error), np.clip(self.model_error, 0.0, 0.5), 0.08)
            good = err < 0.045
            if np.any(good):
                low = np.where(good & (low > lo0 + 0.028) & (low <= lo0 + 0.08), lo0 + 0.028, low)
                high = np.where(good & (high < hi0 - 0.028) & (high >= hi0 - 0.08), hi0 - 0.028, high)
                low, high = self._ordered_band(low, high)
        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = self.phys_kappa
        if self.plan_mode and not self._standby_all_off:
            hr = float(self._cur_hour)
            rem_steps = max(1.0, (float(self.end_hour) - hr) * 12.0 - 1.0)
            k_use = float(old_k)
            # (1) Heating-only mild kappa calibration (`4.0 -> 2.4`) on steady in-band heating steps
            if np.isfinite(outside) and float(outside) < float(self.comfort_band[0]) - 2.0:
                act = ~self._v9_latched_mask[group]
                if np.any(act):
                    t = temperature[group][act]
                    lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                    worst = float(max(np.max(lo0 - t), np.max(t - hi0), 0.0))
                    if worst <= 0.12:
                        k_use = self.V10_HEAT_KAPPA
                    elif worst < 0.45:
                        frac = (worst - 0.12) / 0.33
                        k_use = self.V10_HEAT_KAPPA + frac * (3.8 - self.V10_HEAT_KAPPA)
            # (2) Universal EOD Bellman terminal decay on ALL AHUs (`17:30-18:50`, no multi-step slab drag!)
            if rem_steps <= 10.0:
                k_use = min(k_use, max(0.85, 0.40 * rem_steps))
            self.phys_kappa = k_use
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    def _water_target(self):
        old_r = self.DRAIN_ENERGY_RATIO
        old_dp = self.DRAIN_MAX_DP_BAR
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        self.DRAIN_ENERGY_RATIO = self.V10_DRAIN_RATIO_FRI if is_fri else self.V10_DRAIN_RATIO_WK
        self.DRAIN_MAX_DP_BAR = self.V10_DRAIN_DP_CAP
        try:
            base_tw = super()._water_target()
        finally:
            self.DRAIN_ENERGY_RATIO = old_r
            self.DRAIN_MAX_DP_BAR = old_dp

        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            return base_tw
        hr = float(self._cur_hour)
        obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.V10_DRAIN_DP_CAP)) + 1.5))
        drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
        dp_now = float(np.max(q / (self.WATER_VALVE_CAPACITY * np.maximum(obs_tw - sa, 1.0))) ** 2)
        load_w = max(float(self.eb_active_reheat_w), float(self._ema_reheat_w))

        if (not self.plan_mode) and (not self.weekend) and (5.35 <= hr < 5.98) and dp_now < 6.5 and obs_tw > drain_floor + 1.8:
            self._et_tk_pre += 1
            self.held_water_target = 310.0
            return 310.0
        if self.plan_mode and (not self.weekend) and (11.15 <= hr < 11.98) and dp_now < 6.5 and obs_tw > drain_floor + 1.2:
            self._et_tk_pre += 1
            self.held_water_target = 310.0
            return 310.0
        if self.plan_mode and (not self.weekend) and (12.0 <= hr < 15.75) and load_w >= 5000.0:
            wg_now = _gas_weight_hour(self, int(hr), False)
            wg_late = 0.35 * _gas_weight_hour(self, 16) + 0.35 * _gas_weight_hour(self, 17) + 0.30 * _gas_weight_hour(self, 18)
            hold_h = max(0.5, 16.8 - hr)
            if (wg_late / wg_now) * math.exp(-hold_h / 278.6) > 1.003:
                est_late_j = 0.65 * load_w * max(0.0, float(self.end_hour) - max(hr, 16.0)) * 3600.0
                tgt_tw = float(np.clip(min(350.0, drain_floor + est_late_j / self.TANK_CAP_J_PER_K), base_tw, 350.0))
                if tgt_tw > base_tw + 0.8:
                    self._et_tk_chg += 1
                    self.held_water_target = tgt_tw
                    self.maximum_water_target = max(self.maximum_water_target, tgt_tw)
                    return tgt_tw
        if dp_now >= 12.5 and base_tw < 350.0:
            self.held_water_target = 350.0
            self.maximum_water_target = max(self.maximum_water_target, 350.0)
            return 350.0
        return base_tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["et_eod"] = int(self._et_eod_steps)
        d["et_tkC"] = int(self._et_tk_chg)
        d["et_tkD"] = int(self._et_tk_pre)
        return d


V10_PROBE3_VARIANTS: dict[str, type] = {
    "V10_PreCompress": V10PreCompressPolicy,
    "V10_PreUltra": V10PreUltraPolicy,
    "V10_OccWallLagOnly": V10OccWallLagOnlyPolicy,
    "V10_OccSuper": V10OccSuperPolicy,
    "V10_CoolClean": V10CoolCleanPolicy,
    "V10_MPC_EOD_Tank": V10MpcEodTankPolicy,
}
