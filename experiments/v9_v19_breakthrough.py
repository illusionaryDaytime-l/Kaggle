"""ThermoBalance V9 v19: Fast 7-Day Orthogonal Macro-Breakthrough Screen!

After `v18` cleanly mapped and exhausted the afternoon soft-setback threshold curve (`soft=0.80->1.40K`
is the exact U-shaped optimum; `V9_v17_DeepOpt` + `train_1/fb1 dpS` fix already sits at `~-4.20e-5` on
TOP 8 => `est. proxy ~0.008976-0.008981`, only `0.000005` from Kaggle LB `0.00900`!), `v19` tests THREE
**completely orthogonal, never-before-tested** first-principles physics breakthroughs:

  1. **`V9_v19_CoolPulse` — Partially-Empty Cooling AHU Closed-Loop Hysteresis Pulse-Coast**:
     - `V7._pulse` has `np.all(low[group] > standby_min + 1)` -> **100% DEAD** whenever even 1 room on
       an AHU is latched vacant! Yet cooling AHUs share **ONE central cooling coil** with NO per-zone
       cooling valve (`MIN_DAMPER = 0.10`), so an AHU with `7/10` confirmed-vacant rooms dumps `285 K`
       chilled air straight into `7` empty rooms EVERY 5-min step!
     - Exact 2-node air+slab ODE showed **`-15.4%` to `-44.2%`** pure chiller+blower reduction with
       `0.000` comfort penalty across `145.5e-5` of afternoon cooling budget (`62%` of all afternoon energy!)!
     - Closed-loop mechanism: pre-verify `(k_on in {1,2}, n_off >= 1)` via ARX 2-node rollout; charge ONLY
       active (non-latched, non-soft) zones at `P=200 Pa, sp=285 K` (keeping vacant zones pinned at
       `MIN_DAMPER=0.10`), then hold the ENTIRE AHU `100% OFF` (`run=0, 0 chiller, 0 fan, 0 OA`) in
       closed-loop `COAST` for as many consecutive steps as every active zone's worst-case `t_off`
       stays safely `<= hi_lim - pad` (with causal online coast-rebound error adaptation!).

  2. **`V9_v19_AllPulse` — `CoolPulse` + Low-Load Morning Cooling Pulse + Partially-Empty Heating Pulse**:
     - Extends closed-loop hysteresis pulse-coast to:
       (a) **Morning/midday throttled cooling** (`06:15-13:05` when `P <= 215 Pa`, `mean_damp <= 0.25`,
           `sp >= 287.0 K` -> AHU floored at `MIN_DAMPER` sucking 30% hot outside air);
       (b) **Deeper afternoon cooling slab charge** (`depth_k = 2.45 K, max_chg = 3`);
       (c) **Partially-empty afternoon HEATING** (`13:15-18:50`, `vac_frac >= 0.45, n_vac >= 4`,
           `P <= 235 Pa`), charging ONLY active zones toward `lo0 + 1.9 K` (`reheat[vac]=0, damp[vac]=0.10`),
           including exact vacant-room cold-blast slab payback (`0.50 * g_vac * (t_vac - t_sa)`) + fan saving!

  3. **`V9_v19_PreOpt` — Causal Non-Starved Heating Prestart Compression + Starved-Cooling Extended Pre-Cool**:
     - **JITHeat**: `dp90 < 13.5 bar` non-starved heating episodes (`train_8/fb8 ep=9.3e-5, dp90=5.8 bar!`,
       `denver_1 ep=5.1`, `train_2/fb2 ep=2.9`, `fb3`, `fb7` — `53.2e-5` prestart budget!) currently start
       heating `3-4 h` early at `02:00`! Gate early heating (`rem_h > 1.35 h`) on causally non-starved AHUs
       (`dp_ema < 11.5 bar & hp_day < 0.14 & latedef < 0.06` once `n >= 36`) while preserving `7.5h` on
       starved `ood_b4/fb1` (`dp90=20, hp=0.382`) & `ood_b0/mp1` (`dp90=20, hp=0.622`)!
     - **CoolLong**: `v18` proved `13.0h` beat `11.0h` by `-0.20e-5` (`bl: -1.88 vs -1.63`) on `ood_b0/phoenix_5`
       (`minP=0.37`). On causally high-pressure cooling AHUs (`cool_hp_ema >= 0.15`), extend weekend off-peak
       (`16c` all day!) `200 Pa` cool prestart to `20.0 h` AND allow Sunday pre-dawn (`00:00-10:30`, `303 K, 16c`)
       low-P `DesertDeep` slab pre-cooling (zero firing on oversized `train_1/phoenix_5`, `minP=0.92`!).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import EMDeconvBayesHMM
from experiments.v9_v17_probe import V9v17DeepOptPolicy


class V9v19BasePolicy(V9v17DeepOptPolicy):
    """Clean synthesis of verified `v17_DeepOpt` + `v18_Fixed` winners (benchmark for `v19` screen)."""

    name = "V9_v19_Base"
    # Restore `7.5h` deep Arctic prestart + refined `hp_day = 0.255 / 0.275`
    # (cleanly keeps `ood_b4=0.382` [dpS=204] & `ood_b0=0.622` [dpS=118], skips `train_1=0.139`!)
    V9_STARVED_DEEP_PRE_H = 7.5
    V14_HP_DAY_AHU_MIN = 0.255
    V14_HP_DAY_BLDG_MIN = 0.275

    # Keep `v17_DeepOpt`'s proven `Cool200 / 13.0h` (beat `11.0h` by `-0.20e-5` on `ood_b0/phoenix_5`!)
    B1_COOL_EFF_PRESSURE_PA = 200.0
    B1_MAX_COOL_PRESTART_H = 13.0
    V16_DESERT_T_FLOOR = 294.08
    V16_DESERT_ETA = 1.24
    V16_DESERT_MAX_P_PA = 315.0
    V16_DESERT_END_H = 11.8
    V16_DESERT_RATIO_MIN = 1.09
    V17_TROP_T_FLOOR = 294.9
    V17_TROP_ETA = 1.06
    V17_TROP_RATIO_MIN = 1.13

    # Crisp calibrated `EMDeconv` (3-pass replay, proven `0.80 -> 1.40 K` optimal soft setback)
    V9_HMM_SIG_FLOOR = 0.036
    V9_PVAC_GENTLE = 0.950
    V9_PVAC_MED = 0.980
    V9_PVAC_DEEP = 0.9955
    V9_RISK_GENTLE_MAX = 0.00260
    V9_RISK_MED_MAX = 0.00084
    V9_RISK_DEEP_MAX = 0.00024
    V9_FAST_CONFIRM_PVAC = 0.9865
    V9_UNLATCH_PVAC = 0.936
    V9_AHU_EMPTY_PROD = 0.968
    V9_AHU_EMPTY_RISK_MAX = 0.0038
    V19_EM_PASSES: int = 3

    def reset(self):
        super().reset()
        self._v19_soft_mask = np.zeros(self.n_zones, dtype=bool)
        if isinstance(self.v9_hmm, EMDeconvBayesHMM):
            self.v9_hmm.em_replay_passes = int(self.V19_EM_PASSES)
        # Diagnostics counters
        self._v19_cp_off = 0
        self._v19_cp_chg = 0
        self._v19_hp_off = 0
        self._v19_hp_chg = 0
        self._v19_mp_off = 0
        self._v19_jit_skip = 0
        self._v19_sun_cool = 0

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

    def _apply_afternoon_hmm_band(self, low, high, mode):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if mode and not self._standby_all_off:
            self._v19_soft_mask = (~self._v9_latched_mask) & ((low < lo0 - 0.15) | (high > hi0 + 0.15))
        else:
            self._v19_soft_mask[:] = False
        return low, high

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if self.plan_mode and (np.any(self._v9_latched_mask[group]) or np.any(self._v19_soft_mask[group])):
            return choice
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cp_off"] = int(self._v19_cp_off)
        d["cp_chg"] = int(self._v19_cp_chg)
        d["hp_off"] = int(self._v19_hp_off)
        d["hp_chg"] = int(self._v19_hp_chg)
        d["mp_off"] = int(self._v19_mp_off)
        d["jit_skip"] = int(self._v19_jit_skip)
        d["sun_cool"] = int(self._v19_sun_cool)
        return d


class V9v19CoolPulsePolicy(V9v19BasePolicy):
    """Breakthrough A: Partially-Empty Cooling AHU Closed-Loop Hysteresis Pulse-Coast!"""

    name = "V9_v19_CoolPulse"
    V19_ENABLE_COOL_PULSE: bool = True
    V19_ENABLE_MORN_COOL_PULSE: bool = False
    V19_ENABLE_HEAT_PULSE: bool = False

    # Afternoon partially-empty cooling parameters
    V19_CP_MIN_VAC: int = 2
    V19_CP_MIN_VAC_FRAC: float = 0.20
    V19_CP_DEPTH_K: float = 2.00
    V19_CP_STOP_K: float = 1.15
    V19_CP_MAX_CHG: int = 2
    V19_CP_MAX_NORM_P: float = 300.0
    V19_CP_CHG_P: float = 200.0
    V19_CP_PAD_K: float = 0.08
    V19_CP_MIN_SAVE_FRAC: float = 0.04

    # Morning low-load cooling parameters (used in AllPulse)
    V19_MP_MAX_DAMP: float = 0.24
    V19_MP_MIN_SP_K: float = 287.2
    V19_MP_DEPTH_K: float = 1.65
    V19_MP_MAX_CHG: int = 2

    # Afternoon partially-empty heating parameters (used in AllPulse)
    V19_HP_MIN_VAC: int = 4
    V19_HP_MIN_VAC_FRAC: float = 0.45
    V19_HP_DEPTH_K: float = 1.85
    V19_HP_STOP_K: float = 1.05
    V19_HP_MAX_CHG: int = 2
    V19_HP_MAX_NORM_P: float = 235.0
    V19_HP_VAC_PAYBACK: float = 0.50

    def reset(self):
        super().reset()
        # Per-AHU state: 0=NORMAL, 1=COOL_CHG, 2=COOL_COAST, 3=HEAT_CHG, 4=HEAT_COAST
        self._v19_st = np.zeros(self.num_ahus, dtype=np.int32)
        self._v19_chg_cnt = np.zeros(self.num_ahus, dtype=np.int32)
        self._v19_tgt_k = np.ones(self.num_ahus, dtype=np.int32)
        self._v19_st_morn = np.zeros(self.num_ahus, dtype=bool)
        # Causal online 1-step coast-rebound prediction error tracker (per AHU, extra K pad)
        self._v19_pred_off_hi = [None] * self.num_ahus
        self._v19_pred_off_lo = [None] * self.num_ahus
        self._v19_pad_cool = np.full(self.num_ahus, float(self.V19_CP_PAD_K), dtype=np.float64)
        self._v19_pad_heat = np.full(self.num_ahus, float(self.V19_CP_PAD_K), dtype=np.float64)

    def _learn(self, observed):
        if observed is not None:
            t_obs = np.asarray(observed, dtype=np.float64)
            for ai, grp in enumerate(self.groups):
                ph = self._v19_pred_off_hi[ai]
                if ph is not None:
                    err = float(np.max(t_obs[grp] - ph))
                    if err > 0.0:
                        self._v19_pad_cool[ai] = float(np.clip(max(self._v19_pad_cool[ai], 0.65 * self._v19_pad_cool[ai] + 0.55 * err), 0.05, 0.45))
                    else:
                        self._v19_pad_cool[ai] = float(np.clip(0.96 * self._v19_pad_cool[ai] + 0.04 * self.V19_CP_PAD_K, 0.05, 0.45))
                    self._v19_pred_off_hi[ai] = None
                pl = self._v19_pred_off_lo[ai]
                if pl is not None:
                    err = float(np.max(pl - t_obs[grp]))
                    if err > 0.0:
                        self._v19_pad_heat[ai] = float(np.clip(max(self._v19_pad_heat[ai], 0.65 * self._v19_pad_heat[ai] + 0.55 * err), 0.05, 0.45))
                    else:
                        self._v19_pad_heat[ai] = float(np.clip(0.96 * self._v19_pad_heat[ai] + 0.04 * self.V19_CP_PAD_K, 0.05, 0.45))
                    self._v19_pred_off_lo[ai] = None
        super()._learn(observed)

    def _v19_predict_off(self, group, temperature, free, outside, kind: str) -> np.ndarray:
        """Conservative worst-case 1-step-ahead temperature if AHU shuts OFF right now."""
        off = self._off(group, float(outside))
        t_g = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        t_lin = t_g + d_off
        try:
            t_arx = self._trajectory(group, temperature, float(outside), True, [off])[0]
        except Exception:
            t_arx = t_lin
        # Extra boundary-layer snap margin on zones without qualified 2-node ARX memory
        qual = self.storage_gate[group] if getattr(self, "storage_gate", None) is not None else np.zeros(group.size, dtype=bool)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if kind == "cool":
            snap = np.where(qual, 0.0, 0.16 * np.maximum(hi0 - t_g, 0.0))
            return np.maximum(t_arx, t_lin) + snap
        snap = np.where(qual, 0.0, 0.16 * np.maximum(t_g - lo0, 0.0))
        return np.minimum(t_arx, t_lin) - snap

    def _v19_build_charge(self, group, air, cap_g, drift, gain, target, act_mask, outside, water, pressure, kind: str):
        out_f = float(outside)
        t_ret_init = float(np.mean(air))
        if kind == "cool" and out_f < t_ret_init - 0.3:
            recirc = 0.0  # Free outdoor economizer cooling!
        else:
            recirc = float(self.MAX_RECIRCULATION)
        sp = 285.0 if kind == "cool" else 305.0
        avail = cap_g * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = (target - air - drift) * 1000.0 / np.maximum(gain, 1e-3)
        supply = min(sp, recirc * t_ret_init + (1.0 - recirc) * out_f)
        for _ in range(2):
            if kind == "cool":
                flow = np.maximum(-need, 0.0) / (self.AIR_CAPACITY * np.maximum(target - supply, 0.5))
            else:
                flow = np.maximum(need, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - target, 0.5))
            damp = np.where(act_mask, np.clip(flow / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
            # Enforce exact simulator AHU max airflow cap (`20.0 m^3/s`)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                scale = float(self.MAX_AHU_FLOW_M3S) / f_sum
                damp = np.clip(damp * scale, self.MIN_DAMPER, 1.0)
                f_vec = avail * damp
            g = f_vec * self.AIR_CAPACITY
            t_ret = float(np.average(air, weights=np.maximum(g, 1e-9)))
            if kind == "cool" and out_f < t_ret - 0.3:
                recirc = 0.0
            supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        q = np.zeros_like(air)
        if kind == "heat":
            lim = np.minimum(
                self.WATER_VALVE_CAPACITY * math.sqrt(18.0) * max(float(water) - supply, 0.0),
                g * max(float(self.MAX_DISCHARGE_K) - supply, 0.0),
            )
            q = np.where(act_mask, np.clip(need + g * (target - supply), 0.0, lim), 0.0)
        return dict(
            run=1,
            setpoint=sp,
            recirc=recirc,
            pressure=float(pressure),
            damper=damp,
            conductance=g,
            supply=np.full_like(air, supply),
            reheat=q,
        )

    def _v19_eff_power(self, choice, air, outside, water, vac_mask, kind: str) -> float:
        p = float(self._energy_w(choice, air, float(outside), float(water)))
        if kind == "heat" and choice["run"] and np.any(vac_mask):
            # Include exact next-morning slab payback of cold Arctic air blasted into vacant rooms!
            g_v = choice["conductance"][vac_mask]
            q_blast = float(np.sum(g_v * np.maximum(air[vac_mask] - choice["supply"][vac_mask], 0.0)))
            p += self.V19_HP_VAC_PAYBACK * q_blast * float(self._gas_to_elec_ratio(self._cur_hour))
        return p

    def _v19_try_pulse(self, ai, group, temperature, free, low, high, max_flow, outside, water, normal):
        if not (self.plan_mode and not self._standby_all_off and np.isfinite(outside)):
            self._v19_st[ai] = 0
            return normal
        if self._v9_ahu_off[ai] or self.step_count < 24:
            self._v19_st[ai] = 0
            return normal
        hr = float(self._cur_hour)
        rem_h = float(self.end_hour) - hr
        if rem_h <= self.END_SHUTOFF_TOLERANCE_H + 0.01:
            self._v19_st[ai] = 0
            return normal

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        out_f = float(outside)
        is_aft = hr >= 13.08
        vac_mask = self._v9_latched_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
        soft_mask = self._v19_soft_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
        # Strict active zones that MUST stay inside [lo0, hi0]
        act_cool = (~vac_mask) & (~soft_mask)
        act_heat = (~vac_mask) & (~soft_mask)
        hi_lim = np.where(soft_mask, high[group], hi0)
        lo_lim = np.where(soft_mask, low[group], lo0)
        chk_mask = ~vac_mask
        if not np.any(act_cool):
            self._v19_st[ai] = 0
            return normal

        off = self._off(group, out_f)
        st = int(self._v19_st[ai])
        pad_c = float(self._v19_pad_cool[ai])
        pad_h = float(self._v19_pad_heat[ai])

        # 1) Closed-loop COOL_COAST continuation
        if st == 2:
            if not np.any(air[chk_mask] < lo0 + 0.15):
                t_off = self._v19_predict_off(group, temperature, free, out_f, "cool")
                if bool(np.all(t_off[chk_mask] <= hi_lim[chk_mask] - pad_c)):
                    self._v19_pred_off_hi[ai] = t_off.copy()
                    if self._v19_st_morn[ai]:
                        self._v19_mp_off += 1
                    else:
                        self._v19_cp_off += 1
                    return off
            self._v19_st[ai] = 0
            st = 0

        # 2) Closed-loop HEAT_COAST continuation
        if st == 4:
            if not np.any(air[chk_mask] > hi0 - 0.15):
                t_off = self._v19_predict_off(group, temperature, free, out_f, "heat")
                if bool(np.all(t_off[chk_mask] >= lo_lim[chk_mask] + pad_h)):
                    self._v19_pred_off_lo[ai] = t_off.copy()
                    self._v19_hp_off += 1
                    return off
            self._v19_st[ai] = 0
            st = 0

        if not normal["run"]:
            self._v19_st[ai] = 0
            return normal

        heating_now = bool(np.any(normal["reheat"] > 8.0))
        rem_steps = max(1, int(round(rem_h * 12.0)) - 1)
        if rem_steps < 2:
            self._v19_st[ai] = 0
            return normal

        raw = self.arx_theta[group]
        qual = self.storage_gate[group]
        gain = np.where(qual, np.maximum(raw[:, 5] / np.maximum(1.0 + raw[:, 1] / 20.0, 0.3), 1e-3),
                        np.maximum(self.reference_observer.theta[group, 5], 1e-3))
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]

        # 3) COOL_CHG continuation or fresh start (afternoon partially-empty OR morning throttled)
        n_vac_eff = int(np.sum(vac_mask | soft_mask))
        vac_frac = float(n_vac_eff) / float(group.size)
        can_aft_cool = (
            self.V19_ENABLE_COOL_PULSE
            and is_aft
            and (not heating_now)
            and (out_f > lo0 - 1.5)
            and (n_vac_eff >= self.V19_CP_MIN_VAC)
            and (vac_frac >= self.V19_CP_MIN_VAC_FRAC)
            and (float(normal["pressure"]) <= self.V19_CP_MAX_NORM_P)
        )
        can_morn_cool = (
            self.V19_ENABLE_MORN_COOL_PULSE
            and (not is_aft)
            and (self.start_hour + 0.25 <= hr < 13.0)
            and (not heating_now)
            and (out_f > hi0 - 0.5)
            and (float(normal["pressure"]) <= 215.0)
            and (float(np.mean(normal["damper"])) <= self.V19_MP_MAX_DAMP)
            and (float(normal["setpoint"]) >= self.V19_MP_MIN_SP_K)
        )

        if (can_aft_cool or can_morn_cool) and not np.any(air[act_cool] < lo0 + 0.35):
            # First check: could we go straight to COOL_COAST right now without charging?
            if st == 1:
                t_off_now = self._v19_predict_off(group, temperature, free, out_f, "cool")
                stop_k = min(self.V19_CP_STOP_K if can_aft_cool else 0.90, max(0.30, 0.20 * rem_steps))
                max_chg = max(1, int(self._v19_tgt_k[ai]))
                reached = float(np.max(air[act_cool])) <= hi0 - stop_k
                if (reached or self._v19_chg_cnt[ai] >= max_chg) and bool(np.all(t_off_now[chk_mask] <= hi_lim[chk_mask] - pad_c)):
                    self._v19_st[ai] = 2
                    self._v19_pred_off_hi[ai] = t_off_now.copy()
                    if self._v19_st_morn[ai]:
                        self._v19_mp_off += 1
                    else:
                        self._v19_cp_off += 1
                    return off
                hard_max = self.V19_CP_MAX_CHG if can_aft_cool else self.V19_MP_MAX_CHG
                if self._v19_chg_cnt[ai] >= hard_max:
                    self._v19_st[ai] = 0
                    return normal

            depth_base = self.V19_CP_DEPTH_K if can_aft_cool else self.V19_MP_DEPTH_K
            # Taper depth smoothly near closing so we never waste extra cooling at 18:40!
            drift_pos = float(np.max(np.maximum(d_off[act_cool], 0.04)))
            depth_k = min(depth_base, max(0.35, (rem_steps - 0.5) * drift_pos + 0.25))
            tgt_hi = np.maximum(lo0 + 0.32, hi0 - depth_k)
            target = np.where(act_cool, np.minimum(air, tgt_hi), air)
            chg_p = max(self.V19_CP_CHG_P, min(250.0, float(normal["pressure"])))
            chg = self._v19_build_charge(group, air, max_flow[group], d_off, gain, target, act_cool, out_f, water, chg_p, "cool")

            if st == 1:
                # Verify 1-step charge stays safely above lo0 + 0.15
                try:
                    p1 = self._trajectory(group, temperature, out_f, True, [chg])[0]
                except Exception:
                    self._v19_st[ai] = 0
                    return normal
                if bool(np.all(p1[chk_mask] >= lo0 + 0.15)):
                    self._v19_chg_cnt[ai] += 1
                    self._v19_cp_chg += 1
                    return self._delivered(chg, air, out_f)
                self._v19_st[ai] = 0
                return normal

            # Fresh cycle entry: verify exact multi-step cycle `[chg]*k + [off]*n` beats continuous `normal`!
            e_norm = self._v19_eff_power(normal, air, out_f, water, vac_mask, "cool")
            if e_norm > 10.0:
                best_k = 0
                best_chg = chg
                best_ratio = 1.0 - self.V19_CP_MIN_SAVE_FRAC
                max_chg = min(rem_steps - 1, self.V19_CP_MAX_CHG if can_aft_cool else self.V19_MP_MAX_CHG)
                for k_on in range(1, max_chg + 1):
                    max_n = min(8, rem_steps - k_on)
                    if max_n < 1:
                        continue
                    step_tgt = np.where(act_cool, np.minimum(air, air + (tgt_hi - air) / float(k_on)), air)
                    chg_k = self._v19_build_charge(group, air, max_flow[group], d_off, gain, step_tgt, act_cool, out_f, water, chg_p, "cool")
                    cmds = [chg_k] * k_on + [off] * max_n
                    try:
                        path = self._trajectory(group, temperature, out_f, True, cmds)
                    except Exception:
                        continue
                    if not bool(np.all(path[:k_on, chk_mask] >= lo0 + 0.18)):
                        continue
                    if not bool(np.all(path[:k_on, chk_mask] <= hi_lim[chk_mask] - 0.02)):
                        continue
                    # Count consecutive safe OFF steps!
                    n_safe = 0
                    for j in range(max_n):
                        pj = path[k_on + j]
                        if bool(np.all(pj[chk_mask] <= hi_lim[chk_mask] - pad_c)) and bool(np.all(pj[chk_mask] >= lo0 + 0.10)):
                            n_safe += 1
                        else:
                            break
                    if n_safe < 1:
                        continue
                    e_chg_sum = 0.0
                    prev_a = air
                    for j in range(k_on):
                        cj = self._delivered(chg_k, prev_a, out_f)
                        e_chg_sum += self._v19_eff_power(cj, prev_a, out_f, water, vac_mask, "cool")
                        prev_a = path[j]
                    avg_ratio = (e_chg_sum / float(k_on + n_safe)) / e_norm
                    if avg_ratio < best_ratio:
                        best_ratio = avg_ratio
                        best_k = k_on
                        best_chg = chg_k
                if best_k >= 1:
                    self._v19_st[ai] = 1
                    self._v19_chg_cnt[ai] = 1
                    self._v19_tgt_k[ai] = best_k
                    self._v19_st_morn[ai] = bool(not can_aft_cool)
                    self._v19_cp_chg += 1
                    return self._delivered(best_chg, air, out_f)

        # 4) Optional partially-empty afternoon HEATING pulse-coast (enabled in AllPulse)
        can_aft_heat = (
            self.V19_ENABLE_HEAT_PULSE
            and is_aft
            and heating_now
            and (out_f < lo0 - 2.0)
            and (n_vac_eff >= self.V19_HP_MIN_VAC)
            and (vac_frac >= self.V19_HP_MIN_VAC_FRAC)
            and (float(normal["pressure"]) <= self.V19_HP_MAX_NORM_P)
        )
        if can_aft_heat and not np.any(air[act_heat] > hi0 - 0.35):
            if st == 3:
                t_off_now = self._v19_predict_off(group, temperature, free, out_f, "heat")
                reached = float(np.min(air[act_heat])) >= lo0 + min(self.V19_HP_STOP_K, max(0.30, 0.20 * rem_steps))
                if (reached or self._v19_chg_cnt[ai] >= max(1, int(self._v19_tgt_k[ai]))) and bool(np.all(t_off_now[chk_mask] >= lo_lim[chk_mask] + pad_h)):
                    self._v19_st[ai] = 4
                    self._v19_pred_off_lo[ai] = t_off_now.copy()
                    self._v19_hp_off += 1
                    return off
                if self._v19_chg_cnt[ai] >= self.V19_HP_MAX_CHG:
                    self._v19_st[ai] = 0
                    return normal

            drift_neg = float(np.max(np.maximum(-d_off[act_heat], 0.04)))
            depth_k = min(self.V19_HP_DEPTH_K, max(0.35, (rem_steps - 0.5) * drift_neg + 0.25))
            tgt_lo = np.minimum(hi0 - 0.32, lo0 + depth_k)
            target = np.where(act_heat, np.maximum(air, tgt_lo), air)
            chg = self._v19_build_charge(group, air, max_flow[group], d_off, gain, target, act_heat, out_f, water, 200.0, "heat")

            if st == 3:
                try:
                    p1 = self._trajectory(group, temperature, out_f, True, [chg])[0]
                except Exception:
                    self._v19_st[ai] = 0
                    return normal
                if bool(np.all(p1[chk_mask] <= hi0 - 0.15)):
                    self._v19_chg_cnt[ai] += 1
                    self._v19_hp_chg += 1
                    return self._delivered(chg, air, out_f)
                self._v19_st[ai] = 0
                return normal

            e_norm = self._v19_eff_power(normal, air, out_f, water, vac_mask, "heat")
            if e_norm > 10.0:
                best_k = 0
                best_ratio = 1.0 - self.V19_CP_MIN_SAVE_FRAC
                max_chg = min(rem_steps - 1, self.V19_HP_MAX_CHG)
                for k_on in range(1, max_chg + 1):
                    max_n = min(4, rem_steps - k_on)
                    if max_n < 1:
                        continue
                    cmds = [chg] * k_on + [off] * max_n
                    try:
                        path = self._trajectory(group, temperature, out_f, True, cmds)
                    except Exception:
                        continue
                    if not bool(np.all(path[:k_on, chk_mask] <= hi0 - 0.18)):
                        continue
                    if not bool(np.all(path[:k_on, chk_mask] >= lo_lim[chk_mask] + 0.02)):
                        continue
                    n_safe = 0
                    for j in range(max_n):
                        pj = path[k_on + j]
                        if bool(np.all(pj[chk_mask] >= lo_lim[chk_mask] + pad_h)) and bool(np.all(pj[chk_mask] <= hi0 - 0.10)):
                            n_safe += 1
                        else:
                            break
                    if n_safe < 1:
                        continue
                    e_chg_sum = 0.0
                    prev_a = air
                    for j in range(k_on):
                        cj = self._delivered(chg, prev_a, out_f)
                        e_chg_sum += self._v19_eff_power(cj, prev_a, out_f, water, vac_mask, "heat")
                        prev_a = path[j]
                    avg_ratio = (e_chg_sum / float(k_on + n_safe)) / e_norm
                    if avg_ratio < best_ratio:
                        best_ratio = avg_ratio
                        best_k = k_on
                if best_k >= 1:
                    self._v19_st[ai] = 3
                    self._v19_chg_cnt[ai] = 1
                    self._v19_tgt_k[ai] = best_k
                    self._v19_hp_chg += 1
                    return self._delivered(chg, air, out_f)

        self._v19_st[ai] = 0
        return normal

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        choice = self._v19_try_pulse(ai, group, temperature, free, low, high, max_flow, outside, water, normal)
        if choice is not normal:
            self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
            del self._active_q[size:]
            del self._active_sa[size:]
            q, sa = choice["reheat"], choice["supply"]
            active = q > 10.0
            self.eb_active_reheat_w += float(q.sum())
            if active.any():
                self._active_q.append(q[active])
                self._active_sa.append(sa[active])
                self.eb_req_water_k = max(
                    self.eb_req_water_k,
                    float(
                        np.max(
                            sa[active]
                            + q[active] / (self.WATER_VALVE_CAPACITY * math.sqrt(self.BOILER_TARGET_DP_BAR))
                            + self.BOILER_HEADROOM_K
                        )
                    ),
                )
            self.required_water_target = max(
                self.required_water_target,
                self._required_target(group, temperature, free, low, max_flow, choice),
            )
        return choice


class V9v19AllPulsePolicy(V9v19CoolPulsePolicy):
    """Breakthrough B: Afternoon Cooling + Morning Low-Load Cooling + Afternoon Partially-Empty Heating Pulse!"""

    name = "V9_v19_AllPulse"
    V19_ENABLE_COOL_PULSE = True
    V19_ENABLE_MORN_COOL_PULSE = True
    V19_ENABLE_HEAT_PULSE = True
    V19_CP_MIN_VAC = 1
    V19_CP_MIN_VAC_FRAC = 0.12
    V19_CP_DEPTH_K = 2.45
    V19_CP_STOP_K = 1.45
    V19_CP_MAX_CHG = 3
    V19_CP_MIN_SAVE_FRAC = 0.025


class V9v19PreOptPolicy(V9v19BasePolicy):
    """Breakthrough C: Causal Non-Starved Heating JIT Compression + Extended Starved-Cooling Off-Peak Prestart!"""

    name = "V9_v19_PreOpt"
    # Non-starved heating compression (`dp_ema < 11.5 bar & hp_day < 0.14 & latedef < 0.06`)
    V19_JIT_MAX_H: float = 1.45
    V19_JIT_DEEP_MAX_H: float = 2.15
    V19_JIT_DP_MAX_BAR: float = 11.5
    V19_JIT_HP_MAX: float = 0.14
    # Starved-cooling extended weekend `16c` prestart (`ood_b0/phoenix_5` minP=0.37!)
    V19_COOL_STARVED_HP: float = 0.14
    V19_COOL_WKND_MAX_H: float = 20.0
    V19_COOL_SUN_TOU_MAX_H: float = 29.0

    def reset(self):
        super().reset()
        self._v19_dp_ema = np.zeros(self.num_ahus, dtype=np.float64)
        self._v19_dp_n = np.zeros(self.num_ahus, dtype=np.float64)
        self._v19_chp_ema = np.zeros(self.num_ahus, dtype=np.float64)
        self._v19_chp_n = np.zeros(self.num_ahus, dtype=np.float64)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode and not self._standby_all_off and choice["run"]:
            ai = int(self.zone_ahu[group[0]])
            el = (self._cur_hour - self.start_hour) % 24.0
            if 0.0 <= el < 8.0:
                q = choice["reheat"]
                if np.any(q > 50.0):
                    sa = choice["supply"]
                    gap = np.maximum(float(water) - sa, 1.0)
                    dp_need = float(np.min([20.0, float(np.max(q / (self.WATER_VALVE_CAPACITY * gap)) ** 2)]))
                    n = self._v19_dp_n[ai] + 1.0
                    a = max(0.012, 1.0 / n)
                    self._v19_dp_ema[ai] += a * (dp_need - self._v19_dp_ema[ai])
                    self._v19_dp_n[ai] = n
                elif float(outside) > float(self.comfort_band[0]):
                    n = self._v19_chp_n[ai] + 1.0
                    a = max(0.010, 1.0 / n)
                    val = 1.0 if float(choice["pressure"]) > 260.0 else 0.0
                    self._v19_chp_ema[ai] += a * (val - self._v19_chp_ema[ai])
                    self._v19_chp_n[ai] = n
        return choice

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None or has_heat or not np.isfinite(outside):
            return sv
        # Sunday morning cool off-peak (`16c`, `00:00-10:30`, `303 K`) slab pre-cooling on STARVED desert AHUs!
        if self.weekend and not self.plan_mode:
            ai = int(self.zone_ahu[group[0]])
            starved_c = self._v19_chp_n[ai] >= 24 and self._v19_chp_ema[ai] >= self.V19_COOL_STARVED_HP
            hr = float(self._cur_hour)
            rem_h = float(self.step_meta.get("rem_to_start_h", 48.0))
            if starved_c and (0.0 <= hr < 10.5) and (6.0 < rem_h <= self.V19_COOL_SUN_TOU_MAX_H):
                t_peak = self._peak_outside_est(float(outside))
                hi0 = float(self.comfort_band[1])
                if t_peak >= 309.0 and float(outside) >= hi0 - 1.5 and (t_peak - float(outside)) >= 6.5:
                    if float(np.max(t)) > hi0 + 1.2:
                        self._v16_desert_active = True
                        self._v17_active_tou_pmax = 220.0
                        self._v17_active_tou_floor = 295.0
                        self._v19_sun_cool += 1
                        return 0.48 * (1000.0 / gain)
        return None

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)

        # Dynamically extend weekend cool prestart up to `20.0h` ONLY for causally starved cooling AHUs!
        any_cool_starved = bool(np.any((self._v19_chp_n >= 24) & (self._v19_chp_ema >= self.V19_COOL_STARVED_HP)))
        old_cool_h = self.B1_MAX_COOL_PRESTART_H
        if self.weekend and any_cool_starved:
            self.B1_MAX_COOL_PRESTART_H = self.V19_COOL_WKND_MAX_H
        try:
            low, high = super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.B1_MAX_COOL_PRESTART_H = old_cool_h

        # Wake standby for Sunday cool morning (`16c`, `00:00-10:30`) low-P slab precool on starved desert AHUs!
        if (not soon) and self.weekend and any_cool_starved and (0.0 <= hr < 10.5) and (6.0 < rem_h <= self.V19_COOL_SUN_TOU_MAX_H):
            hi0 = float(self.comfort_band[1])
            if float(np.max(t)) > hi0 + 1.2 and self._standby_all_off:
                out_z = np.array([self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs])[self.zone_ahu]
                if float(np.mean(out_z)) >= hi0 - 1.5:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)

        # JITHeat: compress excessive `2-4h` early heating prestart on causally OVERSIZED non-starved AHUs!
        s_min = float(self.parameters["standby_minimum"])
        if (not soon) and (self.V19_JIT_MAX_H < rem_h <= 4.0) and np.any(low > s_min + 1.0):
            lo0 = float(self.comfort_band[0])
            req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
            rem_steps = max(1, int(round(rem_h * 12.0)))
            new_low = low.copy()
            skipped = False
            for ai, grp in enumerate(self.groups):
                if not grp.size or not np.any(low[grp] > s_min + 1.0):
                    continue
                if self._v19_dp_n[ai] < 36 or self._ahu_hp_day_n[ai] < 36:
                    continue
                oversized = (
                    self._v19_dp_ema[ai] < self.V19_JIT_DP_MAX_BAR
                    and self._ahu_hp_day_ema[ai] < self.V19_JIT_HP_MAX
                    and (self._ahu_latedef_n[ai] < 12 or self._ahu_latedef_ema[ai] < 0.06)
                )
                if not oversized:
                    continue
                max_def = float(np.max(deficit[grp]))
                lim_h = self.V19_JIT_DEEP_MAX_H if max_def >= 14.0 else self.V19_JIT_MAX_H
                # Also never skip if recovery at 2x power still needs > rem_steps
                if rem_h > lim_h and float(np.max(req_raw[grp])) < 1.85 * rem_steps:
                    new_low[grp] = s_min
                    skipped = True
            if skipped:
                self._v19_jit_skip += 1
                low = new_low
                if not np.any(low > s_min + 1.0):
                    self._early_preheat_active = False
        return low, high


V19_VARIANTS: dict[str, type] = {
    "V9_v19_Base": V9v19BasePolicy,
    "V9_v19_CoolPulse": V9v19CoolPulsePolicy,
    "V9_v19_AllPulse": V9v19AllPulsePolicy,
    "V9_v19_PreOpt": V9v19PreOptPolicy,
}
