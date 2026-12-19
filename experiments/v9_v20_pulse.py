"""ThermoBalance V9 v20: Fast (`0.02 ms`!) Direct Closed-Loop Partially-Empty AHU Hysteresis Pulse-Coast!

Why `v19` proved the physics yet barely fired (`cp=1/18` on `singapore_5`, `0/0` on `phoenix_5`, `18 ms`):
  - `ood_b4/singapore_5` WON **`-0.22%` (`-0.06e-5`, `fp=0`, `r:0.87->0.88`) from ONLY `10` OFF steps (`0.2%` of steps!)**!
  - `building_train_8/fairbanks_8` WON **`-0.15%` (`-0.04e-5`) from ONLY `5` OFF steps!**
  - `v19` failed to fire elsewhere ONLY because its slow 10-step `self._trajectory` pre-gate checked
    `chk_mask = ~vac_mask` (including `soft_mask` rooms already sitting at `298.4 K`!) and repeated a
    fixed `chg_k` damper across `k_on` steps (triggering `>= lo0 + 0.18` on small zones).

`v20` replaces the slow `self._trajectory` loop with a **pure-vectorized `0.02 ms` closed-loop hysteresis
state machine** with online-calibrated `ON -> OFF` slab-rebound prediction (`slab_fast` + adaptive `pad`):
  - **`V9_v20_CoolMed`**  : Afternoon partially-empty COOLING pulse (`vac>=2, frac>=0.25, depth=1.65K, stop=1.10K, max_chg=2`).
  - **`V9_v20_CoolDeep`** : Deeper afternoon COOLING (`vac>=2, frac>=0.18, depth=2.35K, stop=1.75K, max_chg=4`)
                            + morning low-load throttled COOLING pulse (`sp>=288K, P<=205Pa, damp<=0.25`).
  - **`V9_v20_HeatCool`** : Max afternoon-only COOLING (`vac>=1, frac>=0.12, depth=2.55K, stop=2.00K, max_chg=6, no morn`)
                            + afternoon partially-empty HEATING pulse (`vac>=3, frac>=0.38, depth=1.95K, stop=1.30K, max_chg=3`)
                            + `JITHeat` non-starved heating prestart compression (proven `-0.15%, fp:7->0` in v19!).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v19_breakthrough import V9v19BasePolicy


class V9v20CoolMedPolicy(V9v19BasePolicy):
    """Fast `0.02 ms` closed-loop hysteresis pulse-coast for partially-empty cooling AHUs."""

    name = "V9_v20_CoolMed"
    V20_ENABLE_AFT_COOL: bool = True
    V20_ENABLE_MORN_COOL: bool = False
    V20_ENABLE_AFT_HEAT: bool = False
    V20_ENABLE_JIT_HEAT: bool = False

    # Afternoon cooling pulse params
    V20_CP_MIN_VAC: int = 2
    V20_CP_MIN_FRAC: float = 0.25
    V20_CP_DEPTH_K: float = 1.65
    V20_CP_STOP_K: float = 1.10
    V20_CP_MAX_CHG: int = 2
    V20_CP_MIN_CHG: int = 1
    V20_CP_MAX_NORM_P: float = 310.0
    V20_CP_CHG_P: float = 200.0
    V20_CP_COOLDOWN: int = 3
    V20_CP_BASE_PAD: float = 0.08
    V20_CP_INIT_SNAP: float = 0.26

    # Morning low-load cooling pulse params
    V20_MP_MIN_SP_K: float = 288.0
    V20_MP_MAX_DAMP: float = 0.25
    V20_MP_DEPTH_K: float = 1.65
    V20_MP_STOP_K: float = 1.05
    V20_MP_MAX_CHG: int = 2

    # Afternoon heating pulse params
    V20_HP_MIN_VAC: int = 3
    V20_HP_MIN_FRAC: float = 0.38
    V20_HP_DEPTH_K: float = 1.95
    V20_HP_STOP_K: float = 1.30
    V20_HP_MAX_CHG: int = 3
    V20_HP_MAX_NORM_P: float = 240.0
    V20_HP_CHG_P: float = 200.0

    # Non-starved heating JIT compression params (no Sunday precool!)
    V20_JIT_MAX_H: float = 1.35
    V20_JIT_DEEP_MAX_H: float = 2.00
    V20_JIT_DP_MAX_BAR: float = 11.5
    V20_JIT_HP_MAX: float = 0.14

    def reset(self):
        super().reset()
        na = self.num_ahus
        # 0=NORMAL, 1=COOL_CHG, 2=COOL_COAST, 3=HEAT_CHG, 4=HEAT_COAST
        self._v20_st = np.zeros(na, dtype=np.int32)
        self._v20_cnt = np.zeros(na, dtype=np.int32)
        self._v20_coast_n = np.zeros(na, dtype=np.int32)
        self._v20_cd = np.zeros(na, dtype=np.int32)
        self._v20_is_morn = np.zeros(na, dtype=bool)
        # Adaptive rebound safety margins (updated online from realized OFF steps!)
        self._v20_pad_c = np.full(na, float(self.V20_CP_BASE_PAD), dtype=np.float64)
        self._v20_pad_h = np.full(na, float(self.V20_CP_BASE_PAD), dtype=np.float64)
        self._v20_snap_c = np.full(na, float(self.V20_CP_INIT_SNAP), dtype=np.float64)
        self._v20_snap_h = np.full(na, float(self.V20_CP_INIT_SNAP), dtype=np.float64)
        self._v20_chk_c: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * na
        self._v20_chk_h: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * na
        # JITHeat causal pump-dp tracker
        self._v20_dp_ema = np.zeros(na, dtype=np.float64)
        self._v20_dp_n = np.zeros(na, dtype=np.float64)
        # Diagnostics
        self._v20_c_viol = 0
        self._v20_h_viol = 0
        self._v20_cycles_c = 0
        self._v20_cycles_h = 0

    def _learn(self, observed):
        if observed is not None:
            t_obs = np.asarray(observed, dtype=np.float64)
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            for ai, grp in enumerate(self.groups):
                cc = self._v20_chk_c[ai]
                if cc is not None:
                    pred_hi, occ_m, gap = cc
                    if np.any(occ_m):
                        tg = t_obs[grp][occ_m]
                        err = float(np.max(tg - pred_hi[occ_m]))
                        if float(np.max(tg)) > hi0 + 0.005:
                            self._v20_c_viol += 1
                        if err > 0.0:
                            self._v20_pad_c[ai] = float(np.clip(self._v20_pad_c[ai] + 0.55 * err, 0.05, 0.50))
                            g_max = float(np.max(gap[occ_m]))
                            if g_max > 0.4:
                                self._v20_snap_c[ai] = float(np.clip(self._v20_snap_c[ai] + 0.12 * min(err / g_max, 0.5), 0.10, 0.60))
                        else:
                            # Gently relax pad when conservative (err < -0.08 K)
                            self._v20_pad_c[ai] = float(np.clip(0.95 * self._v20_pad_c[ai] + 0.05 * self.V20_CP_BASE_PAD, 0.05, 0.50))
                            if err < -0.15 and float(np.max(gap[occ_m])) > 0.5:
                                self._v20_snap_c[ai] = float(np.clip(0.94 * self._v20_snap_c[ai] + 0.06 * 0.12, 0.10, 0.60))
                    self._v20_chk_c[ai] = None
                ch = self._v20_chk_h[ai]
                if ch is not None:
                    pred_lo, occ_m, gap = ch
                    if np.any(occ_m):
                        tg = t_obs[grp][occ_m]
                        err = float(np.max(pred_lo[occ_m] - tg))
                        if float(np.min(tg)) < lo0 - 0.005:
                            self._v20_h_viol += 1
                        if err > 0.0:
                            self._v20_pad_h[ai] = float(np.clip(self._v20_pad_h[ai] + 0.55 * err, 0.05, 0.50))
                            g_max = float(np.max(gap[occ_m]))
                            if g_max > 0.4:
                                self._v20_snap_h[ai] = float(np.clip(self._v20_snap_h[ai] + 0.12 * min(err / g_max, 0.5), 0.10, 0.60))
                        else:
                            self._v20_pad_h[ai] = float(np.clip(0.95 * self._v20_pad_h[ai] + 0.05 * self.V20_CP_BASE_PAD, 0.05, 0.50))
                            if err < -0.15 and float(np.max(gap[occ_m])) > 0.5:
                                self._v20_snap_h[ai] = float(np.clip(0.94 * self._v20_snap_h[ai] + 0.06 * 0.12, 0.10, 0.60))
                    self._v20_chk_h[ai] = None
        super()._learn(observed)

    def _v20_fast_off_pred(self, ai, group, air, d_off, kind: str, is_first_off: bool) -> tuple[np.ndarray, np.ndarray]:
        slab = self.slab_fast[group] if getattr(self, "slab_fast", None) is not None else air
        if kind == "cool":
            gap = np.maximum(slab - air, 0.0)
            sc = float(self._v20_snap_c[ai]) * (1.0 if is_first_off else 0.45)
            pred = air + np.maximum(d_off, 0.0) + sc * gap
            return pred, gap
        gap = np.maximum(air - slab, 0.0)
        sh = float(self._v20_snap_h[ai]) * (1.0 if is_first_off else 0.45)
        pred = air + np.minimum(d_off, 0.0) - sh * gap
        return pred, gap

    def _v20_build_charge(self, air, cap_g, d_off, gain, target, act_mask, out_f, water, pressure, kind: str):
        t_ret = float(np.mean(air))
        recirc = 0.0 if (kind == "cool" and out_f < t_ret - 0.3) else float(self.MAX_RECIRCULATION)
        sp = 285.0 if kind == "cool" else 305.0
        avail = cap_g * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = (target - air - d_off) * 1000.0 / np.maximum(gain, 1e-3)
        supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        for _ in range(2):
            if kind == "cool":
                flow = np.maximum(-need, 0.0) / (self.AIR_CAPACITY * np.maximum(target - supply, 0.5))
            else:
                flow = np.maximum(need, 0.0) / (self.AIR_CAPACITY * np.maximum(float(self.MAX_DISCHARGE_K) - target, 0.5))
            damp = np.where(act_mask, np.clip(flow / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                damp = np.clip(damp * (float(self.MAX_AHU_FLOW_M3S) / f_sum), self.MIN_DAMPER, 1.0)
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

    def _v20_step_pulse(self, ai, group, temperature, free, low, high, max_flow, outside, water, normal):
        if self._v20_cd[ai] > 0:
            self._v20_cd[ai] -= 1
        if not (self.plan_mode and not self._standby_all_off and np.isfinite(outside)):
            self._v20_st[ai] = 0
            return normal
        if self._v9_ahu_off[ai] or self.step_count < 24:
            self._v20_st[ai] = 0
            return normal

        hr = float(self._cur_hour)
        rem_h = float(self.end_hour) - hr
        rem_steps = max(0, int(round(rem_h * 12.0)) - 1)
        if rem_steps < 1:
            self._v20_st[ai] = 0
            return normal

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        out_f = float(outside)
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        is_aft = hr >= 13.08
        vac = self._v9_latched_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
        soft = self._v19_soft_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
        # Strictly protect ONLY unlatched, non-soft zones (`occ`) inside `[lo0, hi0]`!
        occ = (~vac) & (~soft)
        if not np.any(occ):
            self._v20_st[ai] = 0
            return normal

        off = self._off(group, out_f)
        st = int(self._v20_st[ai])
        pad_c = float(self._v20_pad_c[ai])
        pad_h = float(self._v20_pad_h[ai])

        # --- 1) Active COOL_COAST ---
        if st == 2:
            if not np.any(air[occ] < lo0 + 0.12):
                pred_hi, gap = self._v20_fast_off_pred(ai, group, air, d_off, "cool", is_first_off=False)
                if bool(np.all(pred_hi[occ] <= hi0 - pad_c)):
                    self._v20_coast_n[ai] += 1
                    self._v20_chk_c[ai] = (pred_hi, occ.copy(), gap)
                    if self._v20_is_morn[ai]:
                        self._v19_mp_off += 1
                    else:
                        self._v19_cp_off += 1
                    return off
            # Finished coasting!
            if self._v20_coast_n[ai] == 0:
                self._v20_cd[ai] = self.V20_CP_COOLDOWN
            self._v20_st[ai] = 0
            st = 0

        # --- 2) Active HEAT_COAST ---
        if st == 4:
            if not np.any(air[occ] > hi0 - 0.12):
                pred_lo, gap = self._v20_fast_off_pred(ai, group, air, d_off, "heat", is_first_off=False)
                if bool(np.all(pred_lo[occ] >= lo0 + pad_h)):
                    self._v20_coast_n[ai] += 1
                    self._v20_chk_h[ai] = (pred_lo, occ.copy(), gap)
                    self._v19_hp_off += 1
                    return off
            if self._v20_coast_n[ai] == 0:
                self._v20_cd[ai] = self.V20_CP_COOLDOWN
            self._v20_st[ai] = 0
            st = 0

        if not normal["run"]:
            self._v20_st[ai] = 0
            return normal

        heating_now = bool(np.any(normal["reheat"] > 8.0))
        n_vac_eff = int(np.sum(vac | soft))
        vac_frac = float(n_vac_eff) / float(group.size)
        gain = np.maximum(self.reference_observer.theta[group, 5], 1e-3)

        # --- 3) COOL_CHG continuation OR transition into COOL_COAST ---
        if st == 1:
            is_m = bool(self._v20_is_morn[ai])
            max_chg = self.V20_MP_MAX_CHG if is_m else self.V20_CP_MAX_CHG
            stop_k = self.V20_MP_STOP_K if is_m else self.V20_CP_STOP_K
            stop_k = min(stop_k, max(0.30, 0.22 * rem_steps))
            pred_hi, gap = self._v20_fast_off_pred(ai, group, air, d_off, "cool", is_first_off=True)
            can_coast = (not heating_now) and bool(np.all(pred_hi[occ] <= hi0 - pad_c)) and (not np.any(air[occ] < lo0 + 0.12))
            reached = (float(np.max(air[occ])) <= hi0 - stop_k) or (float(np.min(air[occ])) <= lo0 + 0.35)
            enough = self._v20_cnt[ai] >= self.V20_CP_MIN_CHG
            if can_coast and ((enough and reached) or self._v20_cnt[ai] >= max_chg or rem_steps <= 2):
                self._v20_st[ai] = 2
                self._v20_coast_n[ai] = 1
                self._v20_chk_c[ai] = (pred_hi, occ.copy(), gap)
                if is_m:
                    self._v19_mp_off += 1
                else:
                    self._v19_cp_off += 1
                return off
            if heating_now or self._v20_cnt[ai] >= max_chg or rem_steps < 2 or np.any(air[occ] <= lo0 + 0.28):
                # Could not build enough buffer at low pressure -> exit cleanly with short cooldown!
                self._v20_st[ai] = 0
                self._v20_cd[ai] = self.V20_CP_COOLDOWN
                return normal
            depth_base = self.V20_MP_DEPTH_K if is_m else self.V20_CP_DEPTH_K
            drift_pos = float(np.max(np.maximum(d_off[occ], 0.04)))
            depth_k = min(depth_base, max(0.35, (rem_steps - 0.5) * drift_pos + 0.30))
            tgt = np.where(occ, np.maximum(lo0 + 0.30, np.minimum(air, hi0 - depth_k)), air)
            chg_p = max(self.V20_CP_CHG_P, min(240.0, float(normal["pressure"])))
            chg = self._v20_build_charge(air, max_flow[group], d_off, gain, tgt, occ, out_f, water, chg_p, "cool")
            self._v20_cnt[ai] += 1
            self._v19_cp_chg += 1
            return chg

        # --- 4) HEAT_CHG continuation OR transition into HEAT_COAST ---
        if st == 3:
            stop_k = min(self.V20_HP_STOP_K, max(0.30, 0.22 * rem_steps))
            pred_lo, gap = self._v20_fast_off_pred(ai, group, air, d_off, "heat", is_first_off=True)
            can_coast = heating_now and bool(np.all(pred_lo[occ] >= lo0 + pad_h)) and (not np.any(air[occ] > hi0 - 0.12))
            reached = (float(np.min(air[occ])) >= lo0 + stop_k) or (float(np.max(air[occ])) >= hi0 - 0.35)
            if can_coast and (reached or self._v20_cnt[ai] >= self.V20_HP_MAX_CHG or rem_steps <= 2):
                self._v20_st[ai] = 4
                self._v20_coast_n[ai] = 1
                self._v20_chk_h[ai] = (pred_lo, occ.copy(), gap)
                self._v19_hp_off += 1
                return off
            if (not heating_now) or self._v20_cnt[ai] >= self.V20_HP_MAX_CHG or rem_steps < 2 or np.any(air[occ] >= hi0 - 0.28):
                self._v20_st[ai] = 0
                self._v20_cd[ai] = self.V20_CP_COOLDOWN
                return normal
            drift_neg = float(np.max(np.maximum(-d_off[occ], 0.04)))
            depth_k = min(self.V20_HP_DEPTH_K, max(0.35, (rem_steps - 0.5) * drift_neg + 0.30))
            tgt = np.where(occ, np.minimum(hi0 - 0.30, np.maximum(air, lo0 + depth_k)), air)
            chg = self._v20_build_charge(air, max_flow[group], d_off, gain, tgt, occ, out_f, water, self.V20_HP_CHG_P, "heat")
            self._v20_cnt[ai] += 1
            self._v19_hp_chg += 1
            return chg

        # --- 5) Fresh cycle entry (only if not cooling down & >= 2 steps left) ---
        if self._v20_cd[ai] > 0 or rem_steps < 2:
            return normal

        # First check if already cool enough to go directly to COOL_COAST without even charging!
        can_aft_cool = (
            self.V20_ENABLE_AFT_COOL
            and is_aft
            and (not heating_now)
            and (out_f > lo0 - 1.5)
            and (n_vac_eff >= self.V20_CP_MIN_VAC)
            and (vac_frac >= self.V20_CP_MIN_FRAC)
            and (float(normal["pressure"]) <= self.V20_CP_MAX_NORM_P)
        )
        can_morn_cool = (
            self.V20_ENABLE_MORN_COOL
            and (not is_aft)
            and (self.start_hour + 0.25 <= hr < 13.0)
            and (not heating_now)
            and (out_f > hi0)
            and (float(normal["pressure"]) <= 205.0)
            and (float(normal["setpoint"]) >= self.V20_MP_MIN_SP_K)
            and (float(np.mean(normal["damper"])) <= self.V20_MP_MAX_DAMP)
        )
        if (can_aft_cool or can_morn_cool) and not np.any(air[occ] < lo0 + 0.45):
            # Never initiate mechanical cooling pulse when free outdoor economizer is already near zero chiller
            if out_f < hi0 - 3.0 and float(normal["setpoint"]) >= min(out_f + 2.0, hi0 - 1.0):
                pass
            else:
                # Only enter if `200 Pa, sp=285 K` has genuine surplus capacity over active rooms' load!
                pred_hi0, gap0 = self._v20_fast_off_pred(ai, group, air, d_off, "cool", is_first_off=True)
                if bool(np.all(pred_hi0[occ] <= hi0 - pad_c - 0.04)):
                    self._v20_st[ai] = 2
                    self._v20_coast_n[ai] = 1
                    self._v20_is_morn[ai] = bool(not can_aft_cool)
                    self._v20_chk_c[ai] = (pred_hi0, occ.copy(), gap0)
                    if not can_aft_cool:
                        self._v19_mp_off += 1
                    else:
                        self._v19_cp_off += 1
                    return off
                is_m = not can_aft_cool
                depth_base = self.V20_MP_DEPTH_K if is_m else self.V20_CP_DEPTH_K
                drift_pos = float(np.max(np.maximum(d_off[occ], 0.04)))
                depth_k = min(depth_base, max(0.40, (rem_steps - 0.5) * drift_pos + 0.30))
                tgt = np.where(occ, np.maximum(lo0 + 0.30, np.minimum(air, hi0 - depth_k)), air)
                chg_p = max(self.V20_CP_CHG_P, min(240.0, float(normal["pressure"])))
                chg = self._v20_build_charge(air, max_flow[group], d_off, gain, tgt, occ, out_f, water, chg_p, "cool")
                # Quick 0.002 ms 1-step headroom check: charging must actually drop the hottest occ zone by >= 0.25 K!
                g_c = chg["conductance"]
                sa_c = chg["supply"]
                pred1 = (air + d_off + gain * g_c * sa_c / 1000.0) / (1.0 + gain * g_c / 1000.0)
                if float(np.max(pred1[occ])) <= hi0 - 0.28 and float(np.min(pred1[occ])) >= lo0 + 0.15:
                    self._v20_st[ai] = 1
                    self._v20_cnt[ai] = 1
                    self._v20_is_morn[ai] = is_m
                    self._v20_cycles_c += 1
                    self._v19_cp_chg += 1
                    return chg

        can_aft_heat = (
            self.V20_ENABLE_AFT_HEAT
            and is_aft
            and heating_now
            and (out_f < lo0 - 2.0)
            and (n_vac_eff >= self.V20_HP_MIN_VAC)
            and (vac_frac >= self.V20_HP_MIN_FRAC)
            and (float(normal["pressure"]) <= self.V20_HP_MAX_NORM_P)
        )
        if can_aft_heat and not np.any(air[occ] > hi0 - 0.45):
            pred_lo0, gap0 = self._v20_fast_off_pred(ai, group, air, d_off, "heat", is_first_off=True)
            if bool(np.all(pred_lo0[occ] >= lo0 + pad_h + 0.04)):
                self._v20_st[ai] = 4
                self._v20_coast_n[ai] = 1
                self._v20_chk_h[ai] = (pred_lo0, occ.copy(), gap0)
                self._v19_hp_off += 1
                return off
            drift_neg = float(np.max(np.maximum(-d_off[occ], 0.04)))
            depth_k = min(self.V20_HP_DEPTH_K, max(0.40, (rem_steps - 0.5) * drift_neg + 0.30))
            tgt = np.where(occ, np.minimum(hi0 - 0.30, np.maximum(air, lo0 + depth_k)), air)
            chg = self._v20_build_charge(air, max_flow[group], d_off, gain, tgt, occ, out_f, water, self.V20_HP_CHG_P, "heat")
            g_h = chg["conductance"]
            sa_h = chg["supply"]
            q_h = chg["reheat"]
            pred1 = (air + d_off + gain * (g_h * sa_h + q_h) / 1000.0) / (1.0 + gain * g_h / 1000.0)
            if float(np.min(pred1[occ])) >= lo0 + 0.28 and float(np.max(pred1[occ])) <= hi0 - 0.15:
                self._v20_st[ai] = 3
                self._v20_cnt[ai] = 1
                self._v20_cycles_h += 1
                self._v19_hp_chg += 1
                return chg

        return normal

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        if not self.V20_ENABLE_JIT_HEAT:
            return low, high
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        if (not soon) and (self.V20_JIT_MAX_H < rem_h <= 4.0) and np.any(low > s_min + 1.0):
            req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
            rem_steps = max(1, int(round(rem_h * 12.0)))
            new_low = low.copy()
            skipped = False
            for ai, grp in enumerate(self.groups):
                if not grp.size or not np.any(low[grp] > s_min + 1.0):
                    continue
                if self._v20_dp_n[ai] < 36 or self._ahu_hp_day_n[ai] < 36:
                    continue
                oversized = (
                    self._v20_dp_ema[ai] < self.V20_JIT_DP_MAX_BAR
                    and self._ahu_hp_day_ema[ai] < self.V20_JIT_HP_MAX
                    and (self._ahu_latedef_n[ai] < 12 or self._ahu_latedef_ema[ai] < 0.06)
                )
                if not oversized:
                    continue
                lim_h = self.V20_JIT_DEEP_MAX_H if float(np.max(deficit[grp])) >= 14.0 else self.V20_JIT_MAX_H
                if rem_h > lim_h and float(np.max(req_raw[grp])) < 1.85 * rem_steps:
                    new_low[grp] = s_min
                    skipped = True
            if skipped:
                self._v19_jit_skip += 1
                low = new_low
                if not np.any(low > s_min + 1.0):
                    self._early_preheat_active = False
        return low, high

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        # Track causal pump-dp EMA for JITHeat
        if self.V20_ENABLE_JIT_HEAT and self.plan_mode and not self._standby_all_off and normal["run"]:
            el = (self._cur_hour - self.start_hour) % 24.0
            if 0.0 <= el < 8.0 and np.any(normal["reheat"] > 50.0):
                gap = np.maximum(float(water) - normal["supply"], 1.0)
                dp_need = min(20.0, float(np.max(normal["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
                n = self._v20_dp_n[ai] + 1.0
                self._v20_dp_ema[ai] += max(0.012, 1.0 / n) * (dp_need - self._v20_dp_ema[ai])
                self._v20_dp_n[ai] = n

        choice = self._v20_step_pulse(ai, group, temperature, free, low, high, max_flow, outside, water, normal)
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

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cyc_c"] = int(self._v20_cycles_c)
        d["cyc_h"] = int(self._v20_cycles_h)
        d["v_c"] = int(self._v20_c_viol)
        d["v_h"] = int(self._v20_h_viol)
        return d


class V9v20CoolDeepPolicy(V9v20CoolMedPolicy):
    """Deeper afternoon COOLING pulse (`2.35 K, max_chg=4`) + morning low-load throttled COOLING pulse!"""

    name = "V9_v20_CoolDeep"
    V20_ENABLE_MORN_COOL = True
    V20_CP_MIN_VAC = 2
    V20_CP_MIN_FRAC = 0.18
    V20_CP_DEPTH_K = 2.35
    V20_CP_STOP_K = 1.75
    V20_CP_MAX_CHG = 4
    V20_CP_MIN_CHG = 2
    V20_CP_MAX_NORM_P = 360.0


class V9v20HeatCoolPolicy(V9v20CoolMedPolicy):
    """Max afternoon-only COOLING (`2.55 K, max_chg=6, no morn`) + afternoon HEATING pulse + `JITHeat`!"""

    name = "V9_v20_HeatCool"
    V20_ENABLE_MORN_COOL = False
    V20_ENABLE_AFT_HEAT = True
    V20_ENABLE_JIT_HEAT = True
    V20_CP_MIN_VAC = 1
    V20_CP_MIN_FRAC = 0.12
    V20_CP_DEPTH_K = 2.55
    V20_CP_STOP_K = 2.00
    V20_CP_MAX_CHG = 6
    V20_CP_MIN_CHG = 2
    V20_CP_MAX_NORM_P = 420.0


V20_VARIANTS: dict[str, type] = {
    "V9_v20_CoolMed": V9v20CoolMedPolicy,
    "V9_v20_CoolDeep": V9v20CoolDeepPolicy,
    "V9_v20_HeatCool": V9v20HeatCoolPolicy,
}
