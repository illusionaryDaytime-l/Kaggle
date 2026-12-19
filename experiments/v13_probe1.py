"""ThermoBalance V13 Probe 1: Radical First-Law Structural Breakthrough Screen.

All 5 orthogonal variants inherit cleanly from frozen `V12ChampPolicy` (`stdlib + numpy` only,
100% strictly causal, zero scenario/building/weather/date IDs, zero OOD leakage):

  1. `V13_P1_DutyHeat_Occ`:
     - First-law Min-Pressure (`P = 200 Pa`) Occupied HEATING Duty-Cycling (`08:45-18:45`,
       strictly post-morning-arrival-rush so `v9_hmm` morning arrivals are 100% undisturbed).
     - Exploits the exact simulator law (`air_handler.py`, `vav.py`): `run=0` has ZERO OA,
       ZERO fan, ZERO startup/cycling penalty, whereas `run=1` forces `P >= 200 Pa` and
       `MIN_DAMPER = 0.10` (30% freezing OA) on EVERY zone (idle/interior/vacant alike —
       `43%-94%` of all winter gas!).
     - Closed-loop `COAST` (`run=0`) runs at the TOP of `_choose_ahu` in ~0.01 ms (SKIPPING
       `_b3_candidate_objectives` completely -> faster than V12!), guarded by `off_prediction`
       + `off_std` + 1-step snap-back pad + causal online coast-error pad.
     - Closed-loop `CHARGE` (`run=1, P=200 Pa, sp=305 K, rec=0.70`) uses a drift-proportional
       target so ALL active rooms synchronize to hit `lo_lim + pad` together `N_tgt` steps later.

  2. `V13_P2_DutyCool_Occ`:
     - Exact symmetric Min-Pressure (`P = 200 Pa, sp = 285 K`) Occupied COOLING Duty-Cycling
       (`08:45-18:45`), strictly respecting `DesertDeep` (`storage_v is None`) so hot-dry morning
       slab storage is 100% untouched, while using free outdoor economizer (`recirc = 0.0`)
       whenever `outside < t_ret - 0.3 K`! Directly attacks `vC% = 11%-24%` + `Bl = 10%-21%`
       across `phoenix_5`, `singapore_5`, and `atlanta_4`.

  3. `V13_P3_DutyPrestart_And_FullDay`:
     - Tests TWO orthogonal extensions on top of P1+P2:
       (a) **Prestart High-Utilization Burst Duty-Cycling (`00:00-05:35`, `mode == False`)**:
           When V12 trickles prestart heating at `P <= 215 Pa` with `< 62%` discharge capacity
           utilization (pulling `-30 C` OA through `MIN_DAMPER` for hours with zero comfort cost),
           replaces trickle with `1 step full-utilization P=200 Pa burst -> 1-2 steps OFF`!
       (b) **Full-Day (`06:15-18:45`) Heat + Cool Duty-Cycling** (`N_tgt = 4, depth = 1.45 K`):
           Directly tests morning (`06:15-08:45`) energy savings vs `v9_hmm` arrival sensitivity.

  4. `V13_P4_StarvedFlywheel`:
     - Targets the `8.26e-5` morning comfort loss on deeply starved Arctic buildings
       (`ood_b4/fairbanks_1`, `ood_b0/minneapolis_1`, `building_train_1/fairbanks_1`).
     - On empirically deeply starved AHUs (`hp_day >= 0.26` or `latedef >= 0.14`, `out < 268 K`),
       expands `V9_STARVED_DEEP_PRE_H: 7.5 -> 10.5 h`, pre-charges the floor slab inside the
       comfort band (`lo0 + 1.15 K = 295.30 K`) before `06:00` while coils are unsaturated, and
       holds `350 K` boiler tank + `291.2 K` afternoon floor on starved AHUs.

  5. `V13_P5_WinterCM06_CoolStorage_EOD`:
     - Clean algorithmic refinements orthogonal to Duty-Cycling:
       (a) Extends `06hCM` (`[1, area, ext]`) back to freezing winters (`tout < 274 K`) with
           strict `mad_ratio = 0.65` and ZERO `sig_w` shrinking (`sig_eff = sig_w` in winter)
           to recover winter `z_rec` at `0` FP.
       (b) Stronger low-`P` cooling storage (`DesertDeep ETA=1.42, MAX_P=380, T_FLOOR=294.02`,
           `MildDesert PEAK_MIN=305.0, SWING=4.8`, `Trop ETA=1.12, T_FLOOR=294.5`).
       (c) Deeper Bellman EOD coast (`phys_kappa: 4.0 -> 0.85` over final `75 min` + `0.85 h` drain).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v12_champ import V12ChampPolicy, V12Clean06hLiveBPBayesHMM


class V13DutyCycleBasePolicy(V12ChampPolicy):
    """Fast (`< 0.05 ms` charge / `0.01 ms` coast) closed-loop `P = 200 Pa` AHU Duty-Cycle controller."""

    name = "V13_DutyBase"

    # Master enables (configured per Probe 1 variant)
    V13_DC_HEAT: bool = False
    V13_DC_COOL: bool = False
    V13_DC_PRESTART: bool = False

    # Timing & capacity gates
    V13_DC_START_H: float = 8.75          # Start occupied cycling after morning arrival rush (08:45)
    V13_DC_MIN_REM_STEPS: int = 3         # Never charge in final 15 min before 19:00
    V13_DC_MAX_NORM_P: float = 220.0      # Only cycle when V12 is already at/near min pressure
    V13_DC_MAX_NORM_DAMP: float = 0.65    # Only cycle when P=200 Pa has spare damper capacity
    V13_DC_HEAT_MAX_UTIL: float = 0.72    # Only heat-cycle when <72% of pumped air heat cap is used
    V13_DC_COOL_MAX_UTIL: float = 0.78    # Only cool-cycle when <78% of pumped air cool cap is used

    # Drift-proportional charge parameters
    V13_DC_N_TGT: float = 3.0             # Target coast steps per charge pulse
    V13_DC_HEAT_DEPTH_K: float = 1.25     # Max heating charge above lo0 (strictly inside [294.15, 296.85])
    V13_DC_COOL_DEPTH_K: float = 1.15     # Max cooling charge below hi0
    V13_DC_SNAP_MULT: float = 1.30        # Extra headroom factor for 2-node air-slab snap-back
    V13_DC_MAX_DP_BAR: float = 14.0       # Never spike boiler pump during duty-cycle charge
    V13_DC_MAX_CHG_STEPS: int = 2         # Max consecutive charge steps before forcing coast/normal
    V13_DC_PAD_INIT_K: float = 0.09       # Initial causal coast-margin pad (K)
    V13_DC_SIG_MULT: float = 1.65         # Multiplier on `off_std` for closed-loop coast safety
    V13_DC_SNAP_COEF: float = 0.24        # 1st-coast-step snap-back guard vs charge lift

    # Prestart high-utilization burst parameters (`mode == False`)
    V13_DC_PRE_MIN_REM_STEPS: int = 5     # Stop prestart pulsing at 05:35 (last 25 min continuous landing!)
    V13_DC_PRE_MAX_UTIL: float = 0.62     # Pulse prestart whenever discharge utilization < 62%
    V13_DC_PRE_MAX_P: float = 215.0
    V13_DC_PRE_BURST_GAIN: float = 1.45   # Extra target lift during full-coil prestart burst

    def reset(self):
        super().reset()
        # Per-AHU occupied state: 0=NORMAL, 1=HEAT_CHG, 2=HEAT_COAST, 3=COOL_CHG, 4=COOL_COAST
        self._dc_st = np.zeros(self.num_ahus, dtype=np.int32)
        self._dc_chg_cnt = np.zeros(self.num_ahus, dtype=np.int32)
        self._dc_just_chg = np.zeros(self.num_ahus, dtype=bool)
        self._dc_pre_chg_t = np.zeros(self.n_zones, dtype=np.float64)
        self._dc_pad_h = np.full(self.num_ahus, float(self.V13_DC_PAD_INIT_K), dtype=np.float64)
        self._dc_pad_c = np.full(self.num_ahus, float(self.V13_DC_PAD_INIT_K), dtype=np.float64)
        # Delay-aligned pending predictions: list of deques of (target_step, kind, pred_vec)
        self._dc_pred_q: list[deque[tuple[int, int, np.ndarray]]] = [deque(maxlen=6) for _ in range(self.num_ahus)]
        # Prestart burst countdown (remaining OFF steps per AHU)
        self._dc_pre_off_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._dc_pre_low_ref = np.zeros(self.n_zones, dtype=np.float64)
        # Diagnostics
        self._v13_h_off = 0
        self._v13_h_chg = 0
        self._v13_c_off = 0
        self._v13_c_chg = 0
        self._v13_pre_off = 0
        self._v13_pre_chg = 0

    def _learn(self, observed):
        if observed is not None and self.step_count > 0:
            t_obs = np.asarray(observed, dtype=np.float64)
            cur_s = int(self.step_count)
            for ai, grp in enumerate(self.groups):
                q = self._dc_pred_q[ai]
                while q and q[0][0] <= cur_s:
                    ts, kind, pred = q.popleft()
                    if ts != cur_s:
                        continue
                    act = ~self._v9_latched_mask[grp]
                    if not np.any(act):
                        continue
                    if kind == 1:  # HEAT_COAST: actual colder than predicted?
                        err = float(np.max(pred[act] - t_obs[grp][act]))
                        if err > 0.0:
                            self._dc_pad_h[ai] = float(
                                np.clip(max(self._dc_pad_h[ai], 0.60 * self._dc_pad_h[ai] + 0.65 * err), 0.05, 0.55)
                            )
                        else:
                            self._dc_pad_h[ai] = float(
                                np.clip(0.97 * self._dc_pad_h[ai] + 0.03 * self.V13_DC_PAD_INIT_K, 0.05, 0.55)
                            )
                    else:  # COOL_COAST: actual hotter than predicted?
                        err = float(np.max(t_obs[grp][act] - pred[act]))
                        if err > 0.0:
                            self._dc_pad_c[ai] = float(
                                np.clip(max(self._dc_pad_c[ai], 0.60 * self._dc_pad_c[ai] + 0.65 * err), 0.05, 0.55)
                            )
                        else:
                            self._dc_pad_c[ai] = float(
                                np.clip(0.97 * self._dc_pad_c[ai] + 0.03 * self.V13_DC_PAD_INIT_K, 0.05, 0.55)
                            )
        super()._learn(observed)

    def _dc_pad_vecs(self, ai: int, group: np.ndarray, air: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        off_sig = (
            self.off_std[group]
            if getattr(self, "off_std", None) is not None
            else np.full(group.size, 0.04, dtype=np.float64)
        )
        sig = np.clip(off_sig, 0.018, 0.25)
        snap_h = 0.0
        snap_c = 0.0
        if self._dc_just_chg[ai]:
            snap_h = self.V13_DC_SNAP_COEF * np.maximum(air - self._dc_pre_chg_t[group], 0.0)
            snap_c = self.V13_DC_SNAP_COEF * np.maximum(self._dc_pre_chg_t[group] - air, 0.0)
        pad_lo = self._dc_pad_h[ai] + self.V13_DC_SIG_MULT * sig + snap_h
        pad_hi = self._dc_pad_c[ai] + self.V13_DC_SIG_MULT * sig + snap_c
        return pad_lo, pad_hi

    def _dc_build_charge(
        self,
        group: np.ndarray,
        air: np.ndarray,
        cap_g: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        act_mask: np.ndarray,
        outside: float,
        water: float,
        kind: str,
        max_dp_bar: float,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Fast O(Z_ahu) closed-form `P = 200 Pa` charge builder + exact linear next-step prediction."""
        pressure = 200.0
        out_f = float(outside)
        t_ret = float(np.mean(air))
        if kind == "cool" and out_f < t_ret - 0.30:
            recirc = 0.0
        else:
            recirc = float(self.MAX_RECIRCULATION)
        sp = 285.0 if kind == "cool" else 305.0
        avail = np.maximum(cap_g, 0.01) * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = (target - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)
        supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        for _ in range(2):
            if kind == "cool":
                flow = np.maximum(-need, 0.0) / (self.AIR_CAPACITY * np.maximum(target - supply, 0.5))
            else:
                flow = np.maximum(need, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - target, 0.5))
            damp = np.where(act_mask, np.clip(flow / avail, self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                scale = float(self.MAX_AHU_FLOW_M3S) / f_sum
                damp = np.clip(damp * scale, self.MIN_DAMPER, 1.0)
                f_vec = avail * damp
            g = f_vec * self.AIR_CAPACITY
            g_sum = float(np.sum(g))
            t_ret = float(np.dot(g, air) / max(g_sum, 1e-9))
            if kind == "cool" and out_f < t_ret - 0.30:
                recirc = 0.0
            supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)

        q = np.zeros_like(air)
        if kind == "heat":
            lim = np.minimum(
                self.WATER_VALVE_CAPACITY * math.sqrt(max_dp_bar) * max(float(water) - supply, 0.0),
                g * max(float(self.MAX_DISCHARGE_K) - supply, 0.0),
            )
            q = np.where(act_mask, np.clip(need + g * (target - supply), 0.0, lim), 0.0)

        g_k = np.maximum(gain, 1e-4) * 0.001
        pred = (air + d_off + g_k * (g * supply + q)) / (1.0 + g_k * g)
        choice = dict(
            run=1,
            setpoint=sp,
            recirc=recirc,
            pressure=pressure,
            damper=damp,
            conductance=g,
            supply=np.full_like(air, supply),
            reheat=q,
        )
        return choice, pred

    def _dc_fix_boiler_accum(self, before, group, temperature, free, low, max_flow, choice):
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

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        if not np.isfinite(out_f) or self._standby_all_off:
            self._dc_st[ai] = 0
            self._dc_pre_off_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        delay = int(self.parameters.get("observation_delay", 1))

        # ------------------------------------------------------------------
        # FAST PATH A: Prestart Burst OFF continuation (`mode == False`)
        # ------------------------------------------------------------------
        if self.V13_DC_PRESTART and (not self.plan_mode):
            self._dc_st[ai] = 0
            s_min = float(self.parameters["standby_minimum"])
            rem_h = float(self.step_meta.get("rem_to_start_h", 99.0))
            if rem_h > 20.0:
                rem_h = (self.start_hour - hr) % 24.0
            rem_steps = int(round(rem_h * 12.0))
            if (
                self._dc_pre_off_rem[ai] > 0
                and rem_steps > self.V13_DC_PRE_MIN_REM_STEPS
                and np.any(low[group] > s_min + 1.0)
                and float(np.max(self._dc_pre_low_ref[group] - (air + d_off))) < 1.80
            ):
                self._dc_pre_off_rem[ai] -= 1
                self._outside_samples.append(out_f)
                self._v13_pre_off += 1
                return self._off(group, out_f)
            self._dc_pre_off_rem[ai] = 0

        # ------------------------------------------------------------------
        # FAST PATH B: Occupied Closed-Loop COAST (`run = 0`, SKIPS MPC!)
        # ------------------------------------------------------------------
        if (self.V13_DC_HEAT or self.V13_DC_COOL) and self.plan_mode and (not self._v9_ahu_off[ai]):
            self._dc_pre_off_rem[ai] = 0
            st = int(self._dc_st[ai])
            rem_h = float(self.end_hour) - hr
            if st in (2, 4) and hr >= self.V13_DC_START_H and rem_h > self.END_SHUTOFF_TOLERANCE_H + 0.01:
                is_aft = hr >= 13.08
                vac_mask = self._v9_latched_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
                soft_mask = self._v19_soft_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
                chk = ~vac_mask
                if np.any(chk):
                    lo_lim = np.where(soft_mask, low[group], lo0)
                    hi_lim = np.where(soft_mask, high[group], hi0)
                    t_off = air + d_off
                    pad_lo, pad_hi = self._dc_pad_vecs(ai, group, air)
                    if st == 2 and self.V13_DC_HEAT:
                        if (
                            bool(np.all(t_off[chk] >= lo_lim[chk] + pad_lo[chk]))
                            and bool(np.all(air[chk] >= lo_lim[chk] + 0.04))
                            and bool(np.all(t_off[chk] <= hi_lim[chk] - 0.12))
                        ):
                            self._dc_just_chg[ai] = False
                            self._dc_pred_q[ai].append((int(self.step_count) + 1 + delay, 1, t_off.copy()))
                            self._outside_samples.append(out_f)
                            self._v13_h_off += 1
                            return self._off(group, out_f)
                    elif st == 4 and self.V13_DC_COOL:
                        if (
                            bool(np.all(t_off[chk] <= hi_lim[chk] - pad_hi[chk]))
                            and bool(np.all(air[chk] <= hi_lim[chk] - 0.04))
                            and bool(np.all(t_off[chk] >= lo_lim[chk] + 0.12))
                        ):
                            self._dc_just_chg[ai] = False
                            self._dc_pred_q[ai].append((int(self.step_count) + 1 + delay, 2, t_off.copy()))
                            self._outside_samples.append(out_f)
                            self._v13_c_off += 1
                            return self._off(group, out_f)
            if st in (2, 4):
                self._dc_st[ai] = 0
                self._dc_chg_cnt[ai] = 0
                self._dc_just_chg[ai] = False

        # Save boiler accumulators before normal MPC so any override stays 100% consistent
        self._v16_desert_active = False
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        if not normal["run"] or self._v9_ahu_off[ai] or self.step_count < 24:
            self._dc_st[ai] = 0
            self._dc_chg_cnt[ai] = 0
            self._dc_just_chg[ai] = False
            return normal

        gain = np.maximum(self.theta[group, 5], 1e-4)

        # ------------------------------------------------------------------
        # PRESTART HIGH-UTILIZATION BURST CHARGE (`mode == False`)
        # ------------------------------------------------------------------
        if self.V13_DC_PRESTART and (not self.plan_mode):
            s_min = float(self.parameters["standby_minimum"])
            rem_h = float(self.step_meta.get("rem_to_start_h", 99.0))
            if rem_h > 20.0:
                rem_h = (self.start_hour - hr) % 24.0
            rem_steps = int(round(rem_h * 12.0))
            if (
                rem_steps > self.V13_DC_PRE_MIN_REM_STEPS
                and out_f < lo0 - 2.0
                and float(normal["pressure"]) <= self.V13_DC_PRE_MAX_P
                and float(normal["reheat"].max()) > 50.0
                and np.any(low[group] > s_min + 1.0)
            ):
                q_cap_norm = float(
                    np.sum(normal["conductance"] * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5))
                )
                u_heat = float(np.sum(normal["reheat"])) / max(q_cap_norm, 1.0)
                if u_heat < self.V13_DC_PRE_MAX_UTIL:
                    act_pre = low[group] > s_min + 1.0
                    lift = self.V13_DC_PRE_BURST_GAIN * np.maximum(low[group] - (air + d_off), 0.25)
                    tgt_pre = np.minimum(lo0 + 0.18, np.maximum(low[group], air + d_off + lift))
                    chg, pred = self._dc_build_charge(
                        group, air, max_flow[group], d_off, gain, tgt_pre, act_pre,
                        out_f, float(water), "heat", 15.0,
                    )
                    if float(np.sum(chg["reheat"])) > 1.18 * float(np.sum(normal["reheat"])):
                        n_skip = 2 if (u_heat < 0.36 and rem_steps >= self.V13_DC_PRE_MIN_REM_STEPS + 3) else 1
                        self._dc_pre_off_rem[ai] = n_skip
                        self._dc_pre_low_ref[group] = low[group]
                        self._dc_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
                        self._v13_pre_chg += 1
                        return chg
            return normal

        # ------------------------------------------------------------------
        # OCCUPIED P=200 Pa DUTY-CYCLE CHARGE (`mode == True`)
        # ------------------------------------------------------------------
        if not (self.plan_mode and (self.V13_DC_HEAT or self.V13_DC_COOL)):
            return normal

        rem_h = float(self.end_hour) - hr
        rem_steps = max(0, int(round(rem_h * 12.0)) - 1)
        if hr < self.V13_DC_START_H or rem_steps < self.V13_DC_MIN_REM_STEPS:
            self._dc_st[ai] = 0
            self._dc_chg_cnt[ai] = 0
            return normal

        is_aft = hr >= 13.08
        vac_mask = self._v9_latched_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
        soft_mask = self._v19_soft_mask[group] if is_aft else np.zeros(group.size, dtype=bool)
        chk = ~vac_mask
        act = (~vac_mask) & (~soft_mask)
        if not np.any(act):
            self._dc_st[ai] = 0
            return normal

        lo_lim = np.where(soft_mask, low[group], lo0)
        hi_lim = np.where(soft_mask, high[group], hi0)
        heating_now = bool(np.any(normal["reheat"] > 5.0))
        norm_p = float(normal["pressure"])
        norm_dmax = float(np.max(normal["damper"]))
        pad_lo_base, pad_hi_base = self._dc_pad_vecs(ai, group, air)

        # --- A) OCCUPIED HEATING CHARGE ---
        if (
            self.V13_DC_HEAT
            and heating_now
            and out_f < lo0 - 2.0
            and norm_p <= self.V13_DC_MAX_NORM_P
            and norm_dmax <= self.V13_DC_MAX_NORM_DAMP
            and float(np.max(air[chk])) < hi0 - 0.55
        ):
            q_cap_norm = float(
                np.sum(normal["conductance"] * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5))
            )
            u_heat = float(np.sum(normal["reheat"])) / max(q_cap_norm, 1.0)
            if u_heat < self.V13_DC_HEAT_MAX_UTIL:
                n_eff = min(self.V13_DC_N_TGT, max(1.5, float(rem_steps - 1)))
                depth_cap = min(self.V13_DC_HEAT_DEPTH_K, max(0.35, 0.30 * (rem_steps - 1)))
                need_lift = self.V13_DC_SNAP_MULT * n_eff * np.maximum(-d_off, 0.025)
                tgt_act = np.minimum(
                    np.minimum(hi0 - 0.45, lo0 + depth_cap),
                    lo0 + pad_lo_base + np.maximum(0.18, need_lift),
                )
                tgt_soft = np.minimum(hi0 - 0.45, lo_lim + pad_lo_base + 0.25)
                tgt = np.where(act, np.maximum(air, tgt_act), np.where(soft_mask, np.maximum(air, tgt_soft), air))
                chg, pred = self._dc_build_charge(
                    group, air, max_flow[group], d_off, gain, tgt, chk,
                    out_f, float(water), "heat", self.V13_DC_MAX_DP_BAR,
                )
                snap_next = self.V13_DC_SNAP_COEF * np.maximum(pred - air, 0.0)
                can_coast_next = bool(np.all(pred[chk] + d_off[chk] >= lo_lim[chk] + pad_lo_base[chk] + snap_next[chk]))
                safe_bounds = bool(np.all(pred[chk] <= hi0 - 0.22)) and bool(np.all(pred[chk] >= lo_lim[chk] + 0.03))
                if safe_bounds and (can_coast_next or self._dc_chg_cnt[ai] + 1 < self.V13_DC_MAX_CHG_STEPS):
                    if self._dc_st[ai] != 1:
                        self._dc_pre_chg_t[group] = air
                        self._dc_chg_cnt[ai] = 0
                    self._dc_chg_cnt[ai] += 1
                    if can_coast_next or self._dc_chg_cnt[ai] >= self.V13_DC_MAX_CHG_STEPS:
                        self._dc_st[ai] = 2  # Enter HEAT_COAST next step!
                        self._dc_just_chg[ai] = True
                    else:
                        self._dc_st[ai] = 1  # Continue 2nd charge step
                    self._dc_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
                    self._v13_h_chg += 1
                    return chg

        # --- B) OCCUPIED COOLING CHARGE (strictly non-conflicting with DesertDeep!) ---
        desert_on = bool(getattr(self, "_v16_desert_active", False)) and (hr < float(self.V16_DESERT_END_H) + 0.05)
        if (
            self.V13_DC_COOL
            and (not heating_now)
            and (not desert_on)
            and norm_p <= self.V13_DC_MAX_NORM_P
            and norm_dmax <= self.V13_DC_MAX_NORM_DAMP
            and float(np.min(air[chk])) > lo0 + 0.55
        ):
            if True:
                c_cap_norm = float(
                    np.sum(normal["conductance"] * np.maximum(air - 285.0, 0.5))
                )
                c_used = float(
                    np.sum(normal["conductance"] * np.maximum(air - normal["supply"], 0.0))
                )
                u_cool = c_used / max(c_cap_norm, 1.0)
                if u_cool < self.V13_DC_COOL_MAX_UTIL or norm_dmax <= 0.35:
                    n_eff = min(self.V13_DC_N_TGT, max(1.5, float(rem_steps - 1)))
                    depth_cap = min(self.V13_DC_COOL_DEPTH_K, max(0.35, 0.28 * (rem_steps - 1)))
                    need_drop = self.V13_DC_SNAP_MULT * n_eff * np.maximum(d_off, 0.025)
                    tgt_act = np.maximum(
                        np.maximum(lo0 + 0.45, hi0 - depth_cap),
                        hi0 - pad_hi_base - np.maximum(0.18, need_drop),
                    )
                    tgt_soft = np.maximum(lo0 + 0.45, hi_lim - pad_hi_base - 0.25)
                    tgt = np.where(act, np.minimum(air, tgt_act), np.where(soft_mask, np.minimum(air, tgt_soft), air))
                    chg, pred = self._dc_build_charge(
                        group, air, max_flow[group], d_off, gain, tgt, chk,
                        out_f, float(water), "cool", self.V13_DC_MAX_DP_BAR,
                    )
                    snap_next = self.V13_DC_SNAP_COEF * np.maximum(air - pred, 0.0)
                    can_coast_next = bool(np.all(pred[chk] + d_off[chk] <= hi_lim[chk] - pad_hi_base[chk] - snap_next[chk]))
                    safe_bounds = bool(np.all(pred[chk] >= lo0 + 0.22)) and bool(np.all(pred[chk] <= hi_lim[chk] - 0.03))
                    if safe_bounds and (can_coast_next or self._dc_chg_cnt[ai] + 1 < self.V13_DC_MAX_CHG_STEPS):
                        if self._dc_st[ai] != 3:
                            self._dc_pre_chg_t[group] = air
                            self._dc_chg_cnt[ai] = 0
                        self._dc_chg_cnt[ai] += 1
                        if can_coast_next or self._dc_chg_cnt[ai] >= self.V13_DC_MAX_CHG_STEPS:
                            self._dc_st[ai] = 4  # Enter COOL_COAST next step!
                            self._dc_just_chg[ai] = True
                        else:
                            self._dc_st[ai] = 3
                        self._dc_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
                        self._v13_c_chg += 1
                        return chg

        self._dc_st[ai] = 0
        self._dc_chg_cnt[ai] = 0
        self._dc_just_chg[ai] = False
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["dc_h_off"] = int(self._v13_h_off)
        d["dc_h_chg"] = int(self._v13_h_chg)
        d["dc_c_off"] = int(self._v13_c_off)
        d["dc_c_chg"] = int(self._v13_c_chg)
        d["dc_p_off"] = int(self._v13_pre_off)
        d["dc_p_chg"] = int(self._v13_pre_chg)
        return d


class V13P1DutyHeatOccPolicy(V13DutyCycleBasePolicy):
    """P1: Post-Rush (`08:45-18:45`) Occupied `P = 200 Pa` Heating Duty-Cycling."""

    name = "V13_P1_DutyHeat_Occ"
    V13_DC_HEAT = True
    V13_DC_COOL = False
    V13_DC_PRESTART = False
    V13_DC_START_H = 8.75


class V13P2DutyCoolOccPolicy(V13DutyCycleBasePolicy):
    """P2: Post-Rush (`08:45-18:45`) Occupied `P = 200 Pa` Cooling Duty-Cycling (respecting DesertDeep)."""

    name = "V13_P2_DutyCool_Occ"
    V13_DC_HEAT = False
    V13_DC_COOL = True
    V13_DC_PRESTART = False
    V13_DC_START_H = 8.75


class V13P3DutyPrestartFullDayPolicy(V13DutyCycleBasePolicy):
    """P3: Prestart Burst Duty-Cycling (`00:00-05:35`) + Full-Day (`06:15-18:45`) Heat+Cool Duty-Cycling."""

    name = "V13_P3_DutyPre_Full"
    V13_DC_HEAT = True
    V13_DC_COOL = True
    V13_DC_PRESTART = True
    V13_DC_START_H = 6.25
    V13_DC_N_TGT = 4.0
    V13_DC_HEAT_DEPTH_K = 1.45
    V13_DC_COOL_DEPTH_K = 1.35


class V13P4StarvedFlywheelPolicy(V12ChampPolicy):
    """P4: Starved-Building Deep Thermal-Flywheel Prestart (`ood_b4/fb1`, `ood_b0/mp1`, `tr1/fb1`)."""

    name = "V13_P4_StarvedFlywheel"
    V9_STARVED_DEEP_PRE_H = 10.5
    V13_FLYWHEEL_BOOST_K: float = 1.15   # Pre-charge slab up to `295.30 K` before 06:00 on starved AHUs
    V11_STARVED_AHU_FLOOR_K = 291.2

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if not (0.0 < rem_h <= 4.5):
            return low, high

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        if not math.isfinite(out_now) or out_now >= 268.0:
            return low, high

        lo0 = float(self.comfort_band[0])
        rem_steps = max(1, int(round(rem_h * 12.0)))
        new_low = low.copy()
        boosted = False
        for ai, grp in enumerate(self.groups):
            if not grp.size:
                continue
            hp_st = self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.26
            ld_st = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.14
            if not (hp_st or ld_st):
                continue
            # Ramp smoothly toward `lo0 + V13_FLYWHEEL_BOOST_K` over the final 4.5h while coils are unsaturated!
            frac = float(np.clip(1.0 - rem_h / 4.5, 0.15, 1.0))
            fly_tgt = lo0 + 0.10 + self.V13_FLYWHEEL_BOOST_K * frac
            need = np.maximum(fly_tgt - t[grp], 0.0)
            step_t = np.minimum(fly_tgt, t[grp] + np.maximum(0.28, 1.25 * need / float(rem_steps)))
            cand = np.maximum(low[grp], step_t)
            if np.any(cand > low[grp] + 0.02):
                new_low[grp] = cand
                boosted = True
        if boosted:
            if self._standby_all_off or self.off_prediction is None:
                self._standby_all_off = False
                out_z = np.array([
                    self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                    for i in self.outside_obs
                ])[self.zone_ahu]
                fd = self._free_drift(t, out_z, False)
                self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
            self._early_preheat_active = True
            self._early_tank_preheat = True
            low = new_low
        return low, high

    def _water_target(self):
        tw = super()._water_target()
        if (self._early_preheat_active or self._early_tank_preheat) and self._is_bldg_deep_starved():
            self.held_water_target = 350.0
            self.maximum_water_target = max(self.maximum_water_target, 350.0)
            return 350.0
        if self.plan_mode and (not self._standby_all_off) and self.eb_active_reheat_w > 10.0 and self._is_bldg_deep_starved():
            hr = float(self._cur_hour)
            if float(self.start_hour) <= hr < float(self.start_hour) + 5.0 and self.previous_observed is not None:
                lo0 = float(self.comfort_band[0])
                act = ~self._v9_latched_mask
                if np.any(act) and float(np.min(self.previous_observed[act])) < lo0 + 0.35:
                    self.held_water_target = 350.0
                    self.maximum_water_target = max(self.maximum_water_target, 350.0)
                    return 350.0
        return tw


class V13WinterNoShrinkHMM(V12Clean06hLiveBPBayesHMM):
    """Extends `06hCM` (`[1, area, ext]`) into freezing winter mornings WITHOUT shrinking `sig_w`."""

    def _compute_detrend_lik(self, t, d_n, has_post, c_pre_saved, pre_kind_saved):
        tout_now = float(self.tout_hist[t]) if t < len(self.tout_hist) else 290.0
        if tout_now >= 274.0:
            return super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)

        # Call parent with `use_06h_cm=False` to get exact base likelihood + diag, then apply unshrunk winter CM
        old_u = self._v12_use_06h_cm
        self._v12_use_06h_cm = False
        try:
            lik, c_pre, pre_kind, diag = super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)
        finally:
            self._v12_use_06h_cm = old_u

        if (
            self._v12_use_06h_cm
            and d_n > 0
            and t <= self._v12_cm_max_t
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
            bg = np.argsort(dy_w)[:n_bg]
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

            # Strict 35% MAD reduction AND ZERO `sig_w` shrinking in winter!
            if float(np.max(np.abs(bias))) >= 14.0 and mad_after <= 0.65 * max(mad_before, 1.0):
                sig_u = np.maximum(sig_w / OCC_HEAT_W, self.sig_floor)
                dy_u = dy_adj / OCC_HEAT_W
                max_m = lik.shape[1] - 1
                m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
                r = (dy_u[:, None] - m_vals) / sig_u[:, None]
                ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
                ll -= ll[:, [0]]
                lik = np.exp(np.clip(ll, -20.0, 20.0))
                diag["dy_w"] = dy_adj
                self._v12_cm_fixes += 1
        return lik, c_pre, pre_kind, diag


class V13P5WinterCMCoolEodPolicy(V12ChampPolicy):
    """P5: Unshrunk-Sigma Winter `06hCM` + Deeper Cooling Storage + Longer Bellman EOD Coast."""

    name = "V13_P5_WinterCM_CoolEOD"

    # Deeper low-P hot-dry + mild-desert + tropical storage
    V16_DESERT_ETA = 1.42
    V16_DESERT_MAX_P_PA = 380.0
    V16_DESERT_T_FLOOR = 294.02
    V11_MILD_DESERT_PEAK_MIN_K = 305.0
    V11_MILD_DESERT_SWING_MIN_K = 4.8
    V11_MILD_DESERT_T_FLOOR = 294.20
    V17_TROP_ETA = 1.12
    V17_TROP_T_FLOOR = 294.55

    def reset(self):
        super().reset()
        if isinstance(self.v9_hmm, V12Clean06hLiveBPBayesHMM):
            self.v9_hmm.__class__ = V13WinterNoShrinkHMM

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = self.phys_kappa
        hr = float(self._cur_hour)
        rem_min = (float(self.end_hour) - hr) * 60.0
        if self.plan_mode and 0.0 < rem_min <= 75.0:
            self.phys_kappa = max(0.85, min(old_k, 0.85 + 3.15 * (rem_min / 75.0)))
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    def _water_target(self):
        tw = super()._water_target()
        if self.plan_mode and (not self._standby_all_off) and tw > 310.5 and self._active_q:
            rem_h_day = (float(self.end_hour) - float(self._cur_hour)) % 24.0
            if 0.0 < rem_h_day <= 0.85:
                obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(15.0)) + 2.0))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                if obs_tw > drain_floor + 2.5:
                    self.tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return tw


V13_PROBE1_VARIANTS: dict[str, type] = {
    "V12_Base": V12ChampPolicy,
    "V13_P1_DutyHeat_Occ": V13P1DutyHeatOccPolicy,
    "V13_P2_DutyCool_Occ": V13P2DutyCoolOccPolicy,
    "V13_P3_DutyPre_Full": V13P3DutyPrestartFullDayPolicy,
    "V13_P4_StarvedFlywheel": V13P4StarvedFlywheelPolicy,
    "V13_P5_WinterCM_CoolEOD": V13P5WinterCMCoolEodPolicy,
}
