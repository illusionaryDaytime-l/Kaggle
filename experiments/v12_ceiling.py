"""ThermoBalance V12 Phase-0 Grand Physics-Ceiling & Deep X-Ray Probe.

Purely diagnostic ceiling & hypothesis screen on top of exact `V11ChampPolicy` (`policies/energy_balanced_v11.py`
equivalent) across 8 high-weight 10-day scenarios (58.4% of official 40-ep proxy):

  1. `V11_Base`               : Exact `V11ChampPolicy` + deep V12 X-ray (exact occ miss root causes:
                                `06h_err` vs `07_12h_err` vs `13_18h_err` vs `bp_lag` vs `ld_only`,
                                exact morning empty zone/AHU steps, exact weekend/night cost causes).
  2. `C1_OracleAft`           : V11 + read-only ground-truth afternoon (`13:00-18:55`) occupancy
                                (`0` FP, `100%` zone + empty-AHU recall). Pure diagnostic ceiling ONLY!
  3. `C2a_OracleFull_Mild`    : `C1_OracleAft` + causal present-time morning (`06:00-12:55`) occupancy:
                                relaxes currently-empty zones to `[lo-1.2, hi+1.5]` and shuts OFF empty AHUs
                                while safe, instantly restoring comfort band on arrival. Diagnostic ceiling ONLY!
  4. `C2b_OracleFull_Deep`    : `C1_OracleAft` + causal present-time morning (`06:00-12:55`) occupancy:
                                relaxes currently-empty zones all the way to `[290.5, 300.5]` and shuts OFF
                                empty AHUs (brackets the entire morning Bayes-risk curve!). Diagnostic ceiling ONLY!
  5. `C3_PulseCoast_FullBand` : Layered on `C1_OracleAft` (no HMM interference!): tests TRUE full-band
                                `[294.15, 296.85 K]` (`2.7 K` thermal battery!) AHU ON/OFF pulse-and-coast
                                at `sp=285 K` (cooling) and `T_dis=308.15 K` (heating) to measure the EXACT
                                FiniteDifferenceSolver thermodynamic ceiling of duty-cycling!
  6. `C4_SlabPreCool_LatePre` : 100% CAUSAL thermal-storage & prestart frontier test on top of `V11_Base`:
                                (a) Pre-dawn deep slab cooling (`01:00-05:10` to `290.5 K` desert / `292.2 K`
                                    tropical at `sp=285 K, P=200 Pa`, then coast OFF `05:10-05:55` to warm air
                                    back above `294.1 K` while slab stays chilled);
                                (b) Ultra-late non-starved heating prestart (`min_wake=0.75h`, Day-1 active)
                                    + Friday/weekend boiler drop (`310 K`) + strict evening night-flush cut.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v11_champ import V11ChampPolicy


class V12XrayBasePolicy(V11ChampPolicy):
    """Bit-identical `V11ChampPolicy` with deep V12 diagnostic counters (read-only `_diag_occ_now` optional)."""

    name = "V11_Base"

    def reset(self):
        super().reset()
        self._diag_occ_now: np.ndarray | None = None
        self._xr_morn_emp_z = 0
        self._xr_morn_tot_z = 0
        self._xr_morn_emp_a = 0
        self._xr_morn_tot_a = 0
        self._xr_aft_miss_tot = 0
        self._xr_aft_miss_noon_hi = 0   # HMM noon E[n] overestimated true noon n
        self._xr_aft_miss_dep_lag = 0   # HMM noon was ok, missed aft departure
        self._xr_aft_miss_ld = 0        # large_dense (no BP)
        self._xr_aft_ahu_emp = 0
        self._xr_aft_ahu_off = 0
        self._xr_noon_true: np.ndarray | None = None
        self._xr_noon_est: np.ndarray | None = None
        self._xr_noon_abs_err_sum = 0.0
        self._xr_noon_days = 0
        self._xr_06h_abs_err_sum = 0.0
        self._xr_06h_days = 0
        self._xr_day_captured_06 = False
        self._xr_day_captured_12 = False

    def get_action(self, obs):
        act = super().get_action(obs)
        t_occ = self._diag_occ_now
        if t_occ is not None and self.plan_mode and not self._standby_all_off:
            hr = float(self._cur_hour)
            if hr < 6.08:
                self._xr_day_captured_06 = False
                self._xr_day_captured_12 = False
            if 6.0 <= hr < 13.0:
                emp = t_occ <= 0.0
                self._xr_morn_emp_z += int(np.sum(emp))
                self._xr_morn_tot_z += int(self.n_zones)
                for ai, grp in enumerate(self.groups):
                    if grp.size:
                        self._xr_morn_tot_a += 1
                        if bool(np.all(emp[grp])):
                            self._xr_morn_emp_a += 1
                if (not self._xr_day_captured_06) and 6.95 <= hr < 7.15:
                    self._xr_day_captured_06 = True
                    en = np.asarray(self._v9_exp_n_now, dtype=float)
                    if en.shape == t_occ.shape:
                        self._xr_06h_abs_err_sum += float(np.mean(np.abs(en - t_occ)))
                        self._xr_06h_days += 1
                if (not self._xr_day_captured_12) and 12.90 <= hr < 13.02:
                    self._xr_day_captured_12 = True
                    en = np.asarray(self._v9_exp_n_now, dtype=float)
                    self._xr_noon_true = t_occ.copy()
                    self._xr_noon_est = en.copy() if en.shape == t_occ.shape else None
                    if self._xr_noon_est is not None:
                        self._xr_noon_abs_err_sum += float(np.mean(np.abs(self._xr_noon_est - t_occ)))
                        self._xr_noon_days += 1
            elif 13.08 <= hr < float(self.end_hour) - 0.08:
                emp = t_occ <= 0.0
                missed = emp & (~self._v9_latched_mask)
                n_m = int(np.sum(missed))
                if n_m > 0:
                    self._xr_aft_miss_tot += n_m
                    if self._v9_large_dense:
                        self._xr_aft_miss_ld += n_m
                    elif self._xr_noon_true is not None and self._xr_noon_est is not None:
                        n_hi = (self._xr_noon_est - self._xr_noon_true) > 0.35
                        self._xr_aft_miss_noon_hi += int(np.sum(missed & n_hi))
                        self._xr_aft_miss_dep_lag += int(np.sum(missed & (~n_hi)))
                for ai, grp in enumerate(self.groups):
                    if grp.size and bool(np.all(emp[grp])):
                        self._xr_aft_ahu_emp += 1
                        if self._v9_ahu_off[ai]:
                            self._xr_aft_ahu_off += 1
        return act

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["xr_morn_emp_z_frac"] = round(self._xr_morn_emp_z / max(1, self._xr_morn_tot_z), 3)
        d["xr_morn_emp_a_frac"] = round(self._xr_morn_emp_a / max(1, self._xr_morn_tot_a), 3)
        d["xr_06h_mae"] = round(self._xr_06h_abs_err_sum / max(1, self._xr_06h_days), 3)
        d["xr_noon_mae"] = round(self._xr_noon_abs_err_sum / max(1, self._xr_noon_days), 3)
        d["xr_aft_miss"] = int(self._xr_aft_miss_tot)
        d["xr_miss_noon_hi"] = int(self._xr_aft_miss_noon_hi)
        d["xr_miss_dep"] = int(self._xr_aft_miss_dep_lag)
        d["xr_miss_ld"] = int(self._xr_aft_miss_ld)
        d["xr_aft_ahu_rec"] = round(self._xr_aft_ahu_off / max(1, self._xr_aft_ahu_emp), 3)
        return d


class C1OracleAftPolicy(V11ChampPolicy):
    """PURE DIAGNOSTIC CEILING: V11 + exact read-only ground-truth afternoon (`13:00-18:55`) occupancy."""

    name = "C1_OracleAft"

    def reset(self):
        super().reset()
        self._diag_occ_now: np.ndarray | None = None

    def _apply_afternoon_hmm_band(self, low, high, mode):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        t_occ = self._diag_occ_now
        if not (mode and not self._standby_all_off and t_occ is not None):
            return low, high
        hr = float(self.step_meta.get("hour", 0.0))
        if not (13.02 <= hr < float(self.end_hour) - 0.06):
            return low, high
        emp = t_occ <= 0.0
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        self._v9_p_vac_now = np.where(emp, 1.0, 0.0)
        self._v9_exp_n_now = t_occ.astype(np.float64).copy()
        self._v9_latched_mask = emp.copy()
        low = np.where(emp, s_min, np.maximum(low, lo0))
        high = np.where(emp, s_max, np.minimum(high, hi0))
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        cur_t = self.previous_observed
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        self._v9_ahu_off[:] = False
        for ai, grp in enumerate(self.groups):
            if grp.size and bool(np.all(emp[grp])):
                if cur_t is not None and out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                    continue
                if (not is_fri) and cur_t is not None and out_now < self.V11_STARVED_AHU_OUT_K and self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= self.V11_STARVED_AHU_HP_MIN and float(np.min(cur_t[grp])) < self.V11_STARVED_AHU_FLOOR_K:
                    continue
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
        return low, high


class C2aOracleFullMildPolicy(C1OracleAftPolicy):
    """PURE DIAGNOSTIC CEILING: `C1_OracleAft` + causal present-time morning (`06:00-12:55`) mild setback
    (`lo-1.2 K, hi+1.5 K`) and empty-AHU shutoff on unarrived zones/AHUs."""

    name = "C2a_OracleFull_Mild"
    MORN_HEAT_RELAX_K = 1.2
    MORN_COOL_RELAX_K = 1.5
    MORN_MIN_OCC_FOR_RELAX = 4  # avoid 1/1 giant penalty at 06:00 when occ_total is tiny

    def _apply_afternoon_hmm_band(self, low, high, mode):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        t_occ = self._diag_occ_now
        if not (mode and not self._standby_all_off and t_occ is not None):
            return low, high
        hr = float(self.step_meta.get("hour", 0.0))
        if not (6.02 <= hr < 13.02):
            return low, high
        tot_occ = float(np.sum(t_occ))
        if tot_occ < self.MORN_MIN_OCC_FOR_RELAX:
            return low, high
        emp = t_occ <= 0.0
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        r_lo = lo0 - self.MORN_HEAT_RELAX_K
        r_hi = hi0 + self.MORN_COOL_RELAX_K
        self._v9_p_vac_now = np.where(emp, 1.0, 0.0)
        self._v9_exp_n_now = t_occ.astype(np.float64).copy()
        self._v9_latched_mask = emp.copy()
        low = np.where(emp, np.minimum(low, r_lo), low)
        high = np.where(emp, np.maximum(high, r_hi), high)
        cur_t = self.previous_observed
        if cur_t is not None:
            for ai, grp in enumerate(self.groups):
                if grp.size and bool(np.all(emp[grp])):
                    if float(np.min(cur_t[grp])) > r_lo + 0.15 and float(np.max(cur_t[grp])) < r_hi - 0.15:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
        return low, high


class C2bOracleFullDeepPolicy(C2aOracleFullMildPolicy):
    """PURE DIAGNOSTIC CEILING: `C1_OracleAft` + deep causal morning setback (`lo-3.5 K, hi+3.5 K`, `min_occ=2`)
    to bracket the FULL morning Bayes-risk curve!"""

    name = "C2b_OracleFull_Deep"
    MORN_HEAT_RELAX_K = 3.5
    MORN_COOL_RELAX_K = 3.5
    MORN_MIN_OCC_FOR_RELAX = 2


class C3PulseCoastFullBandPolicy(C1OracleAftPolicy):
    """PURE THERMODYNAMIC CEILING (on `C1_OracleAft`): Full-band `[294.15, 296.85 K]` (`2.7 K` battery!)
    AHU ON/OFF pulse-and-coast in BOTH heating (`T_dis=308.15 K`) & cooling (`sp=285 K`)!"""

    name = "C3_PulseCoast_FullBand"

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._pc_state = ["idle"] * na      # 'idle' | 'charge' | 'coast'
        self._pc_kind = [""] * na           # 'heat' | 'cool'
        self._pc_chg_steps = [0] * na
        self._pc_off_cnt = 0
        self._pc_chg_cnt = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not mode or self._standby_all_off:
            for ai in range(len(self._pc_state)):
                self._pc_state[ai] = "idle"
                self._pc_kind[ai] = ""
                self._pc_chg_steps[ai] = 0
        return low, high, mode

    def _pc_build_charge(self, group, air, cap, d_off, gain, target, act_mask, out_f, water, kind: str):
        rec = float(self.MAX_RECIRCULATION)
        if kind == "cool":
            sp = 285.0
            need = np.where(act_mask, np.maximum(air + d_off - target, 0.0) * 1000.0 / np.maximum(gain, 1e-3), 0.0)
            # Estimate flow needed at sp=285 K
            flow_req = np.where(act_mask, need / (self.AIR_CAPACITY * np.maximum(target - sp, 0.5)), 0.0)
            p_req = float(np.clip(self.DESIGN_PRESSURE * float(np.max(flow_req / np.maximum(cap, 0.01))) ** 2, 200.0, 380.0))
            avail = np.maximum(cap, 0.01) * math.sqrt(p_req / float(self.DESIGN_PRESSURE))
            damp = np.where(act_mask, np.clip(flow_req / avail, float(self.MIN_DAMPER), 1.0), float(self.MIN_DAMPER))
            flow = avail * damp
            f_sum = float(np.sum(flow))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            t_ret = float(np.dot(flow, air) / max(f_sum, 1e-9))
            sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
            g = flow * self.AIR_CAPACITY
            q = np.zeros_like(air)
            return dict(run=1, setpoint=sp, recirc=rec, pressure=p_req, damper=damp,
                        conductance=g, supply=np.full_like(air, sa), reheat=q)
        else:
            sp = 305.0
            t_dis = float(self.MAX_DISCHARGE_K)
            need = np.where(act_mask, np.maximum(target - air - d_off, 0.0) * 1000.0 / np.maximum(gain, 1e-3), 0.0)
            flow_req = np.where(act_mask, need / (self.AIR_CAPACITY * np.maximum(t_dis - target, 0.5)), 0.0)
            p_req = float(np.clip(self.DESIGN_PRESSURE * float(np.max(flow_req / np.maximum(cap, 0.01))) ** 2, 200.0, 380.0))
            avail = np.maximum(cap, 0.01) * math.sqrt(p_req / float(self.DESIGN_PRESSURE))
            damp = np.where(act_mask, np.clip(flow_req / avail, float(self.MIN_DAMPER), 1.0), float(self.MIN_DAMPER))
            flow = avail * damp
            f_sum = float(np.sum(flow))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            t_ret = float(np.dot(flow, air) / max(f_sum, 1e-9))
            sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
            g = flow * self.AIR_CAPACITY
            w_lim = float(self.WATER_VALVE_CAPACITY) * math.sqrt(20.0) * max(float(water) - sa, 0.0)
            a_lim = g * max(t_dis - sa, 0.0)
            q = np.where(act_mask, np.clip(need + g * np.maximum(target - sa, 0.0), 0.0, np.minimum(w_lim, a_lim)), 0.0)
            return dict(run=1, setpoint=sp, recirc=rec, pressure=p_req, damper=damp,
                        conductance=g, supply=np.full_like(air, sa), reheat=q)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q))
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        hr = float(self._cur_hour)
        if (
            not self.plan_mode
            or self._standby_all_off
            or self._v9_ahu_off[ai]
            or not (6.5 <= hr < float(self.end_hour) - 0.5)
            or not np.isfinite(outside)
        ):
            self._pc_state[ai] = "idle"
            return normal

        act = ~self._v9_latched_mask[group]
        if not np.any(act):
            self._pc_state[ai] = "idle"
            return normal

        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        t_off = air + d_off
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        out_f = float(outside)

        # Skip capacity-starved AHUs
        if normal["run"] and float(normal["pressure"]) > 320.0 and self._pc_state[ai] == "idle":
            return normal

        # Classify pure heating vs pure cooling
        if self._pc_state[ai] == "idle":
            if out_f < lo0 - 4.0 and normal["run"] and float(np.sum(normal["reheat"])) > 50.0:
                self._pc_kind[ai] = "heat"
            elif out_f > hi0 - 1.5 and normal["run"] and float(np.sum(normal["reheat"])) < 10.0:
                self._pc_kind[ai] = "cool"
            else:
                return normal

        kind = self._pc_kind[ai]
        off_choice = self._off(group, out_f)
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)

        def _replace(ch):
            self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
            del self._active_q[size:]
            del self._active_sa[size:]
            q = np.asarray(ch["reheat"], dtype=float)
            sa = np.asarray(ch["supply"], dtype=float)
            am = np.isfinite(q) & np.isfinite(sa) & (q > 10.0)
            if np.any(am):
                self.eb_active_reheat_w += float(np.sum(q[am]))
                self._active_q.append(q[am])
                self._active_sa.append(sa[am])
                self.eb_req_water_k = max(
                    self.eb_req_water_k,
                    float(np.max(sa[am] + q[am] / (self.WATER_VALVE_CAPACITY * math.sqrt(self.BOILER_TARGET_DP_BAR)) + self.BOILER_HEADROOM_K)),
                )
            if ch["run"]:
                self.required_water_target = max(self.required_water_target, self._required_target(group, temperature, free, low, max_flow, ch))
            return ch

        if kind == "cool":
            # Safety check: if already coasting, stay OFF until any active zone approaches hi0 - 0.12
            if self._pc_state[ai] == "coast":
                if float(np.max(t_off[act])) < hi0 - 0.12 and float(np.min(t_off[act])) > lo0 + 0.05:
                    self._pc_off_cnt += 1
                    return _replace(off_choice)
                # Trigger charge!
                self._pc_state[ai] = "charge"
                self._pc_chg_steps[ai] = 0

            if self._pc_state[ai] == "idle":
                if float(np.max(t_off[act])) < hi0 - 0.25 and float(np.min(t_off[act])) > lo0 + 0.05:
                    self._pc_state[ai] = "coast"
                    self._pc_off_cnt += 1
                    return _replace(off_choice)
                self._pc_state[ai] = "charge"
                self._pc_chg_steps[ai] = 0

            if self._pc_state[ai] == "charge":
                # Charge active zones toward lo0 + 0.40 K using sp = 285 K
                tgt = np.full_like(air, lo0 + 0.40)
                ch = self._pc_build_charge(group, air, cap, d_off, gain, tgt, act, out_f, water, "cool")
                self._pc_chg_steps[ai] += 1
                self._pc_chg_cnt += 1
                # Predict next step; if charged enough or hit 3 steps, transition to coast next step
                g_k = gain * 0.001
                pred = (air + d_off + g_k * (ch["conductance"] * ch["supply"])) / (1.0 + g_k * ch["conductance"])
                if self._pc_chg_steps[ai] >= 3 or float(np.min(pred[act])) <= lo0 + 0.55 or float(np.max(pred[act])) <= lo0 + 1.15:
                    self._pc_state[ai] = "coast"
                return _replace(ch)

        elif kind == "heat":
            if self._pc_state[ai] == "coast":
                if float(np.min(t_off[act])) > lo0 + 0.12 and float(np.max(t_off[act])) < hi0 - 0.05:
                    self._pc_off_cnt += 1
                    return _replace(off_choice)
                self._pc_state[ai] = "charge"
                self._pc_chg_steps[ai] = 0

            if self._pc_state[ai] == "idle":
                if float(np.min(t_off[act])) > lo0 + 0.25 and float(np.max(t_off[act])) < hi0 - 0.05:
                    self._pc_state[ai] = "coast"
                    self._pc_off_cnt += 1
                    return _replace(off_choice)
                self._pc_state[ai] = "charge"
                self._pc_chg_steps[ai] = 0

            if self._pc_state[ai] == "charge":
                tgt = np.full_like(air, hi0 - 0.40)
                ch = self._pc_build_charge(group, air, cap, d_off, gain, tgt, act, out_f, water, "heat")
                self._pc_chg_steps[ai] += 1
                self._pc_chg_cnt += 1
                g_k = gain * 0.001
                pred = (air + d_off + g_k * (ch["conductance"] * ch["supply"] + ch["reheat"])) / (1.0 + g_k * ch["conductance"])
                if self._pc_chg_steps[ai] >= 3 or float(np.max(pred[act])) >= hi0 - 0.55 or float(np.min(pred[act])) >= hi0 - 1.15:
                    self._pc_state[ai] = "coast"
                return _replace(ch)

        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["pc_off"] = int(self._pc_off_cnt)
        d["pc_chg"] = int(self._pc_chg_cnt)
        return d


class C4SlabPreCoolLatePrePolicy(V11ChampPolicy):
    """100% CAUSAL thermal-storage & prestart frontier test on top of `V11_Base`:
      (a) Pre-dawn deep slab pre-cooling (`01:30-05:10` to `291.0 K` desert / `292.5 K` tropical at `sp=285, P=200`),
          then coast OFF `05:10-05:55` so room air rebounds above `294.1 K` by `06:00` while slab stays chilled;
      (b) Tighter non-starved heating prestart (`V11_WAKE_INIT_H=1.80, MIN=0.80`) + strict evening night-flush OFF.
    """

    name = "C4_SlabPreCool_LatePre"
    V11_WAKE_INIT_H = 1.80
    V11_WAKE_MIN_H = 0.80
    V9_NF_EVENING = False

    def reset(self):
        super().reset()
        self._c4_precool_steps = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode or self._standby_all_off:
            return low, high, mode
        hr = float(self.step_meta.get("hour", 0.0))
        rem_h = float(self.step_meta.get("rem_to_start_h", 24.0))
        out = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        if not np.isfinite(out):
            return low, high, mode
        t_peak = self._peak_outside_est(out)
        # Pre-dawn deep slab cooling (01:30-05:10 on weekday mornings before hot/tropical days!)
        if (not self.weekend) and 0.85 <= rem_h <= 4.5 and t_peak >= 300.5 and out >= 294.5:
            # Target deep slab chill well below 294 K; stop at 05:10 (rem_h=0.85) so air warms >=294.1 by 06:00!
            deep_hi = 291.2 if t_peak >= 307.0 else 292.8
            # Ramp gently back up between 04:30 and 05:10 if air is too cold
            if rem_h < 1.3:
                deep_hi = max(deep_hi, 293.0)
            high = np.minimum(high, deep_hi)
            low = np.minimum(low, deep_hi - 3.0)
            self._c4_precool_steps += 1
        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["c4_pc"] = int(self._c4_precool_steps)
        return d


V12_CEILING_VARIANTS: dict[str, type] = {
    "V11_Base": V12XrayBasePolicy,
    "C1_OracleAft": C1OracleAftPolicy,
    "C2a_OracleFull_Mild": C2aOracleFullMildPolicy,
    "C2b_OracleFull_Deep": C2bOracleFullDeepPolicy,
    "C3_PulseCoast_FullBand": C3PulseCoastFullBandPolicy,
    "C4_SlabPreCool_LatePre": C4SlabPreCoolLatePrePolicy,
}
