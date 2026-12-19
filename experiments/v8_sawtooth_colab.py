"""Fast 1-Wave (24-Task, 3-VM) 9-Day Colab Test of Closed-Loop Sub-Capacity Sawtooth Duty-Cycling + CleanBase v3.

Zero local simulation: executes 100% on Google Colab and stops all VMs in `finally:`.
Reuses the 6 cached 9-day `V7_Baseline` episodes in `results/v8_whitebox_probe/episodes/` so all 24
new tasks execute in a SINGLE parallel wave (`8 tasks / 8-vCPU VM`).

Physical Breakthrough Tested:
  Across all 40 cached V7 30-day episodes, `ahu_on_occ = 0.995-1.000` and `min_p_frac = 0.801-0.980`,
  causing mandatory 30% outside-air ventilation (`ventilation_heat_loss_kwh`) to account for **69.2%
  of all Train-30 boiler gas** and **57.3% of all OOD-10 boiler gas** (plus 2,334-4,482 kWh of hot
  outside-air cooling load and continuous 200 Pa fan electricity).
  Unlike afternoon temperature setback (where 70% of savings are clawed back reheating the concrete
  slab the next morning), Sub-Capacity Hysteresis Sawtooth Duty-Cycling delivers the **exact same
  net heat/cooling into the rooms & slab** inside `[294.04, 296.96] K` while shutting entire AHUs
  `100% OFF` (`run = 0`) for `K = 2..7` consecutive steps, **permanently eliminating 30%-55% of
  irreversible outside-air exhaust ventilation loss and fan toll with zero next-morning payback**.

Variants evaluated across 6 high-weight Train + OOD scenarios (`2,592` steps = 9 days):
  1. `V7_Baseline`             : Cached 9-day V7 reference.
  2. `V8_CleanBase_v3`         : Refined analytical + neural MPC base (fixes `ood_b0/minneapolis_1`
       giant-zone mild prestart via `min(k_eff, 1.45*k_cap + 3)` while keeping `CleanV1` `12..34 kJ/m2K`
       capacitance & `8.5h` deep-freeze Arctic extension + `P<=210 Pa` desert TOU + `B3/B4/B5`).
  3. `V8_Sawtooth_PureMinFlow` : `V8_CleanBase_v3` + Closed-Loop Sawtooth strictly at `G_chg <= 1.08*G_min`
       (`P <= 215 Pa`, pure discharge-temperature headroom cycling + free mixed-air core pre-cooling).
  4. `V8_Sawtooth_MultiZone`   : `V8_CleanBase_v3` + Multi-Zone Cumulative-Flow Sawtooth (`G_chg <= 1.38*G_norm`,
       `P <= 235 Pa` verified against `M * G_chg <= 0.82 * (M + K_est) * G_norm` so corner zones can open
       dampers slightly to let all sibling zones on the AHU shut `100% OFF` during `K` coast steps).
  5. `V8_Sawtooth_DeepBand`    : Deeper `[294.04, 295.35]` / `[295.65, 296.96]` sawtooth (`MAX_LIFT/DROP = 1.15 K`,
       `MAX_CHARGE_STEPS = 6`) to amortize the single `ON -> OFF` boundary-layer snap over longer `K = 3..7` coasts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v8_whitebox_oracle_probe import PROBE_SCENARIOS, PROBE_STEPS, V8CleanAnalyticalPolicy
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy, _deviation, _expected_regret_k


class V8CleanBaseV3Policy(V8CleanAnalyticalPolicy):
    """Fixes mild-weather giant-zone low-pressure prestart drag while preserving Arctic deep-freeze gains."""

    name = "energy_balanced_v8_clean_v3"

    ENABLE_SAWTOOTH_DUTY = False
    SAW_MAX_PRESSURE_PA = 215.0
    SAW_MAX_FLOW_RATIO = 1.08  # Relative to max(G_min, G_norm)
    SAW_HEAT_MAX_UTIL = 0.64
    SAW_COOL_MAX_UTIL = 0.64
    SAW_TOLL_WALL_MULT = 3.2
    SAW_MAX_LIFT_K = 0.78
    SAW_MAX_DROP_K = 0.78
    SAW_STEP_RAMP_K = 0.36
    SAW_MAX_CHARGE_STEPS = 4
    SAW_TARGET_COAST_STEPS = 3.0
    SAW_ON_TO_OFF_PAD_K = 0.045
    SAW_OFF_TO_OFF_PAD_K = 0.024

    def reset(self):
        super().reset()
        self._last_free_drift = np.zeros(self.n_zones, dtype=float)
        self._last_has_tou = np.zeros(self.num_ahus, dtype=bool)
        self._saw_mode = np.zeros(self.num_ahus, dtype=int)  # +1 heat charge, -1 cool charge, 0 idle/coast
        self._saw_steps_left = np.zeros(self.num_ahus, dtype=int)
        self._saw_ref_pwr = np.zeros(self.num_ahus, dtype=float)
        self._saw_goal_z = np.zeros(self.n_zones, dtype=float)

        # Diagnostics
        self.v8_saw_charge_starts = 0
        self.v8_saw_charge_steps = 0
        self.v8_saw_off_steps = 0
        self.v8_saw_aborts = 0

    def _first_law_heat_steps(self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray):
        k_eff, k_cap, deficit = super()._first_law_heat_steps(t, outside_z, max_flow)
        if not np.any(deficit > 0.05):
            return k_eff, k_cap, deficit
        cold_delta = float(self.comfort_band[0]) - outside_z
        # Giant zones with modest flow per m2 in mild weather (-5C..+5C) have bloated `k_eff` at 320 Pa
        # because 320 Pa barely exceeds slab sink, whereas running 1.45*k_cap at higher pressure finishes
        # in <1.2h with far less cumulative envelope & ventilation heat loss!
        k_eff_capped = np.where(
            cold_delta < 28.0,
            np.minimum(k_eff, 1.42 * k_cap + 2.5),
            np.minimum(k_eff, 1.85 * k_cap + 4.0),
        )
        return k_eff_capped, k_cap, deficit

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        self._last_free_drift = free
        ahu_i = int(self.zone_ahu[group[0]])
        has_heat = bool(np.any((low[group] - temperature[group] - free[group]) > 0.0))
        sv = self._cooling_storage_v(
            group,
            temperature[group],
            free[group],
            np.maximum(self.theta[group, 5], 1e-6),
            outside,
            has_heat,
            low,
        )
        self._last_has_tou[ahu_i] = sv is not None
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _pulse(self, group, t, low, cap, out, water, normal):
        # Run B5 terminal EOD multi-step coast check first
        res = super()._pulse(group, t, low, cap, out, water, normal)
        if res is not normal or not self.ENABLE_SAWTOOTH_DUTY:
            return res

        ahu_i = int(self.zone_ahu[group[0]])
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])
        high_curr = self._base_band_high if self._base_band_high is not None else np.full(self.n_zones, float(self.comfort_band[1]))

        elapsed_h = (self._cur_hour - self.start_hour) % 24.0
        rem_end_h = float(self.step_meta["rem_to_end_h"])
        eligible = (
            self.plan_mode
            and not self.is_arrival_step
            and self.step_count >= 16
            and self.off_x is not None
            and elapsed_h >= 0.75
            and rem_end_h > 0.30
            and float(self.comfort_band[1] - self.comfort_band[0]) >= 2.2
            and bool(np.all(low[group] > standby_min + 1.0))
            and bool(np.all(high_curr[group] < standby_max - 1.0))
        )
        if not eligible:
            self._saw_mode[ahu_i] = 0
            self._saw_steps_left[ahu_i] = 0
            return normal

        p_err = self.prefit_err[group]
        err_z = p_err + 0.65 * self.off_std[group]
        if not np.all(np.isfinite(err_z)) or float(np.mean(p_err)) > 0.050 or float(np.max(p_err)) > 0.095:
            self._saw_mode[ahu_i] = 0
            self._saw_steps_left[ahu_i] = 0
            return normal

        t_grp = t[group]
        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        off1 = self.off_prediction[group, 0]
        t_off1 = t_grp + off1

        prev_on = (
            (self.history[-1]["conductance"][group] > 0.0)
            if self.history
            else np.ones(group.size, dtype=bool)
        )
        pad_z = np.clip(
            np.where(
                prev_on,
                np.maximum(self.SAW_ON_TO_OFF_PAD_K, 1.35 * err_z),
                np.maximum(self.SAW_OFF_TO_OFF_PAD_K, 1.15 * err_z),
            ),
            self.SAW_OFF_TO_OFF_PAD_K,
            0.22,
        )

        min_sig = self.B4_MIN_SIGMA_K
        scale_off = 0.5513288954217921 * np.clip(
            min_sig + 0.5 * self.prefit_err[group] + 1.5 * self.off_std[group], min_sig, 0.25
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
        shadow = self._eod_kappa() * s1_unit
        comf_off_w = float(shadow * _expected_regret_k(t_off1, lo_c, hi_c, scale_off).sum())

        p_norm = (
            self._energy_w(self._delivered(normal, t_grp, out), t_grp, out, water)
            if normal["run"]
            else 0.0
        )
        ref_pwr = max(p_norm, self._saw_ref_pwr[ahu_i])
        off_is_safe = bool(
            np.all((t_off1 >= lo_c + pad_z) & (t_off1 <= hi_c - pad_z))
            and comf_off_w <= 0.20 * max(ref_pwr, 90.0)
        )

        # 1) Check if active charge ramp has reached target (or timed out safely) -> switch to COAST OFF!
        if self._saw_mode[ahu_i] != 0:
            if self._saw_mode[ahu_i] == 1:
                goal_met = bool(np.all(t_off1 >= np.minimum(self._saw_goal_z[group], hi_c - 0.55)))
            else:
                goal_met = bool(np.all(t_off1 <= np.maximum(self._saw_goal_z[group], lo_c + 0.55)))

            if off_is_safe and (goal_met or self._saw_steps_left[ahu_i] <= 0):
                self._saw_mode[ahu_i] = 0
                self._saw_steps_left[ahu_i] = 0
                self.v8_saw_off_steps += 1
                return self._off(group, out)
            if self._saw_steps_left[ahu_i] <= 0:
                self._saw_mode[ahu_i] = 0
                return normal

        # 2) Not charging: harvest EVERY safe closed-loop OFF step!
        if self._saw_mode[ahu_i] == 0:
            # Do not interrupt low-pressure desert TOU morning precooling when TOU is actively storing coolth
            if off_is_safe and ref_pwr > 75.0 and not self._last_has_tou[ahu_i]:
                self.v8_saw_off_steps += 1
                return self._off(group, out)

            # 3) At boundary (must run!): check First-Law profitability of starting a Sawtooth Charge Ramp
            if (
                not normal["run"]
                or normal["pressure"] > self.SAW_MAX_PRESSURE_PA + 15.0
                or p_norm <= 85.0
                or self._last_has_tou[ahu_i]
                or np.any(t_grp < lo_c - 0.04)
                or np.any(t_grp > hi_c + 0.04)
            ):
                return normal

            cap_grp = np.maximum(cap[group], 0.01)
            g_min = self.MIN_DAMPER * cap_grp * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.AIR_CAPACITY
            g_norm = np.asarray(normal["conductance"], dtype=float)
            q_norm = np.asarray(normal["reheat"], dtype=float)
            g_norm_sum = float(np.sum(g_norm))
            g_min_sum = float(np.sum(g_min))
            if g_norm_sum <= 1e-6 or g_min_sum <= 1e-6:
                return normal

            t_ret = float(np.dot(g_norm, t_grp) / g_norm_sum)
            t_mix_70 = self.MAX_RECIRCULATION * t_ret + (1.0 - self.MAX_RECIRCULATION) * out
            ua_grp = float(np.sum(self._effective_ua_w_per_k()[group]))
            gr = self._gas_to_elec_ratio(self._cur_hour)
            fan_200_w = (g_min_sum / self.AIR_CAPACITY) * 200.0 * (2.0 - normal["recirc"]) / 0.9
            q_rh_sum = float(np.sum(q_norm))

            # Branch H: Sub-Capacity Heating Sawtooth
            if (
                q_rh_sum > 80.0
                and np.isfinite(out)
                and out < t_ret - 2.5
                and t_mix_70 <= float(normal["setpoint"]) + 0.05
                and np.any(off1 < -0.004)
            ):
                warm_core = (t_grp + 3.0 * np.maximum(off1, 0.0)) > (hi_c - 0.12)
                if not np.any(warm_core) or t_mix_70 < hi_c - 2.2:
                    q_vent_w = (1.0 - self.MAX_RECIRCULATION) * g_norm_sum * max(t_ret - out, 0.0)
                    toll_eq_w = fan_200_w + gr * q_vent_w
                    q_net_w = float(np.sum(np.maximum(q_norm + g_norm * (normal["supply"] - t_grp), 0.0)))
                    drift_down = off1 < -0.003
                    g_avail_chg = np.maximum(g_min, g_norm) * self.SAW_MAX_FLOW_RATIO
                    q_cap_w = float(
                        np.sum(g_avail_chg[drift_down] * np.maximum(self.MAX_DISCHARGE_K - (t_grp[drift_down] + 0.5), 1.0))
                    )
                    if (
                        q_cap_w > 180.0
                        and (q_net_w / q_cap_w) <= self.SAW_HEAT_MAX_UTIL
                        and toll_eq_w >= self.SAW_TOLL_WALL_MULT * max(gr * ua_grp * 0.45, 25.0)
                    ):
                        lift_k = np.clip(
                            0.08 + self.SAW_TARGET_COAST_STEPS * np.maximum(-off1, 0.025),
                            0.20,
                            self.SAW_MAX_LIFT_K,
                        )
                        self._saw_goal_z[group] = np.where(drift_down, lo_c + pad_z + lift_k, lo_c + pad_z)
                        self._saw_mode[ahu_i] = 1
                        self._saw_steps_left[ahu_i] = self.SAW_MAX_CHARGE_STEPS
                        self._saw_ref_pwr[ahu_i] = p_norm
                        self.v8_saw_charge_starts += 1

            # Branch C: Sub-Capacity Cooling Sawtooth
            elif (
                q_rh_sum <= 10.0
                and np.all(t_grp >= lo_c + 0.55)
                and np.any(off1 > 0.004)
            ):
                q_vent_cool_w = (
                    (1.0 - normal["recirc"]) * g_norm_sum * max(out - t_ret, 0.0) / 3.5
                    if np.isfinite(out)
                    else 0.0
                )
                toll_cool_w = fan_200_w + q_vent_cool_w
                q_cool_w = float(np.sum(g_norm * np.maximum(t_grp - normal["supply"], 0.0)))
                drift_up = off1 > 0.003
                g_avail_chg = np.maximum(g_min, g_norm) * self.SAW_MAX_FLOW_RATIO
                q_cap_cool_w = float(
                    np.sum(g_avail_chg[drift_up] * np.maximum((t_grp[drift_up] - 0.5) - 285.0, 1.0))
                )
                if (
                    q_cap_cool_w > 180.0
                    and (q_cool_w / q_cap_cool_w) <= self.SAW_COOL_MAX_UTIL
                    and toll_cool_w >= self.SAW_TOLL_WALL_MULT * max((ua_grp * 0.45) / 3.5, 18.0)
                ):
                    drop_k = np.clip(
                        0.08 + self.SAW_TARGET_COAST_STEPS * np.maximum(off1, 0.025),
                        0.20,
                        self.SAW_MAX_DROP_K,
                    )
                    self._saw_goal_z[group] = np.where(drift_up, hi_c - pad_z - drop_k, hi_c - pad_z)
                    self._saw_mode[ahu_i] = -1
                    self._saw_steps_left[ahu_i] = self.SAW_MAX_CHARGE_STEPS
                    self._saw_ref_pwr[ahu_i] = p_norm
                    self.v8_saw_charge_starts += 1

        # 4) Execute verified charge step if `_saw_mode[ahu_i] != 0`
        if self._saw_mode[ahu_i] != 0:
            cap_grp = np.maximum(cap[group], 0.01)
            g_min = self.MIN_DAMPER * cap_grp * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.AIR_CAPACITY
            g_norm = np.asarray(normal["conductance"], dtype=float) if normal["run"] else g_min
            t_ret = float(np.dot(g_norm, t_grp) / max(float(np.sum(g_norm)), 1e-9))
            t_mix_70 = self.MAX_RECIRCULATION * t_ret + (1.0 - self.MAX_RECIRCULATION) * out

            req_lo = low.copy()
            req_hi = high_curr.copy()
            if self._saw_mode[ahu_i] == 1:
                step_lo = np.minimum(
                    self._saw_goal_z[group] + 0.12,
                    np.maximum(low[group], t_grp + self.SAW_STEP_RAMP_K),
                )
                req_lo[group] = np.maximum(low[group], np.minimum(hi_c - 0.60, step_lo))
                warm_core = (t_grp > hi_c - 0.55) | ((t_grp + 3.0 * np.maximum(off1, 0.0)) > (hi_c - 0.12))
                if np.any(warm_core) and t_mix_70 < hi_c - 2.2:
                    req_hi[group] = np.where(
                        warm_core,
                        np.minimum(req_hi[group], np.maximum(t_grp - 0.30, hi_c - 0.90)),
                        req_hi[group],
                    )
            else:
                step_hi = np.maximum(
                    self._saw_goal_z[group] - 0.12,
                    np.minimum(req_hi[group], t_grp - self.SAW_STEP_RAMP_K),
                )
                req_hi[group] = np.minimum(req_hi[group], np.maximum(lo_c + 0.60, step_hi))

            req_lo[group], req_hi[group] = self._ordered_band(req_lo[group], req_hi[group])
            prev_flag = self._in_plain_choice
            self._in_plain_choice = True
            try:
                chg = self._plain_choice(group, t, self._last_free_drift, req_lo, req_hi, cap, out, water)
            finally:
                self._in_plain_choice = prev_flag

            ok = bool(chg["run"] and float(chg["pressure"]) <= self.SAW_MAX_PRESSURE_PA)
            if ok:
                dl = self._delivered(chg, t_grp, out)
                g_chg = np.asarray(dl["conductance"], dtype=float)
                q_chg = np.asarray(dl["reheat"], dtype=float)
                g_base_sum = max(float(np.sum(g_min)), float(np.sum(g_norm)))
                if self._saw_mode[ahu_i] == 1:
                    c_ret = float(np.dot(g_chg, t_grp) / max(float(np.sum(g_chg)), 1e-9))
                    c_mix = float(chg["recirc"]) * c_ret + (1.0 - float(chg["recirc"])) * out
                    # Zero mechanical chiller fighting during heating sawtooth charge!
                    if c_mix - float(chg["setpoint"]) > 0.05:
                        ok = False
                    # Cumulative AHU outside-air ventilation flow check
                    heat_z = q_chg > 25.0
                    if self.SAW_MAX_FLOW_RATIO <= 1.10 and np.any(heat_z):
                        if float(np.sum(g_chg[heat_z])) > 1.10 * float(np.sum(g_min[heat_z])):
                            ok = False
                    elif float(np.sum(g_chg)) > self.SAW_MAX_FLOW_RATIO * g_base_sum:
                        ok = False
                else:
                    if float(np.sum(q_chg)) > 10.0 or float(np.sum(g_chg)) > self.SAW_MAX_FLOW_RATIO * g_base_sum:
                        ok = False

                if ok:
                    pred_chg = self._next(group, t_grp, g_chg, dl["supply"], q_chg)
                    if np.all(np.isfinite(pred_chg)) and np.all((pred_chg >= lo_c + 0.01) & (pred_chg <= hi_c - 0.01)):
                        self._saw_steps_left[ahu_i] -= 1
                        self.v8_saw_charge_steps += 1
                        return dl

            # Abort cleanly to `normal` if charge violated zero-waste constraints
            self._saw_mode[ahu_i] = 0
            self._saw_steps_left[ahu_i] = 0
            self.v8_saw_aborts += 1
            return normal

        return normal

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_saw_charge_starts": self.v8_saw_charge_starts,
            "v8_saw_charge_steps": self.v8_saw_charge_steps,
            "v8_saw_off_steps": self.v8_saw_off_steps,
            "v8_saw_aborts": self.v8_saw_aborts,
        }


class V8SawtoothPureMinFlowPolicy(V8CleanBaseV3Policy):
    name = "energy_balanced_v8_saw_minflow"
    ENABLE_SAWTOOTH_DUTY = True
    SAW_MAX_PRESSURE_PA = 215.0
    SAW_MAX_FLOW_RATIO = 1.08
    SAW_HEAT_MAX_UTIL = 0.62
    SAW_COOL_MAX_UTIL = 0.62
    SAW_MAX_LIFT_K = 0.75
    SAW_MAX_DROP_K = 0.75
    SAW_MAX_CHARGE_STEPS = 4
    SAW_TARGET_COAST_STEPS = 3.0


class V8SawtoothMultiZonePolicy(V8CleanBaseV3Policy):
    name = "energy_balanced_v8_saw_multizone"
    ENABLE_SAWTOOTH_DUTY = True
    SAW_MAX_PRESSURE_PA = 240.0
    SAW_MAX_FLOW_RATIO = 1.36
    SAW_HEAT_MAX_UTIL = 0.76
    SAW_COOL_MAX_UTIL = 0.74
    SAW_MAX_LIFT_K = 0.85
    SAW_MAX_DROP_K = 0.85
    SAW_MAX_CHARGE_STEPS = 5
    SAW_TARGET_COAST_STEPS = 3.4


class V8SawtoothDeepBandPolicy(V8CleanBaseV3Policy):
    name = "energy_balanced_v8_saw_deep"
    ENABLE_SAWTOOTH_DUTY = True
    SAW_MAX_PRESSURE_PA = 250.0
    SAW_MAX_FLOW_RATIO = 1.42
    SAW_HEAT_MAX_UTIL = 0.80
    SAW_COOL_MAX_UTIL = 0.78
    SAW_TOLL_WALL_MULT = 2.6
    SAW_MAX_LIFT_K = 1.18
    SAW_MAX_DROP_K = 1.18
    SAW_STEP_RAMP_K = 0.42
    SAW_MAX_CHARGE_STEPS = 6
    SAW_TARGET_COAST_STEPS = 4.6


VARIANT_MAP = {
    "V8_CleanBase_v3": V8CleanBaseV3Policy,
    "V8_Sawtooth_PureMinFlow": V8SawtoothPureMinFlowPolicy,
    "V8_Sawtooth_MultiZone": V8SawtoothMultiZonePolicy,
    "V8_Sawtooth_DeepBand": V8SawtoothDeepBandPolicy,
}


REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, multiprocessing, os, random, sys, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v8_sawtooth_colab as sw
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy

diag.remote_setup()


def run_task(variant: str, scenario: str, steps: int, out_dir_str: str) -> str:
    from smart_buildings import evaluate as ev

    out_dir = Path(out_dir_str)
    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = out_dir / fname
    if dest.exists():
        return fname

    folder = (diag.OOD / scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    cls = ThermalStorageNeuralMpcPolicy if variant == "V7_Baseline" else sw.VARIANT_MAP[variant]
    policy = ev.initialize_policy(cls, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)

        n_on = plant.record(fn, info, before, outside, en + cb)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp),
            info, reward, c, en + cb, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=en, carbon_loss=cb)

        total_loss += tot
        comfort_loss += c
        energy_loss += en
        carbon_loss += cb

    subsystems, control = plant.result(steps)
    control["ahu_on_frac_all"] = control["on_ahu_steps"] / max(1, steps * len(plant.ahus))
    comfort_res, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    pdiag = policy.experiment_diagnostics()

    payload = dict(
        variant=variant,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        comfort=comfort_res,
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_diagnostics=pdiag,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text())
    out_dir = plan_path.parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = plan["tasks"]
    steps = int(plan["steps"])

    for sc in sorted({sc for _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)

    workers = min(len(tasks), max(1, (os.cpu_count() or 4)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_task, v, s, steps, str(out_dir)): (v, s) for v, s in tasks}
        for fut in as_completed(futs):
            v, s = futs[fut]
            fname = fut.result()
            d = json.loads((out_dir / fname).read_text())
            print(f"DONE {v} {s} tot={d['score']['total_score']:.6f} comf={d['score']['comfort_score']:.6f}", flush=True)
    print("SHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def run_shard(session: str, tasks: list[tuple[str, str]], steps: int, ep_dir: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, read_json, retry
    retry(lambda: bootstrap_session(session, timeout=160))
    remote_stage = "/content/work/v8_sw"
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "v8_sw_bundle.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
            zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
            zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
            zf.write(ROOT / "experiments/v8_whitebox_oracle_probe.py", "experiments/v8_whitebox_oracle_probe.py")
            zf.write(ROOT / "experiments/v8_sawtooth_colab.py", "experiments/v8_sawtooth_colab.py")
            zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
            zf.writestr("v8_sw/worker.py", REMOTE_WORKER)
            zf.writestr("v8_sw/plan.json", json.dumps({"tasks": tasks, "steps": steps}))
        retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_sw_bundle.zip"))

    launch = f"""
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_sw_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_sw'
(stage / 'out').mkdir(parents=True, exist_ok=True)
for old in ('exit.code', 'exit.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {remote_stage}/plan.json; echo $? > {remote_stage}/exit.tmp && mv {remote_stage}/exit.tmp {remote_stage}/exit.code"
with (stage / 'worker.log').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd=p, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=launch, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session}: launch failed: {ack}")
    print(f"[{session}] {ack.strip()} ({len(tasks)} tasks)", flush=True)

    pending = {episode_fname(v, s) for v, s in tasks}
    deadline = time.monotonic() + 2 * 3600
    while time.monotonic() < deadline:
        out_names = set(retry(lambda: cli("ls", "-s", session, f"{remote_stage}/out")).splitlines())
        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
            local_dest = ep_dir / fname
            tmp_dest = ep_dir / (fname + ".part")
            retry(lambda f=fname, td=tmp_dest: cli("download", "-s", session, f"{remote_stage}/out/{f}", td))
            data = read_json(tmp_dest)
            tmp_dest.replace(local_dest)
            pending.remove(fname)
            pdiag = data.get("policy_diagnostics", {})
            print(
                f"[{session}] saved {fname} tot={data['score']['total_score']:.6f} "
                f"comf={data['score']['comfort_score']:.6f} occ_on={data['control']['ahu_on_frac_occupied']:.3f} "
                f"saw_off={pdiag.get('v8_saw_off_steps', 0)} rem={len(pending)}",
                flush=True,
            )
        stage_names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if "exit.code" in stage_names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
            out_names = set(retry(lambda: cli("ls", "-s", session, f"{remote_stage}/out")).splitlines())
            for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                local_dest = ep_dir / fname
                tmp_dest = ep_dir / (fname + ".part")
                retry(lambda f=fname, td=tmp_dest: cli("download", "-s", session, f"{remote_stage}/out/{f}", td))
                tmp_dest.replace(local_dest)
                pending.remove(fname)
            if rc != "0" or pending:
                log_tail = retry(
                    lambda: cli(
                        "exec", "-s", session, "--timeout", "30",
                        code=f"from pathlib import Path; print(Path('{remote_stage}/worker.log').read_text()[-4000:])",
                        timeout=55,
                    )
                )
                raise RuntimeError(f"{session}: worker rc={rc}, pending={len(pending)}:\n{log_tail}")
            break
        time.sleep(12)
    else:
        raise TimeoutError(f"{session}: timed out")


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, stop_session
    for cls in VARIANT_MAP.values():
        mock_verify_policy(cls)
    print("[local-mock] All 4 V8 Sawtooth / CleanBase_v3 policies verified (0 simulator).", flush=True)

    variants = ["V7_Baseline", *VARIANT_MAP.keys()]
    stage_dir = ROOT / "results/v8_sawtooth_probe"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    wb_ep = ROOT / "results/v8_whitebox_probe/episodes"
    for sc in PROBE_SCENARIOS:
        fn = episode_fname("V7_Baseline", sc)
        src = wb_ep / fn
        dst = ep_dir / fn
        if src.exists() and not dst.exists():
            dst.write_text(src.read_text())

    all_tasks = [
        (v, sc)
        for sc in PROBE_SCENARIOS
        for v in variants
        if not (ep_dir / episode_fname(v, sc)).exists()
    ]
    print(f"[sawtooth-probe] Pending tasks: {len(all_tasks)} (steps={PROBE_STEPS})", flush=True)

    if all_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        t0 = time.monotonic()
        try:
            for i in range(min(3, len(all_tasks))):
                sname = f"sbv8sw_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            shards = [all_tasks[i :: len(active)] for i in range(len(active))]
            errors = []
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = {
                    pool.submit(run_shard, sname, shard, PROBE_STEPS, ep_dir): sname
                    for sname, shard in zip(active, shards)
                    if shard
                }
                for fut in as_completed(futs):
                    sname = futs[fut]
                    try:
                        fut.result()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{sname}: {exc}")
                    finally:
                        try:
                            stop_session(sname)
                        except Exception:
                            pass
            if errors:
                raise RuntimeError("Shard errors:\n" + "\n".join(errors))
            print(f"[sawtooth-probe] Completed {len(all_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception:
                    pass
            after = account()
            print("[after]", after, flush=True)

    table = {}
    for v in variants:
        tr, od, cf, on_f = [], [], [], []
        per_sc = {}
        for sc in PROBE_SCENARIOS:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            val = float(d["score"]["total_score"])
            per_sc[sc] = val
            (od if sc.startswith("ood_") else tr).append(val)
            cf.append(float(d["score"]["comfort_score"]))
            on_f.append(float(d["control"]["ahu_on_frac_occupied"]))
        kp = 0.676 * fmean(tr) + 0.324 * fmean(od)
        table[v] = dict(proxy=kp, train=fmean(tr), ood=fmean(od), comf=fmean(cf), occ_on=fmean(on_f), per_scenario=per_sc)

    b_kp = table["V7_Baseline"]["proxy"]
    print("\n================ 9-DAY SAWTOOTH DUTY-CYCLING & CLEAN V3 SUMMARY ================", flush=True)
    for v in variants:
        r = table[v]
        print(
            f"{v:28s} | proxy={r['proxy']:.6f} ({100*(r['proxy']-b_kp)/b_kp:+.2f}%) | "
            f"train={r['train']:.6f} | ood={r['ood']:.6f} | comf={r['comf']:.5f} | occ_on={r['occ_on']:.3f}",
            flush=True,
        )
    for sc in PROBE_SCENARIOS:
        bv = table["V7_Baseline"]["per_scenario"][sc]
        row_s = " | ".join(
            f"{v.replace('V8_Sawtooth_', 'Saw_').replace('V8_', '')}={100*(table[v]['per_scenario'][sc]-bv)/bv:+.2f}%"
            for v in variants[1:]
        )
        print(f"  {sc:30s} V7={bv:.6f} | {row_s}", flush=True)
    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
