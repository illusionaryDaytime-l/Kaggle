"""Phase 8A: True Full-Action-Space Differentiable Trajectory Lower-Bound &
Multi-Zone Coupled-PDE Structural Bottleneck Probe on Colab.

Runs 100% on 3 `--high-mem` Google Colab VMs (STRICT ZERO local simulation!) across
8 disjoint `Train-30` + `OD10` scenarios (5 winter heating + 3 cooling, ZERO `Eval-18`):
  - Winter (5): ood_b4/fairbanks_1, ood_b0/minneapolis_1, building_train_1/fairbanks_1,
                building_train_8/fairbanks_8, ood_b2/denver_1
  - Cooling (3): ood_b0/phoenix_5, building_train_1/phoenix_5, ood_b4/singapore_5

For each scenario, rolls `G1_nm` (`V16G1OptimalEconFlushNoMemPolicy`) forward 10 days
(`2,880` steps) and branches `_deepcopy_env` at 3 representative workday checkpoints
(1 post-weekend Monday soak + 2 regular Tue-Thu workdays, skipping US federal holidays):
  - Winter checkpoints (`19:00` evening before workday, `288` steps = `24h`):
      BASE_G1, OPT_BPTT_CAUSAL_CL, OPT_BPTT_EXACTW_CL,
      W_pde_shoot, W_starved_floor, W_starved_nbr, W_pde_plus_nbr, W_rh_mpc
  - Cooling checkpoints (`00:00` of workday, `360` steps = `30h`):
      BASE_G1, OPT_BPTT_CAUSAL_CL, OPT_BPTT_EXACTW_CL,
      C_pre_1.5, C_pre_2.5, C_pre_4.0, C_pde_shoot, C_rh_mpc

Writes `/home/l/D/Kaggle/results/v16_true_optimal_probe/summary.json`.
Always tears down all Colab VMs in `finally:`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import launch_bg_job
from experiments.run_v16_screen_colab import _bundle_zip, _safe_wait_bg_job
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm

WINTER_SCENARIOS: list[str] = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
    "ood_b2/denver_1",
]

COOLING_SCENARIOS: list[str] = [
    "ood_b0/phoenix_5",
    "building_train_1/phoenix_5",
    "ood_b4/singapore_5",
]

DEFAULT_SCENARIOS: list[str] = WINTER_SCENARIOS + COOLING_SCENARIOS

REMOTE_PROBE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy, json, math, multiprocessing, os, random, sys, time, types
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_p8a"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _deepcopy_env(env_base):
    """Deep-copy HybridActionEnvironment while sharing immutable SuperLU & weather controller."""
    memo = {}
    sim = env_base.building.simulator
    slv = getattr(sim, "_solver", None)
    if slv is not None:
        fac = getattr(slv, "_factorization", None)
        if fac is not None:
            memo[id(fac)] = fac
    wc = getattr(sim, "_weather_controller", None)
    if wc is not None:
        memo[id(wc)] = wc
    return copy.deepcopy(env_base, memo)


def _zone_temps_ordered(sim, policy) -> np.ndarray:
    tmap = sim.building.get_zone_average_temps()
    out = np.empty(policy.n_zones, dtype=np.float64)
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(tmap[rname])
    return out


def _inv_norm(policy, name: str, norm_v, lo: float, hi: float):
    cache = getattr(policy, "_action_norm_cache", {})
    params = cache.get((name, lo, hi))
    if params is not None:
        lo_n, out_lo, _, span, denom = params
        return lo_n + (np.asarray(norm_v, dtype=np.float64) - out_lo) * denom / max(span, 1e-12)
    an = getattr(policy, "action_norm", {}) or {}
    spec = an.get(name) or next((v for k, v in an.items() if str(k).endswith(name)), None)
    if spec:
        lo_n = float(spec.get("min_native_value", lo))
        hi_n = float(spec.get("max_native_value", hi))
        out_lo = float(spec.get("min_normalized_value", -1.0))
        out_hi = float(spec.get("max_normalized_value", 1.0))
        return lo_n + (np.asarray(norm_v, dtype=np.float64) - out_lo) * (hi_n - lo_n) / max(out_hi - out_lo, 1e-12)
    return lo + 0.5 * (np.asarray(norm_v, dtype=np.float64) + 1.0) * (hi - lo)


def _decode_action(policy, raw: dict) -> dict:
    cont = np.asarray(raw["continuous_action"], dtype=np.float32).astype(np.float64)
    disc = np.asarray(raw["discrete_action"], dtype=np.int32)
    n_ahu = policy.num_ahus
    run = disc[:n_ahu].astype(np.float64)
    pump_run = int(disc[-1]) if disc.size > n_ahu else 0
    sp = np.array([
        float(_inv_norm(policy, f"{policy.ahu_ids[i]}_supply_air_temperature_setpoint", cont[policy.temp_indices[i]], 285.0, 305.0))
        for i in range(n_ahu)
    ], dtype=np.float64)
    p_ahu = np.array([
        float(_inv_norm(policy, f"{policy.ahu_ids[i]}_supply_air_static_pressure_setpoint", cont[policy.pressure_indices[i]], 0.0, 2000.0))
        for i in range(n_ahu)
    ], dtype=np.float64)
    rec = np.array([
        float(_inv_norm(policy, f"{policy.ahu_ids[i]}_recirculation_percentage_command", cont[policy.recirculation_indices[i]], 0.0, 1.0))
        for i in range(n_ahu)
    ], dtype=np.float64)
    damp = np.asarray(_inv_norm(policy, "supply_air_damper_percentage_command", cont[policy.damper_indices], 0.0, 1.0), dtype=np.float64)
    valve = np.asarray(_inv_norm(policy, "reheat_valve_percentage_command", cont[policy.valve_indices], 0.0, 1.0), dtype=np.float64)
    tw_sp = (
        float(_inv_norm(policy, "supply_water_temperature_setpoint", cont[policy.water_indices[0]], 310.0, 350.0))
        if policy.water_indices else 310.0
    )
    dp_w = (
        float(_inv_norm(policy, "differential_pressure_setpoint", cont[policy.pressure_indices[-1]], 0.0, 20.0))
        if len(policy.pressure_indices) > n_ahu else 0.0
    )
    return dict(run=run, pump_run=pump_run, sp=sp, p_ahu=p_ahu, rec=rec, damp=damp, valve=valve, tw_sp=tw_sp, dp_w=dp_w)


def _encode_action(policy, run, sp, p_ahu, rec, damp, valve, tw_sp, dp_w, pump_run) -> dict:
    cont = np.full(policy.n_continuous, -1.0, dtype=np.float32)
    disc = np.zeros(policy.n_discrete, dtype=np.int32)
    n_ahu = policy.num_ahus
    for i in range(n_ahu):
        disc[i] = int(run[i] >= 0.5)
        cont[policy.temp_indices[i]] = policy._native_action(
            f"{policy.ahu_ids[i]}_supply_air_temperature_setpoint", float(np.clip(sp[i], 285.0, 305.0)), 285.0, 305.0
        )
        cont[policy.pressure_indices[i]] = policy._native_action(
            f"{policy.ahu_ids[i]}_supply_air_static_pressure_setpoint", float(np.clip(p_ahu[i], 0.0, 2000.0)), 0.0, 2000.0
        )
        cont[policy.recirculation_indices[i]] = policy._native_action(
            f"{policy.ahu_ids[i]}_recirculation_percentage_command", float(np.clip(rec[i], 0.0, 1.0)), 0.0, 1.0
        )
    cont[policy.damper_indices] = policy._native_action(
        "supply_air_damper_percentage_command", np.clip(damp, 0.0, 1.0), 0.0, 1.0
    )
    cont[policy.valve_indices] = policy._native_action(
        "reheat_valve_percentage_command", np.clip(valve, 0.0, 1.0), 0.0, 1.0
    )
    if policy.water_indices:
        cont[policy.water_indices[0]] = policy._native_action(
            "supply_water_temperature_setpoint", float(np.clip(tw_sp, 310.0, 350.0)), 310.0, 350.0
        )
    if len(policy.pressure_indices) > n_ahu:
        cont[policy.pressure_indices[-1]] = policy._native_action(
            "differential_pressure_setpoint", float(np.clip(dp_w, 0.0, 20.0)), 0.0, 20.0
        )
    if disc.size > n_ahu:
        disc[-1] = int(pump_run)
    return {
        "continuous_action": np.clip(np.nan_to_num(cont, nan=-1.0), -1.0, 1.0).astype(np.float32),
        "discrete_action": disc.astype(np.int32),
    }


# ==========================================================================
# Exact 4-Node PDE Forward Shooting & Plant Physics Helpers
# ==========================================================================
def _kink_max_heat_w(policy, t_z: np.ndarray, out_z: np.ndarray, max_flow: np.ndarray, water_k: float) -> np.ndarray:
    """Exact `vav.py` kink-capped maximum net heating power into each zone (W)."""
    ac = float(policy.AIR_CAPACITY)
    max_dk = float(policy.MAX_DISCHARGE_K)
    wvc_s20 = float(policy.WATER_VALVE_CAPACITY) * math.sqrt(20.0)
    rec = float(policy.MAX_RECIRCULATION)
    t_grp = policy._group_temperature(t_z)
    sa = rec * t_grp + (1.0 - rec) * out_z
    q_water_max = wvc_s20 * np.maximum(water_k - sa, 0.0)
    f_kink = q_water_max / (ac * np.maximum(max_dk - sa, 0.5))
    f_opt = np.minimum(max_flow, f_kink)
    # Enforce AHU 20.0 m^3/s total flow cap proportionally across calling zones
    for grp in policy.groups:
        if grp.size:
            fs = float(np.sum(f_opt[grp]))
            if fs > float(policy.MAX_AHU_FLOW_M3S):
                f_opt[grp] *= float(policy.MAX_AHU_FLOW_M3S) / fs
    c_air = f_opt * ac
    q_coil = np.minimum(q_water_max, c_air * np.maximum(max_dk - sa, 0.0))
    return c_air * (sa - t_z) + q_coil


def _pde_step_forward(pde, t_air, t_m, t_ew, t_iw, tout, mode_flag, qh, n_sub: int = 1):
    """Advance 4-node coupled zone-graph PDE forward `n_sub` 5-min steps (semi-implicit air)."""
    (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
     g_iw, c_iw_r, inv_iw, g_door) = pde._rates
    q_int = pde.q_int_on if mode_flag else pde.q_int_off
    eu, ev = pde.geom.edge_u, pde.geom.edge_v
    has_e = pde.e > 0
    c_air = pde.c_air_rate
    # Precompute diagonal air-side coupling for unconditional stability
    diag_n = np.zeros(pde.n, dtype=np.float64)
    if has_e:
        g_e = g_iw + g_door
        np.add.at(diag_n, eu, g_e)
        np.add.at(diag_n, ev, g_e)
    denom = c_air + g_m_eff + g_ew_in + diag_n
    for _ in range(n_sub):
        tew_rhs = (c_ew_r * t_ew + g_ew_out * tout) * inv_ew
        # Explicit neighbor air + wall temperatures
        rhs = c_air * t_air + g_m_eff * t_m + g_ew_in * tew_rhs + qh + q_int
        if has_e:
            rhs += pde._fast_edge_sum(
                eu, ev,
                g_iw * t_iw + g_door * t_air[ev],
                g_iw * t_iw + g_door * t_air[eu],
            )
        t_next = rhs / np.maximum(denom - g_ew_in * g_ew_in * inv_ew, 1e-6)
        t_next = np.clip(t_next, t_air - 4.0, t_air + 4.0)
        t_m = m_ret * t_m + m_gain * t_next
        t_ew = (c_ew_r * t_ew + g_ew_in * t_next + g_ew_out * tout) * inv_ew
        if has_e:
            t_iw = (c_iw_r * t_iw + g_iw * (t_next[eu] + t_next[ev])) * inv_iw
        t_air = t_next
    return t_air, t_m, t_ew, t_iw


def _pde_shoot_heat_steps_per_ahu(policy, t_now, out_z, max_flow, max_steps: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Shoot calibrated 4-node PDE forward under exact kink-capped heat to find min steps per zone & AHU."""
    pde = policy.v9_pde
    target_lo = float(policy.comfort_band[0]) + 0.06
    n_z = policy.n_zones
    k_zone = np.full(n_z, max_steps + 1, dtype=np.int32)
    already = t_now >= target_lo
    k_zone[already] = 0
    if np.all(already) or (pde.t_m is None) or (not pde.geom.valid):
        k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
        return k_zone, k_ahu

    ta = t_now.copy()
    tm = pde.t_m.copy()
    tew = pde.t_ew.copy()
    tiw = pde.t_iw.copy()
    tout = float(np.mean(out_z))
    water_k = float(getattr(policy, "PREHEAT_TANK_TARGET_K", 345.0))
    for step in range(1, max_steps + 1):
        need = ta < target_lo + 0.05
        if not np.any(need):
            break
        q_max = _kink_max_heat_w(policy, ta, out_z, max_flow, water_k)
        qh = np.where(need, q_max, 0.0)
        ta, tm, tew, tiw = _pde_step_forward(pde, ta, tm, tew, tiw, tout, False, qh, n_sub=1)
        hit = (k_zone > max_steps) & (ta >= target_lo)
        if np.any(hit):
            k_zone[hit] = step
        if np.all(k_zone <= max_steps):
            break
    k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
    return k_zone, k_ahu


def _pde_shoot_cool_steps_per_ahu(policy, t_now, out_z, max_flow, p_ref: float = 240.0, max_steps: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Shoot calibrated 4-node PDE forward under low-P cooling (SAT=285K, rec=0.70) to find min cool steps."""
    pde = policy.v9_pde
    target_hi = float(policy.comfort_band[1]) - 0.12
    n_z = policy.n_zones
    k_zone = np.full(n_z, max_steps + 1, dtype=np.int32)
    already = t_now <= target_hi
    k_zone[already] = 0
    if np.all(already) or (pde.t_m is None) or (not pde.geom.valid):
        k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
        return k_zone, k_ahu

    ta = t_now.copy()
    tm = pde.t_m.copy()
    tew = pde.t_ew.copy()
    tiw = pde.t_iw.copy()
    tout = float(np.mean(out_z))
    ac = float(policy.AIR_CAPACITY)
    f_ref = max_flow * math.sqrt(p_ref / float(policy.DESIGN_PRESSURE))
    for grp in policy.groups:
        if grp.size:
            fs = float(np.sum(f_ref[grp]))
            if fs > float(policy.MAX_AHU_FLOW_M3S):
                f_ref[grp] *= float(policy.MAX_AHU_FLOW_M3S) / fs
    g_ref = f_ref * ac
    for step in range(1, max_steps + 1):
        need = ta > target_hi - 0.05
        if not np.any(need):
            break
        # Cooling power from SAT = 285.0 K
        qh = np.where(need, g_ref * (285.0 - ta), 0.0)
        ta, tm, tew, tiw = _pde_step_forward(pde, ta, tm, tew, tiw, tout, False, qh, n_sub=1)
        hit = (k_zone > max_steps) & (ta <= target_hi)
        if np.any(hit):
            k_zone[hit] = step
        if np.all(k_zone <= max_steps):
            break
    k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
    return k_zone, k_ahu


# ==========================================================================
# Structural Mechanism Policy Patches (Strictly Causal, Built on G1_nm)
# ==========================================================================
def _patch_w_pde_shoot(pc):
    """W_pde_shoot: 4-node PDE forward-shooting winter prestart + latched smooth ramp."""
    pc.V9_ENABLE_MORN_OCC_PRIO = False
    pc._p8_latched = np.zeros(pc.num_ahus, dtype=bool)
    orig_band = pc._band

    def _wrapped_band(self, obs, t):
        low, high, mode = orig_band(obs, t)
        if mode:
            self._p8_latched[:] = False
            return low, high, mode
        if not np.all(np.isfinite(t)):
            return low, high, mode

        hr = float(self.step_meta.get("hour", 0.0))
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        max_h = 12.0 if is_deep else 9.0
        if not (0.0 < rem_h <= max_h):
            self._p8_latched[:] = False
            return low, high, mode

        out_z = np.array([
            self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
            for i in self.outside_obs
        ])[self.zone_ahu]
        if float(np.mean(out_z)) >= float(self.comfort_band[0]) - 2.0:
            return low, high, mode

        rem_steps = max(1, int(round(rem_h * 12.0)))
        max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + 0.08
        k_z, k_ahu = _pde_shoot_heat_steps_per_ahu(self, t, out_z, max_flow, max_steps=min(144, rem_steps + 16))
        deficit = np.maximum(target_lo - t, 0.0)

        new_low = np.full(self.n_zones, s_min, dtype=np.float64)
        any_tank = False
        any_act = False
        for ai, grp in enumerate(self.groups):
            if not grp.size:
                continue
            trig = int(math.ceil(1.12 * float(k_ahu[ai]))) + 2
            if rem_steps <= trig and float(np.max(deficit[grp])) > 0.20:
                self._p8_latched[ai] = True
            if self._p8_latched[ai] and float(np.max(deficit[grp])) > 0.10:
                any_act = True
                any_tank = True
                # Per-zone smooth convex ramp toward target_lo
                alpha_h = 1.0 - (((max(rem_steps - 1, 0)) / float(rem_steps)) ** 0.72)
                st = np.minimum(target_lo, t[grp] + 1.08 * alpha_h * deficit[grp] + 0.04)
                # Zones that still have ample slack inside this AHU wait until their own k_z triggers
                z_trig = np.ceil(1.15 * k_z[grp]) + 3
                z_on = (deficit[grp] > 0.15) & ((rem_steps <= z_trig) | (rem_steps <= 12))
                if not np.any(z_on):
                    z_on = deficit[grp] > 0.15
                new_low[grp] = np.where(z_on, np.maximum(s_min, st), s_min)
            elif rem_steps <= trig + 4 and float(np.max(deficit[grp])) > 0.50:
                any_tank = True

        if any_act:
            if self._standby_all_off or self.off_prediction is None:
                self._standby_all_off = False
                fd = self._free_drift(t, out_z, False)
                self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
            self._early_preheat_active = True
            self._early_tank_preheat = True
        else:
            self._early_preheat_active = False
            self._early_tank_preheat = bool(any_tank)
            if (not any_tank) and float(np.min(high)) >= s_max - 1.0:
                self._standby_all_off = True

        low, high = self._ordered_band(new_low, high)
        self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    pc._band = types.MethodType(_wrapped_band, pc)


def _patch_w_starved_floor(pc):
    """W_starved_floor: Starved-zone overnight recoverable floor hold + prestart sibling depletion pricing."""
    pc.V9_ENABLE_MORN_OCC_PRIO = False
    orig_band = pc._band
    orig_cand = pc._candidate_objectives

    def _wrapped_band(self, obs, t):
        low, high, mode = orig_band(obs, t)
        if mode or (not np.all(np.isfinite(t))):
            return low, high, mode
        hr = float(self.step_meta.get("hour", 0.0))
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if not (0.5 < rem_h <= 11.5):
            return low, high, mode

        out_z = np.array([
            self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
            for i in self.outside_obs
        ])[self.zone_ahu]
        lo0 = float(self.comfort_band[0])
        if float(np.mean(out_z)) >= lo0 - 15.0:
            return low, high, mode

        max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
        rem_steps = max(1, int(round(rem_h * 12.0)))
        # Identify coil-bottlenecked zones via geometry/history/shooting
        k_z, _ = _pde_shoot_heat_steps_per_ahu(self, t, out_z, max_flow, max_steps=min(132, rem_steps + 12))
        q_max = _kink_max_heat_w(self, t, out_z, max_flow, float(getattr(self, "PREHEAT_TANK_TARGET_K", 345.0)))
        ua = self._effective_ua_w_per_k()
        q_loss_294 = ua * np.maximum(lo0 - out_z, 0.0)
        starved_z = (
            ((self.zone_area / np.maximum(max_flow, 0.1)) >= 190.0)
            | (q_loss_294 >= 0.45 * np.maximum(q_max, 100.0))
            | (k_z >= int(0.88 * rem_steps))
        )
        if not np.any(starved_z):
            return low, high, mode

        # Compute recoverable floor temp for starved zones so they NEVER plunge past recovery horizon
        pde = self.v9_pde
        if pde.t_m is not None and pde.geom.valid:
            c_eff_j = (pde.c_air_rate + pde._rates[0]) * 300.0
        else:
            c_eff_j = 300000.0 / np.maximum(self.theta[:, 5], 0.02)
        net_lift_per_step = np.maximum((0.88 * q_max - 0.65 * q_loss_294) * 300.0 / np.maximum(c_eff_j, 1e4), 0.04)
        # Floor climbs smoothly as rem_steps shrinks; never drops below 285.0 K on starved Arctic zones
        t_rec_floor = np.clip(lo0 + 0.08 - 0.85 * net_lift_per_step * max(rem_steps - 2, 1), 285.0, lo0 - 0.20)
        need_hold = starved_z & ((t < t_rec_floor + 0.25) | (k_z >= rem_steps - 2))
        if np.any(need_hold):
            if self._standby_all_off or self.off_prediction is None:
                self._standby_all_off = False
                fd = self._free_drift(t, out_z, False)
                self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
            self._early_preheat_active = True
            self._early_tank_preheat = True
            st = np.minimum(lo0 + 0.08, np.maximum(t_rec_floor, t + (lo0 + 0.08 - t) / max(rem_steps, 1)))
            low = np.where(need_hold, np.maximum(low, st), low)
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _wrapped_cand(self, group, temperature, free, low, high, max_flow, outside, water):
        res = orig_cand(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode or self._standby_all_off:
            return res
        s_min = float(self.parameters["standby_minimum"])
        lo_g = low[group]
        if not np.any(lo_g > s_min + 1.0):
            return res
        out_f = float(outside)
        t = temperature[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        p = res["pressure"]
        g = res["conductance"]
        q = res["reheat"]
        sa = res["supply"]
        q_sum = q.sum(axis=1)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        hi0 = float(self.comfort_band[1])
        # Price sibling cold-OA stripping accurately WITHOUT slashing comfort_cost!
        if math.isfinite(out_f) and out_f < inside - 3.5 and np.any(p > 210.0) and np.any(q_sum > 20.0):
            heat_reg = (t + free[group]) < (hi0 - 0.80)
            if np.any(heat_reg):
                cap = np.maximum(max_flow[group], 0.01)
                g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                g_exc = np.maximum(g - g_min200[None, :], 0.0)
                t_use = np.minimum(t, hi0 - 0.80)[None, :]
                q_strip = np.where((q <= 1.0) & heat_reg[None, :], g_exc * np.maximum(t_use - sa[:, None], 0.0), 0.0)
                if np.any(q_strip > 5.0):
                    res["objective"] = res["objective"] + (0.72 * gr) * q_strip.sum(axis=1)
        return res

    pc._band = types.MethodType(_wrapped_band, pc)
    pc._candidate_objectives = types.MethodType(_wrapped_cand, pc)


def _patch_w_starved_nbr(pc):
    """W_starved_nbr: Fixed-MIN_DAMPER interior-wall/doorway neighbor idle-reheat thermal assist."""
    orig_choose = pc._choose_ahu

    def _wrapped_choose(self, group, temperature, free, low, high, max_flow, outside, water):
        ch = orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        if (not ch["run"]) or (not self.v9_geom.valid) or self.v9_pde.e <= 0:
            return ch
        hr = float(self._cur_hour)
        if not (self.plan_mode or (3.5 <= hr < float(self.start_hour))):
            return ch
        lo0 = float(self.comfort_band[0])
        # Detect globally coil-starved zones right now (cold below comfort/prestart target)
        t_all = temperature
        lo_all = low
        s_min = float(self.parameters["standby_minimum"])
        starved = (lo_all > s_min + 1.0) & (t_all < np.minimum(lo0, lo_all) - 0.25)
        if not np.any(starved):
            return ch

        # Build pairwise neighbor coupling conductance G_{j <-> s} from calibrated v9_pde rates
        (_, _, _, _, _, _, _, g_iw, _, _, g_door) = self.v9_pde._rates
        g_edge = 0.5 * g_iw + g_door  # steady-state wall+doorway conductance W/K
        eu, ev = self.v9_geom.edge_u, self.v9_geom.edge_v
        nbr_score = np.zeros(self.n_zones, dtype=np.float64)
        for idx_e in range(eu.size):
            ge = float(g_edge[idx_e])
            if ge < 35.0:
                continue
            u, v = int(eu[idx_e]), int(ev[idx_e])
            if starved[u] and (not starved[v]):
                nbr_score[v] += ge * max(0.0, lo0 - float(t_all[u]))
            elif starved[v] and (not starved[u]):
                nbr_score[u] += ge * max(0.0, lo0 - float(t_all[v]))

        grp_scores = nbr_score[group]
        if not np.any(grp_scores > 15.0):
            return ch

        # Only use IDLE reheat capacity on neighbors whose damper is ALREADY near MIN_DAMPER (<=0.15)
        # so AHU static pressure P, total airflow, fan power, and cold OA intake are 100% UNCHANGED!
        damp = np.asarray(ch["damper"], dtype=np.float64)
        g = np.asarray(ch["conductance"], dtype=np.float64)
        sa = np.asarray(ch["supply"], dtype=np.float64)
        q = np.asarray(ch["reheat"], dtype=np.float64).copy()
        t_g = temperature[group]
        d_g = free[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        wvc_s20 = float(self.WATER_VALVE_CAPACITY) * math.sqrt(20.0)
        max_dk = float(self.MAX_DISCHARGE_K)
        t_cap = min(float(self.comfort_band[1]) - 0.25, 296.75)

        added = False
        for k_loc in range(group.size):
            if grp_scores[k_loc] <= 15.0:
                continue
            if damp[k_loc] > 0.16:
                continue
            if self.plan_mode and bool(self._v9_latched_mask[group[k_loc]]):
                continue
            if t_g[k_loc] >= t_cap - 0.05:
                continue
            g_k = float(g[k_loc])
            sa_k = float(sa[k_loc])
            # Max reheat allowed at this fixed airflow & water temp (exact vav.py discharge + valve cap)
            q_lim = min(g_k * max(max_dk - sa_k, 0.0), wvc_s20 * max(float(water) - sa_k, 0.0))
            if q_lim <= q[k_loc] + 50.0:
                continue
            # Heat required to lift neighbor cleanly to t_cap (strictly inside [294, 297])
            gk_s = float(gain[k_loc]) * 0.001
            q_tgt = (t_cap * (1.0 + gk_s * g_k) - (float(t_g[k_loc]) + float(d_g[k_loc])) - gk_s * g_k * sa_k) / max(gk_s, 1e-6)
            q_new = float(np.clip(max(q[k_loc], q_tgt), q[k_loc], q_lim))
            if q_new > q[k_loc] + 50.0:
                dq = q_new - q[k_loc]
                q[k_loc] = q_new
                self.eb_active_reheat_w += dq
                added = True
        if added:
            ch = dict(ch)
            ch["reheat"] = q
            active = np.isfinite(q) & np.isfinite(sa) & (q > 10.0)
            if np.any(active):
                self._active_q.append(q[active])
                self._active_sa.append(sa[active])
        return ch

    pc._choose_ahu = types.MethodType(_wrapped_choose, pc)


def _patch_rh_mpc(pc, is_winter: bool):
    """W_rh_mpc / C_rh_mpc: Vectorized 18-step (1.5h, 3x15min macro-steps) 4-node PDE AHU selector."""
    orig_cand = pc._candidate_objectives

    def _wrapped_cand(self, group, temperature, free, low, high, max_flow, outside, water):
        res = orig_cand(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) or self._standby_all_off:
            return res
        pde = self.v9_pde
        if (pde.t_m is None) or (not pde.geom.valid):
            return res
        hr = float(self._cur_hour)
        rem_occ_h = float(self.end_hour) - hr
        if rem_occ_h <= 0.30:
            return res

        obj = np.asarray(res["objective"], dtype=np.float64)
        n_c = obj.size
        if n_c <= 1:
            return res
        # Select top M = 8 distinct candidates by 1-step objective to re-evaluate over 1.5h multi-step PDE rollout
        m_top = min(8, n_c)
        top_idx = np.argpartition(obj, m_top - 1)[:m_top]

        # Extract group PDE parameters
        (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew, _, _, _, _) = pde._rates
        c_air = pde.c_air_rate[group]
        gm = g_m_eff[group]
        mr = m_ret[group]
        mg = m_gain[group]
        ge_in = g_ew_in[group]
        ge_out = g_ew_out[group]
        ce_r = c_ew_r[group]
        ie = inv_ew[group]
        q_int = pde.q_int_on[group]
        denom = np.maximum(c_air + gm + ge_in - ge_in * ge_in * ie, 1e-6)

        t0 = temperature[group]
        tm0 = pde.t_m[group]
        tew0 = pde.t_ew[group]
        out_f = float(outside) if math.isfinite(float(outside)) else 290.0
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act_z = ~self._v9_latched_mask[group]
        en_w = self._v9_exp_n_now[group] if hr >= 13.08 else np.ones(group.size, dtype=np.float64)
        occ_tot = max(float(self.step_meta.get("occ_total", self.n_zones)), 1.0)
        z_wt = np.where(act_z, en_w / max(occ_tot if hr >= 13.08 else float(self.n_zones), 1.0), 0.0)

        # Evaluate M candidates + OFF over 18 steps (step 0 uses candidate action; steps 1..17 use closed-loop hold!)
        n_eval = m_top + 1
        ta = np.repeat(t0[None, :], n_eval, axis=0)
        tm = np.repeat(tm0[None, :], n_eval, axis=0)
        tew = np.repeat(tew0[None, :], n_eval, axis=0)

        # Step 0 exact candidate power & heat
        g0 = np.vstack([res["conductance"][top_idx], np.zeros((1, group.size))])
        sa0 = np.concatenate([res["supply"][top_idx], np.array([out_f])])[:, None]
        q0 = np.vstack([res["reheat"][top_idx], np.zeros((1, group.size))])
        p0_w = np.concatenate([res["power"][top_idx], np.array([0.0])])

        ac = float(self.AIR_CAPACITY)
        g_min200 = np.maximum(max_flow[group], 0.01) * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * ac
        c_now = max(float(self._electric_weight()), 1e-12)
        gr_now = self._gas_to_elec_ratio(hr)

        tot_cost = p0_w.copy()
        n_steps = min(18, max(2, int(round(rem_occ_h * 12.0))))
        for s in range(n_steps):
            h_s = hr + s / 12.0
            c_rel = self._elec_weight_at(int(h_s) % 24) / c_now
            gr_s = self._gas_to_elec_ratio(h_s)
            if s == 0:
                qh = g0 * (sa0 - ta) + q0
            else:
                # Future steps: optimal steady-state closed-loop maintenance inside [lo0, hi0] at low pressure
                t_free_s = (c_air * ta + gm * tm + ge_in * ((ce_r * tew + ge_out * out_f) * ie) + q_int) / denom
                if is_winter:
                    q_need = np.maximum(lo0 + 0.04 - t_free_s, 0.0) * denom
                    # Minimum ventilation OA penalty when any zone in AHU heats
                    ahu_on = (np.max(q_need, axis=1) > 40.0).astype(np.float64)[:, None]
                    sa_m = 0.7 * np.mean(ta, axis=1, keepdims=True) + 0.3 * out_f
                    q_oa = ahu_on * g_min200[None, :] * np.maximum(ta - sa_m, 0.0)
                    q_coil = q_need + np.where(q_need > 10.0, q_oa, 0.0)
                    qh = np.where(q_need > 10.0, q_need, -q_oa)
                    fan_s = ahu_on[:, 0] * float(np.sum(g_min200) / ac) * 200.0 * 1.3 / 0.9
                    step_p = c_rel * fan_s + gr_s * q_coil.sum(axis=1)
                else:
                    q_cool = np.maximum(t_free_s - (hi0 - 0.06), 0.0) * denom
                    ahu_on = (np.max(q_cool, axis=1) > 40.0).astype(np.float64)[:, None]
                    sa_m = 0.7 * np.mean(ta, axis=1, keepdims=True) + 0.3 * out_f
                    q_oa_hot = ahu_on * g_min200[None, :] * np.maximum(sa_m - ta, 0.0)
                    qh = np.where(q_cool > 10.0, -q_cool, q_oa_hot)
                    ch_w = (q_cool.sum(axis=1) + q_oa_hot.sum(axis=1)) / 3.5
                    fan_s = ahu_on[:, 0] * float(np.sum(g_min200) / ac) * 200.0 * 1.3 / 0.9
                    step_p = c_rel * (fan_s + ch_w)
                tot_cost += step_p

            tew_rhs = (ce_r * tew + ge_out * out_f) * ie
            t_next = (c_air * ta + gm * tm + ge_in * tew_rhs + qh + q_int) / denom
            t_next = np.clip(t_next, ta - 3.0, ta + 3.0)
            tm = mr * tm + mg * t_next
            tew = (ce_r * tew + ge_in * t_next + ge_out * out_f) * ie
            ta = t_next

            # Comfort cost on step s (exact linear shortfall)
            if s == 0:
                # Use policy's existing 1-step regret for step 0 to stay calibrated to exact sigma
                step_cm = np.concatenate([
                    np.maximum(res["objective"][top_idx] - res["power"][top_idx], 0.0),
                    np.array([float(res["off_objective"])]),
                ])
                tot_cost += step_cm
            else:
                dev = np.maximum(lo0 - ta, 0.0) + np.maximum(ta - hi0, 0.0)
                cm_w = (0.12 / c_now) * (dev @ z_wt)
                tot_cost += cm_w

        # Terminal slab value (remaining occupied hours after horizon)
        rem_after_h = max(0.0, rem_occ_h - n_steps / 12.0)
        if rem_after_h > 0.25:
            decay = min(1.0, rem_after_h / 3.0) * 0.55
            c_slab_j = (gm / np.maximum(1.0 - mr, 1e-4)) * 300.0
            if is_winter:
                # Warmer slab saves future gas
                tot_cost -= decay * gr_now * ((tm - lo0) * c_slab_j / 300.0).sum(axis=1) * 0.08
            else:
                # Cooler slab saves future peak chiller
                c_fut_rel = self._elec_weight_at(min(17, int(hr + 2))) / c_now
                tot_cost -= decay * (c_fut_rel / 3.5) * ((hi0 - tm) * c_slab_j / 300.0).sum(axis=1) * 0.08

        # Replace objective on top_idx & off_objective (keep non-top candidates strictly worse)
        new_obj = obj.copy()
        worst_top = float(np.max(tot_cost[:m_top])) + 1e5
        new_obj[:] = worst_top
        new_obj[top_idx] = tot_cost[:m_top]
        res = dict(res)
        res["objective"] = new_obj
        res["off_objective"] = float(tot_cost[-1])
        return res

    pc._candidate_objectives = types.MethodType(_wrapped_cand, pc)


def _patch_c_pre_cap(pc, max_h: float):
    """C_pre_{1.5,2.5,4.0}: Tighten cooling prestart cap & block pre-04:45 mechanical TOU when Tout > Tin."""
    pc.B1_MAX_COOL_PRESTART_H = float(max_h)
    pc.V9_DESERT_PRECOOL_MAX_H = 0.0
    pc.B1_COOL_ARRIVAL_BUFFER_K = 0.08
    orig_sv = pc._cooling_storage_v

    def _wrapped_sv(self, group, t, d, gain, outside, has_heat, low):
        if (not self.plan_mode) and float(self._cur_hour) < 4.75:
            return None
        return orig_sv(group, t, d, gain, outside, has_heat, low)

    pc._cooling_storage_v = types.MethodType(_wrapped_sv, pc)


def _patch_c_pde_shoot(pc):
    """C_pde_shoot: 4-node PDE forward-shooting cooling JIT pull-down (preserving free-OA night flush)."""
    pc.V9_DESERT_PRECOOL_MAX_H = 0.0
    orig_sv = pc._cooling_storage_v
    orig_pre = pc._apply_safe_prestart

    def _wrapped_sv(self, group, t, d, gain, outside, has_heat, low):
        if (not self.plan_mode) and float(self._cur_hour) < 4.75:
            return None
        return orig_sv(group, t, d, gain, outside, has_heat, low)

    def _wrapped_pre(self, obs, t, low, high):
        low, high = orig_pre(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
        if rem_steps >= 2 and 0.0 < rem_h <= 10.0 and np.all(np.isfinite(t)):
            out_z = np.array([
                self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                for i in self.outside_obs
            ])[self.zone_ahu]
            if np.any(np.isfinite(out_z) & (out_z >= self.B1_MIN_OUTSIDE_COOL_JIT_K)):
                max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
                s_max = float(self.parameters["standby_maximum"])
                hi_goal = float(self.comfort_band[1]) - 0.12
                k_z, _ = _pde_shoot_cool_steps_per_ahu(self, t, out_z, max_flow, p_ref=240.0, max_steps=min(108, rem_steps + 12))
                trig = np.ceil(1.12 * k_z) + 1.0
                excess = np.maximum(t - hi_goal, 0.0)
                act_c = (excess > 0.05) & (rem_steps <= trig)
                high = np.full(self.n_zones, s_max, dtype=np.float64)
                if np.any(act_c):
                    if self._standby_all_off or self.off_prediction is None:
                        self._standby_all_off = False
                        fd = self._free_drift(t, out_z, False)
                        self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                        self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                    step_hi = np.maximum(hi_goal, t - 1.08 * excess / float(rem_steps))
                    high = np.where(act_c, step_hi, high)
        return low, high

    pc._cooling_storage_v = types.MethodType(_wrapped_sv, pc)
    pc._apply_safe_prestart = types.MethodType(_wrapped_pre, pc)


# ==========================================================================
# Baseline Rollout with Full Trajectory Recording & PyTorch BPTT Optimizer
# ==========================================================================
def _roll_branch(env_base, pol_base, obs_base, spec, horizon: int, patch_fn=None, record_traj: bool = False):
    from experiments import diag_v3_worker as diag
    from smart_buildings import evaluate as ev

    ec = _deepcopy_env(env_base)
    pc = copy.deepcopy(pol_base)
    if patch_fn is not None:
        patch_fn(pc)
    oc = obs_base.copy()
    sc = ec.building.simulator
    fn = ec.reward_function
    plant = diag.Plant(sc)

    tot = cm = en = cb = 0.0
    t06_min = None
    t06_mean = None
    traj = None
    if record_traj:
        traj = dict(
            T=[], out=[], tw_obs=[], mode=[], occ_tot=[], hr=[], w_occ=[],
            w_elec=[], w_gas=[], run=[], sp=[], p_ahu=[], rec=[], damp=[], valve=[], tw_sp=[], dp_w=[],
            step_tot_e5=[], step_gas_e5=[], step_ch_e5=[], step_fan_e5=[], step_pm_e5=[], step_cm_e5=[],
        )

    for k in range(horizon):
        ts = sc.current_timestamp
        loc = sc.hvac.schedule._localize_or_convert_timezone(ts)
        before = sc.building.get_zone_average_temps()
        outside = float(sc._weather_controller.get_current_temp(ts))
        tv = _zone_temps_ordered(sc, pc)
        if loc.hour == 6 and loc.minute == 0 and t06_min is None:
            t06_min = float(np.min(tv))
            t06_mean = float(np.mean(tv))
        raw = pc.get_action(oc)
        va = ev.validate_action(raw, spec)

        if record_traj:
            dec = _decode_action(pc, va)
            hr_f = float(loc.hour + loc.minute / 60.0)
            occ_tot = max(0, int(round(float(pc.step_meta.get("occ_total", 0.0))))) if pc.plan_mode else 0
            if (not pc.plan_mode) or occ_tot <= 0:
                w_occ = np.zeros(pc.n_zones, dtype=np.float64)
            elif hr_f >= 13.08 and getattr(pc, "_v9_exp_n_now", None) is not None and float(np.sum(pc._v9_exp_n_now)) > 1e-6:
                w_occ = pc._v9_exp_n_now / float(np.sum(pc._v9_exp_n_now))
            else:
                w_occ = np.full(pc.n_zones, 1.0 / max(pc.n_zones, 1), dtype=np.float64)
            tw_obs = float(sc.hvac.hot_water_system.supply_water_temperature_sensor)
            traj["T"].append(tv.copy())
            traj["out"].append(outside)
            traj["tw_obs"].append(tw_obs)
            traj["mode"].append(bool(pc.plan_mode))
            traj["occ_tot"].append(occ_tot)
            traj["hr"].append(hr_f)
            traj["w_occ"].append(w_occ.copy())
            traj["run"].append(dec["run"])
            traj["sp"].append(dec["sp"])
            traj["p_ahu"].append(dec["p_ahu"])
            traj["rec"].append(dec["rec"])
            traj["damp"].append(dec["damp"])
            traj["valve"].append(dec["valve"])
            traj["tw_sp"].append(dec["tw_sp"])
            traj["dp_w"].append(dec["dp_w"])

        plant.start()
        oc, rew, _, _, _ = ec.step(va)
        inf, rr = ec.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        e = 0.2 * float(rr.normalized_energy_cost)
        b = 0.2 * float(rr.normalized_carbon_emission)
        t_step = -float(rew)
        prev_b = (
            float(plant.sums["burner_reward_loss"]),
            float(plant.sums["chiller_reward_loss"]),
            float(plant.sums["blower_reward_loss"]),
            float(plant.sums["pump_reward_loss"]),
        )
        plant.record(fn, inf, before, outside, e + b)
        tot += t_step; cm += c; en += e; cb += b
        if record_traj:
            we, wg = diag.marginal_weights(fn, inf)
            traj["w_elec"].append(float(we))
            traj["w_gas"].append(float(wg))
            traj["step_tot_e5"].append(t_step * 1e5)
            traj["step_cm_e5"].append(c * 1e5)
            traj["step_gas_e5"].append((float(plant.sums["burner_reward_loss"]) - prev_b[0]) * 1e5)
            traj["step_ch_e5"].append((float(plant.sums["chiller_reward_loss"]) - prev_b[1]) * 1e5)
            traj["step_fan_e5"].append((float(plant.sums["blower_reward_loss"]) - prev_b[2]) * 1e5)
            traj["step_pm_e5"].append((float(plant.sums["pump_reward_loss"]) - prev_b[3]) * 1e5)

    t_end = _zone_temps_ordered(sc, pc)
    if record_traj:
        traj["T"].append(t_end.copy())
        for k_arr in ("T", "out", "tw_obs", "occ_tot", "hr", "w_occ", "w_elec", "w_gas",
                      "run", "sp", "p_ahu", "rec", "damp", "valve", "tw_sp", "dp_w",
                      "step_tot_e5", "step_gas_e5", "step_ch_e5", "step_fan_e5", "step_pm_e5", "step_cm_e5"):
            traj[k_arr] = np.asarray(traj[k_arr], dtype=np.float64)
        traj["mode"] = np.asarray(traj["mode"], dtype=bool)

    sub, _ = plant.result(horizon)
    res = dict(
        horizon=horizon,
        tot_e5=round((tot / horizon) * 1e5, 3),
        cm_e5=round((cm / horizon) * 1e5, 3),
        gas_e5=round(sub["burner_reward_loss"] * 1e5, 3),
        ch_e5=round(sub["chiller_reward_loss"] * 1e5, 3),
        fan_e5=round(sub["blower_reward_loss"] * 1e5, 3),
        pm_e5=round(sub["pump_reward_loss"] * 1e5, 3),
        t06_min=round(t06_min, 2) if t06_min is not None else None,
        t06_mean=round(t06_mean, 2) if t06_mean is not None else None,
        t_end_mean=round(float(np.mean(t_end)), 2),
    )
    return (res, traj) if record_traj else res


def _build_causal_weather_forecast(pol_base, horizon: int, t_out_0: float) -> np.ndarray:
    """Strictly causal diurnal weather persistence forecast from `pol_base.weather_history`."""
    wh = np.asarray(getattr(pol_base, "weather_history", []), dtype=np.float64)
    wh = wh[np.isfinite(wh)]
    if wh.size < 288:
        return np.full(horizon, float(t_out_0), dtype=np.float64)
    day_prev = wh[-288:]
    anom = float(t_out_0) - float(day_prev[0])
    idx = np.arange(horizon) % 288
    decay = np.exp(-np.arange(horizon, dtype=np.float64) / 72.0)
    return day_prev[idx] + anom * decay


def _bptt_optimize_and_replay(env_base, pol_base, obs_base, spec, horizon: int, base_traj: dict, exact_weather: bool) -> dict:
    """Differentiable full-action-space PyTorch BPTT on calibrated 4-node PDE + exact HVAC twin,
    replayed in closed loop on `_deepcopy_env` of the live 500k-CV simulator!
    """
    import torch
    torch.set_num_threads(1)
    from experiments import diag_v3_worker as diag
    from smart_buildings import evaluate as ev

    sim = env_base.building.simulator
    pde = pol_base.v9_pde
    H = horizon
    Z = pol_base.n_zones
    K = pol_base.num_ahus
    ac = float(pol_base.AIR_CAPACITY)
    dp_des = float(pol_base.DESIGN_PRESSURE)
    max_dk = float(pol_base.MAX_DISCHARGE_K)
    min_damp = float(pol_base.MIN_DAMPER)
    max_rec = float(pol_base.MAX_RECIRCULATION)
    max_ahu_f = float(pol_base.MAX_AHU_FLOW_M3S)
    lo0, hi0 = float(pol_base.comfort_band[0]), float(pol_base.comfort_band[1])

    # Extract exact VAV max_flow & Kv, and boiler tank parameters from sim
    max_flow = np.empty(Z, dtype=np.float64)
    kv_vav = np.empty(Z, dtype=np.float64)
    for i, zid in enumerate(pol_base.zone_ids):
        vav = sim.hvac.vavs[zid]
        max_flow[i] = float(vav.max_air_flow_rate)
        kv_vav[i] = float(vav._reheat_max_water_flow_factor)
    hws = sim.hvac.hot_water_system
    blr = hws._heat_source
    r_hdr = float(getattr(hws, "_header_resistance", 0.0))
    v_tank = float(getattr(blr, "_water_capacity", 1.5))
    c_tank = 4184.0 * 1000.0 * v_tank
    heat_rate_k_s = float(getattr(blr, "_heating_rate", 0.5)) / 60.0
    t_tank_0 = float(hws.supply_water_temperature_sensor)
    # Linearized tank dissipation W/K
    loss_1k = float(blr.compute_thermal_dissipation_rate(340.0, 290.0)) / 50.0 if hasattr(blr, "compute_thermal_dissipation_rate") else 5.0
    # Water valve thermal capacity W / (K * sqrt(bar)) per zone
    wvc_z = kv_vav * (4184.0 * 1000.0 / 3600.0)

    # Exact AHU membership matrix A_mat (K, Z)
    A_np = np.zeros((K, Z), dtype=np.float64)
    for ai, grp in enumerate(pol_base.groups):
        A_np[ai, grp] = 1.0
    zone_ahu_idx = np.asarray(pol_base.zone_ahu, dtype=np.int64)

    # Calibrated 4-node PDE rates from policy.v9_pde
    (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
     g_iw, c_iw_r, inv_iw, g_door) = pde._rates
    has_e = pde.e > 0
    eu_t = torch.tensor(pde.geom.edge_u, dtype=torch.long) if has_e else None
    ev_t = torch.tensor(pde.geom.edge_v, dtype=torch.long) if has_e else None
    g_iw_t = torch.tensor(g_iw, dtype=torch.float64) if has_e else None
    c_iw_r_t = torch.tensor(c_iw_r, dtype=torch.float64) if has_e else None
    inv_iw_t = torch.tensor(inv_iw, dtype=torch.float64) if has_e else None
    g_door_t = torch.tensor(g_door, dtype=torch.float64) if has_e else None

    c_air_t = torch.tensor(pde.c_air_rate, dtype=torch.float64)
    gm_t = torch.tensor(g_m_eff, dtype=torch.float64)
    mr_t = torch.tensor(m_ret, dtype=torch.float64)
    mg_t = torch.tensor(m_gain, dtype=torch.float64)
    ge_in_t = torch.tensor(g_ew_in, dtype=torch.float64)
    ge_out_t = torch.tensor(g_ew_out, dtype=torch.float64)
    ce_r_t = torch.tensor(c_ew_r, dtype=torch.float64)
    inv_ew_t = torch.tensor(inv_ew, dtype=torch.float64)
    q_int_on_t = torch.tensor(pde.q_int_on, dtype=torch.float64)
    q_int_off_t = torch.tensor(pde.q_int_off, dtype=torch.float64)
    diag_n_np = np.zeros(Z, dtype=np.float64)
    if has_e:
        np.add.at(diag_n_np, pde.geom.edge_u, g_iw + g_door)
        np.add.at(diag_n_np, pde.geom.edge_v, g_iw + g_door)
    denom_t = torch.clamp(c_air_t + gm_t + ge_in_t + torch.tensor(diag_n_np, dtype=torch.float64) - ge_in_t * ge_in_t * inv_ew_t, min=1e-6)

    A_t = torch.tensor(A_np, dtype=torch.float64)
    za_t = torch.tensor(zone_ahu_idx, dtype=torch.long)
    mf_t = torch.tensor(max_flow, dtype=torch.float64)
    kv_t = torch.tensor(kv_vav, dtype=torch.float64)
    wvc_t = torch.tensor(wvc_z, dtype=torch.float64)

    T_ref_t = torch.tensor(base_traj["T"], dtype=torch.float64)  # (H+1, Z)
    out_actual_t = torch.tensor(base_traj["out"], dtype=torch.float64)
    out_plan_np = base_traj["out"] if exact_weather else _build_causal_weather_forecast(pol_base, H, float(base_traj["out"][0]))
    out_plan_t = torch.tensor(out_plan_np, dtype=torch.float64)
    mode_t = torch.tensor(base_traj["mode"].astype(np.float64), dtype=torch.float64)
    w_occ_t = torch.tensor(base_traj["w_occ"], dtype=torch.float64)  # (H, Z), strictly causal!
    occ_pos_t = torch.tensor((base_traj["occ_tot"] > 0).astype(np.float64), dtype=torch.float64)

    # Exact per-step electric & gas weights (calibrate scale against BASE_G1's actual simulator loss!)
    w_elec_t = torch.tensor(base_traj["w_elec"], dtype=torch.float64)
    w_gas_t = torch.tensor(base_traj["w_gas"], dtype=torch.float64)

    t_m_0 = torch.tensor(pde.t_m if pde.t_m is not None else base_traj["T"][0], dtype=torch.float64)
    t_ew_0 = torch.tensor(pde.t_ew if pde.t_ew is not None else (0.65 * base_traj["T"][0] + 0.35 * base_traj["out"][0]), dtype=torch.float64)
    t_iw_0 = torch.tensor(pde.t_iw if (has_e and pde.t_iw is not None) else np.zeros(0), dtype=torch.float64)

    def _sim_forward(run_s, sp_s, p_s, rec_s, damp_s, valve_s, tw_sp_s, dp_w_s, out_seq, q_bias_z, gain_s_z):
        ta = T_ref_t[0]
        tm = t_m_0
        tew = t_ew_0
        tiw = t_iw_0
        t_tank = torch.tensor(t_tank_0, dtype=torch.float64)
        T_list = [ta]
        tot_loss = torch.tensor(0.0, dtype=torch.float64)
        gas_sum = torch.tensor(0.0, dtype=torch.float64)
        ch_sum = torch.tensor(0.0, dtype=torch.float64)
        fan_sum = torch.tensor(0.0, dtype=torch.float64)
        pm_sum = torch.tensor(0.0, dtype=torch.float64)
        cm_sum = torch.tensor(0.0, dtype=torch.float64)

        for s in range(H):
            r_k = run_s[s]          # (K,) in [0, 1]
            sp_k = sp_s[s]          # (K,) in [285, 305]
            p_k = p_s[s]            # (K,) in [200, 2000]
            rec_k = rec_s[s]        # (K,) in [0, 0.7]
            d_z = damp_s[s]         # (Z,) in [0.1, 1.0]
            v_z = valve_s[s]        # (Z,) in [0, 1]
            tw_sp = tw_sp_s[s]      # scalar in [310, 350]
            dp_w = dp_w_s[s]        # scalar in [0, 20]
            to = out_seq[s]

            r_z = r_k[za_t]
            p_z = p_k[za_t]
            f_unr = d_z * mf_t * torch.sqrt(torch.clamp(p_z, min=1.0) / dp_des) * r_z
            f_ahu_unr = A_t @ f_unr
            f_scale_k = torch.clamp(max_ahu_f / torch.clamp(f_ahu_unr, min=1e-6), max=1.0)
            f_z = f_unr * f_scale_k[za_t]
            f_ahu = A_t @ f_z
            t_ret_k = (A_t @ (f_z * ta)) / torch.clamp(f_ahu, min=1e-6)
            t_mix_k = rec_k * t_ret_k + (1.0 - rec_k) * to
            t_sa_k = torch.minimum(t_mix_k, sp_k)
            t_sa_z = t_sa_k[za_t]
            c_air_z = f_z * ac

            # Exact `hot_water_system.py` + `vav.py` coil & discharge cap (`308.15 K`)
            ff_z = v_z * kv_t * r_z
            ff_sum = torch.sum(ff_z)
            w_flow_tot = ff_sum * torch.sqrt(torch.clamp(dp_w, min=0.0) / (1.0 + ff_sum * ff_sum * r_hdr)) / 3600.0
            c_water_z = (4184.0 * 1000.0) * w_flow_tot * (ff_z / torch.clamp(ff_sum, min=1e-9))
            gap_w = torch.clamp(t_tank - t_sa_z, min=0.0)
            headroom = torch.clamp(max_dk - t_sa_z, min=0.0)
            q_coil_z = torch.minimum(c_water_z * gap_w, c_air_z * headroom)
            q_coil_z = torch.minimum(q_coil_z, c_air_z * gap_w)
            qh = (c_air_z * (t_sa_z - ta) + q_coil_z) * gain_s_z + q_bias_z

            # Energy-balanced boiler tank (`boiler.py` lines 160-179)
            q_coils_tot = torch.sum(q_coil_z)
            q_loss = loss_1k * torch.clamp(t_tank - to, min=0.0)
            needed = c_tank * (tw_sp - t_tank) / 300.0 + q_coils_tot + q_loss
            max_rate = q_coils_tot + q_loss + c_tank * heat_rate_k_s
            q_burner = torch.minimum(torch.clamp(needed, min=0.0), max_rate)
            t_tank = t_tank + (q_burner - q_coils_tot - q_loss) * 300.0 / c_tank

            # Advance 4-node PDE
            q_int = mode_t[s] * q_int_on_t + (1.0 - mode_t[s]) * q_int_off_t
            tew_rhs = (ce_r_t * tew + ge_out_t * to) * inv_ew_t
            rhs = c_air_t * ta + gm_t * tm + ge_in_t * tew_rhs + qh + q_int
            if has_e:
                wu = g_iw_t * tiw + g_door_t * ta[ev_t]
                wv = g_iw_t * tiw + g_door_t * ta[eu_t]
                nbr_sum = torch.zeros(Z, dtype=torch.float64)
                nbr_sum = nbr_sum.index_add(0, eu_t, wu).index_add(0, ev_t, wv)
                rhs = rhs + nbr_sum
            ta_next = rhs / denom_t
            tm = mr_t * tm + mg_t * ta_next
            tew = (ce_r_t * tew + ge_in_t * ta_next + ge_out_t * to) * inv_ew_t
            if has_e:
                tiw = (c_iw_r_t * tiw + g_iw_t * (ta_next[eu_t] + ta_next[ev_t])) * inv_iw_t
            ta = ta_next
            T_list.append(ta)

            # Exact step loss (scaled in `1e-5` units)
            fan_w = torch.sum(f_ahu * p_k * (2.0 - rec_k) / 0.9)
            ch_w = torch.sum(f_ahu * ac * torch.clamp(t_mix_k - t_sa_k, min=0.0) / 3.5)
            pm_w = w_flow_tot * 100000.0 * dp_w / 0.98
            step_gas = w_gas_t[s] * q_burner * 1e5
            step_ch = w_elec_t[s] * ch_w * 1e5
            step_fan = w_elec_t[s] * fan_w * 1e5
            step_pm = w_elec_t[s] * pm_w * 1e5
            dev = torch.clamp(lo0 - ta, min=0.0) + torch.clamp(ta - hi0, min=0.0)
            shortfall = torch.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
            step_cm = occ_pos_t[s] * 0.6 * torch.sum(w_occ_t[s] * shortfall) * 1e5
            gas_sum = gas_sum + step_gas
            ch_sum = ch_sum + step_ch
            fan_sum = fan_sum + step_fan
            pm_sum = pm_sum + step_pm
            cm_sum = cm_sum + step_cm
            tot_loss = tot_loss + step_gas + step_ch + step_fan + step_pm + step_cm

        T_all = torch.stack(T_list, dim=0)
        return tot_loss / H, T_all, (gas_sum / H, ch_sum / H, fan_sum / H, pm_sum / H, cm_sum / H)

    # 1. Quick 50-step residual calibration of (q_bias_z, gain_s_z) against BASE_G1 trajectory
    b_run = torch.tensor(base_traj["run"], dtype=torch.float64)
    b_sp = torch.tensor(base_traj["sp"], dtype=torch.float64)
    b_p = torch.tensor(np.clip(base_traj["p_ahu"], 200.0, 2000.0), dtype=torch.float64)
    b_rec = torch.tensor(np.clip(base_traj["rec"], 0.0, max_rec), dtype=torch.float64)
    b_damp = torch.tensor(np.clip(base_traj["damp"], min_damp, 1.0), dtype=torch.float64)
    b_valve = torch.tensor(np.clip(base_traj["valve"], 0.0, 1.0), dtype=torch.float64)
    b_tw = torch.tensor(np.clip(base_traj["tw_sp"], 310.0, 350.0), dtype=torch.float64)
    b_dpw = torch.tensor(np.clip(base_traj["dp_w"], 0.0, 20.0), dtype=torch.float64)

    q_bias_p = torch.zeros(Z, dtype=torch.float64, requires_grad=True)
    log_gs_p = torch.zeros(Z, dtype=torch.float64, requires_grad=True)
    opt_cal = torch.optim.Adam([q_bias_p, log_gs_p], lr=0.05)
    for _ in range(55):
        opt_cal.zero_grad()
        gs = torch.exp(torch.clamp(log_gs_p, -0.45, 0.45))
        qb = torch.clamp(q_bias_p * 200.0, -900.0, 900.0)
        _, T_pred, _ = _sim_forward(b_run, b_sp, b_p, b_rec, b_damp, b_valve, b_tw, b_dpw, out_actual_t, qb, gs)
        loss_cal = torch.mean((T_pred - T_ref_t) ** 2) + 1e-4 * torch.mean(q_bias_p ** 2) + 5e-3 * torch.mean(log_gs_p ** 2)
        loss_cal.backward()
        opt_cal.step()
    with torch.no_grad():
        gs_cal = torch.exp(torch.clamp(log_gs_p, -0.45, 0.45)).detach()
        qb_cal = torch.clamp(q_bias_p * 200.0, -900.0, 900.0).detach()
        base_twin_loss, T_pred0, _ = _sim_forward(b_run, b_sp, b_p, b_rec, b_damp, b_valve, b_tw, b_dpw, out_plan_t, qb_cal, gs_cal)
        twin_rmse_k = float(torch.sqrt(torch.mean((T_pred0 - T_ref_t) ** 2)).item())
        base_twin_e5 = float(base_twin_loss.item())

    # 2. Initialize unconstrained continuous trajectory parameters AT BASE_G1!
    def _inv_sig(y, lo, hi):
        u = np.clip((y - lo) / max(hi - lo, 1e-9), 0.02, 0.98)
        return np.log(u / (1.0 - u))

    z_run = torch.tensor(np.where(base_traj["run"] > 0.5, 2.5, -2.5), dtype=torch.float64, requires_grad=True)
    z_sp = torch.tensor(_inv_sig(base_traj["sp"], 285.0, 305.0), dtype=torch.float64, requires_grad=True)
    z_p = torch.tensor(_inv_sig(np.clip(base_traj["p_ahu"], 200.0, 2000.0), 200.0, 2000.0), dtype=torch.float64, requires_grad=True)
    z_rec = torch.tensor(_inv_sig(np.clip(base_traj["rec"], 0.0, max_rec), 0.0, max_rec), dtype=torch.float64, requires_grad=True)
    z_damp = torch.tensor(_inv_sig(np.clip(base_traj["damp"], min_damp, 1.0), min_damp, 1.0), dtype=torch.float64, requires_grad=True)
    z_valve = torch.tensor(_inv_sig(np.clip(base_traj["valve"], 0.0, 1.0), 0.0, 1.0), dtype=torch.float64, requires_grad=True)
    z_tw = torch.tensor(_inv_sig(np.clip(base_traj["tw_sp"], 310.0, 350.0), 310.0, 350.0), dtype=torch.float64, requires_grad=True)
    z_dpw = torch.tensor(_inv_sig(np.clip(base_traj["dp_w"], 0.0, 20.0), 0.0, 20.0), dtype=torch.float64, requires_grad=True)

    params = [z_run, z_sp, z_p, z_rec, z_damp, z_valve, z_tw, z_dpw]
    opt = torch.optim.Adam(params, lr=0.08)
    best_twin = base_twin_e5
    best_u = None
    best_T_opt = None
    n_iters = 180
    for it in range(n_iters):
        opt.zero_grad()
        # Anneal run gate sharpness smoothly toward binary {0, 1}
        temp = 1.0 + 3.0 * (it / max(n_iters - 1, 1))
        run_s = torch.sigmoid(z_run * temp)
        sp_s = 285.0 + 20.0 * torch.sigmoid(z_sp)
        p_s = 200.0 + 1800.0 * torch.sigmoid(z_p)
        rec_s = max_rec * torch.sigmoid(z_rec)
        damp_s = min_damp + (1.0 - min_damp) * torch.sigmoid(z_damp)
        valve_s = torch.sigmoid(z_valve)
        tw_sp_s = 310.0 + 40.0 * torch.sigmoid(z_tw)
        dp_w_s = 20.0 * torch.sigmoid(z_dpw)

        loss_it, T_opt, _ = _sim_forward(run_s, sp_s, p_s, rec_s, damp_s, valve_s, tw_sp_s, dp_w_s, out_plan_t, qb_cal, gs_cal)
        # Small binary regularizer on run_s in second half so snapped replay matches soft twin!
        reg = 0.02 * (it / n_iters) * torch.mean(run_s * (1.0 - run_s))
        # Terminal energy conservation regularizer (don't cheat by draining building temp below BASE_G1 at H!)
        t_end_pen = 0.8 * torch.mean(torch.clamp(torch.abs(T_opt[-1] - T_ref_t[-1]) - 0.8, min=0.0) ** 2)
        (loss_it + reg + t_end_pen).backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()

        li = float(loss_it.item())
        if it >= 40 and li < best_twin:
            best_twin = li
            best_u = (
                (run_s.detach().numpy() >= 0.5).astype(np.float64),
                sp_s.detach().numpy().copy(),
                p_s.detach().numpy().copy(),
                rec_s.detach().numpy().copy(),
                damp_s.detach().numpy().copy(),
                valve_s.detach().numpy().copy(),
                tw_sp_s.detach().numpy().copy(),
                dp_w_s.detach().numpy().copy(),
            )
            best_T_opt = T_opt.detach().numpy().copy()

    if best_u is None:
        return dict(
            twin_rmse_k=round(twin_rmse_k, 3),
            twin_d_e5=0.0,
            replay_tot_e5=round(float(np.mean(base_traj["step_tot_e5"])), 3),
            replay_d_e5=0.0,
            replay_cm_e5=round(float(np.mean(base_traj["step_cm_e5"])), 3),
            replay_gas_e5=round(float(np.mean(base_traj["step_gas_e5"])), 3),
            replay_ch_e5=round(float(np.mean(base_traj["step_ch_e5"])), 3),
            replay_fan_e5=round(float(np.mean(base_traj["step_fan_e5"])), 3),
            replay_pm_e5=round(float(np.mean(base_traj["step_pm_e5"])), 3),
            du_buckets={},
        )

    opt_run, opt_sp, opt_p, opt_rec, opt_damp, opt_valve, opt_tw, opt_dpw = best_u

    # 3. Closed-Loop Live-Simulator Replay on a fresh `_deepcopy_env`!
    ec = _deepcopy_env(env_base)
    pc = copy.deepcopy(pol_base)
    oc = obs_base.copy()
    sc = ec.building.simulator
    fn = ec.reward_function
    plant = diag.Plant(sc)
    tot = cm = 0.0
    t06_min = None
    t06_mean = None
    live_T = np.empty((H, Z), dtype=np.float64)
    live_run = np.empty((H, K), dtype=np.float64)
    live_p = np.empty((H, K), dtype=np.float64)
    live_sp = np.empty((H, K), dtype=np.float64)
    live_rec = np.empty((H, K), dtype=np.float64)
    live_tw = np.empty(H, dtype=np.float64)

    for s in range(H):
        ts = sc.current_timestamp
        loc = sc.hvac.schedule._localize_or_convert_timezone(ts)
        before = sc.building.get_zone_average_temps()
        outside = float(sc._weather_controller.get_current_temp(ts))
        tv = _zone_temps_ordered(sc, pc)
        live_T[s] = tv
        if loc.hour == 6 and loc.minute == 0 and t06_min is None:
            t06_min = float(np.min(tv))
            t06_mean = float(np.mean(tv))

        r_k = opt_run[s].copy()
        sp_k = opt_sp[s].copy()
        p_k = opt_p[s].copy()
        rec_k = opt_rec[s].copy()
        d_z = opt_damp[s].copy()
        v_z = opt_valve[s].copy()
        tw_s = float(opt_tw[s])
        dpw_s = float(opt_dpw[s])
        t_water_live = float(sc.hvac.hot_water_system.supply_water_temperature_sensor)

        # Closed-loop feedback trim around optimized trajectory `best_T_opt[s+1]`
        # + occupied comfort safety net (prevents open-loop mismatch from causing comfort blowups!)
        t_tgt = best_T_opt[s + 1]
        is_occ = bool(base_traj["mode"][s]) and (base_traj["occ_tot"][s] > 0)
        for ai, grp in enumerate(pc.groups):
            if not grp.size:
                continue
            if is_occ:
                # Active occupied zones (high causal weight) must not violate comfort due to twin error
                act_g = grp[base_traj["w_occ"][s, grp] > 0.15 / max(Z, 1)]
                if act_g.size:
                    if float(np.min(tv[act_g])) < lo0 - 0.08 or float(np.max(tv[act_g])) > hi0 + 0.08:
                        r_k[ai] = 1.0
            if r_k[ai] < 0.5:
                continue
            t_ret = float(np.mean(tv[grp]))
            t_sa = min(float(sp_k[ai]), float(rec_k[ai] * t_ret + (1.0 - rec_k[ai]) * outside))
            t_err = t_tgt[grp] - tv[grp]
            if is_occ:
                # Enforce comfort floor/ceiling on active zones
                t_tgt_safe = np.where(
                    base_traj["w_occ"][s, grp] > 0.15 / max(Z, 1),
                    np.clip(t_tgt[grp], lo0 + 0.03, hi0 - 0.03),
                    t_tgt[grp],
                )
                t_err = t_tgt_safe - tv[grp]
            gain_g = np.maximum(pc.theta[grp, 5], 0.03)
            # Feedback delta heat only where twin & live diverged by > 0.05 K
            err_from_twin = best_T_opt[s, grp] - tv[grp]
            dq_fb = np.where(np.abs(err_from_twin) > 0.05, 0.75 * err_from_twin * 1000.0 / gain_g, 0.0)
            if is_occ:
                # Extra push if live temp is below lo0 or above hi0
                act_m = base_traj["w_occ"][s, grp] > 0.15 / max(Z, 1)
                dq_fb += np.where(act_m & (tv[grp] < lo0 + 0.04), (lo0 + 0.05 - tv[grp]) * 1000.0 / gain_g, 0.0)
                dq_fb -= np.where(act_m & (tv[grp] > hi0 - 0.04), (tv[grp] - (hi0 - 0.05)) * 1000.0 / gain_g, 0.0)

            f_avail = max_flow[grp] * math.sqrt(max(float(p_k[ai]), 200.0) / dp_des)
            for j_loc, jz in enumerate(grp):
                dq = float(dq_fb[j_loc])
                if abs(dq) < 40.0:
                    continue
                if dq > 0.0:
                    # Need more heat: raise valve first (at current damper), then damper up to kink!
                    c_a = float(d_z[jz] * f_avail[j_loc] * ac)
                    q_cap_air = c_a * max(max_dk - t_sa, 0.0)
                    q_cur = min(q_cap_air, float(v_z[jz] * wvc_z[jz] * math.sqrt(max(dpw_s, 0.5)) * max(t_water_live - t_sa, 0.0)))
                    q_want = q_cur + dq
                    if q_want > q_cap_air and t_sa < max_dk - 1.0:
                        f_need = q_want / (ac * max(max_dk - t_sa, 1.0))
                        d_new = min(1.0, max(float(d_z[jz]), f_need / max(float(f_avail[j_loc]), 1e-4)))
                        d_z[jz] = d_new
                    v_need = q_want / max(float(wvc_z[jz]) * math.sqrt(max(dpw_s, 1.0)) * max(t_water_live - t_sa, 1.0), 1.0)
                    v_z[jz] = float(np.clip(v_need, v_z[jz], 1.0))
                    if v_need > 1.0 and dpw_s < 18.0:
                        dpw_s = min(20.0, max(dpw_s, min(20.0, (v_need * math.sqrt(max(dpw_s, 1.0))) ** 2)))
                else:
                    # Need more cooling: cut valve first, then open damper if t_sa < tv[jz]
                    v_z[jz] = max(0.0, float(v_z[jz]) - (-dq) / max(float(wvc_z[jz]) * math.sqrt(max(dpw_s, 1.0)) * max(t_water_live - t_sa, 1.0), 1.0))
                    if t_sa < float(tv[jz]) - 0.5:
                        df = (-dq) / (ac * max(float(tv[jz]) - t_sa, 0.5))
                        d_z[jz] = float(np.clip(d_z[jz] + df / max(float(f_avail[j_loc]), 1e-4), min_damp, 1.0))

        pump_run = 1 if (float(np.max(v_z)) > 1e-4 and dpw_s > 0.05) else 0
        if pump_run == 0:
            dpw_s = 0.0
        live_run[s] = r_k; live_p[s] = p_k; live_sp[s] = sp_k; live_rec[s] = rec_k; live_tw[s] = tw_s

        act = _encode_action(pc, r_k, sp_k, p_k, rec_k, d_z, v_z, tw_s, dpw_s, pump_run)
        va = ev.validate_action(act, spec)
        plant.start()
        oc, rew, _, _, _ = ec.step(va)
        inf, rr = ec.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        e = 0.2 * float(rr.normalized_energy_cost)
        b = 0.2 * float(rr.normalized_carbon_emission)
        plant.record(fn, inf, before, outside, e + b)
        tot += -float(rew); cm += c

    sub, _ = plant.result(H)
    base_tot = float(np.mean(base_traj["step_tot_e5"]))
    rep_tot = (tot / H) * 1e5

    # Compute 6-bucket hourly actuator & temperature delta profile `du = u* - u_G1`
    hrs = base_traj["hr"]
    buckets = [
        ("pre_19_00", (hrs >= 19.0)),
        ("pre_00_04", (hrs >= 0.0) & (hrs < 4.0)),
        ("pre_04_06", (hrs >= 4.0) & (hrs < 6.0)),
        ("morn_06_10", (hrs >= 6.0) & (hrs < 10.0)),
        ("mid_10_14", (hrs >= 10.0) & (hrs < 14.0)),
        ("aft_14_19", (hrs >= 14.0) & (hrs < 19.0)),
    ]
    du_buckets = {}
    for bname, mask in buckets:
        if not np.any(mask):
            continue
        du_buckets[bname] = dict(
            n=int(np.sum(mask)),
            d_run=round(float(np.mean(live_run[mask] - base_traj["run"][mask])), 3),
            d_P_pa=round(float(np.mean(live_p[mask] - base_traj["p_ahu"][mask])), 1),
            d_sp_k=round(float(np.mean(live_sp[mask] - base_traj["sp"][mask])), 2),
            d_rec=round(float(np.mean(live_rec[mask] - base_traj["rec"][mask])), 3),
            d_Tw_k=round(float(np.mean(live_tw[mask] - base_traj["tw_sp"][mask])), 2),
            d_T_mean_k=round(float(np.mean(live_T[mask] - base_traj["T"][:-1][mask])), 2),
        )

    return dict(
        twin_rmse_k=round(twin_rmse_k, 3),
        twin_d_e5=round(best_twin - base_twin_e5, 3),
        replay_tot_e5=round(rep_tot, 3),
        replay_d_e5=round(rep_tot - base_tot, 3),
        replay_cm_e5=round((cm / H) * 1e5, 3),
        replay_gas_e5=round(sub["burner_reward_loss"] * 1e5, 3),
        replay_ch_e5=round(sub["chiller_reward_loss"] * 1e5, 3),
        replay_fan_e5=round(sub["blower_reward_loss"] * 1e5, 3),
        replay_pm_e5=round(sub["pump_reward_loss"] * 1e5, 3),
        t06_min=round(t06_min, 2) if t06_min is not None else None,
        t06_mean=round(t06_mean, 2) if t06_mean is not None else None,
        du_buckets=du_buckets,
    )


def _run_one_scenario(scenario: str, regime: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils import conversion_utils
    from experiments.v16_phase4b_methods import V16G1OptimalEconFlushNoMemPolicy

    fname = f"p8a__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    folder = bspec.pair_directory_any(scenario)

    random.seed(0); np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    pol = ev.initialize_policy(V16G1OptimalEconFlushNoMemPolicy, meta, spec)

    obs, _ = env.reset()
    sim = env.building.simulator

    checkpoints = []
    seen_deep = 0
    seen_normal = 0
    t_start = time.monotonic()

    for step_i in range(steps):
        ts = sim.current_timestamp
        loc = sim.hvac.schedule._localize_or_convert_timezone(ts)
        if regime == "winter":
            if loc.hour == 19 and loc.minute == 0 and step_i >= 144 and (len(checkpoints) < 3):
                tmr = loc + pd.Timedelta(days=1)
                if conversion_utils.is_work_day(tmr):
                    is_deep_tmr = bool(pol._v15_seen_occ and (int(pol._v15_off_steps) + 132 >= 240))
                    want = (is_deep_tmr and seen_deep < 1) or ((not is_deep_tmr) and seen_normal < 2)
                    if want:
                        t_vec = _zone_temps_ordered(sim, pol)
                        out_now = float(sim._weather_controller.get_current_temp(ts))
                        ck = dict(
                            step=step_i,
                            timestamp=str(loc),
                            tomorrow_date=str(tmr.date()),
                            is_deep_tomorrow=is_deep_tmr,
                            t_mean_start=round(float(np.mean(t_vec)), 2),
                            t_min_start=round(float(np.min(t_vec)), 2),
                            t_out_start=round(out_now, 2),
                            arms={},
                        )
                        base_res, base_traj = _roll_branch(env, pol, obs, spec, 288, None, record_traj=True)
                        ck["arms"]["BASE_G1"] = base_res
                        ck["bptt_causal"] = _bptt_optimize_and_replay(env, pol, obs, spec, 288, base_traj, exact_weather=False)
                        ck["bptt_exactw"] = _bptt_optimize_and_replay(env, pol, obs, spec, 288, base_traj, exact_weather=True)
                        ck["arms"]["W_pde_shoot"] = _roll_branch(env, pol, obs, spec, 288, _patch_w_pde_shoot)
                        ck["arms"]["W_starved_floor"] = _roll_branch(env, pol, obs, spec, 288, _patch_w_starved_floor)
                        ck["arms"]["W_starved_nbr"] = _roll_branch(env, pol, obs, spec, 288, _patch_w_starved_nbr)
                        def _both_w(p):
                            _patch_w_pde_shoot(p)
                            _patch_w_starved_floor(p)
                            _patch_w_starved_nbr(p)
                        ck["arms"]["W_pde_plus_nbr"] = _roll_branch(env, pol, obs, spec, 288, _both_w)
                        ck["arms"]["W_rh_mpc"] = _roll_branch(env, pol, obs, spec, 288, lambda p: _patch_rh_mpc(p, True))
                        checkpoints.append(ck)
                        if is_deep_tmr:
                            seen_deep += 1
                        else:
                            seen_normal += 1
        else:
            if loc.hour == 0 and loc.minute == 0 and step_i >= 200 and (len(checkpoints) < 3):
                if conversion_utils.is_work_day(loc):
                    if len(checkpoints) == 0 or (step_i - checkpoints[-1]["step"] >= 576):
                        t_vec = _zone_temps_ordered(sim, pol)
                        out_now = float(sim._weather_controller.get_current_temp(ts))
                        ck = dict(
                            step=step_i,
                            timestamp=str(loc),
                            date=str(loc.date()),
                            dow=int(loc.weekday()),
                            t_mean_start=round(float(np.mean(t_vec)), 2),
                            t_max_start=round(float(np.max(t_vec)), 2),
                            t_out_start=round(out_now, 2),
                            arms={},
                        )
                        base_res, base_traj = _roll_branch(env, pol, obs, spec, 360, None, record_traj=True)
                        ck["arms"]["BASE_G1"] = base_res
                        ck["bptt_causal"] = _bptt_optimize_and_replay(env, pol, obs, spec, 360, base_traj, exact_weather=False)
                        ck["bptt_exactw"] = _bptt_optimize_and_replay(env, pol, obs, spec, 360, base_traj, exact_weather=True)
                        for h_c in (1.5, 2.5, 4.0):
                            ck["arms"][f"C_pre_{h_c:.1f}"] = _roll_branch(
                                env, pol, obs, spec, 360, lambda p, hc=h_c: _patch_c_pre_cap(p, hc)
                            )
                        ck["arms"]["C_pde_shoot"] = _roll_branch(env, pol, obs, spec, 360, _patch_c_pde_shoot)
                        ck["arms"]["C_rh_mpc"] = _roll_branch(env, pol, obs, spec, 360, lambda p: _patch_rh_mpc(p, False))
                        checkpoints.append(ck)

        raw = pol.get_action(obs)
        obs, _, _, _, _ = env.step(ev.validate_action(raw, spec))

    agg = {}
    if checkpoints:
        arm_keys = [k for k in checkpoints[0]["arms"].keys() if k != "BASE_G1"]
        agg["mean_base_e5"] = round(float(np.mean([c["arms"]["BASE_G1"]["tot_e5"] for c in checkpoints])), 3)
        agg["arms_d_e5"] = {
            k: round(float(np.mean([c["arms"][k]["tot_e5"] - c["arms"]["BASE_G1"]["tot_e5"] for c in checkpoints])), 3)
            for k in arm_keys
        }
        agg["arms_d_cm_e5"] = {
            k: round(float(np.mean([c["arms"][k]["cm_e5"] - c["arms"]["BASE_G1"]["cm_e5"] for c in checkpoints])), 3)
            for k in arm_keys
        }
        agg["bptt_causal_d_e5"] = round(float(np.mean([c["bptt_causal"]["replay_d_e5"] for c in checkpoints])), 3)
        agg["bptt_exactw_d_e5"] = round(float(np.mean([c["bptt_exactw"]["replay_d_e5"] for c in checkpoints])), 3)
        agg["bptt_exactw_twin_d_e5"] = round(float(np.mean([c["bptt_exactw"]["twin_d_e5"] for c in checkpoints])), 3)
        agg["bptt_exactw_rmse_k"] = round(float(np.mean([c["bptt_exactw"]["twin_rmse_k"] for c in checkpoints])), 3)
        agg["oracle_struct_d_e5"] = round(float(np.mean([
            min([0.0] + [c["arms"][k]["tot_e5"] - c["arms"]["BASE_G1"]["tot_e5"] for k in arm_keys])
            for c in checkpoints
        ])), 3)
        agg["oracle_all_d_e5"] = round(float(np.mean([
            min([0.0, c["bptt_causal"]["replay_d_e5"], c["bptt_exactw"]["replay_d_e5"]]
                + [c["arms"][k]["tot_e5"] - c["arms"]["BASE_G1"]["tot_e5"] for k in arm_keys])
            for c in checkpoints
        ])), 3)

    payload = dict(
        scenario=scenario,
        regime=regime,
        steps=steps,
        n_zones=int(pol.n_zones),
        num_ahus=int(pol.num_ahus),
        elapsed_s=round(time.monotonic() - t_start, 1),
        n_checkpoints=len(checkpoints),
        aggregate=agg,
        checkpoints=checkpoints,
    )
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[DONE] {scenario:28s} ({regime:7s}, {len(checkpoints)} cks, {payload['elapsed_s']:.0f}s) | {agg}", flush=True)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (STAGE / "plan_run.json")
    cfg = json.loads(cfg_path.read_text())
    tasks = cfg["tasks"]
    steps = int(cfg["steps"])
    max_workers = int(cfg.get("max_workers", 4))
    for sc, _ in tasks:
        bspec.pair_directory_any(sc)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks)), mp_context=ctx) as ex:
        futs = {ex.submit(_run_one_scenario, sc, reg, steps): sc for sc, reg in tasks}
        for f in as_completed(futs):
            f.result()
    print("ALL_P8A_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--vms", type=int, default=3)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    compile(REMOTE_PROBE_WORKER, "v16_p8a_worker.py", "exec")
    out_dir = ROOT / "results/v16_true_optimal_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(sc, "winter") for sc in WINTER_SCENARIOS] + [(sc, "cooling") for sc in COOLING_SCENARIOS]
    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_p8a"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(3, max(1, args.vms), len(tasks))
        for i in range(n_vms):
            sname = f"sbv16p8a_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_p8a_bundle.zip"
            _bundle_zip(zpath, REMOTE_PROBE_WORKER)
            with zipfile.ZipFile(zpath, "a", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("v16_p8a/worker.py", REMOTE_PROBE_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_p8a_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[tuple[str, str]]] = [[] for _ in active]
            for idx, item in enumerate(tasks):
                shards[idx % len(active)].append(item)

            for sn, sh in zip(active, shards):
                if sh:
                    print(f"[{sn}] launching {len(sh)} scenarios: {[s for s, _ in sh]}", flush=True)
                    launch_bg_job(
                        sn,
                        {"tasks": sh, "steps": args.steps, "max_workers": min(args.workers, len(sh))},
                        "run",
                        remote_stage,
                    )

            def _wait_fetch(sn: str, sh: list) -> None:
                if not sh:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600)
                print(f"[{sn}] completed. Tail:\n{log_txt[-1800:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_p8a/out'); "
                    "z = Path('/content/work/v16_p8a/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"p8a_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_p8a/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(out_dir)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        rows = {}
        for sc, _ in tasks:
            p = out_dir / f"p8a__{sc.replace('/', '__')}.json"
            if p.exists():
                rows[sc] = json.loads(p.read_text())

        w_rows = [rows[s] for s in WINTER_SCENARIOS if s in rows and rows[s]["n_checkpoints"] > 0]
        c_rows = [rows[s] for s in COOLING_SCENARIOS if s in rows and rows[s]["n_checkpoints"] > 0]
        all_rows = w_rows + c_rows

        def _summarize(sub_rows):
            if not sub_rows:
                return {}
            ak = list(sub_rows[0]["aggregate"]["arms_d_e5"].keys())
            return dict(
                n_scenarios=len(sub_rows),
                mean_base_e5=round(fmean(r["aggregate"]["mean_base_e5"] for r in sub_rows), 2),
                mean_arms_d_e5={k: round(fmean(r["aggregate"]["arms_d_e5"][k] for r in sub_rows), 2) for k in ak},
                mean_arms_d_cm_e5={k: round(fmean(r["aggregate"]["arms_d_cm_e5"][k] for r in sub_rows), 2) for k in ak},
                mean_bptt_causal_d_e5=round(fmean(r["aggregate"]["bptt_causal_d_e5"] for r in sub_rows), 2),
                mean_bptt_exactw_d_e5=round(fmean(r["aggregate"]["bptt_exactw_d_e5"] for r in sub_rows), 2),
                mean_bptt_exactw_twin_d_e5=round(fmean(r["aggregate"]["bptt_exactw_twin_d_e5"] for r in sub_rows), 2),
                mean_bptt_rmse_k=round(fmean(r["aggregate"]["bptt_exactw_rmse_k"] for r in sub_rows), 3),
                mean_oracle_struct_d_e5=round(fmean(r["aggregate"]["oracle_struct_d_e5"] for r in sub_rows), 2),
                mean_oracle_all_d_e5=round(fmean(r["aggregate"]["oracle_all_d_e5"] for r in sub_rows), 2),
            )

        w_summary = _summarize(w_rows)
        c_summary = _summarize(c_rows)
        comb = {}
        if all_rows:
            mb = round(fmean(r["aggregate"]["mean_base_e5"] for r in all_rows), 2)
            mc = round(fmean(r["aggregate"]["bptt_causal_d_e5"] for r in all_rows), 2)
            me = round(fmean(r["aggregate"]["bptt_exactw_d_e5"] for r in all_rows), 2)
            mt = round(fmean(r["aggregate"]["bptt_exactw_twin_d_e5"] for r in all_rows), 2)
            ms = round(fmean(r["aggregate"]["oracle_struct_d_e5"] for r in all_rows), 2)
            ma = round(fmean(r["aggregate"]["oracle_all_d_e5"] for r in all_rows), 2)
            comb = dict(
                n_scenarios=len(all_rows),
                mean_base_e5=mb,
                mean_bptt_causal_d_e5=mc,
                mean_bptt_exactw_d_e5=me,
                mean_bptt_exactw_twin_d_e5=mt,
                mean_oracle_struct_d_e5=ms,
                mean_oracle_all_d_e5=ma,
                oracle_all_rel_pct=round(ma / max(mb, 1e-9) * 100.0, 3),
            )

        summary = dict(
            steps=args.steps,
            elapsed_min=round((time.monotonic() - t0) / 60.0, 2),
            winter_summary=w_summary,
            cooling_summary=c_summary,
            combined_8sc=comb,
            per_scenario=rows,
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n=== Phase 8A True Optimal & Structural Probe ({summary['elapsed_min']} min) ===", flush=True)
        print("WINTER:", json.dumps(w_summary, indent=2), flush=True)
        print("COOLING:", json.dumps(c_summary, indent=2), flush=True)
        print("COMBINED_8SC:", json.dumps(comb, indent=2), flush=True)
        print(f"Saved -> {out_dir / 'summary.json'}", flush=True)
    finally:
        for sn in attempted:
            try:
                retry(lambda s=sn: stop_session(s), attempts=8, delay=5.0)
                print(f"[cleanup] stopped {sn}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[cleanup] warn stopping {sn}: {exc}", flush=True)
        try:
            print("[after]", retry(account, attempts=6, delay=4.0), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[after] warn: {exc}", flush=True)


if __name__ == "__main__":
    main()
