"""Phase 7A: Full-Horizon (24h-30h) Live-Simulator Trajectory Ceiling Probe on Colab.

Runs 100% on 3 `--high-mem` Google Colab VMs (ZERO local simulation!) across 10 disjoint
`Train-30` + `OD10` scenarios (5 winter heating + 5 cooling/temperate, ZERO `Eval-18`):
  - Winter (5): ood_b4/fairbanks_1, ood_b0/minneapolis_1, building_train_1/fairbanks_1,
                building_train_8/fairbanks_8, ood_b2/denver_1
  - Cooling (5): ood_b0/phoenix_5, building_train_1/phoenix_5, ood_b4/singapore_5,
                 building_train_2/denver_8, ood_b2/atlanta_4

For each scenario, rolls `G1_nm` (`V16G1OptimalEconFlushNoMemPolicy`) forward 10 days
(`2,880` steps) and branches `_deepcopy_env` at up to 4 representative workday checkpoints:
  - Winter checkpoints (`19:00` evening before workday):
      * 24h (`288`-step) prestart cap sweep: W0, W_cap_1.5..W_cap_7.5 (zero `l2_mp`, latched deep)
      * 35h (`420`-step, through `06:00` Day d+1) occupied/EOD arms: W0_420, W_eod_coast, W_occ_pulse
  - Cooling checkpoints (`00:00` start of workday):
      * 30h (`360`-step, through `06:00` Day d+1) arms: C0, C_tou_deep, C_tou_mod,
        C_peak_shed, C_tou_plus_shed, C_eod_coast, C_econ_agg, C_occ_pulse

Writes `/home/l/D/Kaggle/results/v16_paradigm_ceiling/summary.json`.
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
    "building_train_2/denver_8",
    "ood_b2/atlanta_4",
]

DEFAULT_SCENARIOS: list[str] = WINTER_SCENARIOS + COOLING_SCENARIOS

REMOTE_CEILING_WORKER = r'''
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
STAGE = WORK / "v16_ceiling"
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


def _extract_true_areal_cap_kj_m2k(sim) -> dict:
    """Diagnostic-only ground-truth thermal capacitance summary of sim.building."""
    b = sim.building
    try:
        cv_m = float(getattr(b, "cv_size_cm", 20.0)) / 100.0
        fh_m = float(getattr(b, "floor_height_cm", 300.0)) / 100.0
        cv_vol = cv_m * cv_m * fh_m
        cv_area = cv_m * cv_m
        dens = np.asarray(b.density, dtype=np.float64)
        cp = np.asarray(b.heat_capacity, dtype=np.float64)
        room_dict = getattr(b, "room_dict", {})
        room_cvs = sum(
            len(coords)
            for rn, coords in room_dict.items()
            if rn not in ("exterior_space", "interior_wall")
        )
        floor_area_m2 = max(1.0, room_cvs * cv_area)
        # Active building fabric (exclude exterior space == -1 in cv_type if available)
        cv_type = getattr(b, "cv_type", None)
        if cv_type is not None:
            ct = np.asarray(cv_type)
            mask = ct != -1
        else:
            mask = np.ones_like(dens, dtype=bool)
        fabric_j_k = float(np.sum(dens[mask] * cp[mask]) * cv_vol)
        imass = getattr(b, "interior_mass", None)
        slab_j_k = 0.0
        if imass is not None:
            im_mask = getattr(imass, "mask", None)
            im_prop = getattr(imass, "properties", None)
            if im_mask is not None and im_prop is not None:
                slab_j_k = float(np.sum(im_mask) * float(im_prop.density) * float(im_prop.heat_capacity) * cv_vol)
        return dict(
            floor_area_m2=round(floor_area_m2, 1),
            fabric_kj_m2k=round((fabric_j_k / floor_area_m2) / 1000.0, 2),
            slab_kj_m2k=round((slab_j_k / floor_area_m2) / 1000.0, 2),
            total_kj_m2k=round(((fabric_j_k + slab_j_k) / floor_area_m2) / 1000.0, 2),
        )
    except Exception as exc:  # noqa: BLE001
        return dict(error=str(exc))


def _patch_winter_cap_policy(pc, h_cap: float):
    """Wrap cloned G1_nm policy with hard wakeup cap H_cap, latched deep prestart, zero l2_mp."""
    pc.V9_ENABLE_MORN_OCC_PRIO = False
    pc.V9_STARVED_DEEP_PRE_H = max(4.0, float(h_cap))
    pc._p7_deep_latched = np.zeros(pc.num_ahus, dtype=bool)
    orig_band = pc._band

    def _wrapped_band(self, obs, t):
        old_deep = self.V9_STARVED_DEEP_PRE_H
        self.V9_STARVED_DEEP_PRE_H = max(4.0, float(h_cap))
        try:
            low, high, mode = orig_band(obs, t)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_deep

        if mode:
            self._p7_deep_latched[:] = False
            return low, high, mode

        hr = float(self.step_meta.get("hour", 0.0))
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        lo0 = float(self.comfort_band[0])

        if rem_h > float(h_cap) + 1e-4:
            self._p7_deep_latched[:] = False
            low = np.full(self.n_zones, s_min, dtype=np.float64)
            self._early_preheat_active = False
            lead_ok = (rem_h <= float(h_cap) + 0.50) and np.all(np.isfinite(t)) and (float(np.min(t)) < lo0 - 0.5)
            self._early_tank_preheat = bool(lead_ok)
            if (not lead_ok) and float(np.min(high)) >= s_max - 1.0:
                self._standby_all_off = True
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        # Inside rem_h <= h_cap: latch deep prestart per AHU once active to stop 97-bounce cycling!
        if (not soon) and (0.0 < rem_h <= float(h_cap)) and np.all(np.isfinite(t)):
            rem_steps = max(1, int(round(rem_h * 12.0)))
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            target_lo = lo0 + 0.08
            changed = False
            new_low = low.copy()
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if np.any(low[grp] > s_min + 1.0):
                    self._p7_deep_latched[ai] = True
                elif self._p7_deep_latched[ai] and float(np.max(deficit[grp])) >= 2.0:
                    # Keep latched smoothly instead of bouncing OFF when deficit dips below 14.0 K
                    alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 0.68)
                    max_lift = deficit[grp] / np.maximum(req_raw[grp], 0.5)
                    cap_floor = target_lo - 0.85 * max_lift * (rem_steps - 1.0)
                    st = np.minimum(target_lo, np.maximum(t[grp] + 1.05 * alpha_h * deficit[grp], cap_floor))
                    urg = deficit[grp] >= 1.5
                    if np.any(urg):
                        new_low[grp] = np.where(urg, np.maximum(new_low[grp], st), new_low[grp])
                        changed = True
            if changed:
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                low, high = self._ordered_band(new_low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    pc._band = types.MethodType(_wrapped_band, pc)


def _patch_winter_eod_coast(pc):
    """Wrap cloned G1_nm policy with 16:30-18:55 heating EOD slab coast-down + boiler drain."""
    orig_cand = pc._candidate_objectives
    orig_choose = pc._choose_ahu
    orig_wt = pc._water_target

    def _wrapped_cand(self, group, temperature, free, low, high, max_flow, outside, water):
        hr = float(self._cur_hour)
        old_kh = self.V15_KAPPA_HEAT
        old_k = self.phys_kappa
        if self.plan_mode and 16.5 <= hr < 18.92:
            frac = min(1.0, max(0.0, (hr - 16.5) / 2.42))
            k_new = 3.4 - frac * (3.4 - 0.75)
            self.V15_KAPPA_HEAT = k_new
            self.phys_kappa = min(old_k, k_new)
        try:
            return orig_cand(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.V15_KAPPA_HEAT = old_kh
            self.phys_kappa = old_k

    def _wrapped_choose(self, group, temperature, free, low, high, max_flow, outside, water):
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        ch = orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        hr = float(self._cur_hour)
        if (
            self.plan_mode
            and ch["run"]
            and (not self._standby_all_off)
            and (16.5 <= hr < 18.92)
            and getattr(self, "off_prediction", None) is not None
        ):
            act = (~self._v9_latched_mask[group]) & (low[group] >= float(self.comfort_band[0]) - 0.5)
            if np.any(act):
                rem_steps = max(1.0, (float(self.end_hour) - hr) * 12.0)
                t_g = temperature[group]
                d_off = self.off_prediction[group, 0]
                if bool(np.all(t_g[act] + d_off[act] * rem_steps >= 293.96)):
                    off_cmd = self._off(group, float(outside))
                    self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
                    return off_cmd
        return ch

    def _wrapped_wt(self):
        tw = orig_wt()
        hr = float(self._cur_hour)
        if self.plan_mode and (not self._standby_all_off) and (16.5 <= hr < 18.98) and self._active_q:
            obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
            q = np.concatenate(self._active_q)
            sa = np.concatenate(self._active_sa)
            drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(16.5)) + 2.0))
            drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
            if obs_tw > drain_floor + 1.0:
                self.held_water_target = 310.0
                return 310.0
        return tw

    pc._candidate_objectives = types.MethodType(_wrapped_cand, pc)
    pc._choose_ahu = types.MethodType(_wrapped_choose, pc)
    pc._water_target = types.MethodType(_wrapped_wt, pc)


def _patch_winter_occ_pulse(pc):
    """Wrap cloned G1_nm policy with 09:30-18:30 synchronized heating hysteresis pulse-coast."""
    orig_choose = pc._choose_ahu
    pc._p7_last_pulse = np.full(pc.num_ahus, -10, dtype=np.int32)

    def _wrapped_choose(self, group, temperature, free, low, high, max_flow, outside, water):
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        ch = orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        hr = float(self._cur_hour)
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        if (
            (not self.plan_mode)
            or self._standby_all_off
            or self.is_arrival_step
            or bool(self._v9_ahu_off[ai])
            or (not ch["run"])
            or (not (9.5 <= hr < 18.5))
            or (not math.isfinite(out_f))
            or out_f >= float(self.comfort_band[0]) - 2.0
            or getattr(self, "off_prediction", None) is None
        ):
            return ch

        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act = (~self._v9_latched_mask[group]) & (low[group] >= cb0 - 0.5)
        if not np.any(act):
            return ch
        t_g = temperature[group]
        d_off = self.off_prediction[group, 0]
        tp_off = t_g + d_off
        if float(ch["pressure"]) <= 220.0 and bool(np.all((t_g[act] >= cb0 + 0.06) & (t_g[act] <= cb1 - 0.30))):
            if bool(np.all(tp_off[act] >= cb0 + 0.03)) and bool(np.all(tp_off[act] <= cb1 - 0.10)):
                off_cmd = self._off(group, out_f)
                self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
                return off_cmd
        if (
            float(ch["pressure"]) <= 220.0
            and int(self._p7_last_pulse[ai]) < int(self.step_count) - 1
            and bool(np.all(t_g[act] <= cb1 - 0.45))
            and float(np.min(tp_off[act])) < cb0 + 0.03
            and float(np.min(t_g[act])) >= cb0 - 0.08
            and np.any(np.asarray(ch["reheat"]) > 20.0)
        ):
            low_p = low.copy()
            low_p[group[act]] = np.maximum(low_p[group[act]], cb0 + 0.38)
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, self._off(group, out_f))
            ch2 = orig_choose(group, temperature, free, low_p, high, max_flow, outside, water)
            if ch2["run"] and float(ch2["pressure"]) <= 240.0:
                self._p7_last_pulse[ai] = int(self.step_count)
                return ch2
            # fallback restore
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, self._off(group, out_f))
            return orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        return ch

    pc._choose_ahu = types.MethodType(_wrapped_choose, pc)


def _patch_cooling_tou(pc, start_h: float, t_floor: float, eta: float, max_p: float):
    """Wrap cloned G1_nm policy with stronger morning TOU slab-charging credit."""
    orig_sv = pc._cooling_storage_v
    orig_b3 = pc._b3_candidate_objectives

    def _wrapped_sv(self, group, t, d, gain, outside, has_heat, low):
        out = float(outside) if np.isfinite(outside) else float("nan")
        hr = float(self._cur_hour)
        if (
            (not has_heat)
            and math.isfinite(out)
            and (start_h <= hr < 12.0)
            and out >= 295.0
            and (not self.weekend)
            and (not np.any(t + d < float(self.comfort_band[0]) + 0.35))
        ):
            t_peak = self._peak_outside_est(out)
            if t_peak >= 299.5:
                hi0 = float(self.comfort_band[1])
                t_fut = 0.25 * out + 0.75 * t_peak
                c_now = self._elec_weight_at(int(hr))
                c_fut = self._elec_weight_at(14)
                phi_now = 1.0 + 0.30 * max(out - t_floor, 0.0) / max(t_floor - 285.0, 4.0)
                phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
                v_per_w = eta * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.012)
                if v_per_w > (phi_now / 3.5) * 1.01:
                    self._v16_desert_active = True
                    self._v17_active_tou_pmax = max_p
                    self._v17_active_tou_floor = t_floor
                    return v_per_w * (1000.0 / gain)
        return orig_sv(group, t, d, gain, outside, has_heat, low)

    def _wrapped_b3(self, group, temperature, free, low, high, max_flow, outside, water):
        hr = float(self._cur_hour)
        old_df, old_tf = self.V16_DESERT_T_FLOOR, self.V17_TROP_T_FLOOR
        if start_h <= hr < 12.0:
            self.V16_DESERT_T_FLOOR = t_floor
            self.V17_TROP_T_FLOOR = t_floor
        try:
            return orig_b3(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.V16_DESERT_T_FLOOR, self.V17_TROP_T_FLOOR = old_df, old_tf

    pc._cooling_storage_v = types.MethodType(_wrapped_sv, pc)
    pc._b3_candidate_objectives = types.MethodType(_wrapped_b3, pc)


def _patch_cooling_peak_shed(pc):
    """Wrap cloned G1_nm policy with 12:30-18:55 peak-TOU tight steady margin + phys_kappa=2.35."""
    orig_band = pc._band
    orig_cand = pc._candidate_objectives

    def _wrapped_band(self, obs, t):
        hr = float(self.step_meta.get("hour", 0.0)) if getattr(self, "step_meta", None) else 0.0
        old_tm = self.V9_TIGHT_STEADY_MARGIN
        if 12.5 <= hr < 18.92:
            self.V9_TIGHT_STEADY_MARGIN = True
        try:
            return orig_band(obs, t)
        finally:
            self.V9_TIGHT_STEADY_MARGIN = old_tm

    def _wrapped_cand(self, group, temperature, free, low, high, max_flow, outside, water):
        hr = float(self._cur_hour)
        old_k = self.phys_kappa
        if self.plan_mode and 12.5 <= hr < 18.92:
            self.phys_kappa = min(old_k, 2.35)
        try:
            return orig_cand(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    pc._band = types.MethodType(_wrapped_band, pc)
    pc._candidate_objectives = types.MethodType(_wrapped_cand, pc)


def _patch_cooling_eod_coast(pc):
    """Wrap cloned G1_nm policy with 16:30-18:55 cooling EOD coast-down."""
    orig_cand = pc._candidate_objectives
    orig_choose = pc._choose_ahu

    def _wrapped_cand(self, group, temperature, free, low, high, max_flow, outside, water):
        hr = float(self._cur_hour)
        old_k = self.phys_kappa
        if self.plan_mode and 16.5 <= hr < 18.92:
            frac = min(1.0, max(0.0, (hr - 16.5) / 2.42))
            self.phys_kappa = min(old_k, 4.0 - frac * (4.0 - 0.75))
        try:
            return orig_cand(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    def _wrapped_choose(self, group, temperature, free, low, high, max_flow, outside, water):
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        ch = orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        hr = float(self._cur_hour)
        if (
            self.plan_mode
            and ch["run"]
            and (not self._standby_all_off)
            and (16.5 <= hr < 18.92)
            and float(np.sum(ch["reheat"])) <= 10.0
            and getattr(self, "off_prediction", None) is not None
        ):
            act = (~self._v9_latched_mask[group]) & (low[group] >= float(self.comfort_band[0]) - 0.5)
            if np.any(act):
                t_g = temperature[group]
                d_off = self.off_prediction[group, 0]
                if bool(np.all(t_g[act] + d_off[act] <= 297.02)):
                    off_cmd = self._off(group, float(outside))
                    self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
                    return off_cmd
        return ch

    pc._candidate_objectives = types.MethodType(_wrapped_cand, pc)
    pc._choose_ahu = types.MethodType(_wrapped_choose, pc)


def _patch_cooling_econ_agg(pc):
    pc.V9_NF_MIN_PEAK_K = 294.5
    pc.V9_NF_MIN_DIFF_K = 1.0
    pc.V9_NF_ROI_NIGHT = 1.20
    pc.V9_NF_ROI_MORN = 1.25


def _patch_cooling_occ_pulse(pc):
    """Apply L1 cooling interior deadband hysteresis duty-cycling on cloned G1_nm."""
    orig_choose = pc._choose_ahu
    pc._p7_last_c_chg = np.full(pc.num_ahus, -10, dtype=np.int32)

    def _wrapped_choose(self, group, temperature, free, low, high, max_flow, outside, water):
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        ch = orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        hr = float(self._cur_hour)
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        if (
            (not self.plan_mode)
            or self._standby_all_off
            or self.is_arrival_step
            or bool(self._v9_ahu_off[ai])
            or (not ch["run"])
            or (not (6.35 <= hr < 18.65))
            or (not math.isfinite(out_f))
            or getattr(self, "off_prediction", None) is None
            or (hr < 12.0 and bool(getattr(self, "_b0_last_had_tou", False)))
            or float(np.sum(ch["reheat"])) > 10.0
        ):
            return ch
        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act = (~self._v9_latched_mask[group]) & (low[group] >= cb0 - 0.5)
        if not np.any(act):
            return ch
        air = temperature[group]
        if out_f < float(np.mean(air[act])) - 1.2 and float(ch["recirc"]) < 0.65:
            return ch
        d_off = self.off_prediction[group, 0]
        tp_off = air + d_off
        if (
            float(ch["pressure"]) <= 255.0
            and bool(np.all(air[act] >= cb0 + 0.13))
            and bool(np.all(air[act] <= cb1 - 0.13))
            and bool(np.all(tp_off[act] >= cb0 + 0.09))
            and bool(np.all(tp_off[act] <= cb1 - 0.09))
        ):
            off_cmd = self._off(group, out_f)
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
            return off_cmd
        return ch

    pc._choose_ahu = types.MethodType(_wrapped_choose, pc)


def _roll_branch(env_base, pol_base, obs_base, spec, horizon: int, patch_fn=None) -> dict:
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
    for k in range(horizon):
        ts = sc.current_timestamp
        loc = sc.hvac.schedule._localize_or_convert_timezone(ts)
        before = sc.building.get_zone_average_temps()
        outside = float(sc._weather_controller.get_current_temp(ts))
        if loc.hour == 6 and loc.minute == 0 and t06_min is None:
            tv = _zone_temps_ordered(sc, pc)
            t06_min = float(np.min(tv))
            t06_mean = float(np.mean(tv))
        raw = pc.get_action(oc)
        va = ev.validate_action(raw, spec)
        plant.start()
        oc, rew, _, _, _ = ec.step(va)
        inf, rr = ec.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        e = 0.2 * float(rr.normalized_energy_cost)
        b = 0.2 * float(rr.normalized_carbon_emission)
        t = -float(rew)
        plant.record(fn, inf, before, outside, e + b)
        tot += t; cm += c; en += e; cb += b

    sub, _ = plant.result(horizon)
    t_end = _zone_temps_ordered(sc, pc)
    return dict(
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


def _run_one_scenario(scenario: str, regime: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils import conversion_utils
    from experiments.v16_phase4b_methods import V16G1OptimalEconFlushNoMemPolicy

    fname = f"ceiling__{scenario.replace('/', '__')}.json"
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
    cap_info = _extract_true_areal_cap_kj_m2k(sim)

    checkpoints = []
    # Collect up to 4 diverse workday checkpoints over the 10-day (`2,880`-step) run
    seen_deep = 0
    seen_normal = 0
    t_start = time.monotonic()

    for step_i in range(steps):
        ts = sim.current_timestamp
        loc = sim.hvac.schedule._localize_or_convert_timezone(ts)
        if regime == "winter":
            # Trigger at 19:00 before a workday (excluding Day 0 evening if policy hasn't learned 1 workday yet? No, include Sun Day 0 -> Mon Day 1 OR Mon -> Tue!)
            if loc.hour == 19 and loc.minute == 0 and step_i >= 144 and (len(checkpoints) < 4):
                tmr = loc + pd.Timedelta(days=1)
                if conversion_utils.is_work_day(tmr):
                    # Tomorrow is deep soak if off_steps by 06:00 tomorrow will be >= 240
                    # (currently at 19:00, 11h = 132 steps until 06:00 -> deep if off_steps >= 108 now!)
                    is_deep_tmr = bool(pol._v15_seen_occ and (int(pol._v15_off_steps) + 132 >= 240))
                    want = (is_deep_tmr and seen_deep < 2) or ((not is_deep_tmr) and seen_normal < 2)
                    if want:
                        t_vec = _zone_temps_ordered(sim, pol)
                        out_now = float(sim._weather_controller.get_current_temp(ts))
                        ck = dict(
                            step=step_i,
                            timestamp=str(loc),
                            tomorrow_date=str(tmr.date()),
                            tomorrow_dow=int(tmr.weekday()),
                            is_deep_tomorrow=is_deep_tmr,
                            off_steps_19=int(pol._v15_off_steps),
                            t_mean_19=round(float(np.mean(t_vec)), 2),
                            t_min_19=round(float(np.min(t_vec)), 2),
                            t_out_19=round(out_now, 2),
                            mean_gain=round(float(np.mean(pol.theta[:, 5])), 5),
                            arms_24h={},
                            arms_35h={},
                        )
                        # 24h (`288`-step) prestart wakeup cap sweep
                        ck["arms_24h"]["W0"] = _roll_branch(env, pol, obs, spec, 288, None)
                        for h_cap in (1.5, 2.5, 3.5, 4.5, 6.0, 7.5):
                            aname = f"W_cap_{h_cap:.1f}"
                            ck["arms_24h"][aname] = _roll_branch(
                                env, pol, obs, spec, 288,
                                lambda p, hc=h_cap: _patch_winter_cap_policy(p, hc),
                            )
                        # 35h (`420`-step, through `06:00` Day d+1) EOD & occupied pulse arms
                        ck["arms_35h"]["W0"] = _roll_branch(env, pol, obs, spec, 420, None)
                        ck["arms_35h"]["W_eod_coast"] = _roll_branch(env, pol, obs, spec, 420, _patch_winter_eod_coast)
                        ck["arms_35h"]["W_occ_pulse"] = _roll_branch(env, pol, obs, spec, 420, _patch_winter_occ_pulse)

                        # Compute per-checkpoint oracle cap
                        b24 = ck["arms_24h"]["W0"]["tot_e5"]
                        cap_arms = {k: v["tot_e5"] - b24 for k, v in ck["arms_24h"].items() if k != "W0"}
                        best_k = min(cap_arms, key=cap_arms.get)
                        ck["best_cap_arm"] = best_k if cap_arms[best_k] < 0.0 else "W0"
                        ck["best_cap_d_e5"] = round(min(0.0, cap_arms[best_k]), 3)
                        ck["eod_d_e5"] = round(ck["arms_35h"]["W_eod_coast"]["tot_e5"] - ck["arms_35h"]["W0"]["tot_e5"], 3)
                        ck["pulse_d_e5"] = round(ck["arms_35h"]["W_occ_pulse"]["tot_e5"] - ck["arms_35h"]["W0"]["tot_e5"], 3)

                        checkpoints.append(ck)
                        if is_deep_tmr:
                            seen_deep += 1
                        else:
                            seen_normal += 1
        else:
            # Cooling regime: trigger at 00:00 of workdays (days 1, 3, 5, 8)
            if loc.hour == 0 and loc.minute == 0 and step_i >= 200 and (len(checkpoints) < 4):
                if conversion_utils.is_work_day(loc):
                    day_num = step_i // 288
                    # Space checkpoints out across week 1 and week 2
                    if len(checkpoints) == 0 or (step_i - checkpoints[-1]["step"] >= 576):
                        t_vec = _zone_temps_ordered(sim, pol)
                        out_now = float(sim._weather_controller.get_current_temp(ts))
                        ck = dict(
                            step=step_i,
                            timestamp=str(loc),
                            date=str(loc.date()),
                            dow=int(loc.weekday()),
                            day_num=int(day_num),
                            t_mean_00=round(float(np.mean(t_vec)), 2),
                            t_max_00=round(float(np.max(t_vec)), 2),
                            t_out_00=round(out_now, 2),
                            arms_30h={},
                        )
                        ck["arms_30h"]["C0"] = _roll_branch(env, pol, obs, spec, 360, None)
                        ck["arms_30h"]["C_tou_deep"] = _roll_branch(
                            env, pol, obs, spec, 360, lambda p: _patch_cooling_tou(p, 4.5, 294.20, 1.45, 280.0)
                        )
                        ck["arms_30h"]["C_tou_mod"] = _roll_branch(
                            env, pol, obs, spec, 360, lambda p: _patch_cooling_tou(p, 5.25, 294.65, 1.25, 240.0)
                        )
                        ck["arms_30h"]["C_peak_shed"] = _roll_branch(env, pol, obs, spec, 360, _patch_cooling_peak_shed)
                        def _both(p):
                            _patch_cooling_tou(p, 4.5, 294.20, 1.45, 280.0)
                            _patch_cooling_peak_shed(p)
                        ck["arms_30h"]["C_tou_plus_shed"] = _roll_branch(env, pol, obs, spec, 360, _both)
                        ck["arms_30h"]["C_eod_coast"] = _roll_branch(env, pol, obs, spec, 360, _patch_cooling_eod_coast)
                        ck["arms_30h"]["C_econ_agg"] = _roll_branch(env, pol, obs, spec, 360, _patch_cooling_econ_agg)
                        ck["arms_30h"]["C_occ_pulse"] = _roll_branch(env, pol, obs, spec, 360, _patch_cooling_occ_pulse)

                        b30 = ck["arms_30h"]["C0"]["tot_e5"]
                        c_deltas = {k: v["tot_e5"] - b30 for k, v in ck["arms_30h"].items() if k != "C0"}
                        best_k = min(c_deltas, key=c_deltas.get)
                        ck["best_cool_arm"] = best_k if c_deltas[best_k] < 0.0 else "C0"
                        ck["best_cool_d_e5"] = round(min(0.0, c_deltas[best_k]), 3)
                        checkpoints.append(ck)

        # Advance baseline G1_nm
        raw = pol.get_action(obs)
        obs, _, _, _, _ = env.step(ev.validate_action(raw, spec))

    # Aggregate scenario-level summaries
    agg = {}
    if regime == "winter" and checkpoints:
        arm_keys_24 = [k for k in checkpoints[0]["arms_24h"].keys() if k != "W0"]
        agg["mean_base_24h_e5"] = round(float(np.mean([c["arms_24h"]["W0"]["tot_e5"] for c in checkpoints])), 3)
        agg["arms_24h_d_e5"] = {
            k: round(float(np.mean([c["arms_24h"][k]["tot_e5"] - c["arms_24h"]["W0"]["tot_e5"] for c in checkpoints])), 3)
            for k in arm_keys_24
        }
        agg["oracle_cap_d_e5"] = round(float(np.mean([c["best_cap_d_e5"] for c in checkpoints])), 3)
        agg["mean_base_35h_e5"] = round(float(np.mean([c["arms_35h"]["W0"]["tot_e5"] for c in checkpoints])), 3)
        agg["eod_coast_d_e5"] = round(float(np.mean([c["eod_d_e5"] for c in checkpoints])), 3)
        agg["occ_pulse_d_e5"] = round(float(np.mean([c["pulse_d_e5"] for c in checkpoints])), 3)
    elif regime == "cooling" and checkpoints:
        arm_keys_30 = [k for k in checkpoints[0]["arms_30h"].keys() if k != "C0"]
        agg["mean_base_30h_e5"] = round(float(np.mean([c["arms_30h"]["C0"]["tot_e5"] for c in checkpoints])), 3)
        agg["arms_30h_d_e5"] = {
            k: round(float(np.mean([c["arms_30h"][k]["tot_e5"] - c["arms_30h"]["C0"]["tot_e5"] for c in checkpoints])), 3)
            for k in arm_keys_30
        }
        agg["oracle_cool_d_e5"] = round(float(np.mean([c["best_cool_d_e5"] for c in checkpoints])), 3)

    payload = dict(
        scenario=scenario,
        regime=regime,
        steps=steps,
        n_zones=int(pol.n_zones),
        num_ahus=int(pol.num_ahus),
        true_cap=cap_info,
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
    print("ALL_CEILING_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--vms", type=int, default=3)
    args = ap.parse_args()

    compile(REMOTE_CEILING_WORKER, "v16_ceiling_worker.py", "exec")
    out_dir = ROOT / "results/v16_paradigm_ceiling"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(sc, "winter") for sc in WINTER_SCENARIOS] + [(sc, "cooling") for sc in COOLING_SCENARIOS]
    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_ceiling"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(3, max(1, args.vms), len(tasks))
        for i in range(n_vms):
            sname = f"sbv16c_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_ceiling_bundle.zip"
            _bundle_zip(zpath, REMOTE_CEILING_WORKER)
            with zipfile.ZipFile(zpath, "a", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("v16_ceiling/worker.py", REMOTE_CEILING_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_ceiling_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[tuple[str, str]]] = [[] for _ in active]
            for idx, item in enumerate(tasks):
                shards[idx % len(active)].append(item)

            for sn, sh in zip(active, shards):
                if sh:
                    print(f"[{sn}] launching {len(sh)} scenarios: {[s for s, _ in sh]}", flush=True)
                    launch_bg_job(sn, {"tasks": sh, "steps": args.steps, "max_workers": min(4, len(sh))}, "run", remote_stage)

            def _wait_fetch(sn: str, sh: list) -> None:
                if not sh:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600)
                print(f"[{sn}] completed. Tail:\n{log_txt[-1800:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_ceiling/out'); "
                    "z = Path('/content/work/v16_ceiling/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"ceiling_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_ceiling/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(out_dir)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        # Build aggregate summary
        rows = {}
        for sc, _ in tasks:
            p = out_dir / f"ceiling__{sc.replace('/', '__')}.json"
            if p.exists():
                rows[sc] = json.loads(p.read_text())

        w_rows = [rows[s] for s in WINTER_SCENARIOS if s in rows and rows[s]["n_checkpoints"] > 0]
        c_rows = [rows[s] for s in COOLING_SCENARIOS if s in rows and rows[s]["n_checkpoints"] > 0]

        w_summary = {}
        if w_rows:
            arm_keys = list(w_rows[0]["aggregate"]["arms_24h_d_e5"].keys())
            w_summary = dict(
                n_scenarios=len(w_rows),
                mean_base_24h_e5=round(fmean(r["aggregate"]["mean_base_24h_e5"] for r in w_rows), 2),
                mean_arms_24h_d_e5={
                    k: round(fmean(r["aggregate"]["arms_24h_d_e5"][k] for r in w_rows), 2) for k in arm_keys
                },
                mean_oracle_cap_d_e5=round(fmean(r["aggregate"]["oracle_cap_d_e5"] for r in w_rows), 2),
                mean_eod_coast_d_e5=round(fmean(r["aggregate"]["eod_coast_d_e5"] for r in w_rows), 2),
                mean_occ_pulse_d_e5=round(fmean(r["aggregate"]["occ_pulse_d_e5"] for r in w_rows), 2),
            )

        c_summary = {}
        if c_rows:
            arm_keys = list(c_rows[0]["aggregate"]["arms_30h_d_e5"].keys())
            c_summary = dict(
                n_scenarios=len(c_rows),
                mean_base_30h_e5=round(fmean(r["aggregate"]["mean_base_30h_e5"] for r in c_rows), 2),
                mean_arms_30h_d_e5={
                    k: round(fmean(r["aggregate"]["arms_30h_d_e5"][k] for r in c_rows), 2) for k in arm_keys
                },
                mean_oracle_cool_d_e5=round(fmean(r["aggregate"]["oracle_cool_d_e5"] for r in c_rows), 2),
            )

        # Combined 10-scenario upper bound (assuming workday weight ~ 5/7 of episode, and 5W + 5C)
        w_tot_orac = (
            (w_summary.get("mean_oracle_cap_d_e5", 0.0)
             + min(0.0, w_summary.get("mean_eod_coast_d_e5", 0.0))
             + min(0.0, w_summary.get("mean_occ_pulse_d_e5", 0.0)))
            if w_summary else 0.0
        )
        c_tot_orac = c_summary.get("mean_oracle_cool_d_e5", 0.0) if c_summary else 0.0
        mean_10sc_workday_orac_e5 = round(0.5 * w_tot_orac + 0.5 * c_tot_orac, 2)
        mean_10sc_base_e5 = round(
            0.5 * w_summary.get("mean_base_24h_e5", 0.0) + 0.5 * c_summary.get("mean_base_30h_e5", 0.0), 2
        )

        summary = dict(
            steps=args.steps,
            elapsed_min=round((time.monotonic() - t0) / 60.0, 2),
            winter_summary=w_summary,
            cooling_summary=c_summary,
            combined_10sc=dict(
                mean_base_workday_e5=mean_10sc_base_e5,
                mean_oracle_workday_d_e5=mean_10sc_workday_orac_e5,
                oracle_rel_pct=round(mean_10sc_workday_orac_e5 / max(mean_10sc_base_e5, 1e-9) * 100.0, 3),
            ),
            per_scenario=rows,
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n=== Phase 7A Full-Horizon (24h-30h) Trajectory Ceiling ({summary['elapsed_min']} min) ===", flush=True)
        print("WINTER:", json.dumps(w_summary, indent=2), flush=True)
        print("COOLING:", json.dumps(c_summary, indent=2), flush=True)
        print("COMBINED_10SC:", json.dumps(summary["combined_10sc"], indent=2), flush=True)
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
