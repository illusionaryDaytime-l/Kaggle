"""Phase-2 Fast 3-Track Breakthrough Probe on Google Colab (0 local simulation).

Runs 38 fast 5-day (1,440-step: Sun + Mon + Tue-Thu) tasks balanced across 3 Colab `--high-mem` VMs:
  - Track A: Exact 7-scalar coupled 2D-floorplan zone-graph PDE observer (air + slab + ext wall
             + solid partition wall + open doorways!) + dual level/jump staircase HMM accuracy
             (Watt RMSE, true material recovery, corr, zPrec/zRec, aPrec/aRec on GIANT rooms
             `ood_b0`, `ood_b3`, 85-zone `fairbanks_2`, `ood_b4`, `train_1`) + closed-loop gain!
  - Track B: Deep pre-dawn free economizer night-flush + occupied morning (`06:00-11:30`) free
             economizer subcooling + off-peak mechanical chiller slab pre-cool on 5 cooling scenarios.
  - Track C: Clean fixed full-day Occupancy+Holiday oracle ceiling + Smart adaptive prestart
             (`05:00` non-starved / `04:00` starved) + Clean forced `1-ON/k-OFF` AHU pulse-and-glide
             (with boiler 346K standby bug removed!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STEPS = 1440  # 5 full days (Sun calibration + Mon holiday/recovery + Tue-Thu)

# Explicit balanced task list (track, variant, scenario) — heaviest first for even 3-VM striping
TASKS = [
    # 85-zone building first so it starts immediately at t=0
    ("A", "V7_ObsDiag",          "building_train_2/fairbanks_2"),
    ("A", "V9_PdeHmm_CL",        "building_train_2/fairbanks_2"),
    # Track A (observer diag + closed-loop V9_PdeHmm) on remaining 5 giant/high-weight scenarios
    ("A", "V7_ObsDiag",          "ood_b0/minneapolis_1"),
    ("A", "V9_PdeHmm_CL",        "ood_b0/minneapolis_1"),
    ("A", "V7_ObsDiag",          "ood_b0/phoenix_5"),
    ("A", "V9_PdeHmm_CL",        "ood_b0/phoenix_5"),
    ("A", "V7_ObsDiag",          "ood_b3/minneapolis_2"),
    ("A", "V9_PdeHmm_CL",        "ood_b3/minneapolis_2"),
    ("A", "V7_ObsDiag",          "ood_b4/fairbanks_1"),
    ("A", "V9_PdeHmm_CL",        "ood_b4/fairbanks_1"),
    ("A", "V7_ObsDiag",          "building_train_1/fairbanks_1"),
    ("A", "V9_PdeHmm_CL",        "building_train_1/fairbanks_1"),
    # Track B (cooling: deep night-flush + morning free econ + off-peak chiller)
    ("B", "V7_ObsDiag",          "ood_b2/atlanta_4"),
    ("B", "NF_Free_DeepMorn",    "ood_b2/atlanta_4"),
    ("B", "NF_Plus_OffPeak",     "ood_b2/atlanta_4"),
    ("B", "V7_ObsDiag",          "building_train_7/denver_5"),
    ("B", "NF_Free_DeepMorn",    "building_train_7/denver_5"),
    ("B", "V7_ObsDiag",          "ood_b3/phoenix_7"),
    ("B", "NF_Free_DeepMorn",    "ood_b3/phoenix_7"),
    ("B", "NF_Plus_OffPeak",     "ood_b3/phoenix_7"),
    ("B", "NF_Free_DeepMorn",    "ood_b0/phoenix_5"),
    ("B", "NF_Plus_OffPeak",     "ood_b0/phoenix_5"),
    ("B", "V7_ObsDiag",          "ood_b4/singapore_5"),
    ("B", "NF_Free_DeepMorn",    "ood_b4/singapore_5"),
    ("B", "NF_Plus_OffPeak",     "ood_b4/singapore_5"),
    # Track C (clean fixed oracle + smart prestart + clean forced pulse-and-glide)
    ("C", "Oracle_AftOnly",      "ood_b4/fairbanks_1"),
    ("C", "Oracle_AftMorn",      "ood_b4/fairbanks_1"),
    ("C", "Oracle_AftOnly",      "ood_b0/minneapolis_1"),
    ("C", "Oracle_AftOnly",      "ood_b0/phoenix_5"),
    ("C", "Oracle_AftOnly",      "ood_b4/singapore_5"),
    ("C", "Prestart_Smart",      "ood_b4/fairbanks_1"),
    ("C", "Prestart_Smart",      "ood_b0/minneapolis_1"),
    ("C", "Prestart_Smart",      "building_train_1/fairbanks_1"),
    ("C", "V7_ObsDiag",          "ood_b1/fairbanks_3"),
    ("C", "ForcedPulse_1_2",     "ood_b1/fairbanks_3"),
    ("C", "V7_ObsDiag",          "ood_b2/denver_1"),
    ("C", "ForcedPulse_1_2",     "ood_b2/denver_1"),
    ("C", "ForcedPulse_1_1",     "ood_b4/singapore_5"),
]

REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

STAGE = WORK / "v9_bt_probe"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=np.float64)
    if sim._occupancy is None:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
    return out


def is_workday_sim(sim, ts) -> bool:
    """Correct timezone-safe check whether `ts`'s local calendar day is a workday (not wknd/holiday)."""
    sched = sim.hvac.schedule
    local = sched._localize_or_convert_timezone(ts)
    # Build UTC timestamp corresponding to 12:00 local time!
    noon_local = local.replace(hour=12, minute=0, second=0, microsecond=0)
    noon_utc = noon_local.tz_convert("UTC")
    # Pass naive UTC if sim timestamps are naive, else tz-aware UTC
    probe_ts = noon_utc.tz_localize(None) if ts.tz is None else noon_utc
    return bool(sched.is_comfort_mode(probe_ts))


def build_policies():
    from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy
    from experiments.v9_pde_rom_observer import (
        ZoneGraphGeometry, CoupledZoneGraphPdeObserver, DualLevelJumpStaircaseHMM
    )

    class PdeHmmClosedLoopPolicy(ThermalStorageNeuralMpcPolicy):
        """V7 + Coupled 4-Node PDE Zone-Graph Observer + Dual Level/Jump Staircase HMM (all room sizes!)."""
        name = "V9_PdeHmm_CL"
        PVAC_HARD_THRESH = 0.975
        AHU_EMPTY_THRESH = 0.94
        LEVEL_W = 0.14
        JUMP_W = 1.0

        def __init__(self, building_meta_data, action_spec=None, parameters=None):
            self._meta_fp = building_meta_data.get("floor_plan")
            self._meta_zm = building_meta_data.get("zone_map")
            super().__init__(building_meta_data, action_spec, parameters)

        def reset(self):
            super().reset()
            self.zg = ZoneGraphGeometry.from_maps(
                self._meta_fp, self._meta_zm, self.n_zones, fallback_area=self.zone_area
            )
            self.pde_obs = CoupledZoneGraphPdeObserver(self.zg, max_buf=720)
            self.stair_hmm = DualLevelJumpStaircaseHMM(
                self.n_zones, level_weight=self.LEVEL_W, jump_weight=self.JUMP_W
            )
            self._prev_obs_t = None
            self._prev_step_occ = 0
            self._prev_applied_pde = None
            self._active_vac = np.zeros(self.n_zones, dtype=bool)
            self._active_ahu_off = np.zeros(self.num_ahus, dtype=bool)
            self._diag_vac_z_steps = 0
            self._diag_vac_a_steps = 0

        def _update_pde_hmm(self, obs, t_cur):
            m = self.step_meta
            cur_occ = max(0, int(round(float(m["occ_total"]))))
            mode_now = bool(m["mode_now"] > 0.5)
            hour = float(m["hour"])

            if self._prev_obs_t is not None and self._prev_applied_pde is not None:
                ap = self._prev_applied_pde
                # Note: during transition t0 -> t1, `cur_occ` is reported at end of step (lag-0)
                if cur_occ > 0:
                    w_imp = int(math.ceil((cur_occ - 1e-6) / max(1, self.n_zones)))
                    if w_imp > self.stair_hmm.w_slots:
                        self.stair_hmm._expand_slots(w_imp)
                y_lvl, dy = self.pde_obs.observe_transition(
                    self._prev_obs_t, t_cur, ap["outside"], ap["mode"],
                    ap["conductance"], ap["supply"], ap["reheat"],
                    occ_total_during_step=cur_occ if ap["mode"] else 0,
                    w_slots=self.stair_hmm.w_slots,
                    hour_local=ap["hour"],
                )
                use_lvl = bool(self.pde_obs.fitted and (ap["hour"] >= 13.0 or self.pde_obs.midday_anchor_n == 0))
                self.stair_hmm.update(
                    occ_total_step=cur_occ if ap["mode"] else 0,
                    mode=ap["mode"],
                    hour_local=ap["hour"],
                    y_level=y_lvl,
                    dy_jump=dy,
                    sig_level=self.pde_obs.sigma_level,
                    sig_jump=self.pde_obs.sigma_jump,
                    use_level=use_lvl,
                )
            self._prev_obs_t = t_cur.copy()

        def _band(self, obs, t):
            self._update_pde_hmm(obs, t)
            low, high, mode = super()._band(obs, t)
            self._active_vac[:] = False
            self._active_ahu_off[:] = False
            hour = float(self.step_meta["hour"])
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            max_occ = self.stair_hmm.w_slots * self.n_zones
            if mode and not self._standby_all_off and self.pde_obs.fitted and 13.08 <= hour < 18.92:
                if 0 < cur_occ < max_occ:
                    pv = self.stair_hmm.p_vac
                    # Monotonic afternoon latching once p_vac clears strict threshold!
                    self.stair_hmm.latched_vac |= (pv >= self.PVAC_HARD_THRESH)
                    # Safety guard: never latch more empty zones than mathematically possible (`n_zones - ceil(cur_occ / w_slots)`)
                    max_empty = max(0, self.n_zones - int(math.ceil(cur_occ / max(1, self.stair_hmm.w_slots))))
                    if int(np.sum(self.stair_hmm.latched_vac)) > max_empty:
                        # Keep only the highest-probability empty rooms up to max_empty
                        order = np.argsort(-pv)
                        mask = np.zeros(self.n_zones, dtype=bool)
                        if max_empty > 0:
                            mask[order[:max_empty]] = pv[order[:max_empty]] >= self.PVAC_HARD_THRESH
                        self.stair_hmm.latched_vac = mask
                    vac = self.stair_hmm.latched_vac
                    if np.any(vac):
                        self._active_vac = vac.copy()
                        self._diag_vac_z_steps += int(np.sum(vac))
                        low = np.where(vac, 270.0, low)
                        high = np.where(vac, 320.0, high)
                    for ai, grp in enumerate(self.groups):
                        if grp.size and float(np.prod(pv[grp])) >= self.AHU_EMPTY_THRESH:
                            self._active_ahu_off[ai] = True
                            self._diag_vac_a_steps += 1
                            low[grp] = 270.0
                            high[grp] = 320.0
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            ai = int(self.zone_ahu[group[0]])
            if self._active_ahu_off[ai]:
                if np.isfinite(outside):
                    self._outside_samples.append(float(outside))
                return dict(
                    run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
                    damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
                    conductance=np.zeros(group.size, dtype=float),
                    supply=np.full(group.size, float(outside), dtype=float),
                    reheat=np.zeros(group.size, dtype=float),
                )
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        def get_action(self, obs):
            act = super().get_action(obs)
            if self.history:
                h = self.history[-1]
                self._prev_applied_pde = dict(
                    outside=float(np.mean(h["outside"])),
                    mode=bool(h["mode"]),
                    conductance=np.asarray(h["conductance"], dtype=float).copy(),
                    supply=np.asarray(h["supply"], dtype=float).copy(),
                    reheat=np.asarray(h["reheat"], dtype=float).copy(),
                    hour=float(self.step_meta["hour"]),
                )
            return act

    class NightFlushPolicy(ThermalStorageNeuralMpcPolicy):
        """Deep pre-dawn free economizer night-flush + occupied morning free econ subcooling + optional off-peak chill."""
        USE_OFFPEAK_CHILL = False
        MAX_AHU_FLOW = 8.67

        def reset(self):
            super().reset()
            self.diag_nf_night = 0
            self.diag_nf_morn = 0
            self.diag_nf_offpeak = 0

        def _register(self, group, temperature, free, low, max_flow, outside, ch):
            if np.isfinite(outside):
                self._outside_samples.append(float(outside))
            self.required_water_target = max(
                self.required_water_target,
                self._required_target(group, temperature, free, low, max_flow, ch),
            )
            return ch

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            t = temperature[group]
            out = float(outside)
            t_mean = float(np.mean(t))
            t_peak = self._peak_outside_est(out)
            hr = float(self._cur_hour)
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
            gain = np.maximum(self.theta[group, 5], 1e-6)
            cap = np.maximum(max_flow[group], 0.01)

            # 1. Pre-dawn (00:00-05:55) on upcoming weekdays: FREE economizer deep slab flush!
            if not self.plan_mode and not self.weekend and 0.0 <= hr < self.start_hour - 1e-3:
                rem_h = self.start_hour - hr
                # Dynamic deep target: down to 292.0 K early night, smoothly rising to 294.25 K by 05:30!
                tgt_k = max(292.2, lo0 + 0.25 - 0.50 * max(0.0, rem_h - 0.5))
                if t_peak >= 298.5 and out <= t_mean - 1.2 and t_mean > tgt_k + 0.15:
                    p = self.MIN_PRESSURE
                    avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
                    warm = (t + d_off) > (tgt_k + 0.08)
                    if np.any(warm):
                        sa = out
                        req_q = np.where(warm, np.maximum(t + d_off - tgt_k, 0.0) * 1000.0 / gain, 0.0)
                        req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_k - sa, 0.5))
                        damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                        flow = avail * damp
                        f_sum = float(np.sum(flow))
                        if f_sum > self.MAX_AHU_FLOW:
                            flow = flow * (self.MAX_AHU_FLOW / f_sum)
                            f_sum = self.MAX_AHU_FLOW
                        g = flow * self.AIR_CAPACITY
                        pred = (t + d_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                        min_safe = lo0 + 0.05 if rem_h <= 0.6 else max(291.5, lo0 - 0.50 * rem_h)
                        if float(np.min(pred)) >= min_safe:
                            cool_w = float(np.sum(g * np.maximum(pred - sa, 0.0)))
                            fan_w = f_sum * p * 2.0 / 0.9
                            if cool_w / 3.5 > 2.0 * fan_w:
                                self.diag_nf_night += 1
                                ch = dict(
                                    run=1, pressure=float(p), setpoint=305.0, recirc=0.0,
                                    damper=damp, conductance=g,
                                    supply=np.full(group.size, sa, dtype=float),
                                    reheat=np.zeros(group.size, dtype=float),
                                )
                                return self._register(group, temperature, free, low, max_flow, outside, ch)

                # 2. Optional off-peak pre-dawn (02:30-05:55) mechanical chiller slab pre-cool on hot nights!
                if self.USE_OFFPEAK_CHILL and 2.5 <= hr < self.start_hour - 1e-3 and t_peak >= 303.0:
                    w_now = self._elec_weight_at(int(hr))
                    w_peak = max(self._elec_weight_at(h) for h in range(12, 18))
                    if (w_now <= 0.95 * w_peak or out <= t_peak - 6.0) and t_mean > lo0 + 0.45:
                        p = self.MIN_PRESSURE
                        rec = self.MAX_RECIRCULATION if out > t_mean else 0.0
                        sp = 285.0
                        tgt_c = lo0 + 0.30
                        avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
                        warm = (t + d_off) > tgt_c + 0.10
                        if np.any(warm):
                            mixed = rec * t_mean + (1.0 - rec) * out
                            sa = min(mixed, sp)
                            req_q = np.where(warm, np.maximum(t + d_off - tgt_c, 0.0) * 1000.0 / gain, 0.0)
                            req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_c - sa, 0.5))
                            damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                            flow = avail * damp
                            f_sum = float(np.sum(flow))
                            if f_sum > self.MAX_AHU_FLOW:
                                flow = flow * (self.MAX_AHU_FLOW / f_sum)
                                f_sum = self.MAX_AHU_FLOW
                            ret = float(np.dot(flow, t) / max(f_sum, 1e-9))
                            mixed = rec * ret + (1.0 - rec) * out
                            sa = min(mixed, sp)
                            g = flow * self.AIR_CAPACITY
                            pred = (t + d_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                            if float(np.min(pred)) >= lo0 + 0.08:
                                self.diag_nf_offpeak += 1
                                ch = dict(
                                    run=1, pressure=float(p), setpoint=float(sp), recirc=float(rec),
                                    damper=damp, conductance=g,
                                    supply=np.full(group.size, float(sa), dtype=float),
                                    reheat=np.zeros(group.size, dtype=float),
                                )
                                return self._register(group, temperature, free, low, max_flow, outside, ch)

            # 3. OCCUPIED MORNING (06:00-11:30): FREE economizer subcooling down to 294.2 K inside [294, 297]!
            if self.plan_mode and not self._standby_all_off and 6.0 <= hr < 11.5:
                if t_peak >= 299.0 and out <= t_mean - 1.8 and float(np.min(t + d_off)) >= lo0 + 0.15:
                    tgt_m = lo0 + 0.25
                    p = self.MIN_PRESSURE
                    avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
                    warm = (t + d_off) > tgt_m + 0.15
                    if np.any(warm) and float(np.max(t + d_off)) <= hi0 - 0.05:
                        # Only override when normal cooling wouldn't need >200 Pa
                        sa = out
                        req_q = np.where(warm, np.maximum(t + d_off - tgt_m, 0.0) * 1000.0 / gain, 0.0)
                        req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_m - sa, 0.5))
                        damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                        flow = avail * damp
                        f_sum = float(np.sum(flow))
                        if f_sum > self.MAX_AHU_FLOW:
                            flow = flow * (self.MAX_AHU_FLOW / f_sum)
                            f_sum = self.MAX_AHU_FLOW
                        g = flow * self.AIR_CAPACITY
                        pred = (t + d_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                        if float(np.min(pred)) >= lo0 + 0.08 and float(np.max(pred)) <= hi0 - 0.02:
                            cool_w = float(np.sum(g * np.maximum(pred - sa, 0.0)))
                            fan_w = f_sum * p * 2.0 / 0.9
                            if cool_w / 3.5 > 2.2 * fan_w:
                                self.diag_nf_morn += 1
                                ch = dict(
                                    run=1, pressure=float(p), setpoint=305.0, recirc=0.0,
                                    damper=damp, conductance=g,
                                    supply=np.full(group.size, sa, dtype=float),
                                    reheat=np.zeros(group.size, dtype=float),
                                )
                                return self._register(group, temperature, free, low, max_flow, outside, ch)

            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    class NFPlusOffPeakPolicy(NightFlushPolicy):
        USE_OFFPEAK_CHILL = True

    class CleanOraclePolicy(ThermalStorageNeuralMpcPolicy):
        """Clean fixed-timezone Occupancy + Holiday oracle (AftOnly or Aft+Morn soft setback)."""
        MORN_SETBACK_K = 0.0

        def reset(self):
            super().reset()
            self._occ_true = None
            self._is_workday = True

        def _band(self, obs, t):
            low, high, mode = super()._band(obs, t)
            if not mode:
                if not self._is_workday:
                    self._early_tank_preheat = False
                    self._early_preheat_active = False
                    low = np.full(self.n_zones, 270.0, dtype=float)
                    high = np.full(self.n_zones, 320.0, dtype=float)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
                return low, high, False
            if self._occ_true is not None and not self._standby_all_off:
                hr = float(self.step_meta["hour"])
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                empty = self._occ_true <= 0.0
                if hr >= 13.0:
                    low = np.where(empty, 270.0, low)
                    high = np.where(empty, 320.0, high)
                elif self.MORN_SETBACK_K > 0.0:
                    low = np.where(empty, np.minimum(low, lo0 - self.MORN_SETBACK_K), low)
                    high = np.where(empty, np.maximum(high, hi0 + self.MORN_SETBACK_K), high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            if self.plan_mode and self._occ_true is not None and float(self._cur_hour) >= 13.0:
                if bool(np.all(self._occ_true[group] <= 0.0)):
                    if np.isfinite(outside):
                        self._outside_samples.append(float(outside))
                    return dict(
                        run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
                        damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
                        conductance=np.zeros(group.size, dtype=float),
                        supply=np.full(group.size, float(outside), dtype=float),
                        reheat=np.zeros(group.size, dtype=float),
                    )
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    class CleanOracleAftMorn(CleanOraclePolicy):
        MORN_SETBACK_K = 1.0

    class SmartPrestartPolicy(ThermalStorageNeuralMpcPolicy):
        """Wait until 05:00 (`comfort_mode_soon`) unless AHU is truly capacity-starved (`rem_steps <= k_req`), capped at 04:00."""
        def _band(self, obs, t):
            low, high, mode = super()._band(obs, t)
            if not mode:
                soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
                if not soon:
                    hr = float(self.step_meta["hour"])
                    rem_h = self._hours_until_next_weekday_start(obs, hr)
                    # Never prestart before 04:00 (max 1h before soon=05:00); only allow 04:00-05:00 if starved!
                    if rem_h > 2.0:
                        self._early_tank_preheat = False
                        self._early_preheat_active = False
                        low = np.full(self.n_zones, 270.0, dtype=float)
                        high = np.full(self.n_zones, 320.0, dtype=float)
                        self._base_band_low, self._base_band_high = low.copy(), high.copy()
                    else:
                        # Only allow AHUs with history of high pressure or deep deficit >= 12 steps to prestart 04:00-05:00
                        req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
                        rem_steps = max(1, int(round(rem_h * 12.0)))
                        allow = np.zeros(self.n_zones, dtype=bool)
                        for ai, grp in enumerate(self.groups):
                            starved = (
                                (self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.25)
                                or (float(np.max(req_raw[grp])) >= 1.15 * rem_steps)
                            )
                            if starved and float(np.max(deficit[grp])) >= 5.0:
                                allow[grp] = True
                        low = np.where(allow, low, 270.0)
                        high = np.where(allow, high, 320.0)
                        if not np.any(allow):
                            self._early_tank_preheat = False
                            self._early_preheat_active = False
                        self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

    class ForcedPulsePolicy(ThermalStorageNeuralMpcPolicy):
        """Clean forced 1-ON / K-OFF micro-pulse sanity test (NO 346K boiler holding bug!)."""
        K_OFF = 2
        MAX_AHU_FLOW = 8.67

        def reset(self):
            super().reset()
            self.diag_fp_off = 0
            self.diag_fp_on = 0

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            occ_band = (
                self.plan_mode and not self._standby_all_off
                and self._cur_hour < self.end_hour - 0.35
                and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
            )
            if not occ_band:
                return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

            t = temperature[group]
            d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            t_off = t + d_off
            pad = 0.04
            # Coast OFF whenever ALL zones stay strictly inside comfort band!
            if bool(np.all(t_off >= lo0 + pad)) and bool(np.all(t_off <= hi0 - pad)):
                self.diag_fp_off += 1
                if np.isfinite(outside):
                    self._outside_samples.append(float(outside))
                return dict(
                    run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
                    damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
                    conductance=np.zeros(group.size, dtype=float),
                    supply=np.full(group.size, float(outside), dtype=float),
                    reheat=np.zeros(group.size, dtype=float),
                )

            any_h = bool(np.any(t_off < lo0 + pad))
            any_c = bool(np.any(t_off > hi0 - pad))
            gain = np.maximum(self.theta[group, 5], 1e-6)
            cap = np.maximum(max_flow[group], 0.01)
            out = float(outside)
            inside = float(np.average(t, weights=self.zone_area[group]))
            p = self.MIN_PRESSURE
            avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)

            if any_h and not any_c and out < inside - 1.0:
                # Force charge proportional to drift to survive K_OFF steps OFF!
                cool_r = np.maximum(-d_off, 0.01)
                tgt = np.minimum(lo0 + pad + 1.35 * self.K_OFF * cool_r + 0.05, hi0 - 0.12)
                rec, sp = self.MAX_RECIRCULATION, 305.0
                mixed = rec * inside + (1.0 - rec) * out
                sa = min(mixed, sp)
                req_q = np.maximum(tgt - t_off, 0.0) * 1000.0 / gain
                req_f = req_q / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - tgt, 0.5))
                damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                flow = avail * damp
                f_sum = float(np.sum(flow))
                if f_sum > self.MAX_AHU_FLOW:
                    flow = flow * (self.MAX_AHU_FLOW / f_sum); f_sum = self.MAX_AHU_FLOW
                ret = float(np.dot(flow, t) / max(f_sum, 1e-9))
                sa = min(rec * ret + (1.0 - rec) * out, sp)
                g = flow * self.AIR_CAPACITY
                max_q = np.minimum(
                    g * max(self.MAX_DISCHARGE_K - sa, 0.0),
                    self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * max(float(water) - sa, 0.0),
                )
                q = np.clip((tgt - t_off) * 1000.0 / gain + g * (tgt - sa), 0.0, max_q)
                pred = (t_off + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
                if bool(np.all(pred >= lo0 + pad + 0.7 * cool_r)) and bool(np.all(pred <= hi0 - 0.04)):
                    self.diag_fp_on += 1
                    ch = dict(
                        run=1, pressure=float(p), setpoint=float(sp), recirc=float(rec),
                        damper=damp, conductance=g, supply=np.full(group.size, float(sa), dtype=float),
                        reheat=q,
                    )
                    if np.isfinite(outside):
                        self._outside_samples.append(out)
                    self.required_water_target = max(
                        self.required_water_target,
                        self._required_target(group, temperature, free, low, max_flow, ch),
                    )
                    return ch

            elif any_c and not any_h:
                warm_r = np.maximum(d_off, 0.01)
                tgt = np.maximum(hi0 - pad - 1.35 * self.K_OFF * warm_r - 0.05, lo0 + 0.12)
                rec, sp = (0.0, 305.0) if out <= inside - 4.0 else (self.MAX_RECIRCULATION, 285.0)
                mixed = rec * inside + (1.0 - rec) * out
                sa = min(mixed, sp)
                req_q = np.maximum(t_off - tgt, 0.0) * 1000.0 / gain
                req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt - sa, 0.5))
                damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                flow = avail * damp
                f_sum = float(np.sum(flow))
                if f_sum > self.MAX_AHU_FLOW:
                    flow = flow * (self.MAX_AHU_FLOW / f_sum); f_sum = self.MAX_AHU_FLOW
                ret = float(np.dot(flow, t) / max(f_sum, 1e-9))
                sa = min(rec * ret + (1.0 - rec) * out, sp)
                g = flow * self.AIR_CAPACITY
                pred = (t_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                if bool(np.all(pred <= hi0 - pad - 0.7 * warm_r)) and bool(np.all(pred >= lo0 + 0.04)):
                    self.diag_fp_on += 1
                    ch = dict(
                        run=1, pressure=float(p), setpoint=float(sp), recirc=float(rec),
                        damper=damp, conductance=g, supply=np.full(group.size, float(sa), dtype=float),
                        reheat=np.zeros(group.size, dtype=float),
                    )
                    if np.isfinite(outside):
                        self._outside_samples.append(out)
                    return ch

            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    class ForcedPulse11(ForcedPulsePolicy):
        K_OFF = 1

    return dict(
        V7_ObsDiag=ThermalStorageNeuralMpcPolicy,
        V9_PdeHmm_CL=PdeHmmClosedLoopPolicy,
        NF_Free_DeepMorn=NightFlushPolicy,
        NF_Plus_OffPeak=NFPlusOffPeakPolicy,
        Oracle_AftOnly=CleanOraclePolicy,
        Oracle_AftMorn=CleanOracleAftMorn,
        Prestart_Smart=SmartPrestartPolicy,
        ForcedPulse_1_2=ForcedPulsePolicy,
        ForcedPulse_1_1=ForcedPulse11,
    )


def eval_one(track: str, variant: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments.v9_pde_rom_observer import (
        ZoneGraphGeometry, CoupledZoneGraphPdeObserver, DualLevelJumpStaircaseHMM
    )
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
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

    pmap = build_policies()
    policy = ev.initialize_policy(pmap[variant], meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    # Extra shadow PDE observer & multi-config HMM evaluation on `V7_ObsDiag`
    run_shadow = (variant == "V7_ObsDiag" and track == "A")
    if run_shadow:
        zg = ZoneGraphGeometry.from_maps(meta.get("floor_plan"), meta.get("zone_map"), policy.n_zones, policy.zone_area)
        pde = CoupledZoneGraphPdeObserver(zg, max_buf=720)
        hmms = {
            "jump_only":  DualLevelJumpStaircaseHMM(policy.n_zones, level_weight=0.0, jump_weight=1.0),
            "lvl_008":    DualLevelJumpStaircaseHMM(policy.n_zones, level_weight=0.08, jump_weight=1.0),
            "lvl_020":    DualLevelJumpStaircaseHMM(policy.n_zones, level_weight=0.20, jump_weight=1.0),
            "lvl_only":   DualLevelJumpStaircaseHMM(policy.n_zones, level_weight=0.25, jump_weight=0.0),
        }
        w_err_aft, w_err_lag1 = [], []
        h_stats = {
            k: dict(aft_corr=[], morn_corr=[],
                    thr={str(th): [0, 0, 0] for th in (0.90, 0.95, 0.98, 0.99)},  # tp, pred, true_empty
                    ahu=[0, 0, 0])
            for k in hmms
        }
        prev_t = None
        prev_true_occ = None
        prev_ap = None

    cl_stats = dict(z_tp=0, z_pred=0, a_tp=0, a_pred=0, corr=[])
    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []
    wd_cache: dict = {}

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        need_occ = variant.startswith("Oracle_") or run_shadow or variant == "V9_PdeHmm_CL"
        true_occ = get_true_zone_occ(sim, policy) if need_occ else None

        if variant.startswith("Oracle_"):
            dk = local.date()
            if dk not in wd_cache:
                wd_cache[dk] = is_workday_sim(sim, ts)
            policy._occ_true = true_occ
            policy._is_workday = wd_cache[dk]

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if variant == "V9_PdeHmm_CL" and true_occ is not None and 785 <= minute < 1135:
            tsum = float(np.sum(true_occ))
            mocc = policy.stair_hmm.w_slots * policy.n_zones
            if 1 <= tsum <= mocc - 1 and policy.pde_obs.fitted:
                en_est = policy.stair_hmm.exp_n
                if np.std(true_occ) > 1e-6 and np.std(en_est) > 1e-6:
                    cl_stats["corr"].append(float(np.corrcoef(true_occ, en_est)[0, 1]))
                av = policy._active_vac
                if np.any(av):
                    cl_stats["z_pred"] += int(np.sum(av))
                    cl_stats["z_tp"] += int(np.sum(true_occ[av] <= 0.0))
                for ai, grp in enumerate(policy.groups):
                    if policy._active_ahu_off[ai]:
                        cl_stats["a_pred"] += 1
                        if float(np.sum(true_occ[grp])) <= 0.0:
                            cl_stats["a_tp"] += 1

        if run_shadow:
            t_cur = np.array([before[sim.hvac.get_zones_for_vav(z)[0]] for z in policy.zone_ids], dtype=np.float64)
            obs_occ_now = max(0, int(round(float(policy.step_meta["occ_total"]))))
            if prev_t is not None and prev_ap is not None:
                # Note: `prev_true_occ` was true occ DURING transition prev_t -> t_cur!
                y_lvl, dy = pde.observe_transition(
                    prev_t, t_cur, prev_ap["outside"], prev_ap["mode"],
                    prev_ap["conductance"], prev_ap["supply"], prev_ap["reheat"],
                    occ_total_during_step=obs_occ_now if prev_ap["mode"] else 0,
                    w_slots=2, hour_local=prev_ap["hour"],
                )
                if pde.fitted and prev_ap["mode"] and 785 <= prev_ap["minute"] < 1135:
                    # Check exact Watt residual vs prev_true_occ (during step) AND true_occ (next step)
                    w_err_aft.append(70.0 * (y_lvl - prev_true_occ))
                    w_err_lag1.append(70.0 * (y_lvl - true_occ))
                for hk, hm in hmms.items():
                    hm.update(
                        occ_total_step=obs_occ_now if prev_ap["mode"] else 0,
                        mode=prev_ap["mode"], hour_local=prev_ap["hour"],
                        y_level=y_lvl, dy_jump=dy,
                        sig_level=pde.sigma_level, sig_jump=pde.sigma_jump,
                        use_level=pde.fitted,
                    )
                    if pde.fitted and prev_ap["mode"]:
                        tsum = float(np.sum(prev_true_occ))
                        if 1 <= tsum <= 2 * policy.n_zones - 1:
                            if np.std(prev_true_occ) > 1e-6 and np.std(hm.exp_n) > 1e-6:
                                c_val = float(np.corrcoef(prev_true_occ, hm.exp_n)[0, 1])
                                if prev_ap["minute"] >= 785:
                                    h_stats[hk]["aft_corr"].append(c_val)
                                elif prev_ap["minute"] >= 365:
                                    h_stats[hk]["morn_corr"].append(c_val)
                            if prev_ap["minute"] >= 785:
                                emp = prev_true_occ <= 0.0
                                n_emp = int(np.sum(emp))
                                for th in (0.90, 0.95, 0.98, 0.99):
                                    pm = hm.p_vac >= th
                                    rec = h_stats[hk]["thr"][str(th)]
                                    rec[0] += int(np.sum(pm & emp))
                                    rec[1] += int(np.sum(pm))
                                    rec[2] += n_emp
                                for grp in policy.groups:
                                    a_emp = bool(np.all(emp[grp]))
                                    a_pm = float(np.prod(hm.p_vac[grp])) >= 0.94
                                    h_stats[hk]["ahu"][0] += int(a_pm and a_emp)
                                    h_stats[hk]["ahu"][1] += int(a_pm)
                                    h_stats[hk]["ahu"][2] += int(a_emp)

            prev_t = t_cur
            prev_true_occ = true_occ.copy()
            h_last = policy.history[-1]
            prev_ap = dict(
                outside=float(outside), mode=bool(h_last["mode"]),
                conductance=np.asarray(h_last["conductance"], dtype=float).copy(),
                supply=np.asarray(h_last["supply"], dtype=float).copy(),
                reheat=np.asarray(h_last["reheat"], dtype=float).copy(),
                hour=float(policy.step_meta["hour"]), minute=minute,
            )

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
        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb

    subsystems, control = plant.result(steps)
    _, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)

    extra = {}
    if run_shadow:
        ea = np.asarray(w_err_aft) if w_err_aft else np.zeros((1, 1))
        el = np.asarray(w_err_lag1) if w_err_lag1 else np.zeros((1, 1))
        extra["geom"] = dict(valid=zg.valid, n=zg.n_zones, edges=zg.n_edges,
                             mean_area=float(np.mean(zg.area_m2)), max_area=float(np.max(zg.area_m2)),
                             door_cvs=float(np.sum(zg.edge_door_cvs)), wall_cvs=float(np.sum(zg.edge_wall_cvs)))
        extra["pde_params"] = pde.param_dict()
        extra["watt_mae_lag0"] = float(np.mean(np.abs(ea)))
        extra["watt_rmse_lag0"] = float(np.sqrt(np.mean(ea * ea)))
        extra["watt_med_abs_lag0"] = float(np.median(np.abs(ea)))
        extra["watt_mae_lag1"] = float(np.mean(np.abs(el)))
        extra["sigma_level_med_w"] = float(np.median(pde.sigma_level) * 70.0)
        extra["sigma_jump_med_w"] = float(np.median(pde.sigma_jump) * 70.0)
        extra["hmm"] = {
            hk: dict(
                aft_corr=float(np.mean(v["aft_corr"])) if v["aft_corr"] else 0.0,
                morn_corr=float(np.mean(v["morn_corr"])) if v["morn_corr"] else 0.0,
                thr={tk: dict(prec=r[0]/max(1,r[1]), rec=r[0]/max(1,r[2]), pred=r[1]) for tk, r in v["thr"].items()},
                ahu=dict(prec=v["ahu"][0]/max(1,v["ahu"][1]), rec=v["ahu"][0]/max(1,v["ahu"][2]), pred=v["ahu"][1]),
            )
            for hk, v in h_stats.items()
        }
    if variant == "V9_PdeHmm_CL":
        extra["cl_hmm"] = dict(
            aft_corr=float(np.mean(cl_stats["corr"])) if cl_stats["corr"] else 0.0,
            z_prec=cl_stats["z_tp"] / max(1, cl_stats["z_pred"]),
            z_pred=cl_stats["z_pred"],
            a_prec=cl_stats["a_tp"] / max(1, cl_stats["a_pred"]),
            a_pred=cl_stats["a_pred"],
        )
    if variant.startswith("NF_"):
        extra["nf"] = dict(night=policy.diag_nf_night, morn=policy.diag_nf_morn, offpeak=policy.diag_nf_offpeak)
    if variant.startswith("ForcedPulse"):
        extra["fp"] = dict(off=policy.diag_fp_off, on=policy.diag_fp_on)

    payload = dict(
        track=track, variant=variant, scenario=scenario, steps=steps,
        score=dict(
            total_score=total_loss / steps, comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps, carbon_score=carbon_loss / steps,
        ),
        subsystems=subsystems, control=control, time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)), policy_p95_ms=float(np.percentile(arr_ms, 95)),
        extra=extra,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    tasks = plan["tasks"]
    steps = int(plan["steps"])
    for sc in sorted({sc for _, _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)
    workers = min(len(tasks), max(1, min(4, os.cpu_count() or 4)))
    print(f"Running {len(tasks)} tasks ({steps} steps) workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, tr, v, sc, steps): (tr, v, sc) for tr, v, sc in tasks}
        for fut in as_completed(futs):
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(f"DONE [{d['track']}] {d['variant']:18s} {d['scenario']:28s} tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} on={d['control']['ahu_on_frac_occupied']:.3f} ms={d['policy_mean_ms']:.1f}", flush=True)
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def launch_bg_job(session: str, plan_dict: dict, tag: str, remote_stage: str) -> None:
    from experiments.v8_colab_utils import cli, retry
    plan_json = json.dumps(plan_dict)
    code = f"""
import os, subprocess, sys
from pathlib import Path
stage = Path('{remote_stage}')
stage.mkdir(parents=True, exist_ok=True)
plan_p = stage / 'plan_{tag}.json'
plan_p.write_text({plan_json!r})
for old in ('exit_{tag}.code', 'exit_{tag}.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {{plan_p}}; echo $? > {remote_stage}/exit_{tag}.tmp && mv {remote_stage}/exit_{tag}.tmp {remote_stage}/exit_{tag}.code"
with (stage / 'log_{tag}.txt').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=code, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session}: launch failed: {ack}")
    print(f"[{session}] {tag}: {ack.strip()}", flush=True)


def wait_bg_job(session: str, tag: str, remote_stage: str, timeout_s: int = 3600) -> str:
    from experiments.v8_colab_utils import cli, retry
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if f"exit_{tag}.code" in names:
            rc = retry(lambda: cli("exec", "-s", session, "--timeout", "25",
                                   code=f"from pathlib import Path; print(Path('{remote_stage}/exit_{tag}.code').read_text().strip())",
                                   timeout=50)).strip()
            log_txt = retry(lambda: cli("exec", "-s", session, "--timeout", "30",
                                        code=f"from pathlib import Path; print(Path('{remote_stage}/log_{tag}.txt').read_text()[-4500:])",
                                        timeout=55))
            if rc != "0":
                raise RuntimeError(f"{session} ({tag}) failed rc={rc}:\n{log_txt}")
            return log_txt
        time.sleep(10)
    raise TimeoutError(f"{session} ({tag}) timed out")


def bootstrap_and_stage_vm(session: str, zpath: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, retry
    retry(lambda: bootstrap_session(session, timeout=180))
    retry(lambda: cli("upload", "-s", session, zpath, "/content/v9_bt_bundle.zip"))
    setup = """
import zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v9_bt_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('STAGED_OK')
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=setup, timeout=65))
    if "STAGED_OK" not in ack:
        raise RuntimeError(f"{session}: stage failed: {ack}")


def main():
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session
    # Quick local syntax check of REMOTE_WORKER & v9_pde_rom_observer (0 simulator!)
    compile(REMOTE_WORKER, "remote_worker.py", "exec")
    import experiments.v9_pde_rom_observer  # noqa: F401
    print(f"[local-check] Syntax & observer import OK. Total tasks: {len(TASKS)} ({STEPS} steps)", flush=True)

    stage_dir = ROOT / "results/v9_bt_probe"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    pending_tasks = [(tr, v, sc) for tr, v, sc in TASKS if not (ep_dir / episode_fname(v, sc)).exists()]
    print(f"[plan] Pending tasks: {len(pending_tasks)} / {len(TASKS)}", flush=True)

    if pending_tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_bt_probe"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(pending_tasks) + 4) // 5))
            for i in range(n_vms):
                sname = f"sbv9bt_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_bt_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v9_pde_rom_observer.py", "experiments/v9_pde_rom_observer.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v9_bt_probe/worker.py", REMOTE_WORKER)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [pending_tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS}, "bt", remote_stage)
                pending = {episode_fname(v, sc) for _, v, sc in shard}
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        print(
                            f"[{sname}] [{d['track']}] {d['variant']:18s} {d['scenario']:28s} "
                            f"tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"on={d['control']['ahu_on_frac_occupied']:.3f} ms={d['policy_mean_ms']:.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_bt.code" in st_names:
                        wait_bg_job(sname, "bt", remote_stage, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing after exit: {pending}")
                        break
                    time.sleep(8)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] Completed {len(pending_tasks)} tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Pretty summary for all 3 tracks
    def load(v, sc):
        p = ep_dir / episode_fname(v, sc)
        return read_json(p) if p.exists() else None

    print("\n================ TRACK A: COUPLED 2D PDE OBSERVER + STAIRCASE HMM ================", flush=True)
    for sc in ("ood_b0/minneapolis_1", "ood_b0/phoenix_5", "ood_b3/minneapolis_2",
               "ood_b4/fairbanks_1", "building_train_2/fairbanks_2", "building_train_1/fairbanks_1"):
        d0 = load("V7_ObsDiag", sc); d1 = load("V9_PdeHmm_CL", sc)
        if not d0:
            continue
        ex = d0["extra"]
        gm = ex.get("geom", {})
        print(f"\n[{sc}] meanA={gm.get('mean_area',0):.0f}m2 maxA={gm.get('max_area',0):.0f}m2 doors={gm.get('door_cvs',0):.0f} "
              f"W_medAbs={ex.get('watt_med_abs_lag0',0):.1f}W W_mae0={ex.get('watt_mae_lag0',0):.1f}W (lag1={ex.get('watt_mae_lag1',0):.1f}W) "
              f"sigL={ex.get('sigma_level_med_w',0):.1f}W sigJ={ex.get('sigma_jump_med_w',0):.1f}W", flush=True)
        for hk, hv in ex.get("hmm", {}).items():
            t95 = hv["thr"]["0.95"]; t98 = hv["thr"]["0.98"]; ah = hv["ahu"]
            print(f"  {hk:10s}: aft_r={hv['aft_corr']:.3f} morn_r={hv['morn_corr']:.3f} | "
                  f"p>=.95:{t95['prec']:.3f}(rec={t95['rec']:.2f},n={t95['pred']}) | "
                  f"p>=.98:{t98['prec']:.3f}(rec={t98['rec']:.2f},n={t98['pred']}) | "
                  f"AHU:{ah['prec']:.3f}(rec={ah['rec']:.2f},n={ah['pred']})", flush=True)
        if d1:
            b, n = d0["score"]["total_score"], d1["score"]["total_score"]
            ch = d1["extra"].get("cl_hmm", {})
            print(f"  CLOSED-LOOP: V7={b:.6f} -> V9_PdeHmm={n:.6f} ({100*(n-b)/b:+.2f}%) "
                  f"cm:{d0['score']['comfort_score']:.5f}->{d1['score']['comfort_score']:.5f} "
                  f"r={ch.get('aft_corr',0):.3f} zP={ch.get('z_prec',0):.3f}({ch.get('z_pred',0)}) "
                  f"aP={ch.get('a_prec',0):.3f}({ch.get('a_pred',0)}) ms={d1['policy_mean_ms']:.1f}", flush=True)

    print("\n================ TRACK B: DEEP NIGHT-FLUSH + MORNING FREE ECON + OFF-PEAK CHILL ================", flush=True)
    for sc in ("ood_b2/atlanta_4", "building_train_7/denver_5", "ood_b3/phoenix_7", "ood_b0/phoenix_5", "ood_b4/singapore_5"):
        d0 = load("V7_ObsDiag", sc)
        if not d0:
            continue
        b = d0["score"]["total_score"]
        parts = [f"V7={b:.6f}"]
        for v in ("NF_Free_DeepMorn", "NF_Plus_OffPeak"):
            dv = load(v, sc)
            if dv:
                nv = dv["score"]["total_score"]
                nf = dv["extra"].get("nf", {})
                parts.append(f"{v}={nv:.6f}({100*(nv-b)/b:+.2f}%,cm={dv['score']['comfort_score']:.5f},n/m/o={nf.get('night',0)}/{nf.get('morn',0)}/{nf.get('offpeak',0)})")
        print(f"  {sc:28s}: " + " | ".join(parts), flush=True)

    print("\n================ TRACK C: CLEAN ORACLE + SMART PRESTART + CLEAN FORCED PULSE ================", flush=True)
    for tr, v, sc in TASKS:
        if tr == "C" and v != "V7_ObsDiag":
            d0 = load("V7_ObsDiag", sc); dv = load(v, sc)
            if d0 and dv:
                b, n = d0["score"]["total_score"], dv["score"]["total_score"]
                print(f"  {v:18s} {sc:28s}: V7={b:.6f} -> {n:.6f} ({100*(n-b)/b:+.2f}%) "
                      f"cm:{d0['score']['comfort_score']:.5f}->{dv['score']['comfort_score']:.5f} "
                      f"on={dv['control']['ahu_on_frac_occupied']:.3f} extra={dv['extra']}", flush=True)


if __name__ == "__main__":
    main()
