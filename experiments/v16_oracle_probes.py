"""Phase 3A: Strictly Causal Occupancy Oracle Ceilings (O1, O2) & Three Causal Pillars (C1, C2, C3).

All 5 variants run with `DISABLE_SHIPPED_WEATHER_MEM = True` (pure unseen-weather Kaggle protocol)
on top of the proven `V16M3NoMemPolicy` base (`M0` universal holiday + `O(Z)` Newton-Cavity LD BP
+ unlatched guard + econ-safe zero-load shutoff):
  - `O1_nm`: Strictly causal (`ts - 5min` to `ts`) Afternoon (`13:00-18:55`) True Occupancy ceiling.
  - `O2_nm`: `O1_nm` + Strictly causal (`ts - 5min` to `ts`) Morning (`06:10-13:00`) Unarrived-AHU
             Shutoff & Unarrived-Zone Arrival-Hazard Setback ceiling.
  - `C1_nm`: 100% Causal Full-Day Morning+Afternoon LiveBP (`12:50/12:55` wipeout fix + explicit
             `13:00` end-of-arrival BP solve + `13:00` latch unlock + DC `q_raw` level evidence).
  - `C2_nm`: 100% Causal Universal Hot-Day (`t_peak >= 300.5 K`) `09:00-11:55` Off-Peak TOU
             Pre-Cooling (`294.35 K`) + Wide-Deadband (`295.25 -> 296.84 K`) Cooling Pulse-Coast.
  - `C3_nm`: 100% Causal Wide-Deadband (`295.30 -> 294.15 K`) Low-Load Occupied Heating Pulse-Coast
             (`oa_steal` + low-load fan killer) + Daily Afternoon Boiler Tank Drain (disables `348 K`
             Mon-Thu overnight boiler hold).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies import energy_balanced_v15 as _eb15
from policies.energy_balanced_v15 import (
    FullDayBPBayesHMM,
    V12Clean06hLiveBPBayesHMM,
)
from experiments.v16_m3_clean_surgical import V16M3NoMemPolicy, _newton_row_pb_cavity


# ==========================================================================
# O1_nm: Strictly Causal Afternoon (`13:00-18:55`) True-Occupancy Ceiling
# ==========================================================================
class V16O1AftCausalOccNoMemPolicy(V16M3NoMemPolicy):
    """Oracle Ceiling 1: Exact causal (`ts - 5min`) room occupancy for `13:00-18:55`."""

    name = "O1_nm"
    NEEDS_ORACLE_OCC: bool = True

    def reset(self):
        super().reset()
        self._oracle_causal_occ_prev: np.ndarray | None = None
        self._o1_z_steps: int = 0
        self._o1_a_steps: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(
            1,
            int(getattr(self.v9_hmm, "w_slots", 1)),
            int(round(max(float(self.max_obs_occ), float(cur_occ)) / max(1.0, float(self.n_zones)))),
        )
        max_occ = w * self.n_zones
        if (
            mode
            and (not self._standby_all_off)
            and (13.00 <= hr < float(self.end_hour) - 0.08)
            and (0 < cur_occ < max_occ)
            and (self._oracle_causal_occ_prev is not None)
        ):
            occ_p = np.asarray(self._oracle_causal_occ_prev, dtype=np.float64)
            emp = occ_p <= 0.0
            self._v9_p_vac_now = np.where(emp, 1.0, 0.0)
            self._v9_exp_n_now = np.maximum(occ_p, 0.0)
            self._v9_latched_mask = emp.copy()
            self._v9_ahu_off[:] = False
            low = np.where(emp, 270.0, low)
            high = np.where(emp, 320.0, high)
            self._o1_z_steps += int(np.sum(emp))
            for ai, grp in enumerate(self.groups):
                if grp.size and bool(np.all(emp[grp])):
                    self._v9_ahu_off[ai] = True
                    self._o1_a_steps += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(o1_z=int(self._o1_z_steps), o1_a=int(self._o1_a_steps))
        return d


# ==========================================================================
# O2_nm: Strictly Causal Full-Day (`06:10-18:55`) True-Occupancy Ceiling
# ==========================================================================
class V16O2AllDayCausalOccNoMemPolicy(V16O1AftCausalOccNoMemPolicy):
    """Oracle Ceiling 2: `O1_nm` + causal (`ts - 5min`) morning (`06:10-13:00`) arrival-hazard control."""

    name = "O2_nm"
    NEEDS_ORACLE_OCC: bool = True
    V9_ENABLE_MORN_OCC_PRIO: bool = True
    V9_MORN_OCC_BLEND: float = 0.92

    def reset(self):
        super().reset()
        self._o2_morn_z: int = 0
        self._o2_morn_a: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(
            1,
            int(getattr(self.v9_hmm, "w_slots", 1)),
            int(round(max(float(self.max_obs_occ), float(cur_occ)) / max(1.0, float(self.n_zones)))),
        )
        max_occ = w * self.n_zones
        if not (
            mode
            and (not self._standby_all_off)
            and (6.15 <= hr < 13.00)
            and (8 <= cur_occ < max_occ)
            and (self._oracle_causal_occ_prev is not None)
            and (self.current_air is not None)
        ):
            return low, high

        occ_p = np.asarray(self._oracle_causal_occ_prev, dtype=np.float64)
        emp = occ_p <= 0.0
        h_slot = float(w) / 36.0
        self._v9_p_vac_now = np.where(emp, 1.0 - h_slot, 0.0)
        self._v9_exp_n_now = np.where(emp, h_slot, occ_p)

        cur_t = np.asarray(self.current_air, dtype=np.float64)
        d_off = (
            self.off_prediction[:, 0]
            if getattr(self, "off_prediction", None) is not None
            else np.zeros(self.n_zones, dtype=np.float64)
        )
        tp_off = cur_t + d_off
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0

        # Morning unarrived-zone setback (bounded by fast 1-step recovery!)
        if cur_occ >= 16 and np.any(emp):
            sb_m = 0.95 if cur_occ >= 28 else 0.55
            self._v9_latched_mask = emp.copy()
            low = np.where(emp, np.minimum(low, lo0 - sb_m), low)
            high = np.where(emp, np.maximum(high, hi0 + sb_m), high)
            self._o2_morn_z += int(np.sum(emp))

        # Morning unarrived whole-AHU shutoff (Bellman hazard vs mandatory fan+30% OA cost)
        n_ahu = max(1, int(self.num_ahus))
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)
        max_fl = self._v9_ap_q[-1]["max_flow"] if self._v9_ap_q else None
        p_ratio_min = math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        oa_frac = 1.0 - float(self.MAX_RECIRCULATION)
        for ai, grp in enumerate(self.groups):
            if not grp.size or not bool(np.all(emp[grp])):
                continue
            dev_off = np.maximum(np.maximum(lo0 - tp_off[grp], tp_off[grp] - hi0), 0.0)
            if float(np.max(dev_off)) > 1.05:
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
            c_haz = float(np.sum(1.65 * 0.12 * (h_slot / (float(cur_occ) + 1.0)) * np.maximum(dev_off, 0.15)))
            if c_haz <= 0.65 * perm_loss:
                self._v9_ahu_off[ai] = True
                self._v9_latched_mask[grp] = True
                low[grp] = np.minimum(low[grp], lo0 - 1.25)
                high[grp] = np.maximum(high[grp], hi0 + 1.25)
                self._o2_morn_a += 1

        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        hr = float(self._cur_hour)
        if not (self.plan_mode and (6.15 <= hr < 13.00) and np.any(self._v9_latched_mask[group])):
            return res
        cur_occ = max(1.0, float(self.step_meta["occ_total"]))
        c_lo = low[group]
        c_hi = high[group]
        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
        k_log = math.sqrt(3.0) / math.pi
        scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
        scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * off_sig, 0.015), 0.25)
        wz = self._v9_exp_n_now[group] / cur_occ
        sw = float(self.phys_kappa) * (0.12 / max(self._electric_weight(), 1e-12)) * wz
        pred = res["predicted"]
        inv_s = 1.0 / scale
        dl = c_lo - pred
        dh = pred - c_hi
        reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
        if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
            o5 = np.maximum(np.maximum(dl, dh) - 5.0, 0.0)
            reg = reg + 0.4 * (o5 * o5)
        res["objective"] = res["power"] + reg @ sw

        t = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        tp = t + d_off
        inv_so = 1.0 / scale_off
        dlo = c_lo - tp
        dho = tp - c_hi
        reg_off = scale_off * (np.logaddexp(dlo * inv_so, 0.0) + np.logaddexp(dho * inv_so, 0.0))
        if float(dlo.max()) > 5.0 or float(dho.max()) > 5.0:
            o5o = np.maximum(np.maximum(dlo, dho) - 5.0, 0.0)
            reg_off = reg_off + 0.4 * (o5o * o5o)
        res["off_objective"] = float(reg_off @ sw)
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(o2_mz=int(self._o2_morn_z), o2_ma=int(self._o2_morn_a))
        return d


# ==========================================================================
# C1_nm: 100% Causal Full-Day Morning+Afternoon LiveBP + `13:00` Never-Arrived Catch
# ==========================================================================
class V16MorningAndAftLiveBPHMM(V12Clean06hLiveBPBayesHMM):
    """Fixes late-morning BP wipeout (`12:50/12:55`), adds explicit `13:00` BP solve & DC `q_raw` level evidence."""

    def _init_c1_state(self) -> None:
        self._c1_arr_since_bp: int = 0
        self._c1_did_13h_bp: bool = False
        self._c1_bp13_cnt: int = 0
        self._c1_q0_base = np.zeros(self.n_zones, dtype=np.float64)
        self._c1_q0_n = np.zeros(self.n_zones, dtype=np.float64)
        self._c1_dc_sum = np.zeros(self.n_zones, dtype=np.float64)
        self._c1_dc_n = np.zeros(self.n_zones, dtype=np.float64)

    def reset(self) -> None:
        super().reset()
        self._init_c1_state()

    def _clear_day(self) -> None:
        super()._clear_day()
        self._c1_arr_since_bp = 0
        self._c1_did_13h_bp = False
        if hasattr(self, "_c1_dc_sum"):
            self._c1_dc_sum.fill(0.0)
            self._c1_dc_n.fill(0.0)

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        if not hasattr(self, "_c1_q0_base"):
            self._init_c1_state()

        # 1. Calibrate per-zone zero-occupancy spatial `q_raw` baseline during empty/standby quiet steps
        if q_raw is not None and qh is not None and ((not mode) or occ_step <= 0):
            qr = np.asarray(q_raw, dtype=np.float64)
            qh_a = np.asarray(qh, dtype=np.float64)
            if np.all(np.isfinite(qr)) and np.all(np.isfinite(qh_a)):
                quiet0 = np.abs(qh_a) < 400.0
                if np.any(quiet0):
                    med0 = float(np.median(qr[quiet0]))
                    dev0 = np.clip(qr - med0, -350.0, 350.0)
                    self._c1_q0_n[quiet0] += 1.0
                    a0 = np.maximum(0.02, 1.0 / self._c1_q0_n[quiet0])
                    self._c1_q0_base[quiet0] += a0 * (dev0[quiet0] - self._c1_q0_base[quiet0])

        # 2. Wrap `bp_min_dep_gap` just like `V12Clean06hLiveBPBayesHMM.update`
        old_gap = self.bp_min_dep_gap
        if self._bp_deps_since >= 1 and self._has_near_empty_ahu():
            self.bp_min_dep_gap = 1

        try:
            if self._fwd_p_state is not None and self._fwd_p_state.shape == self.p_state.shape:
                self.p_state = self._fwd_p_state.copy()
            n_ev_before = len(self.events)
            prev_ref = bool(self.events[-1].get("refined", False)) if self.events else False
            super(FullDayBPBayesHMM, self).update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)

            max_occ = self.w_slots * self.n_zones
            if (not mode) or self.prev_occ <= 0:
                self._fwd_p_state = None
                self._bp_p_state = None
                self._bp_live_state = None
                self._bp_live_pre_ev = None
                self._bp_live_ev_idx = -1
                self._bp_deps_since = 0
                self._bp_pending_ref = False
                self._c1_arr_since_bp = 0
                self._c1_did_13h_bp = False
                return

            self._fwd_p_state = self.p_state.copy()

            # Accumulate late-morning (`10:00-13:00`, steps 48..84) DC spatial thermal residual
            has_dep = any(int(ev["d_n"]) < 0 for ev in self.events)
            if (not has_dep) and len(self.q_hist) >= 48 and q_raw is not None and qh is not None:
                qr = np.asarray(q_raw, dtype=np.float64)
                qh_a = np.asarray(qh, dtype=np.float64)
                if np.all(np.isfinite(qr)) and np.all(np.isfinite(qh_a)):
                    quiet_m = np.abs(qh_a) < 2500.0
                    if int(np.sum(quiet_m)) >= max(4, self.n_zones // 4):
                        med_m = float(np.median(qr[quiet_m]))
                        q_det = np.clip((qr - med_m) - self._c1_q0_base, -400.0, 400.0)
                        self._c1_dc_sum[quiet_m] += q_det[quiet_m]
                        self._c1_dc_n[quiet_m] += 1.0

            if self.prev_occ >= max_occ:
                self._bp_p_state = None
                self._bp_live_state = None
                self._bp_live_pre_ev = None
                self._bp_live_ev_idx = -1
                self._bp_deps_since = 0
                self._bp_pending_ref = False
                self._c1_arr_since_bp = 0
                return

            if self._bp_live_state is not None and self._bp_live_state.shape != self.p_state.shape:
                self._bp_live_state = None
                self._bp_live_pre_ev = None
                self._bp_live_ev_idx = -1

            if not (self.use_fullday_bp and self.events):
                return

            new_ev = len(self.events) > n_ev_before
            just_ref = (not new_ev) and (not prev_ref) and bool(self.events[-1].get("refined", False))
            last_ev = self.events[-1]
            last_dn = int(last_ev["d_n"])
            last_occ = int(last_ev["occ"])

            # Morning arrivals (`d_n > 0`): preserve & advance `_bp_live_state` instead of wiping it!
            if new_ev and last_dn > 0:
                self._c1_arr_since_bp += 1
                if self._bp_live_state is not None:
                    self._advance_live_new_ev(prev_ref)
                return

            if just_ref and last_dn > 0:
                if self._c1_arr_since_bp >= 8:
                    ok_before = self._bp_ok_cnt
                    self._run_bp_update(allow_domino=False, is_aft=False)
                    if self._bp_ok_cnt > ok_before:
                        self._sync_live_from_bp()
                        self._c1_arr_since_bp = 0
                        return
                if self._refine_live_last_ev():
                    return

            # Explicit `13:00` end-of-arrival full morning BP solve (once arrivals `[06:00..12:55]` are done!)
            if (not self._c1_did_13h_bp) and len(self.q_hist) >= 84 and (not new_ev):
                ok_before = self._bp_ok_cnt
                self._run_bp_update(allow_domino=True, is_aft=True)
                self._c1_did_13h_bp = True
                if self._bp_ok_cnt > ok_before:
                    self._sync_live_from_bp()
                    self._c1_arr_since_bp = 0
                    self._c1_bp13_cnt += 1
                    return

            # Afternoon departures (`d_n < 0`): identical to `FastLiveBPBayesHMM`
            if new_ev and last_dn < 0:
                self._c1_did_13h_bp = True
                self._bp_deps_since += 1
                if abs(last_dn) >= 4:
                    ok_before = self._bp_ok_cnt
                    self._run_bp_update(allow_domino=True, is_aft=True)
                    if self._bp_ok_cnt > ok_before:
                        self._sync_live_from_bp()
                        self._bp_deps_since = 0
                        self._bp_pending_ref = False
                        return
                self._bp_pending_ref = True
                self._advance_live_new_ev(prev_ref)
                return

            if just_ref and last_dn < 0:
                if (
                    self._bp_deps_since >= self.bp_min_dep_gap
                    or abs(last_dn) >= 3
                    or (last_occ <= 6 and self._bp_deps_since >= 1)
                ):
                    ok_before = self._bp_ok_cnt
                    self._run_bp_update(allow_domino=True, is_aft=True)
                    if self._bp_ok_cnt > ok_before:
                        self._sync_live_from_bp()
                        self._bp_deps_since = 0
                        self._bp_pending_ref = False
                        return
                self._bp_pending_ref = False
                if self._refine_live_last_ev():
                    return

            if self._bp_live_state is not None and self._bp_live_state.shape == self.p_state.shape:
                ks = np.arange(self.w_slots + 1, dtype=np.float64)
                if abs(float(np.sum(self._bp_live_state @ ks)) - float(self.prev_occ)) <= 0.35:
                    self._publish_state(self._bp_live_state)
                    if self._bp_deps_since > 0:
                        self._bp_live_steps += 1
        finally:
            self.bp_min_dep_gap = old_gap


class V16C1FullDayBPNoMemPolicy(V16M3NoMemPolicy):
    """Causal Pillar C1: Morning+`13:00` LiveBP + `13:00` latch unlock + conservative DC `q_raw` nudge."""

    name = "C1_nm"

    def reset(self):
        super().reset()
        _eb15._fast_row_pb_cavity = _newton_row_pb_cavity
        if isinstance(self.v9_hmm, V12Clean06hLiveBPBayesHMM):
            self.v9_hmm.__class__ = V16MorningAndAftLiveBPHMM
            self.v9_hmm._init_c1_state()
        self._c1_dc_nudges: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
        max_occ = w * self.n_zones

        # Conservative DC level nudge at >= 13:00 for never-arrived rooms (only when well-calibrated!)
        saved_pv = saved_en = None
        if (
            mode
            and (not self._standby_all_off)
            and (13.00 <= hr < float(self.end_hour) - 0.08)
            and (0 < cur_occ < max_occ)
            and hasattr(self.v9_hmm, "_c1_dc_n")
            and float(np.min(self.v9_hmm._c1_q0_n)) >= 12.0
            and float(np.median(self.v9_hmm._c1_dc_n)) >= 16.0
        ):
            dc_n = self.v9_hmm._c1_dc_n
            ok_dc = dc_n >= 12.0
            if int(np.sum(ok_dc)) >= max(6, self.n_zones // 2):
                q_mean = np.where(ok_dc, self.v9_hmm._c1_dc_sum / np.maximum(dc_n, 1.0), 0.0)
                # Expected vacant fraction at 13:00 -> align 0W vs +70W midpoint cleanly
                occ_frac = float(np.clip(cur_occ / max(float(max_occ), 1.0), 0.15, 0.96))
                q_hi = float(np.quantile(q_mean[ok_dc], min(0.85, 0.5 + 0.35 * occ_frac)))
                q_mid = q_hi - 35.0
                mad_dc = float(np.median(np.abs(q_mean[ok_dc] - float(np.median(q_mean[ok_dc]))))) * 1.4826
                sig_dc = max(24.0, min(70.0, mad_dc))
                # Positive llr_vac favors vacant (`q_mean < q_mid`)
                llr_vac = np.where(ok_dc, np.clip((q_mid - q_mean) / (sig_dc * 1.6), -0.80, 0.90), 0.0)
                pv0 = np.clip(self._v9_p_vac_now, 1e-6, 1.0 - 1e-6)
                logit = np.log(pv0 / (1.0 - pv0)) + 0.55 * llr_vac
                pv_new = 1.0 / (1.0 + np.exp(-np.clip(logit, -18.0, 18.0)))
                # Preserve exact sum of expected occupancy `cur_occ`
                en_scale = (1.0 - pv_new) / np.maximum(1.0 - pv0, 1e-6)
                en_raw = self._v9_exp_n_now * en_scale
                s_en = float(np.sum(en_raw))
                if s_en > 1e-6:
                    en_new = np.clip(en_raw * (float(cur_occ) / s_en), 0.0, float(w))
                    saved_pv = self._v9_p_vac_now.copy()
                    saved_en = self._v9_exp_n_now.copy()
                    self._v9_p_vac_now = pv_new
                    self._v9_exp_n_now = en_new
                    self._c1_dc_nudges += 1

        # Unlock afternoon latching 8 minutes earlier (`13.00` instead of `13.08`, zero arrivals >= 13:00!)
        shifted = False
        if mode and (not self._standby_all_off) and (13.00 <= hr < 13.085):
            self.step_meta["hour"] = 13.09
            shifted = True
        try:
            return super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            if shifted:
                self.step_meta["hour"] = hr
            if saved_pv is not None:
                self._v9_p_vac_now = saved_pv
                self._v9_exp_n_now = saved_en

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            c1_bp13=int(getattr(self.v9_hmm, "_c1_bp13_cnt", 0)),
            c1_dcn=int(self._c1_dc_nudges),
        )
        return d


# ==========================================================================
# C2_nm: 100% Causal Universal Hot-Day TOU Pre-Cooling + Wide-Deadband Cooling Pulse-Coast
# ==========================================================================
class V16C2CoolPulseTouNoMemPolicy(V16M3NoMemPolicy):
    """Causal Pillar C2: Universal `09:00-11:55` Hot-Day TOU + Wide-Deadband (`1.59 K`) Cooling Pulse-Coast."""

    name = "C2_nm"

    C2_TOU_START_H: float = 9.0
    C2_TOU_PEAK_MIN_K: float = 300.5
    C2_TOU_OUT_MIN_K: float = 294.5
    C2_TOU_FLOOR_K: float = 294.35
    C2_TOU_MAX_P_PA: float = 260.0
    C2_TOU_ETA: float = 1.22
    C2_TOU_RATIO_MIN: float = 1.15

    C2_COOL_TGT_K: float = 295.25
    C2_COOL_TGT_AFT_K: float = 295.00
    C2_MAX_ELIG_P_PA: float = 265.0
    C2_MAX_CHG_P_PA: float = 245.0
    C2_MAX_UTIL: float = 0.65
    C2_MAX_COAST_STEPS: int = 8
    C2_MIN_SAVE_FRAC: float = 0.06

    def reset(self):
        super().reset()
        self._c2_active_tou_subcool: bool = False
        self._c2_coast_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._c2_tou_steps: int = 0
        self._c2_chg: int = 0
        self._c2_off: int = 0
        self._c2_abt: int = 0

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        self._c2_active_tou_subcool = False
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        hr = float(self._cur_hour)
        if sv is not None:
            self._c2_active_tou_subcool = bool(hr < 12.0 and float(np.mean(t)) > 294.75)
            return sv
        if has_heat or (not self.plan_mode) or self._standby_all_off:
            return None
        out = float(outside) if np.isfinite(outside) else float("nan")
        if not (math.isfinite(out) and (self.C2_TOU_START_H <= hr < 12.0) and out >= self.C2_TOU_OUT_MIN_K):
            return None
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)
        if t_peak < self.C2_TOU_PEAK_MIN_K or np.any(t + d < lo0 + 0.45):
            return None
        t_fl = self.C2_TOU_FLOOR_K
        c_now = self._elec_weight_at(int(hr))
        c_fut = self._elec_weight_at(14)
        t_fut = 0.20 * out + 0.80 * t_peak
        phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.C2_TOU_RATIO_MIN:
            return None
        v_per_w = self.C2_TOU_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.012)
        if v_per_w <= (phi_now / 3.5) * 1.04:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.C2_TOU_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        self._c2_active_tou_subcool = bool(float(np.mean(t)) > t_fl + 0.25)
        self._c2_tou_steps += 1
        return v_per_w * (1000.0 / gain)

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        hr = float(self._cur_hour)
        out = float(outside) if np.isfinite(outside) else float("nan")
        if self.plan_mode and (self.C2_TOU_START_H <= hr < 12.0) and math.isfinite(out) and out >= self.C2_TOU_OUT_MIN_K:
            t_peak = self._peak_outside_est(out)
            if self.C2_TOU_PEAK_MIN_K <= t_peak < self.V16_DESERT_PEAK_MIN_K:
                old_trop = self.V17_TROP_T_FLOOR
                old_tou = self.TOU_T_FLOOR
                self.V17_TROP_T_FLOOR = self.C2_TOU_FLOOR_K
                self.TOU_T_FLOOR = self.C2_TOU_FLOOR_K
                try:
                    return super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
                finally:
                    self.V17_TROP_T_FLOOR = old_trop
                    self.TOU_T_FLOOR = old_tou
        return super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

    def _c2_build_cool_pulse(
        self,
        air: np.ndarray,
        cap_g: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        tgt: np.ndarray,
        call_mask: np.ndarray,
        out_f: float,
    ) -> dict[str, Any]:
        rec = float(self.MAX_RECIRCULATION)
        ac = float(self.AIR_CAPACITY)
        dp_des = float(self.DESIGN_PRESSURE)
        sp = 285.0
        t_ret0 = float(np.mean(air))
        mixed0 = rec * t_ret0 + (1.0 - rec) * out_f
        sa0 = min(sp, mixed0)
        need = (tgt - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)
        flow_req = np.where(call_mask, np.maximum(-need, 0.0) / (ac * np.maximum(tgt - sa0, 0.5)), 0.0)
        p = float(np.clip(dp_des * float(np.max(flow_req / np.maximum(cap_g, 0.01))) ** 2, 200.0, self.C2_MAX_CHG_P_PA))
        avail = np.maximum(cap_g, 0.01) * math.sqrt(p / dp_des)
        damp = np.where(call_mask, np.clip(flow_req / avail, self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
        f_vec = avail * damp
        f_sum = float(np.sum(f_vec))
        if f_sum > float(self.MAX_AHU_FLOW_M3S):
            f_vec = f_vec * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
            f_sum = float(self.MAX_AHU_FLOW_M3S)
        t_ret = float(np.dot(f_vec, air) / max(f_sum, 1e-9))
        mixed = rec * t_ret + (1.0 - rec) * out_f
        sa = min(sp, mixed)
        g = f_vec * ac
        return dict(
            run=1,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            damper=damp,
            conductance=g,
            supply=np.full_like(air, sa),
            mixed=mixed,
            reheat=np.zeros_like(air),
        )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        hr = float(self._cur_hour)
        if not (
            self.plan_mode
            and (not self._standby_all_off)
            and (not self._v9_ahu_off[ai])
            and np.isfinite(out_f)
            and self.step_count >= 24
            and (float(self.start_hour) + 0.25 <= hr < float(self.end_hour) - 0.15)
        ):
            self._c2_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        act = (~self._v9_latched_mask[group]) & ((low[group] > s_min + 1.0) | (high[group] < s_max - 1.0))
        if not np.any(act):
            self._c2_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        tp_off = air + d_off
        off_s = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04)
        base_s = 0.015 + 0.5 * self.prefit_err[group]
        m_coast = np.clip(0.10 + 1.6 * (base_s + off_s), 0.12, 0.24)
        lo_req = np.where(low[group] < lo0 - 0.05, low[group], lo0) + 0.10
        hi_req = np.where(high[group] > hi0 + 0.05, high[group], hi0) - m_coast

        # 1. Coast continuation (skip if morning TOU actively subcooling!)
        if self._c2_coast_rem[ai] > 0:
            in_tou_morn = (self.C2_TOU_START_H <= hr < 12.0) and (self._peak_outside_est(out_f) >= self.C2_TOU_PEAK_MIN_K)
            if (not in_tou_morn) and bool(np.all(tp_off[act] <= hi_req[act]) and np.all(tp_off[act] >= lo_req[act])):
                self._c2_coast_rem[ai] -= 1
                self._c2_off += 1
                self._outside_samples.append(out_f)
                return self._off(group, out_f)
            self._c2_coast_rem[ai] = 0
            self._c2_abt += 1

        # 2. Normal choice + wide-deadband cooling pulse check
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if hr >= 12.0:
            self._v16_desert_active = False
        if (not normal["run"]) or float(normal["pressure"]) > self.C2_MAX_ELIG_P_PA or self._c2_active_tou_subcool:
            return normal

        q_norm = float(np.sum(normal["reheat"]))
        g_norm = normal["conductance"]
        g_sum_n = float(np.sum(g_norm))
        ret_n = float(np.dot(g_norm, air) / max(g_sum_n, 1e-9))
        mix_n = float(normal["recirc"]) * ret_n + (1.0 - float(normal["recirc"])) * out_f
        sa_n = float(normal["supply"][0])
        ch_therm_n = g_sum_n * max(mix_n - sa_n, 0.0)
        if q_norm > 10.0 or ch_therm_n < 150.0 or out_f <= hi0 - 3.5:
            return normal

        c_cap = float(np.sum(max_flow[group])) * math.sqrt(220.0 / float(self.DESIGN_PRESSURE)) * float(self.AIR_CAPACITY) * max(hi0 - 285.0, 4.0)
        if (ch_therm_n / max(c_cap, 1.0)) >= self.C2_MAX_UTIL:
            return normal
        if not np.any(act & (tp_off >= hi0 - 0.35)):
            return normal

        vac_frac = 1.0 - float(np.mean(act))
        tgt_lo = self.C2_COOL_TGT_AFT_K if vac_frac >= 0.35 else self.C2_COOL_TGT_K
        call = act & (tp_off > tgt_lo + 0.10)
        if not np.any(call):
            return normal
        tgt = np.where(call, np.minimum(tp_off, tgt_lo), tp_off)

        gain = np.maximum(self.theta[group, 5], 1e-4)
        chg = self._c2_build_cool_pulse(air, max_flow[group], d_off, gain, tgt, call, out_f)
        g_k = gain * 0.001
        pred_chg = (tp_off + g_k * chg["conductance"] * chg["supply"]) / (1.0 + g_k * chg["conductance"])
        if float(np.min(pred_chg[act])) < lo0 + 0.16 or float(np.max(pred_chg[act])) > hi0 - 0.18:
            return normal

        # Account for slab snap-back (-0.18 K) and cooling energy ratio
        drift_up = np.maximum(d_off[act], 0.035)
        headroom = np.maximum(hi_req[act] - pred_chg[act] - 0.18, 0.0)
        k_drift = int(np.min(np.floor(headroom / drift_up)))
        q_room_norm = float(np.sum(np.maximum(g_norm * (air - sa_n), 0.0)))
        q_room_chg = float(np.sum(np.maximum(chg["conductance"] * (air - chg["supply"]), 0.0)))
        k_energy = int(math.floor(q_room_chg / max(q_room_norm, 80.0) - 0.35))
        rem_occ_steps = max(0, int(round((float(self.end_hour) - hr) * 12.0)) - 2)
        k_est = min(self.C2_MAX_COAST_STEPS, rem_occ_steps, k_drift, max(1, k_energy))
        if k_est < 2:
            return normal

        # Compare First-Law electric power (fan + chiller) per cycle step
        f_sum_n = g_sum_n / float(self.AIR_CAPACITY)
        fan_n = f_sum_n * float(normal["pressure"]) * (2.0 - float(normal["recirc"])) / 0.9
        e_norm = fan_n + ch_therm_n / 3.5

        g_sum_c = float(np.sum(chg["conductance"]))
        f_sum_c = g_sum_c / float(self.AIR_CAPACITY)
        fan_c = f_sum_c * float(chg["pressure"]) * (2.0 - float(chg["recirc"])) / 0.9
        ch_therm_c = g_sum_c * max(float(chg["mixed"]) - float(chg["supply"][0]), 0.0)
        e_chg = fan_c + ch_therm_c / 3.5

        if e_norm <= 20.0 or (e_chg / float(1 + k_est)) > (1.0 - self.C2_MIN_SAVE_FRAC) * e_norm:
            return normal

        self._c2_coast_rem[ai] = int(k_est)
        self._c2_chg += 1
        self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
        return chg

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            c2_tou=int(self._c2_tou_steps),
            c2_chg=int(self._c2_chg),
            c2_off=int(self._c2_off),
            c2_abt=int(self._c2_abt),
        )
        return d


# ==========================================================================
# C3_nm: 100% Causal Wide-Deadband Low-Load Heating Pulse-Coast + Daily Boiler Drain
# ==========================================================================
class V16C3HeatPulseBoilerNoMemPolicy(V16M3NoMemPolicy):
    """Causal Pillar C3: Low-load occupied heating pulse-coast (`oa_steal` killer) + daily boiler drain."""

    name = "C3_nm"

    # Part A: Disable Mon-Thu `348 K` overnight tank hold; enable daily afternoon tank drain when `T_out > 256 K`
    V15_BOILER_EOD_HOLD_K: float = 310.0
    C3_DRAIN_MIN_OUT_K: float = 256.0
    C3_DRAIN_WINDOW_H: float = 3.2
    C3_DRAIN_RATIO: float = 0.68
    C3_DRAIN_MAX_DP_BAR: float = 15.5

    # Part B: Wide-deadband (`295.30 -> 294.15 K`) low-load occupied heating pulse-coast
    C3_HEAT_TGT_K: float = 295.30
    C3_MAX_ELIG_P_PA: float = 225.0
    C3_MAX_CHG_P_PA: float = 235.0
    C3_MAX_UTIL: float = 0.42
    C3_MAX_COAST_STEPS: int = 7
    C3_MIN_SAVE_FRAC: float = 0.07

    def reset(self):
        super().reset()
        self._c3_coast_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._c3_chg: int = 0
        self._c3_off: int = 0
        self._c3_abt: int = 0

    def _water_target(self):
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        if self.plan_mode and (not self._standby_all_off) and math.isfinite(out_now) and out_now > self.C3_DRAIN_MIN_OUT_K:
            old_w = self.DRAIN_WINDOW_HOURS
            old_r = self.DRAIN_ENERGY_RATIO
            old_dp = self.DRAIN_MAX_DP_BAR
            self.DRAIN_WINDOW_HOURS = self.C3_DRAIN_WINDOW_H
            self.DRAIN_ENERGY_RATIO = self.C3_DRAIN_RATIO
            self.DRAIN_MAX_DP_BAR = self.C3_DRAIN_MAX_DP_BAR
            try:
                return super()._water_target()
            finally:
                self.DRAIN_WINDOW_HOURS = old_w
                self.DRAIN_ENERGY_RATIO = old_r
                self.DRAIN_MAX_DP_BAR = old_dp
        return super()._water_target()

    def _c3_build_heat_pulse(
        self,
        air: np.ndarray,
        cap_g: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        tgt: np.ndarray,
        call_mask: np.ndarray,
        out_f: float,
        water: float,
    ) -> dict[str, Any]:
        rec = float(self.MAX_RECIRCULATION)
        ac = float(self.AIR_CAPACITY)
        dp_des = float(self.DESIGN_PRESSURE)
        sp = 305.0
        t_dis = float(self.MAX_DISCHARGE_K)
        need = (tgt - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)
        flow_req = np.where(call_mask, np.maximum(need, 0.0) / (ac * np.maximum(t_dis - tgt, 0.5)), 0.0)
        p = float(np.clip(dp_des * float(np.max(flow_req / np.maximum(cap_g, 0.01))) ** 2, 200.0, self.C3_MAX_CHG_P_PA))
        avail = np.maximum(cap_g, 0.01) * math.sqrt(p / dp_des)
        damp = np.where(call_mask, np.clip(flow_req / avail, self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
        f_vec = avail * damp
        f_sum = float(np.sum(f_vec))
        if f_sum > float(self.MAX_AHU_FLOW_M3S):
            f_vec = f_vec * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
            f_sum = float(self.MAX_AHU_FLOW_M3S)
        t_ret = float(np.dot(f_vec, air) / max(f_sum, 1e-9))
        mixed = rec * t_ret + (1.0 - rec) * out_f
        sa = min(sp, mixed)
        g = f_vec * ac
        w_lim = float(self.WATER_VALVE_CAPACITY) * math.sqrt(16.0) * max(float(water) - sa, 0.0)
        a_lim = g * max(t_dis - sa, 0.0)
        q = np.where(call_mask, np.clip(need + g * (tgt - sa), 0.0, np.minimum(w_lim, a_lim)), 0.0)
        return dict(
            run=1,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            damper=damp,
            conductance=g,
            supply=np.full_like(air, sa),
            mixed=mixed,
            reheat=q,
        )

    def _c3_step_cost(self, choice: dict[str, Any], air: np.ndarray, out_f: float, water: float) -> float:
        g = choice["conductance"]
        q = choice["reheat"]
        sa = choice["supply"]
        g_sum = float(np.sum(g))
        f_sum = g_sum / float(self.AIR_CAPACITY)
        fan = f_sum * float(choice["pressure"]) * (2.0 - float(choice["recirc"])) / 0.9
        gr = self._gas_to_elec_ratio(self._cur_hour)
        kv = float(self.WATER_VALVE_CAPACITY) * np.maximum(float(water) - sa, 0.5)
        vs = q / kv
        pump = float(np.sum(vs)) * (3.0 / 0.98) * min(float(np.max(vs)) ** 2, 20.0)
        steal = np.maximum(g * (air - sa) - q, 0.0)
        return fan + pump + gr * float(np.sum(q)) + 0.75 * gr * float(np.sum(steal))

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        hr = float(self._cur_hour)
        if not (
            self.plan_mode
            and (not self._standby_all_off)
            and (not self._v9_ahu_off[ai])
            and np.isfinite(out_f)
            and self.step_count >= 24
            and (float(self.start_hour) + 0.50 <= hr < float(self.end_hour) - 0.35)
            and (not self._is_ahu_starved_v12(ai))
            and (not self._v15_step_ld_starved)
        ):
            self._c3_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        act = (~self._v9_latched_mask[group]) & ((low[group] > s_min + 1.0) | (high[group] < s_max - 1.0))
        if not np.any(act):
            self._c3_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        tp_off = air + d_off
        off_s = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04)
        base_s = 0.015 + 0.5 * self.prefit_err[group]
        m_coast = np.clip(0.10 + 1.6 * (base_s + off_s), 0.13, 0.25)
        lo_req = np.where(low[group] < lo0 - 0.05, low[group], lo0) + m_coast
        hi_req = np.where(high[group] > hi0 + 0.05, high[group], hi0) - 0.12

        # 1. Coast continuation (zero fan, zero cold-OA sibling bleed!)
        if self._c3_coast_rem[ai] > 0:
            if bool(np.all(tp_off[act] >= lo_req[act]) and np.all(tp_off[act] <= hi_req[act])):
                self._c3_coast_rem[ai] -= 1
                self._c3_off += 1
                self._outside_samples.append(out_f)
                return self._off(group, out_f)
            self._c3_coast_rem[ai] = 0
            self._c3_abt += 1

        # 2. Normal choice + low-load heating pulse check
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not normal["run"]) or float(normal["pressure"]) > self.C3_MAX_ELIG_P_PA or out_f >= lo0 - 1.5 or float(water) < 325.0:
            return normal

        q_norm = float(np.sum(normal["reheat"]))
        g_norm = normal["conductance"]
        g_sum_n = float(np.sum(g_norm))
        ret_n = float(np.dot(g_norm, air) / max(g_sum_n, 1e-9))
        mix_n = float(normal["recirc"]) * ret_n + (1.0 - float(normal["recirc"])) * out_f
        ch_therm_n = g_sum_n * max(mix_n - float(normal["supply"][0]), 0.0)
        if q_norm <= 50.0 or ch_therm_n >= 30.0:
            return normal

        q_cap = float(np.sum(g_norm * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5)))
        if (q_norm / max(q_cap, 1.0)) >= self.C3_MAX_UTIL:
            return normal
        if (not np.any(act & (tp_off <= lo0 + 0.32) & (d_off < -0.005))) or float(np.max(tp_off[act])) > hi0 - 0.55:
            return normal

        call = act & (tp_off < self.C3_HEAT_TGT_K + 0.08)
        if not np.any(call):
            return normal
        tgt = np.where(call, np.maximum(tp_off, self.C3_HEAT_TGT_K), tp_off)

        gain = np.maximum(self.theta[group, 5], 1e-4)
        chg = self._c3_build_heat_pulse(air, max_flow[group], d_off, gain, tgt, call, out_f, float(water))
        g_k = gain * 0.001
        pred_chg = (tp_off + g_k * (chg["conductance"] * chg["supply"] + chg["reheat"])) / (1.0 + g_k * chg["conductance"])
        if float(np.min(pred_chg[act])) < lo0 + 0.20 or float(np.max(pred_chg[act])) > hi0 - 0.20:
            return normal

        drift_dn = np.maximum(-d_off[act], 0.035)
        headroom = np.maximum(pred_chg[act] - lo_req[act] - 0.18, 0.0)
        k_drift = int(np.min(np.floor(headroom / drift_dn)))
        rem_occ_steps = max(0, int(round((float(self.end_hour) - hr) * 12.0)) - 2)
        k_est = min(self.C3_MAX_COAST_STEPS, rem_occ_steps, k_drift)
        if k_est < 2:
            return normal

        c_norm = self._c3_step_cost(normal, air, out_f, float(water))
        c_chg = self._c3_step_cost(chg, air, out_f, float(water))
        if c_norm <= 20.0 or (c_chg / float(1 + k_est)) > (1.0 - self.C3_MIN_SAVE_FRAC) * c_norm:
            return normal

        self._c3_coast_rem[ai] = int(k_est)
        self._c3_chg += 1
        self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
        return chg

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(c3_chg=int(self._c3_chg), c3_off=int(self._c3_off), c3_abt=int(self._c3_abt))
        return d
