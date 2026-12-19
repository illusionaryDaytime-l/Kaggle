"""Phase 6A: Fast Analytical Multi-Step Duty-Cycle MPC, Unified All-Climate TOU,
Surgical Anti-Bounce/Arrival-Priority Winter Control & Full First-Law P=200 Pa Pricing (`*_nm`).

All variants inherit `V16F4CoolTouFlushNoMemPolicy` (`DISABLE_SHIPPED_WEATHER_MEM = True`):
  - `K0_nm` (`V16K0CleanEconPolishNoMemPolicy`): Purified `G1` economizer (`min_pk_n=297.8` fixes
    `fairbanks_6`, extended `06:00-17:45` occupied free-OA economizer, NO pre-04:45 desert TOU block)
    + `J3`'s zero-latency local continuous `(sp, P)` polish.
  - `K1_nm` (`V16K1AnalyticalDutyCycleNoMemPolicy`): `< 0.15 ms` Neural-Anchored Batched Analytical
    `ARX + Reference + Slab` Multi-Step `[1 ON + 1..3 OFF]` Duty-Cycle MPC (ZERO 3-MLP `_trajectory`
    calls!) with horizon-complete calling masks, full `0.85` heating damper authority + warm-core
    unpinching, afternoon partial-vacancy strobe, and true simulator-aligned cycle scoring vs
    re-solved continuous maintenance.
  - `K2_nm` (`V16K2SurgicalWinterPrestartPrioNoMemPolicy`): Preserves `V15`'s `_estimate_recovery_steps`
    100% intact; fixes `V9v8APolicy:7768` (`4.0 < rem_h <= 7.5`) `280.08 K` 97-bounce bug with a clean
    per-zone latch + `V15`'s exact `alpha_h=0.68` & `cap_floor`; enables strictly saturated-only
    morning (`06:05-10:30`) arrived-occupant prioritization (`V9_ENABLE_MORN_OCC_PRIO`).
  - `K3_nm` (`V16K3UnifiedTouPlantMpcNoMemPolicy`): Unlocks `04:45-09:30` low-P tropical TOU and
    continental/subtropical summer morning TOU (`300.8 <= t_peak < 308.5 K`), trims desert TOU fan
    cap (`420 -> 320 Pa`), and adapts afternoon boiler supply water & tank drain on mild heating days.
  - `K4_nm` (`V16K4FirstLawVentP200NoMemPolicy`): Replaces `B0`'s `p > 210 Pa` `g - g_min200` `depl_pen`
    with full-conductance (`g`) First-Law `P >= 200 Pa` heating OA strip pricing (active + doorway-coupled
    vacant siblings), cooling hot-OA injection pricing, and afternoon vacant-zone over-chilling restraint.
  - `K1234_nm` (`V16K1234SynthNoMemPolicy`): Clean MRO-disjoint synthesis of `K0 + K1 + K2 + K3 + K4`.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies import energy_balanced_v15 as _eb15
from experiments.v16_phase4_breakthrough import (
    V16B0BankedNoMemPolicy,
    V16F4CoolTouFlushNoMemPolicy,
)


# ==========================================================================
# Foundation K0: Purified G1 Economizer (No pre-04:45 TOU Block) + Local Polish
# ==========================================================================
class V16K0Mixin:
    """Purified G1 economizer (fairbanks_6-safe + 17:45 occupied free-OA) + vectorized local (sp, P) polish."""

    def reset(self):
        super().reset()
        self._k0_nfe: int = 0
        self._k0_nfn: int = 0
        self._k0_nfo: int = 0
        self._k0_pol: int = 0

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside) -> dict | None:
        if (not self.V9_ENABLE_NIGHT_FLUSH) or (self.step_count < self._holiday_until):
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        ai = int(self.zone_ahu[group[0]])
        if (int(self.step_count) - int(self._v11_ahu_rh_step[ai])) < self.V11_NF_COOLDOWN_STEPS:
            return None
        if self.plan_mode and (self._standby_all_off or bool(self._v9_ahu_off[ai])):
            return None

        t = temperature[group]
        t_mean = float(np.mean(t))
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)
        d_off = (
            self.off_prediction[group, 0]
            if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None)
            else free[group]
        )
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)

        rh_recent = sum(self._f4_reheat_q)
        ch_recent = sum(self._f4_chiller_q)
        cool_conf = (rh_recent == 0) and (ch_recent >= 8)
        day0_warm = (
            self.step_count < 144
            and rh_recent == 0
            and self.eb_active_reheat_w <= 10.0
            and (self.step_count - self.last_heating_step) > 72
        )

        # Regime 1: Evening flush ONLY on extreme hot nights
        is_evening = False
        tgt = lo0 + self.V9_NF_MARGIN_K
        pred_floor = lo0 + self.V9_NF_PRED_MIN_K
        if (not self.plan_mode) and hr >= self.end_hour:
            rem_wk = float(self.step_meta.get("rem_to_start_h", 99.0))
            if (
                6.0 <= rem_wk <= 12.0
                and t_peak >= 306.0
                and t_mean >= hi0 - 0.10
                and out <= t_mean - 3.0
                and float(np.min(t)) > lo0 + 0.65
            ):
                is_evening = True
                tgt = lo0 + 0.80
                pred_floor = lo0 + 0.55

        # Regime 2: Pre-dawn window (`min_pk_n = 297.8` avoids cool-week flush on fairbanks_6)
        is_predawn = False
        if (not self.plan_mode) and (not self.weekend) and (not is_evening):
            nf_start_h = 1.50 if (t_peak >= 304.5 or t_mean >= hi0 + 0.25) else 2.75
            min_pk_n = 297.8 if cool_conf else self.V9_NF_MIN_PEAK_K
            if (
                nf_start_h <= hr < self.start_hour - self.V9_NF_STOP_BEFORE_H - 1e-4
                and t_peak >= min_pk_n
                and out <= t_mean - self.V9_NF_MIN_DIFF_K
            ):
                if (
                    self.V9_NF_ADAPTIVE_DEEP
                    and hr < 4.25
                    and t_peak >= 302.5
                    and out >= 289.5
                    and rh_recent == 0
                    and float(np.min(d_off)) > 0.008
                ):
                    rebound_steps = max(0.0, (self.start_hour - 0.15 - hr) * 12.0)
                    safe_rebound = min(
                        -self.V9_NF_DEEP_MIN_OFFSET_K + 0.35, 0.45 * float(np.min(d_off)) * rebound_steps
                    )
                    tgt = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K, lo0 + 0.38 - safe_rebound)
                    pred_floor = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K - 0.15, tgt - 0.18)
                elif out < 289.5 or t_peak < 301.5:
                    tgt = lo0 + 0.55
                    pred_floor = lo0 + 0.40
                else:
                    tgt = lo0 + self.V9_NF_MARGIN_K
                    pred_floor = lo0 + self.V9_NF_PRED_MIN_K
                if t_mean > tgt + 0.10 and float(np.min(t)) > pred_floor:
                    is_predawn = True

        # Regime 3: Occupied marginal-fan-priced free-OA economizer extended through 17:45 (peak TOU!)
        is_occ_econ = False
        if self.plan_mode and (self.start_hour <= hr < 17.75) and (rh_recent == 0):
            if cool_conf:
                min_pk_m = 293.5
            elif day0_warm and float(np.mean(d_off)) > 0.010 and t_mean >= 295.3:
                min_pk_m = 295.0
            else:
                min_pk_m = self.V9_NF_MORN_MIN_PEAK_K - (2.2 if ch_recent >= 4 else 0.0)
            if (
                t_peak >= min_pk_m
                and 283.5 <= out <= t_mean - 1.20
                and float(np.min(t + d_off)) >= lo0 + 0.28
                and float(np.max(t + d_off)) <= hi0 + 0.22
            ):
                is_occ_econ = True
                if hr < 12.0:
                    tgt = lo0 + 0.36
                    pred_floor = lo0 + 0.24
                elif hr < 15.5:
                    tgt = lo0 + 0.50
                    pred_floor = lo0 + 0.35
                else:
                    tgt = lo0 + 0.62
                    pred_floor = lo0 + 0.45

        if not (is_predawn or is_evening or is_occ_econ):
            return None

        t_free = t + d_off
        t_max_f = float(np.max(t_free))
        if t_max_f <= tgt + 0.08:
            return None

        p = float(self.MIN_PRESSURE)
        r_cands = (0.0, 0.25, 0.50) if (is_occ_econ or float(np.min(t)) < pred_floor + 0.8) else (0.0,)
        if is_occ_econ:
            f_base = min(
                float(self.MAX_AHU_FLOW_M3S),
                float(np.sum(cap)) * math.sqrt(p / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER),
            )
            fan_sunk_w = f_base * p * (2.0 - float(self.MAX_RECIRCULATION)) / 0.9
            roi = 1.65 if hr < 12.5 else (1.95 if hr < 15.5 else 2.10)
        else:
            fan_sunk_w = 0.0
            roi = 2.25 if t_peak < 303.5 else 1.95

        avail = cap * math.sqrt(p / float(self.DESIGN_PRESSURE))
        best = None
        best_net = 0.0
        for rec in r_cands:
            sa_est = rec * t_mean + (1.0 - rec) * out
            if sa_est >= t_max_f - 0.8:
                continue
            tgt_eff = max(tgt, sa_est + 0.15)
            warm = t_free > (tgt_eff + 0.08)
            if not np.any(warm):
                continue
            req_q = np.where(warm, np.maximum(t_free - tgt_eff, 0.0) * 1000.0 / gain, 0.0)
            req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_eff - sa_est, 0.5))
            damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
            flow = avail * damp
            f_sum_u = float(np.sum(flow))
            if f_sum_u <= 1e-9:
                continue
            t_ret = float(np.dot(flow, t) / f_sum_u)
            sa = rec * t_ret + (1.0 - rec) * out
            if f_sum_u > self.MAX_AHU_FLOW_M3S:
                flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum_u)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            else:
                f_sum = f_sum_u
            g = flow * self.AIR_CAPACITY
            pred = (t_free + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
            if float(np.min(pred)) < pred_floor:
                continue
            if is_occ_econ and float(np.max(pred)) > hi0 - 0.02:
                continue
            cool_w = float(f_sum * (1.0 - rec) * self.AIR_CAPACITY * max(t_ret - out, 0.0))
            fan_w = f_sum * p * (2.0 - rec) / 0.9
            fan_cost_w = max(0.0, fan_w - fan_sunk_w) if is_occ_econ else fan_w
            net = (cool_w / 3.5) / roi - fan_cost_w
            if net > best_net:
                best_net = net
                best = (p, rec, damp, g, sa)

        if best is None:
            return None
        p, rec, damp, g, sa = best
        if is_predawn:
            self._v9_nf_night += 1
            self._k0_nfn += 1
        elif is_evening:
            self._v9_nf_eve += 1
            self._k0_nfe += 1
        else:
            self._v9_nf_morn += 1
            self._k0_nfo += 1
        if np.isfinite(out):
            self._outside_samples.append(out)
        return dict(
            run=1,
            pressure=float(p),
            setpoint=305.0,
            recirc=float(rec),
            damper=damp,
            conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        # Fine local continuous (sp, P, multi-outlier) polish around best candidate (skip if TOU active)
        if bool(getattr(self, "_b0_last_had_tou", False)) or res["objective"].size == 0:
            return res

        cap = np.maximum(max_flow[group], 0.01)
        dp_des = float(self.DESIGN_PRESSURE)
        max_fl_ahu = float(self.MAX_AHU_FLOW_M3S)
        t = temperature[group]
        d = free[group]
        lo = low[group]
        hi = high[group]
        td = t + d
        if self._v12_skip_b3_reg:
            score_tmp = res["power"] + 80000.0 * (
                np.maximum(lo - res["predicted"], 0.0) + np.maximum(res["predicted"] - hi, 0.0)
            ).sum(axis=1)
            b0 = int(np.argmin(score_tmp))
        else:
            b0 = int(np.argmin(res["objective"]))

        sp0 = float(res["setpoint"][b0])
        p0 = float(res["pressure"][b0])
        rec0 = float(res["recirc"][b0])
        ch0_w = float(np.sum(res["conductance"][b0])) * max(float(res["mixed"][b0]) - float(res["supply"][b0]), 0.0) / 3.5

        gain = np.maximum(self.theta[group, 5], 1e-6)
        inv_g = 1000.0 / gain
        ac = float(self.AIR_CAPACITY)
        inv_dp = self._v11_inv_dp
        wvc_s20 = self._v11_wvc_s20
        max_dk = float(self.MAX_DISCHARGE_K)
        heat = (lo - td) * inv_g
        heat_flow = np.maximum(heat, 0.0) / (ac * np.maximum(max_dk - lo, 0.5))
        cooling = np.maximum(td - hi, 0.0) * inv_g
        has_heat = bool(heat_flow.max() > 0.0)
        has_cool = bool(cooling.max() > 0.0)

        cand_sp: list[float] = []
        cand_p: list[float] = []
        cand_rec: list[float] = []
        cand_prio: list[bool] = []

        if has_cool and (not has_heat) and ch0_w > 20.0:
            for dsp in (-1.25, -0.75, -0.35, 0.35, 0.75, 1.25):
                sp_c = float(np.clip(sp0 + dsp, 285.0, 305.0))
                if abs(sp_c - sp0) > 0.10:
                    cand_sp.append(sp_c)
                    cand_p.append(p0)
                    cand_rec.append(rec0)
                    cand_prio.append(False)
        if p0 > 210.0:
            for mult in (0.70, 0.82, 0.90, 0.95, 1.06):
                p_c = float(np.clip(p0 * mult, 200.0, 2000.0))
                if abs(p_c - p0) > 3.0:
                    cand_sp.append(sp0)
                    cand_p.append(p_c)
                    cand_rec.append(rec0)
                    cand_prio.append(False)
            if group.size >= 5:
                sa_ref = float(res["supply"][b0])
                if has_cool:
                    cg = hi - sa_ref
                    nf = np.where(cg > 0.10, cooling / (ac * np.maximum(cg, 0.10)), 0.0)
                else:
                    wh = wvc_s20 * max(float(water) - sa_ref, 0.0)
                    nf = np.minimum(heat_flow, wh / (ac * max(max_dk - sa_ref, 0.1)))
                rat = nf / cap
                for k_out in (3, 4):
                    if group.size >= k_out + 1:
                        rk = float(np.partition(rat, -k_out)[-k_out])
                        pk = float(np.clip(dp_des * rk * rk, 200.0, 2000.0))
                        if 200.0 <= pk < p0 - 15.0:
                            cand_sp.append(sp0)
                            cand_p.append(pk)
                            cand_rec.append(rec0)
                            cand_prio.append(False)

        f_unr_b0 = float(np.dot(res["dampers"][b0], cap)) * math.sqrt(p0 / dp_des)
        if f_unr_b0 > max_fl_ahu * 0.99 and (has_heat != has_cool):
            cand_sp.append(sp0)
            cand_p.append(p0)
            cand_rec.append(rec0)
            cand_prio.append(True)

        if not cand_sp:
            return res

        sp_a = np.asarray(cand_sp, dtype=np.float64)
        p_a = np.asarray(cand_p, dtype=np.float64)
        rec_a = np.asarray(cand_rec, dtype=np.float64)
        prio_a = np.asarray(cand_prio, dtype=bool)
        inside = float(np.dot(t, self._v11_grp_w[int(self.zone_ahu[group[0]])]))

        def _needed_loc(sa_col):
            cf = None
            if has_cool:
                cg = hi - sa_col
                cf = np.where(cg > 0.10, cooling / (ac * np.maximum(cg, 0.10)), 0.0)
            hf = None
            if has_heat:
                wh = wvc_s20 * np.maximum(float(water) - sa_col, 0.0)
                hf = np.minimum(heat_flow, wh / (ac * np.maximum(max_dk - sa_col, 0.1)))
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            return cf if cf is not None else (hf if hf is not None else np.zeros((sa_col.shape[0], group.size)))

        mixed_a = rec_a * inside + (1.0 - rec_a) * float(outside)
        sa_a = np.minimum(mixed_a, sp_a)[:, None]
        avail_a = cap * np.sqrt(p_a[:, None] * inv_dp)
        damp_a = np.minimum(np.maximum(_needed_loc(sa_a) / avail_a, self.MIN_DAMPER), 1.0)
        if np.any(prio_a):
            sat_m = (lo - td) < 0.25 if has_heat else (td - hi) < 0.25
            if np.any(sat_m) and np.any(~sat_m):
                damp_a[prio_a] = np.where(sat_m[None, :], np.minimum(damp_a[prio_a], 0.12), damp_a[prio_a])
        flow_a = avail_a * damp_a
        f_sum_u = flow_a.sum(axis=1)
        ret_a = np.dot(flow_a, t) / np.maximum(f_sum_u, 1e-9)
        mixed_a = rec_a * ret_a + (1.0 - rec_a) * float(outside)
        sa_a = np.minimum(mixed_a, sp_a)[:, None]

        f_scale_a = np.minimum(1.0, max_fl_ahu / np.maximum(f_sum_u, 1e-9))
        g_a = (flow_a * f_scale_a[:, None]) * ac
        w_sa_a = np.maximum(float(water) - sa_a, 0.0)
        kv_a = self.WATER_VALVE_CAPACITY * np.maximum(float(water) - sa_a, 0.5)
        q_a = np.minimum(
            np.maximum(heat + g_a * (lo - sa_a), 0.0),
            np.minimum(g_a * np.maximum(max_dk - sa_a, 0.0), wvc_s20 * w_sa_a),
        )
        vsdp_a = q_a / kv_a
        g_k = gain * 0.001
        pred_a = (td + g_k * (g_a * sa_a + q_a)) / (1.0 + g_k * g_a)
        g_sum_a = g_a.sum(axis=1)
        flow_sum_a = g_sum_a * self._v11_inv_ac
        fan_a = flow_sum_a * p_a * (2.0 - rec_a) * (1.0 / 0.9)
        ch_a = g_sum_a * np.maximum(mixed_a - sa_a[:, 0], 0.0) * (1.0 / 3.5)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        vm2_a = vsdp_a.max(axis=1)
        power_a = (
            fan_a
            + ch_a
            + gr * q_a.sum(axis=1)
            + vsdp_a.sum(axis=1) * (3.0 / 0.98) * np.minimum(vm2_a * vm2_a, 20.0)
        )

        if self._v12_skip_b3_reg:
            obj_a = power_a
        else:
            s_min = float(self.parameters["standby_minimum"])
            occupied_band = (
                self.plan_mode
                and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
                and float(lo.min()) > s_min + 1.0
            )
            if occupied_band:
                c_lo = self.comfort_band[0] + np.maximum(lo - self._base_band_low[group], 0.0)
                c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - hi, 0.0)
                base_sigma = 0.015 + 0.5 * self.prefit_err[group]
                k_log = math.sqrt(3.0) / math.pi
                scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
                shadow = float(self.phys_kappa) * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
                reg_a = _eb15._expected_regret_k(pred_a, c_lo, c_hi, scale).sum(axis=1)
                obj_a = power_a + shadow * reg_a
            else:
                shadow = float(self.parameters["comfort_cost"])
                viol_a = np.maximum(lo - pred_a, 0.0) + np.maximum(pred_a - hi, 0.0)
                obj_a = power_a + shadow * (viol_a + 2.0 * (viol_a * viol_a)).sum(axis=1)

        if (not self._v12_skip_b3_reg) and float(obj_a.min()) < float(res["objective"][b0]) - 1e-3:
            self._k0_pol += 1

        return dict(
            power=np.concatenate((res["power"], power_a)),
            objective=np.concatenate((res["objective"], obj_a)),
            off_objective=res["off_objective"],
            setpoint=np.concatenate((res["setpoint"], sp_a)),
            recirc=np.concatenate((res["recirc"], rec_a)),
            pressure=np.concatenate((res["pressure"], p_a)),
            dampers=np.vstack((res["dampers"], damp_a)),
            supply=np.concatenate((res["supply"], sa_a[:, 0])),
            mixed=np.concatenate((res["mixed"], mixed_a)),
            conductance=np.vstack((res["conductance"], g_a)),
            reheat=np.vstack((res["reheat"], q_a)),
            predicted=np.vstack((res["predicted"], pred_a)),
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            k0_nfe=int(self._k0_nfe),
            k0_nfn=int(self._k0_nfn),
            k0_nfo=int(self._k0_nfo),
            k0_pol=int(self._k0_pol),
        )
        return d


class V16K0CleanEconPolishNoMemPolicy(V16K0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Purified G1 economizer + J3 local (sp, P) polish on top of F4_nm."""

    name = "K0_nm"


# ==========================================================================
# Pillar K1: Fast (<0.15ms) Neural-Anchored Analytical Multi-Step Duty-Cycle MPC
# ==========================================================================
class V16K1Mixin:
    """Batched analytical ARX+Ref+Slab `[1 ON + 1..3 OFF]` strobe MPC (ZERO 3-MLP `_trajectory` calls)."""

    K1_MAX_P_PA: float = 280.0
    K1_MAX_P_PVAC_PA: float = 320.0
    K1_MIN_SAVING_FRAC: float = 0.04
    K1_MIN_SAVING_W: float = 60.0
    K1_KAPPA_TRUE: float = 1.25
    K1_ANCHOR_DECAY: float = 0.82

    def reset(self):
        super().reset()
        self._k1_coast_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._k1_ch_h: int = 0
        self._k1_ch_c: int = 0
        self._k1_cst: int = 0
        self._k1_nat_off: int = 0
        self._k1_abt: int = 0
        self._k1_pvac_cst: int = 0

    def _k1_true_regret_w(
        self,
        pred: np.ndarray,
        c_lo: np.ndarray,
        c_hi: np.ndarray,
        sig_s: np.ndarray,
        sw_true: np.ndarray,
    ) -> np.ndarray:
        """True expected simulator shortfall outside `[c_lo, c_hi]` in Watt-equivalents."""
        scale = (math.sqrt(3.0) / math.pi) * sig_s
        reg = _eb15._expected_regret_k(pred, c_lo, c_hi, scale)
        over5 = np.maximum(np.maximum(c_lo - pred, pred - c_hi) - 5.0, 0.0)
        if np.any(over5 > 0.0):
            reg = reg + 0.4 * (over5 * over5)
        return reg @ sw_true

    def _k1_rollout_batch(
        self,
        group: np.ndarray,
        ai: int,
        air: np.ndarray,
        free_g: np.ndarray,
        out_f: float,
        g_step0: np.ndarray,
        sp_step0: np.ndarray,
        rec_step0: np.ndarray,
        q_step0: np.ndarray,
        horizon: int,
    ) -> np.ndarray:
        """Vectorized `(C, H, Z_g)` neural-anchored analytical rollout for `[step0_cmd] + [OFF]*(H-1)`.

        At `s == 0` with `g == 0, q == 0`, equals `air + off_prediction[group, 0]` to float precision.
        Runs in `< 0.12 ms` for `C <= 14, Z_g <= 30, H <= 4` (ZERO MLP calls!).
        """
        C, Z = g_step0.shape
        H = int(horizon)
        r = self.reference_observer.theta[group]
        r_res = self.reference_observer.residual[group]
        a = self.arx_theta[group]
        a_res = self.arx_residual[group]
        rg = np.maximum(self.ref_gain[group], 1e-4)
        ag = np.maximum(self.arx_gain[group], 1e-4)
        alpha = self.slab_alpha[group]
        area_w = self._v11_grp_w[ai]
        qual = np.where(self.storage_gate[group] & np.isfinite(a).all(axis=1), 0.65, 0.0)
        inv_a1 = 1.0 / np.maximum(1.0 + a[:, 1] / 20.0, 0.25)

        ref0 = self.ref_drift[group]
        arx0 = self.arx_drift[group]
        ana0 = qual * arx0 + (1.0 - qual) * ref0
        bias_off0 = self.off_prediction[group, 0] - ana0
        bias_on0 = free_g - ana0
        bias_off = np.clip(bias_off0, -0.45, 0.45)
        bias_on = np.clip(bias_on0, -0.45, 0.45)

        t = np.broadcast_to(air, (C, Z)).copy()
        fast = np.broadcast_to(self.slab_fast[group], (C, Z)).copy()
        slow = np.broadcast_to(self.slab_slow[group], (C, Z)).copy()
        d0 = air - self.arx_observed[group] if self.arx_observed is not None else np.zeros(Z, dtype=np.float64)
        delta = np.broadcast_to(d0, (C, Z)).copy()

        last = self.history[-1] if self.history else None
        if last is not None:
            prev_g = np.broadcast_to(last["conductance"][group], (C, Z)).copy()
            prev_sa = np.broadcast_to(last["supply"][group], (C, Z)).copy()
            prev_q = np.broadcast_to(last["reheat"][group], (C, Z)).copy()
        else:
            prev_g = np.zeros((C, Z), dtype=np.float64)
            prev_sa = np.full((C, Z), out_f, dtype=np.float64)
            prev_q = np.zeros((C, Z), dtype=np.float64)

        out_path = np.empty((C, H, Z), dtype=np.float64)
        decay = 1.0
        for s in range(H):
            if s == 0:
                ref_s = ref0[None, :]
                arx_s = arx0[None, :]
                g = g_step0
                q = q_step0
                g_sum = g.sum(axis=1)
                is_on = g_sum > 1e-9
                sa = np.full((C, Z), out_f, dtype=np.float64)
                if np.any(is_on):
                    t_ret = (g[is_on] * t[is_on]).sum(axis=1) / np.maximum(g_sum[is_on], 1e-9)
                    mixed = rec_step0[is_on] * t_ret + (1.0 - rec_step0[is_on]) * out_f
                    sa[is_on] = np.minimum(sp_step0[is_on], mixed)[:, None]
            else:
                group_t = (t @ area_w)[:, None]
                ambient = np.clip((out_f - t) / 20.0, -5.0, 5.0)
                slab = slow + alpha[None, :] * (fast - slow)
                ref_s = (
                    r[None, :, 0]
                    + r[None, :, 1] * ambient
                    + r[None, :, 2] * np.clip((slab - t) / 5.0, -5.0, 5.0)
                    + r[None, :, 3] * np.clip((group_t - t) / 5.0, -5.0, 5.0)
                    + r[None, :, 4]
                    + r_res[None, :]
                )
                prev_pw = (prev_g * (prev_sa - t) + prev_q) * 0.001
                arx_s = (
                    a[None, :, 0]
                    + a[None, :, 1] * ambient
                    + a[None, :, 2] * np.clip(delta, -8.0, 8.0)
                    + a[None, :, 3] * np.clip(prev_pw, -100.0, 100.0)
                    + a[None, :, 4]
                    + a_res[None, :]
                ) * inv_a1[None, :]
                g = np.zeros((C, Z), dtype=np.float64)
                q = np.zeros((C, Z), dtype=np.float64)
                sa = np.full((C, Z), out_f, dtype=np.float64)
                is_on = np.zeros(C, dtype=bool)

            g_k = g * 0.001
            q_k = q * 0.001
            pw = g_k * (sa - t) + q_k
            rd = (ref_s + rg[None, :] * pw) / (1.0 + rg[None, :] * g_k)
            ad = (arx_s + ag[None, :] * pw) / (1.0 + ag[None, :] * g_k)
            bias = np.where(is_on[:, None], bias_on0[None, :], bias_off0[None, :]) if s == 0 else np.where(is_on[:, None], bias_on[None, :], bias_off[None, :])
            dt_step = np.clip(qual[None, :] * ad + (1.0 - qual[None, :]) * rd + decay * bias, -5.0, 5.0)
            t_next = t + dt_step

            out_path[:, s, :] = t_next
            fast = fast + (t - fast) / 12.0
            slow = slow + (t - slow) / 60.0
            delta = t_next - t
            prev_g, prev_sa, prev_q = g, sa, q
            t = t_next
            decay *= self.K1_ANCHOR_DECAY
        return out_path

    def _k1_maint_baseline_avgs(
        self,
        group: np.ndarray,
        ai: int,
        air: np.ndarray,
        free_g: np.ndarray,
        out_f: float,
        wat_f: float,
        cap: np.ndarray,
        normal: dict[str, Any],
        act: np.ndarray,
        c_lo: np.ndarray,
        c_hi: np.ndarray,
        sig0: np.ndarray,
        sw_true: np.ndarray,
        horizon: int,
        is_heat: bool,
    ) -> tuple[dict[int, float], np.ndarray]:
        """Re-solved continuous maintenance rollout over `H` steps on the exact same analytical dynamics."""
        Z = group.size
        H = int(horizon)
        r = self.reference_observer.theta[group]
        r_res = self.reference_observer.residual[group]
        a = self.arx_theta[group]
        a_res = self.arx_residual[group]
        rg = np.maximum(self.ref_gain[group], 1e-4)
        ag = np.maximum(self.arx_gain[group], 1e-4)
        alpha = self.slab_alpha[group]
        area_w = self._v11_grp_w[ai]
        qual = np.where(self.storage_gate[group] & np.isfinite(a).all(axis=1), 0.65, 0.0)
        inv_a1 = 1.0 / np.maximum(1.0 + a[:, 1] / 20.0, 0.25)
        gain = np.maximum(self.theta[group, 5], 1e-4)
        ac = float(self.AIR_CAPACITY)
        max_dk = float(self.MAX_DISCHARGE_K)
        wvc_s20 = float(self.WATER_VALVE_CAPACITY) * math.sqrt(20.0)

        ref0 = self.ref_drift[group]
        arx0 = self.arx_drift[group]
        ana0 = qual * arx0 + (1.0 - qual) * ref0
        bias_on = np.clip(free_g - ana0, -0.35, 0.35)

        t = air.copy()
        fast = self.slab_fast[group].copy()
        slow = self.slab_slow[group].copy()
        delta = air - self.arx_observed[group] if self.arx_observed is not None else np.zeros(Z, dtype=np.float64)
        last = self.history[-1] if self.history else None
        if last is not None:
            prev_g = last["conductance"][group].copy()
            prev_sa = last["supply"][group].copy()
            prev_q = last["reheat"][group].copy()
        else:
            prev_g = np.zeros(Z, dtype=np.float64)
            prev_sa = np.full(Z, out_f, dtype=np.float64)
            prev_q = np.zeros(Z, dtype=np.float64)

        p_m = max(200.0, 0.85 * float(normal["pressure"]))
        rec_m = float(normal["recirc"])
        sp_m = float(normal["setpoint"])
        avail_m = cap * math.sqrt(p_m / float(self.DESIGN_PRESSURE))

        tot = 0.0
        avgs: dict[int, float] = {}
        t_mean_path = np.empty(H, dtype=np.float64)
        t_path_all = np.empty((H, Z), dtype=np.float64)
        decay = 1.0
        for s in range(H):
            if s == 0:
                ref_s, arx_s = ref0, arx0
                cmd = self._delivered(normal, t, out_f)
                g, sa, q = cmd["conductance"], cmd["supply"], cmd["reheat"]
            else:
                group_t = float(np.dot(t, area_w))
                ambient = np.clip((out_f - t) / 20.0, -5.0, 5.0)
                slab = slow + alpha * (fast - slow)
                ref_s = (
                    r[:, 0]
                    + r[:, 1] * ambient
                    + r[:, 2] * np.clip((slab - t) / 5.0, -5.0, 5.0)
                    + r[:, 3] * np.clip((group_t - t) / 5.0, -5.0, 5.0)
                    + r[:, 4]
                    + r_res
                )
                prev_pw = (prev_g * (prev_sa - t) + prev_q) * 0.001
                arx_s = (
                    a[:, 0]
                    + a[:, 1] * ambient
                    + a[:, 2] * np.clip(delta, -8.0, 8.0)
                    + a[:, 3] * np.clip(prev_pw, -100.0, 100.0)
                    + a[:, 4]
                    + a_res
                ) * inv_a1
                d_est = np.clip(qual * arx_s + (1.0 - qual) * ref_s + decay * bias_on, -5.0, 5.0)
                td = t + d_est
                t_in = float(np.dot(t, area_w))
                sa_est = min(sp_m, rec_m * t_in + (1.0 - rec_m) * out_f)
                if is_heat:
                    need_h = np.where(act, np.maximum((c_lo + 0.04 - td) * (1000.0 / gain), 0.0), 0.0)
                    req_f = need_h / (ac * np.maximum(max_dk - (c_lo + 0.04), 0.5))
                    damp = np.clip(req_f / np.maximum(avail_m, 1e-6), self.MIN_DAMPER, 1.0)
                    flow = avail_m * damp
                    f_sum = float(np.sum(flow))
                    if f_sum > float(self.MAX_AHU_FLOW_M3S):
                        flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                    g = flow * ac
                    t_ret = float(np.dot(g, t) / max(float(np.sum(g)), 1e-9))
                    sa_v = min(sp_m, rec_m * t_ret + (1.0 - rec_m) * out_f)
                    sa = np.full(Z, sa_v, dtype=np.float64)
                    q_lim = np.minimum(g * max(max_dk - sa_v, 0.0), wvc_s20 * max(wat_f - sa_v, 0.0))
                    q = np.where(act, np.clip(need_h + g * ((c_lo + 0.04) - sa_v), 0.0, q_lim), 0.0)
                else:
                    need_c = np.where(act, np.maximum((td - (c_hi - 0.04)) * (1000.0 / gain), 0.0), 0.0)
                    req_f = need_c / (ac * np.maximum((c_hi - 0.04) - sa_est, 0.5))
                    damp = np.clip(req_f / np.maximum(avail_m, 1e-6), self.MIN_DAMPER, 1.0)
                    flow = avail_m * damp
                    f_sum = float(np.sum(flow))
                    if f_sum > float(self.MAX_AHU_FLOW_M3S):
                        flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                    g = flow * ac
                    t_ret = float(np.dot(g, t) / max(float(np.sum(g)), 1e-9))
                    sa_v = min(sp_m, rec_m * t_ret + (1.0 - rec_m) * out_f)
                    sa = np.full(Z, sa_v, dtype=np.float64)
                    q = np.zeros(Z, dtype=np.float64)
                cmd = dict(
                    run=1, setpoint=sp_m, recirc=rec_m, pressure=p_m,
                    damper=damp, conductance=g, supply=sa, reheat=q,
                )

            en_s = float(self._energy_w(cmd, t, out_f, wat_f))
            g_k = g * 0.001
            q_k = q * 0.001
            pw = g_k * (sa - t) + q_k
            rd = (ref_s + rg * pw) / (1.0 + rg * g_k)
            ad = (arx_s + ag * pw) / (1.0 + ag * g_k)
            t_next = t + np.clip(qual * ad + (1.0 - qual) * rd + decay * bias_on, -5.0, 5.0)

            sig_s = sig0 * math.sqrt(1.0 + 0.45 * s)
            reg_s = float(self._k1_true_regret_w(t_next, c_lo, c_hi, sig_s, sw_true))
            tot += en_s + reg_s
            t_mean_path[s] = float(np.mean(t_next[act]))
            t_path_all[s] = t_next
            if s >= 1:
                avgs[s + 1] = tot / float(s + 1)

            fast = fast + (t - fast) / 12.0
            slow = slow + (t - slow) / 60.0
            delta = t_next - t
            prev_g, prev_sa, prev_q = g, sa, q
            t = t_next
            decay *= self.K1_ANCHOR_DECAY
        return avgs, t_mean_path, t_path_all

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        out_f = float(outside)
        hr = float(self._cur_hour)
        if (
            (not self.plan_mode)
            or self._standby_all_off
            or self.is_arrival_step
            or self.step_count < 18
            or bool(self._v9_ahu_off[ai])
            or (not (float(self.start_hour) + 0.30 <= hr < float(self.end_hour) - 0.30))
            or getattr(self, "off_prediction", None) is None
            or getattr(self, "ref_drift", None) is None
            or getattr(self, "arx_drift", None) is None
            or self.slab_fast is None
            or (hr < 12.0 and bool(getattr(self, "_b0_last_had_tou", False)))
            or (not math.isfinite(out_f))
        ):
            self._k1_coast_rem[ai] = 0
            return normal

        air = temperature[group]
        lo_g = low[group]
        hi_g = high[group]
        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act = (~self._v9_latched_mask[group]) & (lo_g >= cb0 - 0.50)
        if not np.any(act):
            self._k1_coast_rem[ai] = 0
            return normal

        c_lo = np.where(act, cb0, lo_g)
        c_hi = np.where(act, cb1, hi_g)
        sig0 = np.clip(0.014 + 0.45 * self.prefit_err[group] + 0.90 * self.off_std[group], 0.015, 0.16)

        cur_occ = float(self.step_meta["occ_total"])
        max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
        if self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
            fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
            wz = np.where(
                act,
                np.maximum(fl, self._v9_exp_n_now[group] / max(1.0, cur_occ)),
                0.0,
            )
        else:
            wz = np.where(act, 1.0 / max(1, self.n_zones), 0.0)
        sw_true = float(self.K1_KAPPA_TRUE) * (0.12 / max(self._electric_weight(), 1e-12)) * wz

        wat_f = float(water)
        d_free = self.off_prediction[group, 0]
        tp_off = air + d_free
        has_pvac = bool(np.any(~act))

        # Step A: Closed-loop verification of scheduled coast (`OFF`) step
        if self._k1_coast_rem[ai] > 0:
            if not normal["run"]:
                self._k1_coast_rem[ai] = max(0, int(self._k1_coast_rem[ai]) - 1)
                self._k1_nat_off += 1
                return normal
            off_reg = float(self._k1_true_regret_w(tp_off, c_lo, c_hi, sig0, sw_true))
            norm_pow = float(self._energy_w(normal, air, out_f, wat_f))
            if (
                float(normal["pressure"]) <= 275.0
                and bool(np.all(tp_off[act] >= c_lo[act] + 0.020))
                and bool(np.all(tp_off[act] <= c_hi[act] - 0.020))
                and off_reg <= 0.35 * norm_pow
            ):
                self._k1_coast_rem[ai] -= 1
                self._k1_cst += 1
                if has_pvac:
                    self._k1_pvac_cst += 1
                off_cmd = self._off(group, out_f)
                self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
                return off_cmd
            self._k1_coast_rem[ai] = 0
            self._k1_abt += 1

        # Step B: Multi-step `[1 ON + k OFF]` candidate generation (ZERO MLP calls!)
        if not normal["run"]:
            self._k1_nat_off += 1
            return normal
        p_n = float(normal["pressure"])
        pvac_frac = float(np.mean(~act))
        p_lim = self.K1_MAX_P_PVAC_PA if pvac_frac >= 0.35 else self.K1_MAX_P_PA
        if p_n > p_lim:
            return normal

        rem_close_steps = int(math.floor((float(self.end_hour) - hr) * 12.0))
        max_h = min(4, rem_close_steps - 1)
        if max_h < 2:
            return normal

        d_n = np.asarray(normal["damper"], dtype=float)
        g_n = np.asarray(normal["conductance"], dtype=float)
        rec_n = float(normal["recirc"])
        sa_n = float(normal["supply"][0])
        q_n = np.asarray(normal["reheat"], dtype=float)
        g_sum = float(np.sum(g_n))
        if g_sum <= 1e-9:
            return normal
        t_ret = float(np.dot(g_n, air) / g_sum)
        mixed_n = rec_n * t_ret + (1.0 - rec_n) * out_f

        is_heat = bool(np.any(q_n > 20.0)) and (out_f < t_ret - 2.0)
        is_cool = (not np.any(q_n > 10.0)) and (mixed_n - sa_n > 0.20) and (out_f >= cb1 - 3.5)
        if not (is_heat or is_cool):
            return normal

        # Fast 1-candidate 4-step all-OFF rollout to build horizon-complete calling masks
        z_sz = group.size
        zero_1 = np.zeros((1, z_sz), dtype=np.float64)
        off_path = self._k1_rollout_batch(
            group, ai, air, free[group], out_f,
            zero_1, np.array([305.0]), np.array([rec_n]), zero_1, max_h,
        )[0]  # shape (max_h, Z)
        if not np.all(np.isfinite(off_path)):
            return normal

        cap = np.maximum(max_flow[group], 0.01)
        ac = float(self.AIR_CAPACITY)
        gain = np.maximum(self.theta[group, 5], 1e-4)
        dp_des = float(self.DESIGN_PRESSURE)
        max_fl_ahu = float(self.MAX_AHU_FLOW_M3S)
        # Cap heating strobe valve head at 6.5 bar so cubic pump power (`dp * flow`) never spikes!
        wvc_pulse = float(self.WATER_VALVE_CAPACITY) * math.sqrt(6.5)
        max_dk = float(self.MAX_DISCHARGE_K)

        cands: list[dict[str, Any]] = []
        seen_keys: set[tuple[float, int, float]] = set()
        k_targets = tuple(range(1, max_h))  # 1, 2, 3

        if is_heat:
            q_n_sum = float(np.sum(q_n))
            for kt in k_targets:
                call_h = act & ((off_path[kt] < c_lo + 0.08) | (tp_off < c_lo + 0.22) | (q_n > 20.0)) & (air < c_hi - 0.22)
                if not np.any(call_h):
                    continue
                hot_core = (
                    act
                    & (~call_h)
                    & ((off_path[kt] > c_hi - 0.08) | (tp_off > c_hi - 0.14))
                    & (q_n <= 1.0)
                )
                if np.any(hot_core) and sa_n >= float(np.min(air[hot_core])) - 1.5:
                    hot_core = np.zeros(z_sz, dtype=bool)
                drift_h = np.maximum(air - off_path[kt], 0.03)
                for m_h in (0.04, 0.14):
                    tgt_h = np.minimum(c_hi - 0.22, np.maximum(air + 0.02, c_lo + 0.10 + drift_h + m_h))
                    need_h = np.where(call_h, np.maximum((tgt_h - tp_off) * (1000.0 / gain), 0.0), 0.0)
                    req_fh = need_h / (ac * np.maximum(max_dk - tgt_h, 1.0))
                    for p_c in (200.0, 250.0):
                        key = (p_c, kt, m_h)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        avail_c = cap * math.sqrt(p_c / dp_des)
                        d_c = np.where(
                            call_h,
                            np.clip(np.maximum(d_n, req_fh / avail_c), self.MIN_DAMPER, 0.85),
                            self.MIN_DAMPER,
                        )
                        if np.any(hot_core):
                            tgt_core = c_hi - 0.24
                            need_core = np.maximum((tp_off - tgt_core) * (1000.0 / gain), 0.0)
                            req_fc = need_core / (ac * np.maximum(tgt_core - sa_n, 1.0))
                            d_c = np.where(hot_core, np.clip(req_fc / avail_c, self.MIN_DAMPER, 0.65), d_c)
                        flow_c = avail_c * d_c
                        f_sum = float(np.sum(flow_c))
                        if f_sum > max_fl_ahu:
                            flow_c = flow_c * (max_fl_ahu / f_sum)
                        g_c = flow_c * ac
                        t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
                        sa_c = min(305.0, rec_n * t_ret_c + (1.0 - rec_n) * out_f)
                        q_lim = np.minimum(
                            g_c * max(max_dk - sa_c, 0.0),
                            wvc_pulse * max(wat_f - sa_c, 0.0),
                        )
                        q_c = np.where(call_h, np.clip(need_h + g_c * (tgt_h - sa_c), 0.0, q_lim), 0.0)
                        if float(np.sum(q_c)) > q_n_sum + 150.0 or bool(np.any(hot_core)):
                            cands.append(
                                dict(
                                    run=1, setpoint=305.0, recirc=rec_n, pressure=p_c,
                                    damper=d_c, conductance=g_c,
                                    supply=np.full(z_sz, sa_c, dtype=np.float64), reheat=q_c,
                                )
                            )
        else:
            q_cool_n = float(np.sum(g_n * np.maximum(air - sa_n, 0.0)))
            sa_est = min(285.0, mixed_n)
            for kt in k_targets:
                call_c = act & ((off_path[kt] > c_hi - 0.08) | (tp_off > c_hi - 0.20)) & (air > c_lo + 0.26)
                if not np.any(call_c):
                    continue
                drift_c = np.maximum(off_path[kt] - air, 0.03)
                for m_c in (0.04, 0.14):
                    tgt_c = np.maximum(c_lo + 0.25, np.minimum(air - 0.02, c_hi - 0.10 - drift_c - m_c))
                    need_c = np.where(call_c, np.maximum((tp_off - tgt_c) * (1000.0 / gain), 0.0), 0.0)
                    req_fc = need_c / (ac * np.maximum(tgt_c - sa_est, 1.0))
                    for p_c in (200.0, 245.0):
                        key = (p_c, kt, m_c)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        avail_c = cap * math.sqrt(p_c / dp_des)
                        d_c = np.where(
                            call_c,
                            np.clip(np.maximum(d_n, req_fc / avail_c), self.MIN_DAMPER, 0.95),
                            self.MIN_DAMPER,
                        )
                        flow_c = avail_c * d_c
                        f_sum = float(np.sum(flow_c))
                        if f_sum > max_fl_ahu:
                            flow_c = flow_c * (max_fl_ahu / f_sum)
                        g_c = flow_c * ac
                        t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
                        mixed_c = rec_n * t_ret_c + (1.0 - rec_n) * out_f
                        sa_c = min(285.0, mixed_c)
                        if float(np.sum(g_c * np.maximum(air - sa_c, 0.0))) > q_cool_n + 150.0:
                            cands.append(
                                dict(
                                    run=1, setpoint=285.0, recirc=rec_n, pressure=p_c,
                                    damper=d_c, conductance=g_c,
                                    supply=np.full(z_sz, sa_c, dtype=np.float64),
                                    reheat=np.zeros(z_sz, dtype=np.float64),
                                )
                            )

        if not cands:
            return normal

        # Evaluate re-solved continuous maintenance baseline over `2..max_h`
        base_avg, base_tmean, base_path_all = self._k1_maint_baseline_avgs(
            group, ai, air, free[group], out_f, wat_f, cap, normal, act, c_lo, c_hi, sig0, sw_true, max_h, is_heat
        )

        # Single batched analytical rollout of ALL charge candidates simultaneously (`shape (C, max_h, Z)`)
        C = len(cands)
        g_mat = np.stack([c["conductance"] for c in cands], axis=0)
        q_mat = np.stack([c["reheat"] for c in cands], axis=0)
        sp_vec = np.array([c["setpoint"] for c in cands], dtype=np.float64)
        rec_vec = np.array([c["recirc"] for c in cands], dtype=np.float64)
        paths = self._k1_rollout_batch(
            group, ai, air, free[group], out_f, g_mat, sp_vec, rec_vec, q_mat, max_h
        )
        if not np.all(np.isfinite(paths)):
            return normal

        ua_sum = float(np.sum(self.zone_ua[group][act]))
        gr_now = self._gas_to_elec_ratio(hr)
        env_w_per_k = ua_sum * (gr_now if is_heat else (1.0 / 3.5))
        rem_h_day = max(0.0, float(self.end_hour) - hr)
        # First-Law terminal enthalpy continuation weight (closes finite-horizon energy balance!)
        eta_term = 0.55 * min(1.0, max(0.0, (rem_h_day - 0.50) / 1.50))
        if is_heat:
            term_mask = act & (air < c_hi - 0.70)
            term_w = np.where(term_mask, eta_term * gr_now * (1000.0 / gain), 0.0)
        else:
            term_mask = act & (air > c_lo + 0.70)
            term_w = np.where(term_mask, eta_term * (1.0 / 3.5) * (1000.0 / gain), 0.0)

        best_choice = None
        best_noff = 0
        best_saving = 0.0

        for ci, chg in enumerate(cands):
            path = paths[ci]  # (max_h, Z)
            # Step-0 interior headroom guard
            if is_heat and (not bool(np.all(path[0, act] <= c_hi[act] - 0.16))):
                continue
            if (not is_heat) and (not bool(np.all(path[0, act] >= c_lo[act] + 0.16))):
                continue

            en0 = float(self._energy_w(self._delivered(chg, air, out_f), air, out_f, wat_f))
            cum_cost = en0
            cum_env = 0.0
            ok_prefix = True
            for s in range(max_h):
                sig_s = sig0 * math.sqrt(1.0 + 0.45 * s)
                buf_s = 0.025 + 0.35 * sig_s
                if not (
                    bool(np.all(path[s, act] >= c_lo[act] + buf_s[act]))
                    and bool(np.all(path[s, act] <= c_hi[act] - buf_s[act]))
                ):
                    ok_prefix = False
                    break
                cum_cost += float(self._k1_true_regret_w(path[s], c_lo, c_hi, sig_s, sw_true))
                dt_env = (float(np.mean(path[s, act])) - base_tmean[s]) if is_heat else (base_tmean[s] - float(np.mean(path[s, act])))
                cum_env += max(0.0, dt_env) * env_w_per_k
                if s >= 1:
                    h = s + 1
                    dt_end = (path[s] - base_path_all[s]) if is_heat else (base_path_all[s] - path[s])
                    term_cred = float(np.clip(dt_end, -0.50, 0.50) @ term_w)
                    c_avg = (cum_cost + cum_env - term_cred) / float(h)
                    b_avg = base_avg[h]
                    sav = b_avg - c_avg
                    if c_avg <= (1.0 - self.K1_MIN_SAVING_FRAC) * b_avg and sav >= self.K1_MIN_SAVING_W and sav > best_saving:
                        best_saving = sav
                        best_choice = chg
                        best_noff = h - 1
            if not ok_prefix and best_choice is None:
                continue

        if best_choice is not None:
            self._k1_coast_rem[ai] = best_noff
            if is_heat:
                self._k1_ch_h += 1
            else:
                self._k1_ch_c += 1
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, best_choice)
            return best_choice
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            k1_ch_h=int(self._k1_ch_h),
            k1_ch_c=int(self._k1_ch_c),
            k1_cst=int(self._k1_cst),
            k1_abt=int(self._k1_abt),
            k1_pvac=int(self._k1_pvac_cst),
        )
        return d


class V16K1AnalyticalDutyCycleNoMemPolicy(V16K1Mixin, V16K0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar K1 standalone on top of K0."""

    name = "K1_nm"


# ==========================================================================
# Pillar K2: Surgical Anti-Bounce Deep Prestart + Saturated-Only Morning Prio
# ==========================================================================
class V16K2Mixin:
    """Fixes 280.08 K 97-bounce prestart latch (100% V15 recovery steps!) + saturated morning occ prio."""

    K2_DEEP_TRIG_DEF_K: float = 13.0
    K2_MORN_BLEND: float = 0.62

    def reset(self):
        super().reset()
        self._k2_deep_z = np.zeros(self.n_zones, dtype=bool)
        self._k2_dlat: int = 0
        self._k2_mprio: int = 0

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if self.plan_mode or rem_h > 8.5 or rem_h <= 4.0:
            self._k2_deep_z[:] = False

        # Intercept ONLY `4.0 < rem_h <= V9_STARVED_DEEP_PRE_H`, keeping V15's exact recovery estimator & cap_floor!
        if (not soon) and self.V9_STARVED_DEEP_PRE_H > 4.0 and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            ready = self._ahu_hp_day_n >= 48
            if bool(np.any(ready)):
                bldg_max = float(np.max(np.where(ready, self._ahu_hp_day_ema, 0.0)))
                any_ok = (
                    bldg_max >= self.V14_HP_DAY_BLDG_MIN
                    or bool(np.any(ready & (self._ahu_hp_day_ema >= self.V14_HP_DAY_AHU_MIN)))
                )
                if not any_ok:
                    self._k2_deep_z[:] = False
                    return low, high

            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = float(self.comfort_band[0]) + 0.08
            deep_urg = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                ld_starved = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.30
                hp_starved = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.35
                if not (ld_starved or hp_starved):
                    continue
                trig = (
                    (cold_delta[grp] >= self.V9_STARVED_DEEP_COLD_DELTA_K)
                    & (deficit[grp] >= self.K2_DEEP_TRIG_DEF_K)
                    & (1.15 * req_raw[grp] >= rem_steps)
                )
                if np.any(trig):
                    self._k2_deep_z[grp] |= trig
                u_g = (
                    self._k2_deep_z[grp]
                    & (cold_delta[grp] >= 32.0)
                    & (deficit[grp] >= 1.5)
                    & (1.22 * req_raw[grp] >= rem_steps)
                )
                if np.any(u_g):
                    deep_urg[grp] = u_g

            if np.any(deep_urg):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                self._v9_deep_pre_steps += 1
                self._k2_dlat += 1
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 0.68)
                max_lift = deficit / np.maximum(req_raw, 0.5)
                cap_floor = target_lo - 0.85 * max_lift * (rem_steps - 1.0)
                step_tgt = np.minimum(target_lo, np.maximum(t + 1.05 * alpha_h * deficit, cap_floor))
                low = np.where(deep_urg, np.maximum(low, step_tgt), low)
            return low, high

        return super()._apply_safe_prestart(obs, t, low, high)

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        enable_prio = False
        if self.plan_mode and (not self._standby_all_off):
            hr = float(self._cur_hour)
            if float(self.start_hour) + 0.08 <= hr < 10.5:
                cur_occ = float(self.step_meta["occ_total"])
                max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
                if 1.0 <= cur_occ < 0.78 * max_occ:
                    t_g = temperature[group]
                    lo0 = float(self.comfort_band[0])
                    if int(np.sum(t_g < lo0 - 0.35)) >= 2:
                        ai = int(self.zone_ahu[group[0]])
                        sat_sig = (
                            (float(np.min(t_g)) < lo0 - 0.85)
                            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.08)
                            or (self._v21_dp_n[ai] >= 12 and self._v21_dp_ema[ai] >= 7.5)
                        )
                        if sat_sig and float(np.sum(self._v9_exp_n_now[group])) > 0.15:
                            enable_prio = True

        if not enable_prio:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        old_en = self.V9_ENABLE_MORN_OCC_PRIO
        old_bl = self.V9_MORN_OCC_BLEND
        self.V9_ENABLE_MORN_OCC_PRIO = True
        self.V9_MORN_OCC_BLEND = float(self.K2_MORN_BLEND)
        self._k2_mprio += 1
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.V9_ENABLE_MORN_OCC_PRIO = old_en
            self.V9_MORN_OCC_BLEND = old_bl

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(k2_dlat=int(self._k2_dlat), k2_mprio=int(self._k2_mprio))
        return d


class V16K2SurgicalWinterPrestartPrioNoMemPolicy(V16K2Mixin, V16K0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar K2 standalone on top of K0."""

    name = "K2_nm"


# ==========================================================================
# Pillar K3: Unified All-Climate Cooling TOU & Adaptive Boiler Water MPC
# ==========================================================================
class V16K3Mixin:
    """Unlocks 04:45-09:30 tropical TOU, continental summer TOU, desert 320Pa trim, mild boiler drain."""

    V15_DES_UP_MAX_P_PA: float = 320.0
    V15_TROP_MORN_START_H: float = 6.0
    V15_TROP_MORN_MAX_P_PA: float = 220.0
    K3_CONT_TOU_FLOOR_K: float = 294.75
    K3_CONT_TOU_MAX_P_PA: float = 225.0
    K3_CONT_TOU_ETA: float = 1.06

    def reset(self):
        super().reset()
        self._k3_trop_early: int = 0
        self._k3_cont_tou: int = 0
        self._k3_wdrn: int = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        # Keep `_v15_step_trop24_ok` active during pre-opening 04:45-06:00 & morning 06:00-12:00
        hr = float(self.step_meta["hour"])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else float("nan")
        if (
            (not self._v15_step_trop24_ok)
            and (4.70 <= hr < 12.0)
            and math.isfinite(out_now)
            and out_now >= self.V15_TROP_MORN_TMIN24_MIN_K
            and (mode or ((not self.weekend) and float(self.step_meta.get("rem_to_start_h", 99.0)) <= 1.35))
        ):
            wh = np.asarray(self.weather_history, dtype=float)[-288:]
            fin = wh[np.isfinite(wh)]
            if fin.size >= 24 and float(np.min(fin)) >= self.V15_TROP_MORN_TMIN24_MIN_K:
                self._v15_step_trop24_ok = True
        return low, high, mode

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        out = float(outside) if np.isfinite(outside) else float("nan")
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])

        # Retention-calibrated tropical eta over 06:00-12:00 (04:45-06:00 handled below if super returns None)
        if self._v15_step_trop24_ok and self.plan_mode and (6.0 <= hr < 12.0) and (not self._is_warm_night_desert(out)):
            old_eta = self.V15_TROP_MORN_ETA
            self.V15_TROP_MORN_ETA = 0.96 + 0.22 * min(1.0, max(0.0, (hr - 4.75) / 5.0))
            try:
                sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
            finally:
                self.V15_TROP_MORN_ETA = old_eta
            if sv is not None and hr < 9.5:
                self._k3_trop_early += 1
            return sv

        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None or has_heat or (not math.isfinite(out)):
            return sv

        # 1. Pre-opening off-peak 16c/kWh tropical TOU (04:45-06:00 weekdays)
        if (
            (not self.plan_mode)
            and (not self.weekend)
            and self._v15_step_trop24_ok
            and (4.75 <= hr < 6.0)
            and float(self.step_meta.get("rem_to_start_h", 99.0)) <= 1.30
            and out >= hi0 - 1.0
            and self._is_flat_tropical(out)
            and (not np.any(t + d < lo0 + 0.55))
        ):
            t_peak = self._peak_outside_est(out)
            t_fl = self.V15_TROP_MORN_FLOOR_K
            t_fut = 0.25 * out + 0.75 * t_peak
            c_now = self._elec_weight_at(int(hr))
            c_fut = self._elec_weight_at(14)
            phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
            phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
            ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
            if ratio >= self.V15_TROP_MORN_RATIO_MIN:
                eta_pre = 0.96 + 0.22 * min(1.0, max(0.0, (hr - 4.75) / 5.0))
                v_per_w = eta_pre * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.012)
                if v_per_w > (phi_now / 3.5) * 1.02:
                    self._v16_desert_active = True
                    self._v17_active_tou_pmax = self.V15_TROP_MORN_MAX_P_PA
                    self._v17_active_tou_floor = t_fl
                    self._k3_trop_early += 1
                    self._b0_last_had_tou = True
                    return v_per_w * (1000.0 / gain)

        # 2. Continental & subtropical summer morning TOU (300.8 <= t_peak < 308.5 K, out >= hi0 - 1.10)
        if (
            self.plan_mode
            and (7.25 <= hr < 11.85)
            and (self.step_count - self.last_heating_step >= 288)
            and (sum(self._f4_reheat_q) == 0)
            and (sum(self._f4_chiller_q) >= 8)
            and out >= hi0 - 1.10
            and (not np.any(t + d < lo0 + 0.65))
        ):
            t_peak = self._peak_outside_est(out)
            if 300.8 <= t_peak < self.V16_DESERT_PEAK_MIN_K:
                t_fl = self.K3_CONT_TOU_FLOOR_K
                t_fut = 0.25 * out + 0.75 * t_peak
                c_now = self._elec_weight_at(int(hr))
                c_fut = self._elec_weight_at(14)
                phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
                phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
                ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
                if ratio >= 1.12:
                    v_per_w = self.K3_CONT_TOU_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.010)
                    if v_per_w > (phi_now / 3.5) * 1.02:
                        self._v16_desert_active = True
                        self._v17_active_tou_pmax = self.K3_CONT_TOU_MAX_P_PA
                        self._v17_active_tou_floor = t_fl
                        self._k3_cont_tou += 1
                        self._b0_last_had_tou = True
                        return v_per_w * (1000.0 / gain)

        return None

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        out = float(outside) if np.isfinite(outside) else float("nan")
        hr = float(self._cur_hour)
        hi0 = float(self.comfort_band[1])
        use_trop_pre = bool(
            (not self.plan_mode)
            and self._v15_step_trop24_ok
            and (4.75 <= hr < 6.0)
            and math.isfinite(out)
            and self._is_flat_tropical(out)
        )
        use_cont = bool(
            self.plan_mode
            and (7.25 <= hr < 11.85)
            and (not self._v15_step_trop24_ok)
            and math.isfinite(out)
            and out >= hi0 - 1.10
            and (300.8 <= self._peak_outside_est(out) < self.V16_DESERT_PEAK_MIN_K)
            and (sum(self._f4_reheat_q) == 0)
            and (sum(self._f4_chiller_q) >= 8)
        )
        if use_trop_pre or use_cont:
            old_fl = self.V17_TROP_T_FLOOR
            self.V17_TROP_T_FLOOR = self.V15_TROP_MORN_FLOOR_K if use_trop_pre else self.K3_CONT_TOU_FLOOR_K
            try:
                return super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
            finally:
                self.V17_TROP_T_FLOOR = old_fl
        return super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

    def _water_target(self):
        if self.step_count >= self.EPISODE_STEPS - 1:
            return 310.0
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        left = self.EPISODE_STEPS - self.step_count
        if (
            self.plan_mode
            and (not self._standby_all_off)
            and (not self._v15_step_ld_starved)
            and math.isfinite(out_now)
            and out_now > 264.0
            and left > 192
        ):
            old_w = self.DRAIN_WINDOW_HOURS
            old_r = self.DRAIN_ENERGY_RATIO
            old_dp = self.DRAIN_MAX_DP_BAR
            old_min = self.MIN_ACTIVE_DP_BAR
            self.DRAIN_WINDOW_HOURS = 4.2
            self.DRAIN_ENERGY_RATIO = 0.66
            self.DRAIN_MAX_DP_BAR = 16.5
            if float(getattr(self, "_v13_step_dp_max", 20.0)) < 11.0:
                self.MIN_ACTIVE_DP_BAR = 13.5
            try:
                tw = super(V16B0BankedNoMemPolicy, self)._water_target()
                if tw <= 310.5 and self.eb_active_reheat_w > 10.0:
                    self._k3_wdrn += 1
                return tw
            finally:
                self.DRAIN_WINDOW_HOURS = old_w
                self.DRAIN_ENERGY_RATIO = old_r
                self.DRAIN_MAX_DP_BAR = old_dp
                self.MIN_ACTIVE_DP_BAR = old_min
        return super()._water_target()

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            k3_te=int(self._k3_trop_early),
            k3_ct=int(self._k3_cont_tou),
            k3_wd=int(self._k3_wdrn),
        )
        return d


class V16K3UnifiedTouPlantMpcNoMemPolicy(V16K3Mixin, V16K0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar K3 standalone on top of K0."""

    name = "K3_nm"


# ==========================================================================
# Pillar K4: Full First-Law `P >= 200 Pa` Sibling/Vacant Ventilation Pricing
# ==========================================================================
class V16K4Mixin:
    """Replaces B0's `g - g_min200` depl_pen with full-conductance `g` P>=200 Pa First-Law pricing."""

    B0_USE_DEPL_PEN: bool = False
    K4_HEAT_STRIP_ETA: float = 0.66
    K4_VAC_COUPLE_W: float = 0.42
    K4_HOT_INJ_ETA: float = 0.72
    K4_VAC_COOL_PEN: float = 0.18

    def reset(self):
        super().reset()
        self._k4_hstrip: int = 0
        self._k4_hinj: int = 0
        self._k4_vpen: int = 0
        self._k4_off_win: int = 0

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) or self._standby_all_off or res["objective"].size == 0:
            return res

        hr = float(self._cur_hour)
        rem_h = float(self.end_hour) - hr
        out_f = float(outside)
        if not math.isfinite(out_f):
            return res

        t = temperature[group]
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        inside = float(np.average(t, weights=self.zone_area[group]))
        sa = res["supply"]
        g = res["conductance"]
        q = res["reheat"]
        p = res["pressure"]
        gr = self._gas_to_elec_ratio(hr)
        act_z = ~self._v9_latched_mask[group]
        prev_best = float(np.min(res["objective"]))
        prev_off_won = float(res["off_objective"]) <= prev_best
        added_any = False

        # 1. Full First-Law P >= 200 Pa heating cold-OA strip (active + doorway-coupled vacant siblings)
        if out_f < inside - 3.0 and np.any(q.sum(axis=1) > 15.0):
            eta_h = float(self.K4_HEAT_STRIP_ETA) * min(1.0, max(0.0, (rem_h - 0.35) / 1.50))
            if eta_h > 0.02:
                heat_act = act_z & ((t + free[group]) < (hi0 - 0.80)) & (t >= lo0 - 0.15)
                vac_c = (~act_z) & (t > float(np.min(sa)) + 1.0)
                w_zone = np.where(heat_act, 1.0, np.where(vac_c, float(self.K4_VAC_COUPLE_W), 0.0))
                if float(w_zone.max()) > 0.0:
                    t_use = np.minimum(t, hi0 - 0.80)[None, :]
                    q_net_strip = w_zone[None, :] * np.maximum(g * np.maximum(t_use - sa[:, None], 0.0) - q, 0.0)
                    strip_sum = q_net_strip.sum(axis=1)
                    if float(strip_sum.max()) > 5.0:
                        res["objective"] = res["objective"] + (eta_h * gr) * strip_sum
                        self._k4_hstrip += 1
                        added_any = True

        # 2. Cooling hot-OA injection & afternoon vacant-zone over-chilling restraint
        if float(np.max(q)) <= 1.0:
            eta_c = float(self.K4_HOT_INJ_ETA) * min(1.0, max(0.0, (rem_h - 0.75) / 2.0))
            if out_f > inside + 0.5 and eta_c > 0.02 and np.any(act_z):
                warm_z = act_z & ((t + free[group]) > 295.55)
                if np.any(warm_z):
                    t_ref = np.maximum(t, 295.55)[None, :]
                    hot_inj = np.where(warm_z[None, :], g * np.maximum(sa[:, None] - t_ref, 0.0), 0.0).sum(axis=1)
                    if float(hot_inj.max()) > 5.0:
                        res["objective"] = res["objective"] + (eta_c / 3.5) * hot_inj
                        self._k4_hinj += 1
                        added_any = True

            if hr >= 13.08 and out_f > hi0 - 1.0 and np.any(~act_z) and np.any(act_z) and np.any(p > 205.0):
                cap = np.maximum(max_flow[group], 0.01)
                g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                g_exc_v = np.where((~act_z)[None, :], np.maximum(g - g_min200[None, :], 0.0), 0.0)
                ch_vac_w = (g_exc_v * np.maximum(res["mixed"] - sa, 0.0)[:, None]).sum(axis=1) / 3.5
                if float(ch_vac_w.max()) > 5.0:
                    res["objective"] = res["objective"] + float(self.K4_VAC_COOL_PEN) * ch_vac_w
                    self._k4_vpen += 1
                    added_any = True

        if added_any and (not prev_off_won) and float(res["off_objective"]) <= float(np.min(res["objective"])):
            self._k4_off_win += 1
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            k4_hs=int(self._k4_hstrip),
            k4_hi=int(self._k4_hinj),
            k4_vp=int(self._k4_vpen),
            k4_ow=int(self._k4_off_win),
        )
        return d


class V16K4FirstLawVentP200NoMemPolicy(V16K4Mixin, V16K0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar K4 standalone on top of K0."""

    name = "K4_nm"


# ==========================================================================
# Full Phase 6A Synthesis: K1234_nm (K0 + K1 + K2 + K3 + K4)
# ==========================================================================
class V16K1234SynthNoMemPolicy(
    V16K1Mixin,
    V16K2Mixin,
    V16K3Mixin,
    V16K4Mixin,
    V16K0Mixin,
    V16F4CoolTouFlushNoMemPolicy,
):
    """Clean MRO-disjoint synthesis of all Phase 6A pillars on top of K0."""

    name = "K1234_nm"
