"""Phase 5B: Controlled `Micro-6` Breakthrough Shootout (`J0`, `J1`, `J2`, `J3`, `J123`, `*_nm`).

All variants inherit `V16F4CoolTouFlushNoMemPolicy` (`DISABLE_SHIPPED_WEATHER_MEM = True`):
  - `J0_nm` (`V16J0CleanEconBaseNoMemPolicy`): Purified `H1+` economizer & pre-04:45 cooling TOU gate
    (restores `10.5h/13h` low-P desert cooling prestart for `phoenix_5` and raises cool-conf pre-dawn
    `min_pk_n = 298.5 K` to avoid `fairbanks_6` cool-week flush).
  - `J1_nm` (`V16J1DualPinchStrobeNoMemPolicy`): Unblocked Dual-Pinch-Point Occupied Ventilation-Floor
    Duty-Cycling (`P = 200 Pa` active-only damper strobe in cooling & heating, simultaneous warm-core
    free-cooling unpinching in winter, `V12`-exact `sw_vec` neural-ensemble `_trajectory` verification).
  - `J2_nm` (`V16J2CapFloorLatchedPrestartNoMemPolicy`): `cap_floor`-protected latched winter prestart
    (fixes `fairbanks_1` `280.08 K` and `minneapolis_1` `288.58 K` bang-bang ceilings without starving
    coil-limited giant rooms) + strictly safe prestart `depl_pen` (only active when `<= 240 Pa` meets
    `cap_floor` within `0.04 K`) + mild-winter Tier-2/3 prestart cap.
  - `J3_nm` (`V16J3FlowCapKktPolishNoMemPolicy`): Exact `MAX_AHU_FLOW = 20.0 m3/s` Free-Lunch Pressure
    Clamp Theorem (identical zone flows/temps, strictly lower fan power) + vectorized fine local `(sp, P)`
    & starved-damper-priority continuous polish inside `_b3_candidate_objectives`.
  - `J123_nm` (`V16J123SynthNoMemPolicy`): Clean MRO-disjoint synthesis of `J0 + J1 + J2 + J3`.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies import energy_balanced_v15 as _eb15
from experiments.v16_phase4_breakthrough import V16F4CoolTouFlushNoMemPolicy


# ==========================================================================
# Foundation J0: Purified H1+ Economizer & Pre-04:45 Unoccupied Cool TOU Gate
# ==========================================================================
class V16J0Mixin:
    """Purified H1+ foundation without `B1_MAX_COOL_PRESTART_H=7.75` or cool-week flush regressions."""

    def reset(self):
        super().reset()
        self._j0_nfe: int = 0
        self._j0_nfn: int = 0
        self._j0_nfo: int = 0
        self._j0_blk: int = 0

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if (not self.plan_mode) and float(self._cur_hour) < 4.75:
            self._j0_blk += 1
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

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

        # Regime 2: Coldest pre-dawn window (`min_pk_n = 298.5` avoids cool-week flush on fairbanks_6)
        is_predawn = False
        if (not self.plan_mode) and (not self.weekend) and (not is_evening):
            nf_start_h = (
                1.50
                if (t_peak >= 304.5 or t_mean >= hi0 + 0.25 or (cool_conf and (t_mean - out) >= 6.5))
                else 2.75
            )
            min_pk_n = 298.5 if cool_conf else self.V9_NF_MIN_PEAK_K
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
                    safe_rebound = min(-self.V9_NF_DEEP_MIN_OFFSET_K + 0.35, 0.45 * float(np.min(d_off)) * rebound_steps)
                    tgt = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K, lo0 + 0.38 - safe_rebound)
                    pred_floor = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K - 0.15, tgt - 0.18)
                elif cool_conf and (t_mean - out) >= 5.5 and out >= 283.5:
                    tgt = lo0 + 0.28
                    pred_floor = lo0 + 0.14
                elif (not cool_conf) and (out < 289.5 or t_peak < 301.5):
                    tgt = lo0 + 0.55
                    pred_floor = lo0 + 0.40
                else:
                    tgt = lo0 + self.V9_NF_MARGIN_K
                    pred_floor = lo0 + self.V9_NF_PRED_MIN_K
                if t_mean > tgt + 0.10 and float(np.min(t)) > pred_floor:
                    is_predawn = True

        # Regime 3: Occupied marginal-fan-priced free-OA economizer (06:00-15:30)
        is_occ_econ = False
        if self.plan_mode and (self.start_hour <= hr < 15.5) and (rh_recent == 0):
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
                tgt = lo0 + (0.36 if hr < 12.0 else 0.50)
                pred_floor = lo0 + (0.24 if hr < 12.0 else 0.35)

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
            roi = 1.65 if hr < 12.5 else 1.95
        else:
            fan_sunk_w = 0.0
            roi = 1.92 if cool_conf else (2.25 if t_peak < 303.5 else 1.95)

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
            self._j0_nfn += 1
        elif is_evening:
            self._v9_nf_eve += 1
            self._j0_nfe += 1
        else:
            self._v9_nf_morn += 1
            self._j0_nfo += 1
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

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            j0_nfe=int(self._j0_nfe),
            j0_nfn=int(self._j0_nfn),
            j0_nfo=int(self._j0_nfo),
            j0_blk=int(self._j0_blk),
        )
        return d


class V16J0CleanEconBaseNoMemPolicy(V16J0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Purified H1+ foundation on top of F4_nm."""

    name = "J0_nm"


# ==========================================================================
# Pillar J1: Unblocked Dual-Pinch-Point Occupied Ventilation-Floor Strobe
# ==========================================================================
class V16J1Mixin:
    """Active-only damper strobe at P=200 Pa in cooling & heating (with winter warm-core unpinching)."""

    J1_MAX_P_PA: float = 225.0
    J1_MAX_MEAN_DAMP_COOL: float = 0.34
    J1_MAX_MEAN_DAMP_HEAT: float = 0.30
    J1_MIN_SAVING_FRAC: float = 0.035
    J1_COAST_MARGIN_K: float = 0.012

    def reset(self):
        super().reset()
        self._j1_coast_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._j1_ch_h: int = 0
        self._j1_ch_c: int = 0
        self._j1_cst: int = 0
        self._j1_nat_off: int = 0
        self._j1_abt: int = 0

    def _j1_sw_vec(
        self,
        group: np.ndarray,
        t: np.ndarray,
        lo_g: np.ndarray,
        hi_g: np.ndarray,
        out_f: float,
        hr: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act = (~self._v9_latched_mask[group]) & (lo_g >= cb0 - 0.50)
        c_lo = np.where(act, cb0, lo_g)
        c_hi = np.where(act, cb1, hi_g)
        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        k_log = math.sqrt(3.0) / math.pi
        scale = k_log * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
        scale_off = k_log * np.clip(base_sigma + 1.5 * self.off_std[group], 0.015, 0.25)

        k_base = (
            float(self.V15_KAPPA_HEAT)
            if ((not self._v15_step_ld_starved) and out_f < self.V15_COLD_WINTER_MAX_K)
            else float(self.phys_kappa)
        )
        rem_min = (float(self.end_hour) - hr) * 60.0
        if 0.0 < rem_min <= 55.0:
            k_base = max(1.0, min(k_base, 1.0 + 3.0 * (rem_min / 55.0)))

        has_relaxed = float(lo_g.min()) < cb0 - 0.5
        cur_occ = float(self.step_meta["occ_total"])
        max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
        aft_reweight = bool(
            has_relaxed or (self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5)
        )
        if aft_reweight:
            rem_steps = max(1.0, (float(self.end_hour) - hr) * 12.0 - 1.0)
            kappa_eff = min(k_base, max(1.0, 0.55 * rem_steps))
            if self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
                fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
                wz = np.where(
                    act,
                    np.maximum(fl, self._v9_exp_n_now[group] / max(1.0, cur_occ)),
                    0.50 / max(1, self.n_zones),
                )
            else:
                wz = np.where(act, 1.0 / max(1, self.n_zones), 0.50 / max(1, self.n_zones))
        else:
            wz = np.full(group.size, 1.0 / max(1, self.n_zones), dtype=np.float64)
            kappa_eff = k_base

        sw_vec = kappa_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz
        return act, c_lo, c_hi, scale, scale_off, sw_vec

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
            or (not (float(self.start_hour) + 0.35 <= hr < float(self.end_hour) - 0.35))
            or getattr(self, "off_prediction", None) is None
            or getattr(self, "off_x", None) is None
            or self.slab_fast is None
            or (hr < 12.0 and bool(getattr(self, "_b0_last_had_tou", False)))
            or (not math.isfinite(out_f))
        ):
            self._j1_coast_rem[ai] = 0
            return normal

        air = temperature[group]
        lo_g = low[group]
        hi_g = high[group]
        act, c_lo, c_hi, scale, scale_off, sw_vec = self._j1_sw_vec(group, air, lo_g, hi_g, out_f, hr)
        if not np.any(act):
            self._j1_coast_rem[ai] = 0
            return normal

        wat_f = float(water)
        d_free = self.off_prediction[group, 0]
        tp_off = air + d_free

        # Step A: Closed-loop verification of scheduled coast (`OFF`) step
        if self._j1_coast_rem[ai] > 0:
            if not normal["run"]:
                self._j1_coast_rem[ai] = max(0, int(self._j1_coast_rem[ai]) - 1)
                self._j1_nat_off += 1
                return normal
            off_reg = float(_eb15._expected_regret_k(tp_off, c_lo, c_hi, scale_off) @ sw_vec)
            norm_pow = float(self._energy_w(normal, air, out_f, wat_f))
            if (
                float(normal["pressure"]) <= 245.0
                and bool(np.all(tp_off[act] >= c_lo[act] + 0.010))
                and bool(np.all(tp_off[act] <= c_hi[act] - 0.010))
                and off_reg <= 0.38 * norm_pow
            ):
                self._j1_coast_rem[ai] -= 1
                self._j1_cst += 1
                off_cmd = self._off(group, out_f)
                self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
                return off_cmd
            self._j1_coast_rem[ai] = 0
            self._j1_abt += 1

        # Step B: Active-only damper / dual-pinch-point P=200 Pa charge generation
        if not normal["run"]:
            return normal
        p_n = float(normal["pressure"])
        if p_n > self.J1_MAX_P_PA:
            return normal

        d_n = np.asarray(normal["damper"], dtype=float)
        g_n = np.asarray(normal["conductance"], dtype=float)
        rec_n = float(normal["recirc"])
        sp_n = float(normal["setpoint"])
        sa_n = float(normal["supply"][0])
        q_n = np.asarray(normal["reheat"], dtype=float)
        g_sum = float(np.sum(g_n))
        if g_sum <= 1e-9:
            return normal
        t_ret = float(np.dot(g_n, air) / g_sum)
        mixed_n = rec_n * t_ret + (1.0 - rec_n) * out_f

        cap = np.maximum(max_flow[group], 0.01)
        avail_200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        ac = float(self.AIR_CAPACITY)
        gain = np.maximum(self.theta[group, 5], 1e-4)
        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])

        cands: list[tuple[dict[str, Any], str]] = []
        has_heat = bool(np.any(q_n > 25.0))
        if has_heat and out_f < t_ret - 2.0 and float(np.mean(d_n[act])) <= self.J1_MAX_MEAN_DAMP_HEAT:
            call_h = act & ((tp_off < c_lo + 0.32) | (q_n > 20.0)) & (air < c_hi - 0.25)
            hot_core = act & (~call_h) & (tp_off > c_hi - 0.14) & (q_n <= 1.0)
            if np.any(hot_core) and sa_n >= float(np.min(air[hot_core])) - 2.0:
                hot_core = np.zeros(group.size, dtype=bool)
            if np.any(call_h):
                wvc_s12 = float(self.WATER_VALVE_CAPACITY) * math.sqrt(12.0)
                q_n_sum = float(np.sum(q_n))
                for delta_h in (0.16, 0.30, 0.45):
                    tgt_h = np.minimum(c_hi - 0.25, np.maximum(air + 0.03, c_lo + delta_h))
                    need_h = np.where(call_h, np.maximum((tgt_h - tp_off) * (1000.0 / gain), 0.0), 0.0)
                    req_fh = need_h / (ac * np.maximum(float(self.MAX_DISCHARGE_K) - tgt_h, 1.0))
                    d_c = np.where(
                        call_h,
                        np.clip(np.maximum(d_n, req_fh / avail_200), self.MIN_DAMPER, 0.38),
                        self.MIN_DAMPER,
                    )
                    if np.any(hot_core):
                        tgt_core = c_hi - 0.24
                        need_core = np.maximum((tp_off - tgt_core) * (1000.0 / gain), 0.0)
                        req_fc = need_core / (ac * np.maximum(tgt_core - sa_n, 1.0))
                        d_c = np.where(hot_core, np.clip(req_fc / avail_200, self.MIN_DAMPER, 0.48), d_c)
                    flow_c = avail_200 * d_c
                    f_sum = float(np.sum(flow_c))
                    if f_sum > float(self.MAX_AHU_FLOW_M3S):
                        flow_c = flow_c * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                    g_c = flow_c * ac
                    t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
                    sa_c = min(305.0, rec_n * t_ret_c + (1.0 - rec_n) * out_f)
                    q_lim = np.minimum(
                        g_c * max(float(self.MAX_DISCHARGE_K) - sa_c, 0.0),
                        wvc_s12 * max(wat_f - sa_c, 0.0),
                    )
                    q_c = np.where(call_h, np.clip(need_h + g_c * (tgt_h - sa_c), 0.0, q_lim), 0.0)
                    if float(np.sum(q_c)) > q_n_sum + 200.0 or bool(np.any(hot_core)):
                        cands.append(
                            (
                                dict(
                                    run=1,
                                    setpoint=305.0,
                                    recirc=rec_n,
                                    pressure=200.0,
                                    damper=d_c,
                                    conductance=g_c,
                                    supply=np.full(group.size, sa_c, dtype=float),
                                    reheat=q_c,
                                ),
                                "heat",
                            )
                        )
        elif (
            (not np.any(q_n > 10.0))
            and (mixed_n - sa_n > 0.25)
            and out_f >= cb1 - 3.0
            and float(np.mean(d_n[act])) <= self.J1_MAX_MEAN_DAMP_COOL
        ):
            call_c = act & (tp_off > c_hi - 0.22) & (air > c_lo + 0.30)
            q_cool_n = float(np.sum(g_n * np.maximum(air - sa_n, 0.0)))
            if np.any(call_c):
                sa_est = min(285.0, mixed_n)
                for delta_c in (0.16, 0.30, 0.46):
                    tgt_c = np.maximum(c_lo + 0.30, np.minimum(air - 0.02, c_hi - delta_c))
                    need_c = np.where(call_c, np.maximum((tp_off - tgt_c) * (1000.0 / gain), 0.0), 0.0)
                    req_fc = need_c / (ac * np.maximum(tgt_c - sa_est, 1.0))
                    d_c = np.where(
                        call_c,
                        np.clip(np.maximum(d_n, req_fc / avail_200), self.MIN_DAMPER, 0.92),
                        self.MIN_DAMPER,
                    )
                    flow_c = avail_200 * d_c
                    f_sum = float(np.sum(flow_c))
                    if f_sum > float(self.MAX_AHU_FLOW_M3S):
                        flow_c = flow_c * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                    g_c = flow_c * ac
                    t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
                    mixed_c = rec_n * t_ret_c + (1.0 - rec_n) * out_f
                    sa_c = min(285.0, mixed_c)
                    if float(np.sum(g_c * np.maximum(air - sa_c, 0.0))) > q_cool_n + 200.0:
                        cands.append(
                            (
                                dict(
                                    run=1,
                                    setpoint=285.0,
                                    recirc=rec_n,
                                    pressure=200.0,
                                    damper=d_c,
                                    conductance=g_c,
                                    supply=np.full(group.size, sa_c, dtype=float),
                                    reheat=np.zeros(group.size, dtype=float),
                                ),
                                "cool",
                            )
                        )
            elif sp_n > 285.5 and bool(np.all(air[act] >= c_lo[act] + 0.35)):
                sa_c = min(285.0, mixed_n)
                if sa_c < sa_n - 0.35:
                    cands.append(
                        (
                            dict(
                                run=1,
                                setpoint=285.0,
                                recirc=rec_n,
                                pressure=p_n,
                                damper=d_n.copy(),
                                conductance=g_n.copy(),
                                supply=np.full(group.size, sa_c, dtype=float),
                                reheat=np.zeros(group.size, dtype=float),
                            ),
                            "cool",
                        )
                    )

        if not cands:
            return normal

        rem_close_steps = int(math.floor((float(self.end_hour) - hr) * 12.0))
        max_h = min(4, rem_close_steps - 1)
        if max_h < 2:
            return normal

        base_cmds = [normal] * max_h
        base_path = self._trajectory(group, temperature, out_f, True, base_cmds)
        if not np.all(np.isfinite(base_path)):
            return normal

        def _horizon_avgs(path: np.ndarray, cmds: list[dict[str, Any]]) -> dict[int, float]:
            tot = 0.0
            avgs: dict[int, float] = {}
            prev_air = air
            for s in range(path.shape[0]):
                cmd_s = cmds[s]
                en_s = float(self._energy_w(self._delivered(cmd_s, prev_air, out_f), prev_air, out_f, wat_f)) if cmd_s["run"] else 0.0
                sc_s = scale * math.sqrt(1.0 + 0.55 * s)
                reg_s = float(_eb15._expected_regret_k(path[s], c_lo, c_hi, sc_s) @ sw_vec)
                tot += en_s + reg_s
                if s >= 1:
                    avgs[s + 1] = tot / float(s + 1)
                prev_air = path[s]
            return avgs

        base_avg = _horizon_avgs(base_path, base_cmds)
        off_cmd = self._off(group, out_f)
        best_choice = None
        best_noff = 0
        best_kind = ""
        best_saving = 0.0

        for chg, kind in cands:
            cmds = [chg] + [off_cmd] * (max_h - 1)
            path = self._trajectory(group, temperature, out_f, True, cmds)
            if not np.all(np.isfinite(path)):
                continue
            if kind == "heat" and (not bool(np.all(path[0, act] <= c_hi[act] - 0.12))):
                continue
            if kind == "cool" and (not bool(np.all(path[0, act] >= c_lo[act] + 0.18))):
                continue
            avgs = _horizon_avgs(path, cmds)
            for h in range(2, max_h + 1):
                sub = path[:h]
                if not (
                    bool(np.all(sub[:, act] >= c_lo[None, act] + self.J1_COAST_MARGIN_K))
                    and bool(np.all(sub[:, act] <= c_hi[None, act] - self.J1_COAST_MARGIN_K))
                ):
                    continue
                c_avg = avgs[h]
                b_avg = base_avg[h]
                if c_avg <= (1.0 - self.J1_MIN_SAVING_FRAC) * b_avg:
                    sav = b_avg - c_avg
                    if sav > best_saving:
                        best_saving = sav
                        best_choice = chg
                        best_noff = h - 1
                        best_kind = kind

        if best_choice is not None:
            self._j1_coast_rem[ai] = best_noff
            if best_kind == "heat":
                self._j1_ch_h += 1
            else:
                self._j1_ch_c += 1
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, best_choice)
            return best_choice
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            j1_ch_h=int(self._j1_ch_h),
            j1_ch_c=int(self._j1_ch_c),
            j1_cst=int(self._j1_cst),
            j1_noff=int(self._j1_nat_off),
            j1_abt=int(self._j1_abt),
        )
        return d


class V16J1DualPinchStrobeNoMemPolicy(V16J1Mixin, V16J0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar J1 standalone on top of J0."""

    name = "J1_nm"


# ==========================================================================
# Pillar J2: `cap_floor`-Protected Latched Winter Prestart + Safe `depl_pen`
# ==========================================================================
class V16J2Mixin:
    """Restores `cap_floor` on latched prestart & restricts prestart `depl_pen` to non-starved `<=240 Pa`."""

    J2_DEEP_MAX_H: float = 8.5
    J2_PRE_DEPL_ETA: float = 0.85
    J2_MILD_CAP_MAX_OUT_K: float = 292.5
    V15_T3_INIT_STEPS: int = 6
    V15_T3_MIN_STEPS: int = 4

    def reset(self):
        super().reset()
        self._j2_deep_latched = np.zeros(self.n_zones, dtype=bool)
        self._j2_mod_latched = np.zeros(self.num_ahus, dtype=bool)
        self._j2_dlat: int = 0
        self._j2_mlat: int = 0
        self._j2_pdep: int = 0
        self._j2_mcap: int = 0

    def _estimate_recovery_steps(
        self, obs: np.ndarray, temperature: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        outside_ahu = np.array([
            self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
            for idx in self.outside_obs
        ])
        outside_z = outside_ahu[self.zone_ahu]
        target_lo = float(self.comfort_band[0]) + 0.08
        temperature = np.where(np.isfinite(temperature), temperature, target_lo)
        deficit = np.maximum(target_lo - temperature, 0.0)
        if not np.any(deficit > 0.5):
            return np.zeros(self.n_zones), deficit, outside_z

        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        flow = obs[self.zone_flow_obs[valid]]
        max_flow[valid] = np.where(np.isfinite(flow) & (flow > 0.0), flow, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        t_mid = 0.5 * (temperature + target_lo)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        q_water_max = (
            self.WATER_VALVE_CAPACITY
            * math.sqrt(18.0)
            * np.maximum(self.PREHEAT_TANK_TARGET_K - sa_mid, 0.0)
        )
        flow_cap = np.minimum(
            max_flow,
            q_water_max / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)),
        )
        for grp in self.groups:
            if not grp.size:
                continue
            f_sum = float(np.sum(flow_cap[grp]))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                flow_cap[grp] *= float(self.MAX_AHU_FLOW_M3S) / f_sum
        q_net_max = flow_cap * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.0)

        gain = self.theta[:, 5]
        ref_gain = np.where(np.isfinite(gain), np.maximum(gain, 0.02), 0.02)
        valid_arx = np.isfinite(self.arx_theta).all(axis=1)
        arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
        arx_mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
        arx_g = arx[:, 5] / arx_mult
        arx_a = np.clip(arx[:, 2], 0.0, 0.90)
        arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / arx_mult
        arx_dc = np.clip((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15), 0.15 * ref_gain, ref_gain)
        sustained_gain = np.where(self.storage_gate & valid_arx & np.isfinite(arx_dc), arx_dc, 0.45 * ref_gain)
        drift_mid = self._free_drift(t_mid, outside_z, False)
        drift_mid = np.where(np.isfinite(drift_mid), drift_mid, 0.0)
        lift_per_step = np.maximum(sustained_gain * (q_net_max / 1000.0) + np.minimum(drift_mid, 0.0), 0.015)
        return deficit / lift_per_step, deficit, outside_z

    def _apply_safe_prestart(self, obs, t, low, high):
        old_deep_h = self.V9_STARVED_DEEP_PRE_H
        old_mod_wait = self.V9_MOD_WINTER_WAIT_0445
        self.V9_STARVED_DEEP_PRE_H = 0.0
        self.V9_MOD_WINTER_WAIT_0445 = False
        try:
            low, high = super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_deep_h
            self.V9_MOD_WINTER_WAIT_0445 = old_mod_wait

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if self.plan_mode or rem_h > 9.5:
            self._j2_deep_latched[:] = False
            self._j2_mod_latched[:] = False
            return low, high

        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + 0.08
        rem_steps = max(1, int(round(rem_h * 12.0)))

        # Part A: `cap_floor`-protected latched moderate-winter gate (1.25 < rem_h <= 4.0)
        if (not soon) and old_mod_wait and (1.25 < rem_h <= 4.0) and (np.any(low > s_min + 1.0) or np.any(self._j2_mod_latched)):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = lo0 - out_z
            max_lift = deficit / np.maximum(req_raw, 1.0)
            cap_floor = target_lo - 0.90 * max_lift * max(0.0, float(rem_steps - 1))
            keep = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if float(np.max(cold_delta[grp])) >= self.V9_STARVED_DEEP_COLD_DELTA_K:
                    keep[grp] = True
                elif self._j2_mod_latched[ai] or (
                    float(np.max(deficit[grp])) >= 5.2 and float(np.max(1.22 * req_raw[grp])) >= rem_steps
                ):
                    if not self._j2_mod_latched[ai]:
                        self._j2_mod_latched[ai] = True
                        self._j2_mlat += 1
                    keep[grp] = True
                    need_m = deficit[grp] > 0.20
                    if np.any(need_m):
                        if self._standby_all_off or self.off_prediction is None:
                            self._standby_all_off = False
                            fd = self._free_drift(t, out_z, False)
                            self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                            self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                        alpha_m = 1.0 - (((rem_steps - 1.0) / max(1.0, float(rem_steps))) ** 0.80)
                        step_tgt_m = np.minimum(
                            target_lo,
                            np.maximum(t[grp] + 1.06 * alpha_m * deficit[grp] + 0.05, cap_floor[grp]),
                        )
                        low[grp] = np.where(need_m, np.maximum(low[grp], step_tgt_m), low[grp])
                        self._early_preheat_active = True
                        self._early_tank_preheat = True
            if np.any((~keep) & (low > s_min + 1.0)):
                self._v9_prestart_gated += 1
            low = np.where(keep, low, s_min)
            if not np.any(keep):
                self._early_tank_preheat = False
                self._early_preheat_active = False

        # Part B: `cap_floor`-protected latched smooth deep-starved prestart (1.0 < rem_h <= 8.5)
        if (not soon) and (1.0 < rem_h <= self.J2_DEEP_MAX_H):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = lo0 - out_z
            max_lift = deficit / np.maximum(req_raw, 1.0)
            cap_floor = target_lo - 0.90 * max_lift * max(0.0, float(rem_steps - 1))
            ready_hp = self._ahu_hp_day_n >= 48
            has_day = bool(np.any(ready_hp))
            bldg_hp_max = float(np.max(np.where(ready_hp, self._ahu_hp_day_ema, 0.0))) if has_day else 0.0
            min_start_def = 6.5 if rem_h > 4.0 else 4.5

            any_act = np.zeros(self.n_zones, dtype=bool)
            tank_need = False
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                starved_sig = (
                    (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.22)
                    or (self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.28)
                    or (float(np.mean(self.zone_area[grp])) >= 260.0)
                )
                if not starved_sig:
                    continue
                if has_day:
                    hp_day_ok = (bldg_hp_max >= self.V14_HP_DAY_BLDG_MIN) or (
                        bool(ready_hp[ai]) and float(self._ahu_hp_day_ema[ai]) >= self.V14_HP_DAY_AHU_MIN
                    )
                    if not hp_day_ok:
                        continue

                req_g = req_raw[grp]
                start_m = (
                    (~self._j2_deep_latched[grp])
                    & (cold_delta[grp] >= 28.0)
                    & (deficit[grp] >= min_start_def)
                    & (1.14 * req_g >= rem_steps)
                )
                if np.any(start_m):
                    self._j2_deep_latched[grp] |= start_m

                act_m = self._j2_deep_latched[grp] & (deficit[grp] >= 0.20)
                if np.any(act_m):
                    any_act[grp] = act_m
                elif np.any(
                    (cold_delta[grp] >= 28.0)
                    & (deficit[grp] >= min_start_def)
                    & (1.14 * req_g >= max(1, rem_steps - self.TANK_LEAD_STEPS))
                ):
                    tank_need = True

            if np.any(any_act):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                self._v9_deep_pre_steps += 1
                self._j2_dlat += 1
                alpha_h = 1.0 - (((rem_steps - 1.0) / max(1.0, float(rem_steps))) ** 0.78)
                step_tgt = np.minimum(
                    target_lo,
                    np.maximum(t + 1.06 * alpha_h * deficit + 0.05, cap_floor),
                )
                low = np.where(any_act, np.maximum(low, step_tgt), low)
            elif tank_need:
                self._early_tank_preheat = True

        return low, high

    def _band(self, obs, t):
        was_prev_mode = bool(self._v15_prev_mode)
        low, high, mode = super()._band(obs, t)
        if mode:
            self._j2_deep_latched[:] = False
            self._j2_mod_latched[:] = False

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        hr = float(self.step_meta.get("hour", 0.0))
        lo0 = float(self.comfort_band[0])

        # Day-2+ Tue-Fri mild-winter (276 <= out < 292.5 K) 06:00 landing feedback
        if (
            mode
            and (not was_prev_mode)
            and (not self.weekend)
            and abs(hr - self.start_hour) < 0.15
            and self.step_count >= 288
            and (not self._v15_was_deep)
            and np.all(np.isfinite(t))
            and (not self._standby_all_off)
            and (self.V15_COLD_WINTER_MAX_K <= out_now < self.J2_MILD_CAP_MAX_OUT_K)
        ):
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                tier = self._v15_get_ahu_tier(ai)
                w_miss = float(np.max(lo0 - t[grp]))
                if tier == 2:
                    if w_miss > self.V15_T2_MISS_GROW_K:
                        self._v15_ahu_t2_tf[ai] = min(4.0, float(self._v15_ahu_t2_tf[ai]) + 0.75)
                elif tier == 3:
                    if w_miss > self.V15_T3_MISS_BIG_K:
                        self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 3)
                    elif w_miss > self.V15_T3_MISS_SMALL_K:
                        self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 2)
                    elif w_miss < self.V15_T3_SHRINK_K:
                        self._v15_t3_steps[ai] = max(self.V15_T3_MIN_STEPS, int(self._v15_t3_steps[ai]) - 1)

        # Day-2+ Tue-Fri mild-winter (276 <= out < 292.5 K) non-starved Tier-2/3 prestart cap
        if mode or self._standby_all_off or (not np.all(np.isfinite(t))) or self.step_count < 288:
            return low, high, mode
        if (not math.isfinite(out_now)) or (not (self.V15_COLD_WINTER_MAX_K <= out_now < self.J2_MILD_CAP_MAX_OUT_K)):
            return low, high, mode
        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        if is_deep:
            return low, high, mode

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = int(round(rem_h * 12.0)) if rem_h < 200.0 else 9999
        if not (0 < rem_steps < 200):
            return low, high, mode

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if not np.any(low > s_min + 1.0):
            return low, high, mode

        req_raw = None
        new_low = low.copy()
        suppressed = False
        any_tank = False
        for ai, grp in enumerate(self.groups):
            if not grp.size or (not np.any(low[grp] > s_min + 1.0)):
                continue
            tier = self._v15_get_ahu_tier(ai)
            if tier == 2:
                cap_h = float(self._v15_ahu_t2_tf[ai])
                if cap_h < 7.4 and rem_h > cap_h:
                    new_low[grp] = s_min
                    suppressed = True
                    self._j2_mcap += 1
                    if rem_h <= cap_h + 0.45 and float(np.min(t[grp])) < lo0 - 0.5:
                        any_tank = True
            elif tier == 3:
                if req_raw is None:
                    req_raw, _, _ = self._estimate_recovery_steps(obs, t)
                phys_n = int(math.ceil(self.V15_T3_REQ_FLOOR_MULT * float(np.max(req_raw[grp]))))
                cap_n = min(self.V15_T3_MAX_STEPS, max(int(self._v15_t3_steps[ai]), phys_n))
                if rem_steps > cap_n:
                    new_low[grp] = s_min
                    suppressed = True
                    self._j2_mcap += 1
                    if rem_steps <= cap_n + self.V15_T3_TANK_LEAD and float(np.min(t[grp])) < lo0 - 0.5:
                        any_tank = True

        if suppressed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = bool(self._early_tank_preheat and any_tank)
                if float(np.min(high)) >= s_max - 1.0:
                    self._standby_all_off = True
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode or self._standby_all_off:
            return res

        s_min = float(self.parameters["standby_minimum"])
        lo_g = low[group]
        if not np.any(lo_g > s_min + 1.0):
            return res

        p = res["pressure"]
        lowp = p <= 240.0
        # STRICTLY SAFE prestart depl_pen: ONLY fire when a <= 240 Pa candidate already tracks `lo_g` within 0.04 K!
        if not (np.any(lowp) and np.any(p > 240.0)):
            return res
        max_viol_lowp = float(np.min(np.max(np.maximum(lo_g - res["predicted"][lowp], 0.0), axis=1)))
        if max_viol_lowp > 0.04:
            return res

        out_f = float(outside)
        t = temperature[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        g = res["conductance"]
        q = res["reheat"]
        sa = res["supply"]
        q_sum = q.sum(axis=1)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        hi0 = float(self.comfort_band[1])

        if math.isfinite(out_f) and out_f < inside - 3.5 and np.any(q_sum > 20.0):
            heat_reg = (t + free[group]) < (hi0 - 0.80)
            if np.any(heat_reg):
                cap = np.maximum(max_flow[group], 0.01)
                g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                g_exc = np.maximum(g - g_min200[None, :], 0.0)
                t_use = np.minimum(t, hi0 - 0.80)[None, :]
                q_strip = np.where((q <= 1.0) & heat_reg[None, :], g_exc * np.maximum(t_use - sa[:, None], 0.0), 0.0)
                if np.any(q_strip > 5.0):
                    res["objective"] = res["objective"] + (self.J2_PRE_DEPL_ETA * gr) * q_strip.sum(axis=1)
                    self._j2_pdep += 1
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            j2_dlat=int(self._j2_dlat),
            j2_mlat=int(self._j2_mlat),
            j2_pdep=int(self._j2_pdep),
            j2_mcap=int(self._j2_mcap),
        )
        return d


class V16J2CapFloorLatchedPrestartNoMemPolicy(V16J2Mixin, V16J0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar J2 standalone on top of J0."""

    name = "J2_nm"


# ==========================================================================
# Pillar J3: Exact `MAX_AHU_FLOW=20` Free-Lunch Pressure Clamp +
#            Vectorized Fine Local `(sp, P, damp)` Continuous Polish
# ==========================================================================
class V16J3Mixin:
    """Air-side hydraulic free-lunch pressure clamp + vectorized local continuous (sp, P, damp) polish."""

    def reset(self):
        super().reset()
        self._j3_fcap: int = 0
        self._j3_pol: int = 0

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        # Apply exact MAX_AHU_FLOW=20.0 free-lunch pressure clamp FIRST to all base candidates
        cap = np.maximum(max_flow[group], 0.01)
        dp_des = float(self.DESIGN_PRESSURE)
        max_fl_ahu = float(self.MAX_AHU_FLOW_M3S)
        cap_damp_sum = (res["dampers"] * cap[None, :]).sum(axis=1)
        f_unr = cap_damp_sum * np.sqrt(res["pressure"] / dp_des)
        over = f_unr > (max_fl_ahu + 0.005)
        if np.any(over):
            p_cap = np.maximum(200.0, dp_des * ((max_fl_ahu + 0.005) / np.maximum(cap_damp_sum, 1e-9)) ** 2)
            dp_save = np.where(over, np.maximum(res["pressure"] - p_cap, 0.0), 0.0)
            if np.any(dp_save > 1.0):
                fan_save = max_fl_ahu * dp_save * (2.0 - res["recirc"]) * (1.0 / 0.9)
                res["power"] = res["power"] - fan_save
                res["objective"] = res["objective"] - fan_save
                res["pressure"] = np.where(over, np.minimum(res["pressure"], p_cap), res["pressure"])
                self._j3_fcap += 1

        # Fine local continuous (sp, P, starved-damper-priority) polish around best candidate (skip if TOU active)
        if bool(getattr(self, "_b0_last_had_tou", False)) or res["objective"].size == 0:
            return res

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
        q0_sum = float(np.sum(res["reheat"][b0]))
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

        # Starved-zone MAX_AHU_FLOW=20 damper priority when hitting flow cap
        if float(f_unr[b0]) > max_fl_ahu * 0.99 and (has_heat != has_cool):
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
            if has_heat:
                sat_m = (lo - td) < 0.25
            else:
                sat_m = (td - hi) < 0.25
            if np.any(sat_m) and np.any(~sat_m):
                damp_a[prio_a] = np.where(sat_m[None, :], np.minimum(damp_a[prio_a], 0.12), damp_a[prio_a])
        flow_a = avail_a * damp_a
        f_sum_u = flow_a.sum(axis=1)
        ret_a = np.dot(flow_a, t) / np.maximum(f_sum_u, 1e-9)
        mixed_a = rec_a * ret_a + (1.0 - rec_a) * float(outside)
        sa_a = np.minimum(mixed_a, sp_a)[:, None]

        # Apply exact free-lunch pressure clamp to polished candidates too
        cd_sum_a = (damp_a * cap[None, :]).sum(axis=1)
        over_a = f_sum_u > (max_fl_ahu + 0.005)
        if np.any(over_a):
            p_cap_a = np.maximum(200.0, dp_des * ((max_fl_ahu + 0.005) / np.maximum(cd_sum_a, 1e-9)) ** 2)
            p_a = np.where(over_a, np.minimum(p_a, p_cap_a), p_a)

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
        power_a = fan_a + ch_a + gr * q_a.sum(axis=1) + vsdp_a.sum(axis=1) * (3.0 / 0.98) * np.minimum(vm2_a * vm2_a, 20.0)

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
            self._j3_pol += 1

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
        d.update(j3_fcap=int(self._j3_fcap), j3_pol=int(self._j3_pol))
        return d


class V16J3FlowCapKktPolishNoMemPolicy(V16J3Mixin, V16J0Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar J3 standalone on top of J0."""

    name = "J3_nm"


# ==========================================================================
# Full Phase 5B Synthesis: J123_nm (J0 + J1 + J2 + J3)
# ==========================================================================
class V16J123SynthNoMemPolicy(
    V16J1Mixin,
    V16J3Mixin,
    V16J2Mixin,
    V16J0Mixin,
    V16F4CoolTouFlushNoMemPolicy,
):
    """Clean MRO-disjoint synthesis of all Phase 5B breakthroughs on top of J0."""

    name = "J123_nm"
