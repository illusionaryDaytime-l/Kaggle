"""ThermoBalance V10 Probe 1: Fast 7-Day Screen of 5 Orthogonal First-Principles Physics Levers + X-Ray.

Target: push live Kaggle LB from `0.009` (`V9_v23_Champ` 40-ep proxy `0.0090043`) down to `<= 0.00891`
(target 40-ep proxy `<= 0.008905`, i.e. `-9.5e-5` to `-10.0e-5` / `-1.05%` to `-1.11%`).

Strictly subclasses `V9v23ChampPolicy` without modifying ANY frozen `policies/energy_balanced_v2..v9.py`
or `experiments/v9_*.py` files. 100% Python stdlib + `numpy`, strictly causal, zero IDs, zero leakage.

Variants (6 total):
  1. `V10_Base`          : Exact `V9_v23_Champ` (0 control change) + read-only physics X-ray telemetry.
  2. `V10_HeatDuty_Low`  : Low-swing strict `max_chg=1` `1-ON / k-OFF` HEATING AHU duty-cycling
                           (`07:30-18:50`, `dT <= 1.35 K`, HMM `d_n==0` guarded, works on `85z` too!).
                           Targets `330.24e-5` `vent_heat_loss` (`36.7%` of entire score!).
  3. `V10_HeatDuty_Deep` : Wider strict `max_chg=1` `1-ON / 2..6-OFF` HEATING AHU duty-cycling
                           (`06:30-18:50`, `dT <= 2.25 K`, `P_norm <= 265 Pa`, `min_save = 1.5%`).
  4. `V10_PontryaginPre` : Pontryagin Bang-Bang late heating prestart with causal online per-AHU
                           `06:00` arrival-slack adaptation + `350 K` boiler + starved morning occ prio.
                           Targets `174.0e-5` prestart + `26.3e-5` weekend/holiday + `7.15e-5` `06-07h` cm!
  5. `V10_CoolTurbo`     : (a) Fixes building-wide `30h > 2kW` `NF_Free` gate -> per-AHU `12h > 12kW`
                               (rescues all 6 `v23` cooling regressions `+0.64e-5`!);
                           (b) Stronger `NF_Free_v3` (`roi_night=1.45, roi_morn=1.75`, multi-P, deep `292.2 K`,
                               Sunday flush `rem_wk <= 16h`);
                           (c) Per-zone `DesertDeep` mask (fixes `np.any` AHU-killer bug!) + pre-dawn
                               sub-294K rebound-safe slab pre-cooling (`>= 292.75 K`, `peak >= 305.5 K`);
                           (d) Tropical hot-night pre-dawn + short-horizon `10:00-11:55` pre-noon TOU.
  6. `V10_TankTOU_PreVac`: (a) Strictly intra-day `69.7 kWh` boiler tank `w_g(h)` arbitrage
                               (drain before `06:00` & `12:00` drops, charge `350 K` at `12:00-15:40`,
                               fast drain `15:45-18:55`, `350 K` starved prestart);
                           (b) Tight `AdmTwin`-guided steady deadband margin (`0.015 -> 0.003 K`);
                           (c) Causal `12:05-13:05` never-arrived gentle pre-coast on `w==1` empty zones.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v9_v23_champ import V9v23ChampPolicy


def _gas_weight_hour(cls_or_self, hour: int, weekend: bool = False) -> float:
    """Exact hourly gas reward weight `w_g(h)` per AHU (*5 normalized scale, exact ratios)."""
    h = int(hour) % 24
    ce = 0.16 if weekend else cls_or_self._ELEC_PRICE_USD_KWH[h]
    ke = cls_or_self._ELEC_CARBON_KG_KWH[h]
    ep = ce * cls_or_self._E_SCALE_PER_AHU + cls_or_self._GAS_PRICE_USD_KWH * cls_or_self._G_SCALE_PER_AHU
    ec = ke * cls_or_self._E_SCALE_PER_AHU + cls_or_self._GAS_CARBON_KG_KWH * cls_or_self._G_SCALE_PER_AHU
    return cls_or_self._GAS_PRICE_USD_KWH / ep + cls_or_self._GAS_CARBON_KG_KWH / ec


class V10BaseXrayPolicy(V9v23ChampPolicy):
    """Exact `V9_v23_Champ` (zero control modifications) with read-only physics X-ray telemetry."""

    name = "V10_Base"

    def reset(self):
        super().reset()
        self._x_vh_idle_kwh = 0.0
        self._x_heat_lowp_steps = 0
        self._x_heat_on_steps = 0
        self._x_cool_lowp_vac_steps = 0
        self._x_pre_on_steps = 0
        self._x_0555_slacks: list[float] = []
        self._x_1855_tws: list[float] = []
        self._x_morn_margins: list[float] = []
        self._x_aft_margins: list[float] = []
        self._x_nf_blocked = 0
        self._x_qerr_by_h: dict[int, list[float]] = {h: [] for h in (6, 7, 8, 10, 13, 15, 17)}
        self._x_last_q_corr: np.ndarray | None = None
        self._x_prev_mode = False
        self._x_last_occ_for_q = 0

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        if (self.step_count - self._v13_last_major_reheat_step) < 360:
            self._x_nf_blocked += 1
        return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._x_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                self._x_0555_slacks.append(float(np.min(t - lo0)))
        if mode and (not self._standby_all_off):
            act = ~self._v9_latched_mask
            if np.any(act):
                mg = low[act] - lo0
                if 7.0 <= hr < 12.0:
                    self._x_morn_margins.append(float(np.mean(mg[mg >= -0.05])) if np.any(mg >= -0.05) else 0.0)
                elif 13.2 <= hr < 18.0:
                    pos = mg[mg >= -0.05]
                    if pos.size:
                        self._x_aft_margins.append(float(np.mean(pos)))
            if 18.88 <= hr < 19.0 and np.isfinite(self.water_target_observed):
                self._x_1855_tws.append(float(self.water_target_observed))
        self._x_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if choice["run"]:
            if not self.plan_mode:
                s_min = float(self.parameters["standby_minimum"])
                if float(np.max(low[group])) > s_min + 1.0:
                    self._x_pre_on_steps += 1
            elif not self._standby_all_off:
                p = float(choice["pressure"])
                is_heat = bool(np.any(choice["reheat"] > 10.0))
                if is_heat:
                    self._x_heat_on_steps += 1
                    if p <= 240.0 and np.isfinite(outside):
                        self._x_heat_lowp_steps += 1
                        g = np.asarray(choice["conductance"], dtype=float)
                        f_tot = float(np.sum(g)) / self.AIR_CAPACITY
                        f_idle = min(
                            f_tot,
                            float(np.sum(max_flow[group])) * float(self.MIN_DAMPER) * math.sqrt(p / self.DESIGN_PRESSURE),
                        )
                        t_ret = float(np.mean(temperature[group]))
                        oa = (1.0 - float(choice["recirc"])) * f_idle * self.AIR_CAPACITY * max(t_ret - float(outside), 0.0)
                        self._x_vh_idle_kwh += oa * 300.0 / 3.6e6
                else:
                    vf = float(np.mean(self._v9_latched_mask[group]))
                    if p <= 240.0 and vf >= 0.40:
                        self._x_cool_lowp_vac_steps += 1
        return choice

    def _learn(self, observed):
        super()._learn(observed)
        h = self.v9_hmm
        if getattr(h, "q_hist", None) and len(h.q_hist) >= 2 and getattr(h, "dn_hist", None):
            if h.dn_hist[-1] == 0:
                hr_i = int(self.step_meta.get("hour", 0.0))
                if hr_i in self._x_qerr_by_h and len(self._x_qerr_by_h[hr_i]) < 200:
                    dq = float(np.median(np.abs(h.q_hist[-1] - h.q_hist[-2])))
                    self._x_qerr_by_h[hr_i].append(dq)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["x_vh_idle_kwh"] = round(self._x_vh_idle_kwh, 1)
        d["x_heat_lp"] = f"{self._x_heat_lowp_steps}/{self._x_heat_on_steps}"
        d["x_cool_lpv"] = int(self._x_cool_lowp_vac_steps)
        d["x_pre_on"] = int(self._x_pre_on_steps)
        d["x_0555_mean"] = round(float(np.mean(self._x_0555_slacks)), 3) if self._x_0555_slacks else 0.0
        d["x_0555_min"] = round(float(np.min(self._x_0555_slacks)), 3) if self._x_0555_slacks else 0.0
        d["x_1855_tw"] = round(float(np.mean(self._x_1855_tws)), 1) if self._x_1855_tws else 0.0
        d["x_mg_mk"] = [
            round(float(np.mean(self._x_morn_margins)) * 1000.0, 1) if self._x_morn_margins else 0.0,
            round(float(np.mean(self._x_aft_margins)) * 1000.0, 1) if self._x_aft_margins else 0.0,
        ]
        d["x_nf_blk"] = int(self._x_nf_blocked)
        d["x_qerr_h"] = {
            str(h): round(float(np.median(v)), 1) for h, v in self._x_qerr_by_h.items() if v
        }
        return d


# =============================================================================
# LEVER 1: Strict `max_chg=1` Low-Swing `1-ON / k-OFF` HEATING AHU Duty-Cycling
# =============================================================================
class V10HeatDutyLowPolicy(V9v23ChampPolicy):
    """Strict 1-step-charge low-swing `1-ON / k-OFF` heating AHU duty-cycling (targets 330e-5 OA toll!).

    Key first-principles differences vs failed `v9_v20` (`max_chg=3`, `dT=1.95 K`, `7:1` ON:OFF):
      - STRICT `max_chg = 1`: 1 single charge step at `T_dis <= 308.15 K`, then immediately enter
        closed-loop `AHU OFF` (`run=0`: zero fan, zero chiller, zero `min_damper=0.1` OA blast!).
      - Low drift-matched per-zone swing (`dT <= 1.35 K`) minimizing envelope + `308.15 - T_on` penalty.
      - Explicitly compares `n_target in (1, 2, 3, 5)` x `p in (200, 250, 310, 360) Pa` via 2-node ARX
        rollout cross-checked with neural `off_prediction`, with conservative terminal energy accounting.
      - Works with latched vacant rooms (`V7._pulse` was 100% dead!) AND on `85z` (`_v9_large_dense`)!
      - HMM-safe: protects `06:00-07:30` arrival rush & skips fresh CHARGE within 1 step of `d_n != 0`
        (while `OFF -> OFF` consecutive steps have exact `d1_qh = 0.0 W`!).
      - Exact online-adaptive per-AHU rebound error pad `pad[ai]` keeps `dCm ~ 0.00`.
    """

    name = "V10_HeatDuty_Low"
    V10_HD_START_H: float = 7.5
    V10_HD_END_MARGIN_H: float = 0.16
    V10_HD_MAX_NORM_P: float = 242.0
    V10_HD_MAX_NORM_DAMP: float = 0.42
    V10_HD_MAX_DT_K: float = 1.15
    V10_HD_MIN_DT_K: float = 0.22
    V10_HD_N_TARGETS: tuple[int, ...] = (1, 2, 3, 4)
    V10_HD_P_CANDS: tuple[float, ...] = (200.0, 250.0, 310.0, 360.0)
    V10_HD_MIN_SAVE_FRAC: float = 0.035
    V10_HD_MIN_NSAFE: int = 1
    V10_HD_MAX_NSAFE: int = 7
    V10_HD_GUARD_DN: bool = True
    V10_HD_VAC_SLAB_BETA: float = 0.35
    V10_HD_CARRY_CREDIT: float = 0.45
    V10_HD_INIT_PAD_K: float = 0.08
    V10_HD_MIN_PAD_K: float = 0.030
    V10_HD_MAX_PAD_K: float = 0.25
    V10_HD_ALLOW_FREE_COAST: bool = True

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._hd_in_coast = [False] * na
        self._hd_coast_len = [0] * na
        self._hd_pad = [float(self.V10_HD_INIT_PAD_K)] * na
        self._hd_last_pred_off: list[np.ndarray | None] = [None] * na
        self._hd_last_chk: list[np.ndarray | None] = [None] * na
        self._hd_last_dn_step = -999
        self._hd_prev_occ_seen = 0
        self._hd_chg_cnt = 0
        self._hd_off_cnt = 0
        self._hd_free_off_cnt = 0
        self._hd_abort_cnt = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        cur_occ = int(round(float(self.step_meta.get("occ_total", 0.0))))
        if mode and cur_occ != self._hd_prev_occ_seen:
            self._hd_last_dn_step = int(self.step_count)
        self._hd_prev_occ_seen = cur_occ
        if not mode or self._standby_all_off:
            for ai in range(len(self._hd_in_coast)):
                self._hd_in_coast[ai] = False
                self._hd_coast_len[ai] = 0
                self._hd_last_pred_off[ai] = None
                self._hd_last_chk[ai] = None
        return low, high, mode

    def _hd_update_pad(self, ai: int, air: np.ndarray) -> None:
        pred = self._hd_last_pred_off[ai]
        chk = self._hd_last_chk[ai]
        self._hd_last_pred_off[ai] = None
        self._hd_last_chk[ai] = None
        if pred is None or chk is None or pred.shape != air.shape or not np.any(chk):
            return
        # Positive `err` means actual room cooled MORE than predicted during OFF step!
        err = float(np.max(pred[chk] - air[chk]))
        if not math.isfinite(err):
            return
        pad = self._hd_pad[ai]
        if err > pad - 0.01:
            pad = min(self.V10_HD_MAX_PAD_K, max(pad + 0.03, err + 0.035))
        else:
            tgt = max(self.V10_HD_MIN_PAD_K, err + 0.03)
            pad = float(np.clip(0.86 * pad + 0.14 * tgt, self.V10_HD_MIN_PAD_K, self.V10_HD_MAX_PAD_K))
        self._hd_pad[ai] = pad

    def _hd_predict_1step_off(self, group, temperature, free, out_f: float) -> np.ndarray:
        air = temperature[group]
        d_off = (
            self.off_prediction[group, 0]
            if getattr(self, "off_prediction", None) is not None
            else free[group]
        )
        t_nn = air + d_off
        if (
            self.slab_fast is not None
            and self.slab_slow is not None
            and self.current_air is not None
            and float(np.mean(self.storage_gate[group])) >= 0.25
        ):
            try:
                off_cmd = self._off(group, out_f)
                t_arx = self._trajectory(group, temperature, out_f, True, [off_cmd])[0]
                qual = self.storage_gate[group]
                return np.where(qual, np.minimum(t_nn, t_arx), t_nn)
            except Exception:
                return t_nn
        return t_nn

    def _hd_build_charge(
        self,
        air: np.ndarray,
        cap: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        act_heat: np.ndarray,
        out_f: float,
        water: float,
        pressure: float,
    ) -> dict[str, Any]:
        rec = float(self.MAX_RECIRCULATION)
        sp = 305.0
        avail = np.maximum(cap, 0.01) * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = np.where(act_heat, np.maximum(target - air - d_off, 0.0) * 1000.0 / np.maximum(gain, 1e-3), 0.0)
        t_dis_cap = float(self.MAX_DISCHARGE_K)
        sa = min(sp, rec * float(np.mean(air)) + (1.0 - rec) * out_f)
        damp = np.full_like(air, float(self.MIN_DAMPER))
        for _ in range(2):
            flow_req = np.where(
                act_heat,
                need / (self.AIR_CAPACITY * np.maximum(t_dis_cap - target, 0.35)),
                0.0,
            )
            damp = np.where(act_heat, np.clip(flow_req / avail, float(self.MIN_DAMPER), 1.0), float(self.MIN_DAMPER))
            flow = avail * damp
            f_sum = float(np.sum(flow))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            t_ret = float(np.dot(flow, air) / max(f_sum, 1e-9))
            sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
        g = flow * self.AIR_CAPACITY
        w_lim = float(self.WATER_VALVE_CAPACITY) * math.sqrt(20.0) * max(float(water) - sa, 0.0)
        a_lim = g * max(t_dis_cap - sa, 0.0)
        limit = np.minimum(w_lim, a_lim)
        # Reheat exact requirement for target air temperature under implicit air balance
        q = np.where(act_heat, np.clip(need + g * np.maximum(target - sa, 0.0), 0.0, limit), 0.0)
        return dict(
            run=1,
            setpoint=sp,
            recirc=rec,
            pressure=float(pressure),
            damper=damp,
            conductance=g,
            supply=np.full_like(air, sa),
            reheat=q,
        )

    def _hd_eff_power(
        self,
        choice: dict[str, Any],
        air: np.ndarray,
        out_f: float,
        water: float,
        idle_mask: np.ndarray,
        gr: float,
        beta_vac: float,
    ) -> float:
        if not choice["run"]:
            return 0.0
        g = np.asarray(choice["conductance"], dtype=float)
        q = np.asarray(choice["reheat"], dtype=float)
        g_sum = float(np.sum(g))
        if g_sum <= 1e-9:
            return 0.0
        r = float(choice["recirc"])
        p = float(choice["pressure"])
        t_ret = float(np.dot(g, air) / g_sum)
        mixed = r * t_ret + (1.0 - r) * out_f
        sa = min(float(choice["setpoint"]), mixed)
        f_sum = g_sum / self.AIR_CAPACITY
        fan = f_sum * p * (2.0 - r) / 0.9
        chill = g_sum * max(mixed - float(choice["setpoint"]), 0.0) / 3.5
        vs = q / (self.WATER_VALVE_CAPACITY * max(float(water) - sa, 0.5))
        dp = min(float(np.max(vs)) ** 2, 20.0) if vs.size else 0.0
        pump = float(np.sum(vs)) * (0.108 / 3600.0) * 100000.0 * dp / 0.98
        gas = gr * float(np.sum(q))
        # Account for cold supply air chilling unheated vacant rooms' thermal mass (partial next-day payback)
        slab_pen = 0.0
        if beta_vac > 0.0 and np.any(idle_mask):
            slab_pen = beta_vac * gr * float(np.sum(g[idle_mask] * np.maximum(air[idle_mask] - sa, 0.0)))
        return fan + chill + pump + gas + slab_pen

    def _replace_ahu_boiler(self, before, group, temperature, free, low, max_flow, choice):
        self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
        del self._active_q[size:]
        del self._active_sa[size:]
        q = np.asarray(choice["reheat"], dtype=float)
        sa = np.asarray(choice["supply"], dtype=float)
        active = np.isfinite(q) & np.isfinite(sa) & (q > 10.0)
        self.eb_active_reheat_w += float(np.sum(q[active])) if np.any(active) else 0.0
        if np.any(active):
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
        if choice["run"]:
            self.required_water_target = max(
                self.required_water_target,
                self._required_target(group, temperature, free, low, max_flow, choice),
            )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q))
        # Prevent legacy V7._pulse from colliding with our low-swing HeatDuty state machine
        self.cycles.pop(ai, None)
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        air = temperature[group]
        self._hd_update_pad(ai, air)

        if (
            not self.plan_mode
            or self._standby_all_off
            or self._v9_ahu_off[ai]
            or (not np.isfinite(outside))
            or self.step_count < 72
            or float(np.mean(self.prefit_err[group])) > 0.09
            or self.slab_fast is None
            or self.current_air is None
        ):
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        # Heating regime only (`outside` genuinely below comfort band so OA imposes a heating toll)
        if out_f >= lo0 - 2.0:
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        hr = float(self._cur_hour)
        rem_h = float(self.end_hour) - hr
        if not (self.V10_HD_START_H <= hr < float(self.end_hour) - self.V10_HD_END_MARGIN_H):
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        vac_mask = self._v9_latched_mask[group]
        soft_mask = (
            self._v19_soft_mask[group]
            if getattr(self, "_v19_soft_mask", None) is not None
            else np.zeros(group.size, dtype=bool)
        )
        # Never check comfort on latched-vacant rooms (they have wide setback); keep soft zones guarded at `low`!
        s_min = float(self.parameters["standby_minimum"])
        chk_mask = (~vac_mask) & (low[group] > s_min + 1.0)
        if not np.any(chk_mask):
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        lo_lim = np.where(soft_mask, low[group], np.maximum(lo0, np.minimum(low[group], lo0 + 0.015)))
        pad = self._hd_pad[ai]
        off_cmd = self._off(group, out_f)

        # 1) Closed-loop COAST continuation (`OFF -> OFF` has EXACT `d1_qh = 0.0 W` for HMM!)
        if self._hd_in_coast[ai]:
            if not np.any(air[chk_mask] > hi0 - 0.14):
                t_off = self._hd_predict_1step_off(group, temperature, free, out_f)
                if bool(np.all(t_off[chk_mask] >= lo_lim[chk_mask] + pad)) and bool(
                    np.all(t_off[chk_mask] <= hi0 - 0.05)
                ):
                    self._hd_coast_len[ai] += 1
                    self._hd_off_cnt += 1
                    self._hd_last_pred_off[ai] = t_off.copy()
                    self._hd_last_chk[ai] = chk_mask.copy()
                    self._replace_ahu_boiler(before, group, temperature, free, low, max_flow, off_cmd)
                    return off_cmd
            if self._hd_coast_len[ai] == 0:
                self._hd_abort_cnt += 1
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0

        if not normal["run"]:
            return normal

        # Only intervene on low-pressure heating steps (`normal` dominated by min-damper OA + fan toll)
        if not bool(np.any(normal["reheat"] > 10.0)):
            return normal
        if float(normal["pressure"]) > self.V10_HD_MAX_NORM_P:
            return normal
        if float(np.mean(normal["damper"])) > self.V10_HD_MAX_NORM_DAMP:
            return normal
        # Skip if any active zone is already hot (mixed heating/cooling corner case)
        if bool(np.any(air[chk_mask] >= hi0 - 0.40)):
            return normal

        # 2) Free 0-step coast if every active zone ALREADY survives 1 OFF step above `lo_lim + pad`!
        if self.V10_HD_ALLOW_FREE_COAST:
            t_off_now = self._hd_predict_1step_off(group, temperature, free, out_f)
            if bool(np.all(t_off_now[chk_mask] >= lo_lim[chk_mask] + pad + 0.02)) and bool(
                np.all(t_off_now[chk_mask] <= hi0 - 0.06)
            ):
                self._hd_in_coast[ai] = True
                self._hd_coast_len[ai] = 1
                self._hd_free_off_cnt += 1
                self._hd_off_cnt += 1
                self._hd_last_pred_off[ai] = t_off_now.copy()
                self._hd_last_chk[ai] = chk_mask.copy()
                self._replace_ahu_boiler(before, group, temperature, free, low, max_flow, off_cmd)
                return off_cmd

        # 3) HMM guard before fresh 1-step CHARGE (never inject sharp `d1_qh` during `d_n != 0` or `t+1` ref!)
        if self.V10_HD_GUARD_DN and (not self._v9_large_dense):
            if (int(self.step_count) - self._hd_last_dn_step) <= 1:
                return normal

        rem_steps = max(1, int(round(rem_h * 12.0)))
        if rem_steps < 2:
            return normal

        d_off = (
            self.off_prediction[group, 0]
            if getattr(self, "off_prediction", None) is not None
            else free[group]
        )
        act_heat = chk_mask & ((d_off < -0.002) | (air < lo_lim + pad + 0.12))
        if not np.any(act_heat):
            return normal

        raw = self.arx_theta[group]
        qual = self.storage_gate[group]
        gain = np.where(
            qual,
            np.maximum(raw[:, 5] / np.maximum(1.0 + raw[:, 1] / 20.0, 0.30), 1e-3),
            np.maximum(self.reference_observer.theta[group, 5], 1e-3),
        )
        # Rebound multiplier from fitted ARX dynamics (2-node air-to-slab fast snap-back)
        reb_coef = np.where(
            qual,
            np.clip(-(raw[:, 2] + raw[:, 3] / np.maximum(raw[:, 5], 1e-3)), 0.0, 0.65),
            0.18,
        )
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        beta_vac = 0.05 if (is_fri and hr >= 13.0) else self.V10_HD_VAC_SLAB_BETA
        gr = float(self._gas_to_elec_ratio(hr))
        idle_mask = ~act_heat
        e_norm = self._hd_eff_power(normal, air, out_f, float(water), idle_mask, gr, beta_vac)
        if e_norm <= 20.0:
            return normal

        cap_g = max_flow[group]
        drift_mag = np.maximum(-d_off, 0.012)
        max_n_roll = min(self.V10_HD_MAX_NSAFE, rem_steps - 1)
        if max_n_roll < self.V10_HD_MIN_NSAFE:
            return normal

        best_chg = None
        best_ratio = 1.0 - self.V10_HD_MIN_SAVE_FRAC
        best_nsafe = 0

        for n_tgt in self.V10_HD_N_TARGETS:
            if n_tgt > max_n_roll:
                continue
            # Drift-matched low swing + fast slab rebound compensation + closing taper
            des = (n_tgt + 0.35) * drift_mag + pad + 0.04
            des = des * (1.0 + 0.55 * reb_coef)
            taper = (rem_steps - 0.5) * drift_mag + pad + 0.04
            dt_z = np.clip(np.minimum(des, taper), self.V10_HD_MIN_DT_K, self.V10_HD_MAX_DT_K)
            tgt = np.where(act_heat, np.minimum(hi0 - 0.28, lo_lim + dt_z), air)
            # Only push above current air temperature
            tgt = np.maximum(tgt, air)
            for p_cand in self.V10_HD_P_CANDS:
                chg = self._hd_build_charge(air, cap_g, d_off, gain, tgt, act_heat, out_f, float(water), p_cand)
                if float(np.sum(chg["reheat"])) <= 10.0:
                    continue
                n_roll = min(max_n_roll, n_tgt + 2)
                cmds = [chg] + [off_cmd] * n_roll
                try:
                    path = self._trajectory(group, temperature, out_f, True, cmds)
                except Exception:
                    continue
                p_chg = path[0]
                if not bool(np.all(p_chg[chk_mask] >= lo_lim[chk_mask] + 0.02)):
                    continue
                if not bool(np.all(p_chg[chk_mask] <= hi0 - 0.06)):
                    continue
                # Also require `p_chg` + linear `d_off` sanity so ARX can't be wildly optimistic on unqualified zones
                n_safe = 0
                for s in range(1, n_roll + 1):
                    ps = path[s]
                    if bool(np.all(ps[chk_mask] >= lo_lim[chk_mask] + pad)) and bool(
                        np.all(ps[chk_mask] <= hi0 - 0.05)
                    ):
                        # Conservative neural drift check on step 1
                        if s == 1 and not bool(np.all((p_chg + d_off)[chk_mask] >= lo_lim[chk_mask] + 0.7 * pad)):
                            break
                        n_safe = s
                    else:
                        break
                if n_safe < self.V10_HD_MIN_NSAFE:
                    continue

                e_chg = self._hd_eff_power(chg, air, out_f, float(water), idle_mask, gr, beta_vac)
                # Conservative terminal air energy carry credit/borrow relative to `air`
                t_end = path[n_safe]
                dq_carry = float(np.sum((t_end[act_heat] - air[act_heat]) * 1000.0 / gain[act_heat]))
                if dq_carry >= 0.0:
                    e_adj = e_chg - self.V10_HD_CARRY_CREDIT * gr * dq_carry
                else:
                    e_adj = e_chg - 1.0 * gr * dq_carry  # penalize borrowing initial buffer in full!
                avg_cost = max(0.0, e_adj) / float(1 + n_safe)
                ratio = avg_cost / e_norm
                # Slight tie-breaker favoring longer OFF runs (`OFF -> OFF` cleaner for HMM + less fan!)
                if ratio < best_ratio - 1e-4 or (abs(ratio - best_ratio) <= 0.004 and n_safe > best_nsafe):
                    best_ratio = ratio
                    best_chg = chg
                    best_nsafe = n_safe

        if best_chg is not None:
            self._hd_in_coast[ai] = True
            self._hd_coast_len[ai] = 0
            self._hd_chg_cnt += 1
            delivered = self._delivered(best_chg, air, out_f)
            self._replace_ahu_boiler(before, group, temperature, free, low, max_flow, delivered)
            return delivered
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["hd_chg"] = int(self._hd_chg_cnt)
        d["hd_off"] = int(self._hd_off_cnt)
        d["hd_free"] = int(self._hd_free_off_cnt)
        d["hd_ab"] = int(self._hd_abort_cnt)
        d["hd_pad"] = round(float(max(self._hd_pad)), 3) if self._hd_pad else 0.0
        return d


class V10HeatDutyDeepPolicy(V10HeatDutyLowPolicy):
    """Wider strict `max_chg=1` heating duty-cycle (`06:30-18:50`, `dT <= 2.25 K`, `min_save=1.5%`)."""

    name = "V10_HeatDuty_Deep"
    V10_HD_START_H = 6.5
    V10_HD_MAX_NORM_P = 268.0
    V10_HD_MAX_NORM_DAMP = 0.52
    V10_HD_MAX_DT_K = 1.85
    V10_HD_MIN_DT_K = 0.32
    V10_HD_N_TARGETS = (2, 3, 4, 6)
    V10_HD_P_CANDS = (200.0, 260.0, 340.0, 420.0)
    V10_HD_MIN_SAVE_FRAC = 0.015
    V10_HD_MIN_NSAFE = 2
    V10_HD_MAX_NSAFE = 9
    V10_HD_VAC_SLAB_BETA = 0.25
    V10_HD_CARRY_CREDIT = 0.45


# =============================================================================
# LEVER 2: Pontryagin Bang-Bang Late Heating Prestart + Online Slack Adaptation
# =============================================================================
class V10PontryaginPrePolicy(V9v23ChampPolicy):
    """Pontryagin Bang-Bang late heating prestart + online `06:00` arrival-slack adaptation.

    Physics: envelope conduction loss (`T_in - T_out`), `min_damper=0.1` OA blast toll, holiday waste,
    AND `w_g(00-05h)` (`+6.4%` peak!) ALL strictly favor holding non-starved heating AHUs OFF as long
    as safely possible, then recovering briskly at `T_water = 350 K, T_dis = 308.15 K`!
    Starved AHUs (`ood_b4/fb1`, `ood_b0/mp1`) keep `7.5h` deep prestart + `350 K` boiler + gentle
    morning occupied-zone priority (`E[N_z] / cur_occ`) under capacity saturation.
    """

    name = "V10_PontryaginPre"
    PREHEAT_TANK_TARGET_K = 350.0
    V9_ENABLE_MORN_OCC_PRIO = True
    V9_MORN_OCC_BLEND = 0.50
    V10_PONT_EFF_P_PA: float = 380.0
    V10_PONT_INIT_MULT: float = 0.88
    V10_PONT_MIN_MULT: float = 0.42
    V10_PONT_MAX_MULT: float = 1.32
    V10_PONT_TANK_LEAD_STEPS: int = 9  # 45 min tank warm-up before wake-up

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._pt_mult = np.full(na, self.V10_PONT_INIT_MULT, dtype=np.float64)
        self._pt_pre_on = np.zeros(na, dtype=np.int32)
        self._pt_pre_max_dp = np.zeros(na, dtype=np.float64)
        self._pt_pre_max_p = np.zeros(na, dtype=np.float64)
        self._pt_lift_ratio = np.ones(na, dtype=np.float64)
        self._pt_lift_n = np.zeros(na, dtype=np.float64)
        self._pt_prev_t: np.ndarray | None = None
        self._pt_prev_pred_lift: np.ndarray | None = None
        self._pt_prev_pre_active = np.zeros(na, dtype=bool)
        self._pt_prev_mode = False
        self._pt_skip_ahu_steps = 0
        self._pt_bang_ahu_steps = 0

    def _pt_estimate_bang_steps(self, obs: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        req_base, deficit, outside_z = self._estimate_recovery_steps(obs, t)
        lo0 = float(self.comfort_band[0])
        t_clean = np.where(np.isfinite(t), t, lo0)
        t_mid = np.minimum(lo0, t_clean + 0.50 * deficit)
        sa_mid = self.MAX_RECIRCULATION * t_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        max_flow = np.full(self.n_zones, 2.0)
        valid_fl = self.zone_flow_obs >= 0
        fl_obs = obs[self.zone_flow_obs[valid_fl]]
        max_flow[valid_fl] = np.where(np.isfinite(fl_obs) & (fl_obs > 0.0), fl_obs, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        p_scale = math.sqrt(self.V10_PONT_EFF_P_PA / float(self.DESIGN_PRESSURE))
        avail = max_flow * p_scale
        q_w_max = self.WATER_VALVE_CAPACITY * math.sqrt(18.5) * np.maximum(349.0 - sa_mid, 0.0)
        flow_cap = np.minimum(avail, q_w_max / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)))
        # Enforce per-AHU 20 m^3/s cap
        for grp in self.groups:
            fs = float(np.sum(flow_cap[grp]))
            if fs > float(self.MAX_AHU_FLOW_M3S):
                flow_cap[grp] *= float(self.MAX_AHU_FLOW_M3S) / fs
        q_net_max = flow_cap * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.0)
        gain = self.theta[:, 5]
        ref_gain = np.where(np.isfinite(gain), np.maximum(gain, 0.02), 0.02)
        valid_arx = np.isfinite(self.arx_theta).all(axis=1)
        arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
        arx_mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
        arx_g = arx[:, 5] / arx_mult
        arx_a = np.clip(arx[:, 2], 0.0, 0.90)
        arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / arx_mult
        arx_dc = np.clip((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15), 0.30 * ref_gain, ref_gain)
        # Less timid than legacy 0.45 * ref_gain, then calibrated online via `_pt_mult`!
        sust = np.where(self.storage_gate & valid_arx & np.isfinite(arx_dc), arx_dc, 0.68 * ref_gain)
        drift_mid = self._free_drift(t_mid, outside_z, False)
        drift_mid = np.where(np.isfinite(drift_mid), drift_mid, 0.0)
        lift = np.maximum(sust * (q_net_max / 1000.0) + np.minimum(drift_mid, 0.0), 0.04)
        req_bang = np.where(deficit > 0.05, deficit / lift, 0.0)
        return req_bang, deficit, outside_z

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        if not (0.15 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_bang, deficit, out_z = self._pt_estimate_bang_steps(obs, t)
        new_low = low.copy()
        need_tank = False
        changed = False
        target_lo = lo0 + 0.06

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            # Never delay causally starved AHUs (`ood_b4/fb1`, `ood_b0/mp1`)!
            is_starved = (
                (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.08)
                or (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.22)
                or (self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 14.5)
                or (self._pt_mult[ai] >= 1.08)
            )
            if is_starved:
                need_tank = True
                continue
            req_g = float(np.max(req_bang[grp])) * float(self._pt_mult[ai])
            # Add tiny safety cushion (2 steps = 10 min) so arrival hits `294.0 K` smoothly without overshoot
            wake_steps = req_g + 2.2
            if (not soon) and rem_steps > wake_steps:
                # Hold AHU completely OFF until true Pontryagin recovery window!
                new_low[grp] = s_min
                self._pt_skip_ahu_steps += 1
                changed = True
                if rem_steps <= wake_steps + self.V10_PONT_TANK_LEAD_STEPS:
                    need_tank = True
            elif soon and rem_steps >= 4 and rem_steps > wake_steps + 1.5 and self._pt_mult[ai] <= 0.85:
                # Even inside last hour (`05:00-05:40`), hold massively oversized AHUs OFF!
                new_low[grp] = s_min
                self._pt_skip_ahu_steps += 1
                changed = True
                need_tank = True
            else:
                # Active Bang-Bang late recovery phase: brisk convex ramp (gamma=1.18) -> hits 294 K cleanly!
                need_tank = True
                if rem_steps >= 2:
                    cold_z = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.35)
                    if np.any(cold_z):
                        alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 1.18)
                        step_t = np.minimum(target_lo, t[grp] + 1.12 * alpha * deficit[grp] + 0.12)
                        new_low[grp] = np.where(cold_z, np.maximum(new_low[grp], step_t), new_low[grp])
                        self._pt_bang_ahu_steps += 1
                        changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
            self._early_tank_preheat = bool(need_tank)
        return low, high

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        # Online causal arrival-slack adaptation once per weekday at 06:00!
        if mode and (not self._pt_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._pt_pre_on[ai] <= 0:
                        continue
                    min_slack = float(np.min(t[grp] - lo0))
                    if min_slack < -0.04:
                        # Arrived cold -> immediately expand safety multiplier!
                        bump = 0.14 + 0.10 * min(-min_slack, 2.0)
                        self._pt_mult[ai] = min(self.V10_PONT_MAX_MULT, self._pt_mult[ai] + bump)
                    elif self._pt_pre_on[ai] >= 4 and self._pt_pre_max_dp[ai] < 14.5 and self._pt_pre_max_p[ai] < 480.0:
                        # Arrived comfortably with ample unused plant headroom -> compress prestart further!
                        shrink = 0.78 if self._pt_pre_max_dp[ai] < 8.5 else 0.87
                        self._pt_mult[ai] = max(self.V10_PONT_MIN_MULT, self._pt_mult[ai] * shrink)
                    elif self._pt_pre_on[ai] >= 6 and min_slack > 0.04 and self._pt_pre_max_dp[ai] < 17.5:
                        self._pt_mult[ai] = max(self.V10_PONT_MIN_MULT, self._pt_mult[ai] * 0.92)
            self._pt_pre_on.fill(0)
            self._pt_pre_max_dp.fill(0.0)
            self._pt_pre_max_p.fill(0.0)
        self._pt_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) and choice["run"] and np.any(choice["reheat"] > 50.0):
            ai = int(self.zone_ahu[group[0]])
            self._pt_pre_on[ai] += 1
            self._pt_pre_max_p[ai] = max(self._pt_pre_max_p[ai], float(choice["pressure"]))
            gap = np.maximum(float(water) - choice["supply"], 1.0)
            dp_n = min(20.0, float(np.max(choice["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
            self._pt_pre_max_dp[ai] = max(self._pt_pre_max_dp[ai], dp_n)
        return choice

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["pt_skip"] = int(self._pt_skip_ahu_steps)
        d["pt_bang"] = int(self._pt_bang_ahu_steps)
        d["pt_mult"] = [round(float(x), 2) for x in self._pt_mult[:6]]
        return d


# =============================================================================
# LEVER 3: Fix `NF_Free` Bug + Stronger `NF_Free_v3` + Sub-294K Desert + Pre-Noon Trop TOU
# =============================================================================
class V10CoolTurboPolicy(V9v23ChampPolicy):
    """Comprehensive cooling upgrade: per-AHU `NF_Free` fix + `NF_Free_v3` + per-zone sub-294K Desert + Trop TOU.

    Fixes 3 exact bugs discovered in `V9_v23_Champ`:
      1. `V9v14ExactStackPolicy._v9_try_night_flush` blocked free economizer cooling building-wide for 30h
         after ANY `> 2 kW` reheat (`phoenix_7 nf_morn: 1163 -> 505`, causing ALL 6 cooling regressions!).
         Replaced with **per-AHU `12h` (`144`-step) cooldown on `> 12 kW` reheat**!
      2. `V9v16DesertTOUPolicy._cooling_storage_v` killed `DesertDeep` for the ENTIRE AHU whenever even 1
         cool zone had `t + d < 294.45 K`! Replaced with **per-zone** `t_fl[z]` & `sv[z]` mask + candidate
         overcool guard penalty!
      3. `V17_TROP_RATIO_MIN = 1.13` never fired on `singapore_*` (`ratio ~ 1.106`). Unlocks both mild
         pre-dawn (`02:00-05:55`) AND short-horizon `10:00-11:55` pre-noon TOU right before `18c -> 20c`!
    """

    name = "V10_CoolTurbo"

    # Stronger `NF_Free_v3`
    V10_NF_AHU_REHEAT_W: float = 12000.0
    V10_NF_AHU_COOLDOWN_STEPS: int = 144  # 12h per-AHU (vs 360 = 30h building-wide!)
    V9_NF_ROI_NIGHT = 1.45
    V9_NF_ROI_MORN = 1.75
    V9_NF_DEEP_MIN_OFFSET_K = -1.80  # rebound-safe down to 292.2 K!
    V9_NF_MULTI_PRESSURE = True
    V10_NF_EVE_MAX_REM_H: float = 16.0  # unlocks Sunday afternoon/evening flush before Monday!

    # Per-zone `DesertDeep` + pre-dawn sub-294K slab pre-cooling
    V16_DESERT_PEAK_MIN_K = 305.5
    V16_DESERT_SWING_MIN_K = 4.8
    V16_DESERT_RATIO_MIN = 1.07
    V16_DESERT_T_FLOOR = 294.08
    V16_DESERT_MAX_P_PA = 330.0
    V16_DESERT_ETA = 1.28
    V10_DESERT_SUB_FLOOR_K: float = 292.75
    V10_DESERT_SUB_END_H: float = 5.15
    V10_DESERT_SUB_REB_COEF: float = 0.48

    # Tropical pre-dawn + short-horizon pre-noon (`10:00-11:55`) TOU (`singapore_*`)
    V17_TROP_PEAK_MIN_K = 301.5
    V17_TROP_T_FLOOR = 294.75
    V17_TROP_MAX_P_PA = 220.0
    V17_TROP_ETA = 1.05
    V17_TROP_RATIO_MIN = 1.065
    V10_PRENOON_RATIO_MIN: float = 1.038
    V10_PRENOON_T_FLOOR: float = 294.95
    V10_PRENOON_MAX_P_PA: float = 220.0
    V10_PRENOON_ETA: float = 1.04

    def reset(self):
        super().reset()
        self._v10_ahu_reheat_step = np.full(max(1, int(self.num_ahus)), -99999, dtype=np.int64)
        self._v10_tou_active = False
        self._v10_tou_pmax = float(self.V16_DESERT_MAX_P_PA)
        self._v10_tou_floor_vec: np.ndarray | None = None
        self._v10_tou_safe_vec: np.ndarray | None = None
        self._v10_sub294_steps = 0
        self._v10_trop_pre_steps = 0
        self._v10_prenoon_steps = 0
        self._v10_sun_nf_steps = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > self.V10_NF_AHU_REHEAT_W:
                    self._v10_ahu_reheat_step[ai] = int(self.step_count)
        return act

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        ai = int(self.zone_ahu[group[0]])
        if (int(self.step_count) - int(self._v10_ahu_reheat_step[ai])) < self.V10_NF_AHU_COOLDOWN_STEPS:
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        # Mild cold-night guard so winter shoulder climates (`denver_3`, `phoenix_1`) never trigger reheat
        old_roi = self.V9_NF_ROI_NIGHT
        old_deep = self.V9_NF_ADAPTIVE_DEEP
        t_peak = self._peak_outside_est(out)
        if out < 285.5 and t_peak < 300.5:
            self.V9_NF_ADAPTIVE_DEEP = False
            if not self.plan_mode:
                self.V9_NF_ROI_NIGHT = 2.05
        try:
            # Bypass V9v14ExactStackPolicy's buggy building-wide 30h >2kW gate -> straight to V9v7 NF_Free_v2!
            res = super(V9v14ExactStackPolicy, self)._v9_try_night_flush(group, temperature, free, max_flow, outside)
            if res is not None:
                return res
            # Extended Sunday evening flush (`12 < rem_wk <= 16h`, free air pre-cooling before Monday!)
            if (
                self.V9_ENABLE_NIGHT_FLUSH
                and self.V9_NF_EVENING
                and (not self.plan_mode)
                and self.weekend
            ):
                rem_wk = float(self.step_meta.get("rem_to_start_h", 99.0))
                if 12.0 < rem_wk <= self.V10_NF_EVE_MAX_REM_H and t_peak >= self.V9_NF_MIN_PEAK_K:
                    old_rem = self.step_meta.get("rem_to_start_h", 99.0)
                    old_hr = self._cur_hour
                    self.step_meta["rem_to_start_h"] = 11.5
                    self._cur_hour = max(float(self.end_hour) + 0.1, old_hr)
                    try:
                        res2 = super(V9v14ExactStackPolicy, self)._v9_try_night_flush(
                            group, temperature, free, max_flow, outside
                        )
                    finally:
                        self.step_meta["rem_to_start_h"] = old_rem
                        self._cur_hour = old_hr
                    if res2 is not None:
                        self._v10_sun_nf_steps += 1
                    return res2
            return None
        finally:
            self.V9_NF_ROI_NIGHT = old_roi
            self.V9_NF_ADAPTIVE_DEEP = old_deep

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        self._v10_tou_active = False
        self._v10_tou_floor_vec = None
        self._v10_tou_safe_vec = None
        if has_heat or not np.isfinite(outside):
            return None
        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        # Never mechanically pre-cool when free outdoor economizer (`NF_Free`) is usable!
        if out_f < hi0 - 1.5:
            return None
        hour = float(self._cur_hour)
        t_peak = self._peak_outside_est(out_f)
        d_off = (
            self.off_prediction[group, 0]
            if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None)
            else d
        )

        # (A) Per-zone DesertDeep + pre-dawn sub-294K rebound-safe slab pre-cooling!
        if self.V16_DESERT_START_H <= hour < self.V16_DESERT_END_H:
            ok_day = (not self.weekend) or self.plan_mode or (float(self.step_meta.get("rem_to_start_h", 48.0)) <= 6.0)
            if ok_day and t_peak >= self.V16_DESERT_PEAK_MIN_K and (t_peak - out_f) >= self.V16_DESERT_SWING_MIN_K:
                is_sub = (not self.plan_mode) and (hour < self.V10_DESERT_SUB_END_H)
                if is_sub:
                    reb_steps = max(0.0, (float(self.start_hour) - 0.15 - hour) * 12.0)
                    safe_reb = np.clip(self.V10_DESERT_SUB_REB_COEF * np.maximum(d_off, 0.0) * reb_steps, 0.0, 1.40)
                    t_fl_vec = np.where(
                        d_off > 0.005,
                        np.maximum(self.V10_DESERT_SUB_FLOOR_K, lo0 + 0.16 - safe_reb),
                        lo0 + 0.45,
                    )
                    safe_vec = np.where(d_off > 0.005, np.maximum(self.V10_DESERT_SUB_FLOOR_K - 0.10, t_fl_vec - 0.12), lo0 + 0.05)
                else:
                    t_fl_vec = np.full(group.size, float(self.V16_DESERT_T_FLOOR), dtype=float)
                    safe_vec = np.full(group.size, lo0 + 0.04, dtype=float)
                elig = (t + d) > (t_fl_vec + 0.08)
                # Allow per-zone pre-cooling whenever >=1 zone is warm and no cool zone is below hard rebound floor
                hard_fl = (
                    np.full(group.size, lo0 + 0.03, dtype=float)
                    if self.plan_mode
                    else np.maximum(self.V10_DESERT_SUB_FLOOR_K - 0.15, lo0 - 0.02 - 0.48 * np.maximum(d_off, 0.0) * max(0.0, (float(self.start_hour) - 0.15 - hour) * 12.0))
                )
                if np.any(elig) and not np.any((t + d) < hard_fl):
                    t_fl_mean = float(np.mean(t_fl_vec[elig]))
                    t_fut = 0.30 * out_f + 0.70 * t_peak
                    c_now = self._elec_weight_at(int(hour))
                    c_fut = self._elec_weight_at(14)
                    phi_now = 1.0 + 0.30 * max(out_f - t_fl_mean, 0.0) / max(t_fl_mean - 285.0, 4.0)
                    phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
                    ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
                    if ratio >= self.V16_DESERT_RATIO_MIN:
                        v_per_w = self.V16_DESERT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
                        if v_per_w > (phi_now / 3.5) * 1.02:
                            sv = np.where(elig, v_per_w * (1000.0 / gain), 0.0)
                            self.TOU_T_FLOOR = t_fl_vec
                            self._v10_tou_active = True
                            self._v10_tou_pmax = float(self.V16_DESERT_MAX_P_PA)
                            self._v10_tou_floor_vec = t_fl_vec
                            self._v10_tou_safe_vec = safe_vec
                            if is_sub and float(np.min(t_fl_vec[elig])) < lo0 - 0.05:
                                self._v10_sub294_steps += 1
                            return sv

        # (B) Tropical hot-night pre-dawn (`01:30-05:55`, 16c -> 20c)
        if (not self.plan_mode) and (1.5 <= hour < float(self.start_hour) - 0.01):
            rem_h = float(self.step_meta.get("rem_to_start_h", 48.0))
            if ((not self.weekend) or rem_h <= 6.0) and t_peak >= self.V17_TROP_PEAK_MIN_K:
                t_fl_vec = np.full(group.size, float(self.V17_TROP_T_FLOOR), dtype=float)
                safe_vec = np.full(group.size, lo0 + 0.25, dtype=float)
                elig = (t + d) > (t_fl_vec + 0.08)
                if np.any(elig) and not np.any((t + d) < safe_vec):
                    t_fl_m = float(self.V17_TROP_T_FLOOR)
                    t_fut = 0.25 * out_f + 0.75 * t_peak
                    c_now = self._elec_weight_at(int(hour))
                    c_fut = self._elec_weight_at(14)
                    phi_now = 1.0 + 0.30 * max(out_f - t_fl_m, 0.0) / max(t_fl_m - 285.0, 4.0)
                    phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
                    ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
                    if ratio >= self.V17_TROP_RATIO_MIN:
                        v_per_w = self.V17_TROP_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.010)
                        if v_per_w > (phi_now / 3.5) * 1.02:
                            sv = np.where(elig, v_per_w * (1000.0 / gain), 0.0)
                            self.TOU_T_FLOOR = t_fl_vec
                            self._v10_tou_active = True
                            self._v10_tou_pmax = float(self.V17_TROP_MAX_P_PA)
                            self._v10_tou_floor_vec = t_fl_vec
                            self._v10_tou_safe_vec = safe_vec
                            self._v10_trop_pre_steps += 1
                            return sv

        # (C) Short-horizon occupied pre-noon TOU (`10:00-11:55`, right before `18c -> 20c` jump, <2h leakage!)
        if self.plan_mode and (not self._standby_all_off) and (10.0 <= hour < 11.95) and t_peak >= self.V17_TROP_PEAK_MIN_K:
            t_fl_vec = np.full(group.size, float(self.V10_PRENOON_T_FLOOR), dtype=float)
            safe_vec = np.full(group.size, lo0 + 0.28, dtype=float)
            elig = (t + d) > (t_fl_vec + 0.08)
            if np.any(elig) and not np.any((t + d) < safe_vec):
                t_fl_m = float(self.V10_PRENOON_T_FLOOR)
                t_fut = 0.25 * out_f + 0.75 * t_peak
                c_now = self._elec_weight_at(int(hour))
                c_fut = self._elec_weight_at(14)
                phi_now = 1.0 + 0.30 * max(out_f - t_fl_m, 0.0) / max(t_fl_m - 285.0, 4.0)
                phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
                ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
                if ratio >= self.V10_PRENOON_RATIO_MIN:
                    v_per_w = self.V10_PRENOON_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.008)
                    if v_per_w > (phi_now / 3.5) * 1.015:
                        sv = np.where(elig, v_per_w * (1000.0 / gain), 0.0)
                        self.TOU_T_FLOOR = t_fl_vec
                        self._v10_tou_active = True
                        self._v10_tou_pmax = float(self.V10_PRENOON_MAX_P_PA)
                        self._v10_tou_floor_vec = t_fl_vec
                        self._v10_tou_safe_vec = safe_vec
                        self._v10_prenoon_steps += 1
                        return sv
        return None

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        self._v10_tou_active = False
        self._v10_tou_floor_vec = None
        self._v10_tou_safe_vec = None
        try:
            res = super(V9v16DesertTOUPolicy, self)._b3_candidate_objectives(
                group, temperature, free, low, high, max_flow, outside, water
            )
            if self._v10_tou_active and self._v10_tou_floor_vec is not None:
                t_fl = self._v10_tou_floor_vec
                safe_vec = self._v10_tou_safe_vec
                p = res["pressure"]
                pred = res["predicted"]
                hi_p = p > self._v10_tou_pmax
                overcool = (
                    np.any(pred < safe_vec[None, :] - 0.05, axis=1)
                    if safe_vec is not None
                    else np.zeros(p.shape, dtype=bool)
                )
                strip = hi_p | overcool
                if np.any(strip):
                    t, d = temperature[group], free[group]
                    gain = np.maximum(self.theta[group, 5], 1e-6)
                    # Temporarily suppress counter increments while recomputing exact `sv`
                    s0, s1, s2 = self._v10_sub294_steps, self._v10_trop_pre_steps, self._v10_prenoon_steps
                    sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
                    self._v10_sub294_steps, self._v10_trop_pre_steps, self._v10_prenoon_steps = s0, s1, s2
                    if sv is not None:
                        csk = np.maximum(np.maximum(t + d, t_fl) - np.maximum(pred[strip], t_fl), 0.0)
                        obj = res["objective"].copy()
                        obj[strip] += (csk * sv).sum(axis=1)
                        res["objective"] = obj
            return res
        finally:
            self.TOU_T_FLOOR = old_fl

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ct_sub"] = int(self._v10_sub294_steps)
        d["ct_trop"] = int(self._v10_trop_pre_steps)
        d["ct_noon"] = int(self._v10_prenoon_steps)
        d["ct_sun"] = int(self._v10_sun_nf_steps)
        return d


# =============================================================================
# LEVER 4: Intra-Day Boiler Tank `w_g(h)` Arbitrage + Tight Margin + `12h` Pre-Coast
# =============================================================================
class V10TankTOUPreVacPolicy(V9v23ChampPolicy):
    """Strictly intra-day `69.7 kWh` boiler tank `w_g(h)` arbitrage + tight AdmTwin margin + `12h` pre-coast.

    Note: strictly intra-day tank arbitrage (drains back to ~310 K by 19:00) so zero energy is ever
    stranded overnight or on the final day of an episode!
      - Drain right before `06:00` (`w_g` drops `-2.31%`!) when non-starved (`dp < 10 bar`).
      - Drain right before `12:00` (`w_g` drops `-2.00%`!) when `obs_tw > drain_floor + 1.0`.
      - Charge toward `350 K` during `12:00-15:40` (daily minimum `w_g = 5.209e-6`, `-1.53%` vs `18h`!).
      - Aggressively drain `15:45-18:55` (`DRAIN_WINDOW_HOURS=4.5, ratio=0.64 Mon-Thu / 0.52 Fri`).
      - `PREHEAT_TANK_TARGET_K = 350.0` (up from `348.0`) on starved mornings (`dp >= 13.5 bar`).
      - Tighter steady deadband margin (`0.015 -> 0.003 K, gain 0.58 -> 0.22`) once `v13_adm.fitted`.
      - Causal `12:05-13:05` gentle pre-coast (`0.30 -> 1.15 K`) on `w==1` still-empty (`pv >= 0.990`) rooms!
    """

    name = "V10_TankTOU_PreVac"
    PREHEAT_TANK_TARGET_K = 350.0
    DRAIN_WINDOW_HOURS = 4.5
    V10_DRAIN_RATIO_WK: float = 0.64
    V10_DRAIN_RATIO_FRI: float = 0.52
    V10_TIGHT_BASE_K: float = 0.003
    V10_TIGHT_GAIN: float = 0.22
    V10_PREVAC_PVAC: float = 0.990
    V10_PREVAC_MIN_OUT_K: float = 258.0

    def reset(self):
        super().reset()
        self._tk_chg_steps = 0
        self._tk_predrain_steps = 0
        self._tk_prevac_z_steps = 0

    def _band(self, obs, t):
        old_b = self.STEADY_BASE_MARGIN_K
        old_g = self.STEADY_ERR_GAIN
        adm_ok = bool(self.v13_adm.fitted and self.step_count >= 120)
        if adm_ok:
            self.STEADY_BASE_MARGIN_K = self.V10_TIGHT_BASE_K
            self.STEADY_ERR_GAIN = self.V10_TIGHT_GAIN
        try:
            low, high, mode = super()._band(obs, t)
        finally:
            self.STEADY_BASE_MARGIN_K = old_b
            self.STEADY_ERR_GAIN = old_g

        if mode and (not self._standby_all_off):
            hr = float(self.step_meta.get("hour", 0.0))
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            # Extra tight steady margin on well-predicted zones after 06:30
            if adm_ok and hr >= self.start_hour + 0.5:
                act = ~self._v9_latched_mask
                tight_ok = act & ((self.prefit_err + 1.5 * self.prefit_std) < 0.060)
                if np.any(tight_ok):
                    low = np.where(tight_ok & (low > lo0 + 0.002), np.minimum(low, lo0 + 0.002), low)
                    high = np.where(tight_ok & (high < hi0 - 0.002), np.maximum(high, hi0 - 0.002), high)

            # Causal 12:05-13:05 never-arrived gentle pre-coast on `w == 1` rooms (`71%-96%` never occupied!)
            if (not self._v9_large_dense) and self.v9_hmm.w_slots == 1 and (12.08 <= hr < 13.08):
                cur_occ = max(0, int(round(float(self.step_meta.get("occ_total", 0.0)))))
                out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                if 0 < cur_occ < self.n_zones and out_now >= self.V10_PREVAC_MIN_OUT_K:
                    pv = self._v9_p_vac_now
                    en = self._v9_exp_n_now
                    rem_arr = max(0.0, (13.0 - hr) * 12.0)
                    # Gentle ramp: `0.25 K` at 12:05 -> `1.10 K` at 12:55; never latched so instant snap-back!
                    sb_k = float(np.clip(0.25 + 0.075 * (12.0 - rem_arr), 0.25, 1.10))
                    cand = (~self._v9_latched_mask) & (pv >= self.V10_PREVAC_PVAC) & (en <= 0.012)
                    if np.any(cand):
                        low = np.where(cand, np.minimum(low, lo0 - sb_k), low)
                        high = np.where(cand, np.maximum(high, hi0 + sb_k), high)
                        self._tk_prevac_z_steps += int(np.sum(cand))
            low, high = self._ordered_band(low, high)
        return low, high, mode

    def _water_target(self):
        old_r = self.DRAIN_ENERGY_RATIO
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        self.DRAIN_ENERGY_RATIO = self.V10_DRAIN_RATIO_FRI if is_fri else self.V10_DRAIN_RATIO_WK
        try:
            base_tw = super()._water_target()
        finally:
            self.DRAIN_ENERGY_RATIO = old_r

        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            return base_tw

        hr = float(self._cur_hour)
        obs_tw = (
            float(np.clip(self.water_target_observed, 310.0, 350.0))
            if np.isfinite(self.water_target_observed)
            else 340.0
        )
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.DRAIN_MAX_DP_BAR)) + 1.5))
        drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
        dp_now = float(np.max(q / (self.WATER_VALVE_CAPACITY * np.maximum(obs_tw - sa, 1.0))) ** 2)
        tot_q = float(self.eb_active_reheat_w)
        load_w = max(tot_q, float(self._ema_reheat_w))

        # 1) Pre-06:00 micro-drain (`05:20-05:55`, non-starved `dp < 10 bar`): avoid `-2.31%` peak `05h` gas!
        if (not self.plan_mode) and (not self.weekend) and (5.32 <= hr < 5.98):
            if dp_now < 10.0 and obs_tw > drain_floor + 2.0 and not (self._early_preheat_active and dp_now > 7.5):
                self._tk_predrain_steps += 1
                self.held_water_target = 310.0
                return 310.0

        # 2) Pre-12:00 drain (`11:05-11:55`): avoid `-2.00%` `11h -> 12h` gas weight drop!
        if self.plan_mode and (not self.weekend) and (11.08 <= hr < 11.98):
            if dp_now < 13.5 and obs_tw > drain_floor + 1.2:
                self._tk_predrain_steps += 1
                self.held_water_target = 310.0
                return 310.0

        # 3) Midday minimum-`w_g` tank charge (`12:00-15:45`): store up to 69.7 kWh at `5.209e-6` for `16-19h`!
        if self.plan_mode and (not self.weekend) and (12.0 <= hr < 15.75) and load_w >= 4500.0:
            wg_now = _gas_weight_hour(self, int(hr), False)
            wg_late = 0.35 * _gas_weight_hour(self, 16, False) + 0.35 * _gas_weight_hour(self, 17, False) + 0.30 * _gas_weight_hour(self, 18, False)
            rem_late_h = max(0.0, float(self.end_hour) - max(hr, 16.0))
            hold_h = max(0.5, 16.8 - hr)
            # Only charge what late-afternoon actually consumes (`0.72 * load_w * rem_late_h`, accounting for vacancies!)
            est_late_j = 0.72 * load_w * rem_late_h * 3600.0
            if (wg_late / wg_now) * math.exp(-hold_h / 278.6) > 1.002 and est_late_j > 0.0:
                need_dt = est_late_j / self.TANK_CAP_J_PER_K
                tgt_tw = float(np.clip(min(350.0, drain_floor + need_dt), base_tw, 350.0))
                if tgt_tw > base_tw + 0.5:
                    self._tk_chg_steps += 1
                    self.held_water_target = tgt_tw
                    self.maximum_water_target = max(self.maximum_water_target, tgt_tw)
                    return tgt_tw

        # 4) Boost to 350 K immediately whenever any zone is valve-dp stressed (`dp >= 13.5 bar`)
        if dp_now >= 13.5 and base_tw < 350.0:
            self.held_water_target = 350.0
            self.maximum_water_target = max(self.maximum_water_target, 350.0)
            return 350.0

        return base_tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["tk_chg"] = int(self._tk_chg_steps)
        d["tk_pre"] = int(self._tk_predrain_steps)
        d["tk_pvz"] = int(self._tk_prevac_z_steps)
        return d


V10_PROBE1_VARIANTS: dict[str, type] = {
    "V10_Base": V10BaseXrayPolicy,
    "V10_HeatDuty_Low": V10HeatDutyLowPolicy,
    "V10_HeatDuty_Deep": V10HeatDutyDeepPolicy,
    "V10_PontryaginPre": V10PontryaginPrePolicy,
    "V10_CoolTurbo": V10CoolTurboPolicy,
    "V10_TankTOU_PreVac": V10TankTOUPreVacPolicy,
}
