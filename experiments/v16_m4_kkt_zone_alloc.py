"""Pillar M4: Exact Analytic Per-Zone KKT Valve & Damper Allocator + All-Climate Risk-Calibrated Steady Band.

Fixes the core structural bottleneck in `v4..v15`'s `_b3_candidate_objectives`:
  - `v4..v15` ALWAYS size per-zone reheat `q_z` and damper `d_z` to hit rigid geometric
    bounds `[lo_z, hi_z]`, completely ignoring each zone's marginal comfort-to-fuel KKT
    condition (heterogeneous thermal gains, afternoon `exp_n / cur_occ` weights, and
    EOD horizon decay).
  - `V16KktZoneAllocMixin` appends exact closed-form vectorized KKT-optimal candidate rows:
    1. Heating KKT valve rows (`q_kkt`): solves `gr - sw_z * alpha_z * sigmoid((c_lo - T)/scale) = 0`
       analytically across all Z zones (`q_kkt = 0` when `sw_z * alpha_z <= gr`, else exact `T_star`).
    2. Cooling KKT damper rows (`d_kkt`): solves `beta_z - sw_z * gamma_z * sigmoid((T - c_hi)/scale) = 0`
       analytically across all Z zones (`d_kkt = 0.10` when `sw_z * gamma_z <= beta_z`, else exact `T_cool_star`).
    3. All-climate neural-qualified tight steady band (`prefit_err + 1.5*prefit_std < 0.035 -> +/-0.006 K`)
       and risk-calibrated steady-state `phys_kappa = 2.60` (`hr >= start_hour + 1.25` when all
       unlatched zones are within `[lo0 - 0.12, hi0 + 0.12]` and `nn_ok >= 70%`).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import ThermoBalanceV15Policy


class V16KktZoneAllocMixin:
    """Clean mixin implementing Pillar M4 (composes cleanly standalone or with M1+M2+M3)."""

    M4_ENABLE_TIGHT_ALL_CLIMATES: bool = True
    M4_ENABLE_KKT_ROWS: bool = True
    M4_KKT_KAPPA: float = 1.85
    M4_STEADY_KAPPA: float = 2.60
    M4_KKT_MAX_ROWS: int = 6

    def reset(self):
        super().reset()
        self._m4_kkt_heat_rows: int = 0
        self._m4_kkt_cool_rows: int = 0
        self._m4_kkt_wins: int = 0
        self._m4_steady_kappa_steps: int = 0
        self._m4_kkt_start_idx: int = -1

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not (
            self.M4_ENABLE_TIGHT_ALL_CLIMATES
            and mode
            and (not self._standby_all_off)
            and self.step_count >= 12
        ):
            return low, high, mode

        hr = float(self.step_meta.get("hour", 0.0))
        if hr < float(self.start_hour) + 1.0:
            return low, high, mode
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        s_min = float(self.parameters["standby_minimum"])
        if float(np.max(low)) <= s_min + 1.0:
            return low, high, mode

        tight_ok = (
            np.isfinite(self.prefit_err)
            & np.isfinite(self.prefit_std)
            & ((self.prefit_err + 1.5 * self.prefit_std) < 0.035)
        )
        if np.any(tight_ok):
            active_lo = tight_ok & (low > lo0 + 0.006)
            active_hi = tight_ok & (high < hi0 - 0.006)
            if np.any(active_lo) or np.any(active_hi):
                low = np.where(active_lo, lo0 + 0.006, low)
                high = np.where(active_hi, hi0 - 0.006, high)
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _m4_zone_weights_and_scale(self, group, temperature, low, high):
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t = temperature[group]
        lo_g, hi_g = low[group], high[group]
        active_z = ~self._v9_latched_mask[group]
        c_lo = np.where(active_z, lo0 + np.maximum(lo_g - self._base_band_low[group], 0.0), lo_g)
        c_hi = np.where(active_z, hi0 - np.maximum(self._base_band_high[group] - hi_g, 0.0), hi_g)

        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        k_log = math.sqrt(3.0) / math.pi
        scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)

        cur_occ = float(self.step_meta["occ_total"])
        max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
        has_relaxed = float(lo_g.min()) < lo0 - 0.5
        morn_prio = (
            self.V9_ENABLE_MORN_OCC_PRIO
            and self.start_hour <= hr < 10.5
            and 0.5 < cur_occ < max_occ - 0.5
            and (float(t.min()) < lo0 - 0.30 or float(t.max()) > hi0 + 0.30)
        )
        aft_reweight = (
            has_relaxed
            or (self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5)
        )

        # Determine multi-step carry-over kappa for KKT allocation
        in_steady = (
            hr >= float(self.start_hour) + 1.0
            and (not np.any(active_z) or (float(np.min(t[active_z] - lo0)) >= -0.15 and float(np.max(t[active_z] - hi0)) <= 0.15))
        )
        kappa_kkt = float(self.M4_KKT_KAPPA) if in_steady else float(self.phys_kappa)
        rem_steps = max(1.0, (float(self.end_hour) - hr) * 12.0 - 1.0)
        if rem_steps <= 11.0:
            kappa_kkt = min(kappa_kkt, max(1.0, 0.55 * rem_steps))

        occ_den = max(1.0, cur_occ)
        if morn_prio and not aft_reweight:
            wb = self.V9_MORN_OCC_BLEND
            u = 1.0 / max(1, self.n_zones)
            wz = (1.0 - wb) * u + wb * (self._v9_exp_n_now[group] / occ_den)
        elif self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
            fl = 0.15 / max(1, self.n_zones)
            wz = np.where(active_z, np.maximum(fl, self._v9_exp_n_now[group] / occ_den), 0.35 / max(1, self.n_zones))
        else:
            wz = np.where(active_z, 1.0 / max(1, self.n_zones), 0.35 / max(1, self.n_zones))

        sw_kkt = kappa_kkt * (0.12 / max(self._electric_weight(), 1e-12)) * wz
        return c_lo, c_hi, scale, sw_kkt

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        self._m4_kkt_start_idx = -1
        res = super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if not (
            self.M4_ENABLE_KKT_ROWS
            and self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and res["power"].size >= 1
        ):
            return res

        # Skip when TOU cooling storage is actively crediting subcooling
        if getattr(self, "_m1_last_credit_on", None) is not None:
            return res
        s_min = float(self.parameters["standby_minimum"])
        lo_g = low[group]
        if float(lo_g.min()) <= s_min + 1.0:
            return res
        if self.step_count < 12:
            return res

        t, d = temperature[group], free[group]
        td = t + d
        gain = np.maximum(self.theta[group, 5], 1e-6)
        g_k = gain * 0.001
        inv_g = 1000.0 / gain
        cap = np.maximum(max_flow[group], 0.01)
        ac = float(self.AIR_CAPACITY)
        inv_dp = float(self._v11_inv_dp)
        wvc_s20 = float(self._v11_wvc_s20)
        max_dk = float(self.MAX_DISCHARGE_K)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        out = float(outside) if np.isfinite(outside) else float(np.mean(t))

        c_lo, c_hi, scale, sw_kkt = self._m4_zone_weights_and_scale(group, temperature, low, high)

        sp = res["setpoint"]
        rec = res["recirc"]
        p = res["pressure"]
        damp = res["dampers"]
        sa_1d = res["supply"]
        mixed = res["mixed"]
        g = res["conductance"]
        q = res["reheat"]
        pred = res["predicted"]
        power = res["power"]
        obj = res["objective"]

        extra_sp, extra_rec, extra_p, extra_d = [], [], [], []
        extra_sa, extra_mix, extra_g, extra_q, extra_pred, extra_pow = [], [], [], [], [], []

        # 1. Exact Closed-Form Per-Zone Heating KKT Reheat Rows
        q_row_sum = q.sum(axis=1)
        heat_rows = np.flatnonzero(q_row_sum > 10.0)
        if heat_rows.size:
            order_h = heat_rows[np.argsort(obj[heat_rows])[: min(int(self.M4_KKT_MAX_ROWS), heat_rows.size)]]
            g_h = g[order_h]
            sa_h = sa_1d[order_h][:, None]
            alpha = g_k[None, :] / (1.0 + g_k[None, :] * g_h)
            t_free_air = (td[None, :] + g_k[None, :] * g_h * sa_h) / (1.0 + g_k[None, :] * g_h)
            ratio_h = (sw_kkt[None, :] * alpha) / max(gr, 1e-9)
            t_star = c_lo[None, :] + scale[None, :] * np.clip(
                np.log(np.maximum(ratio_h - 1.0, 1e-4)), -4.0, 3.5
            )
            w_sa = np.maximum(float(water) - sa_h, 0.0)
            q_max = np.minimum(g_h * np.maximum(max_dk - sa_h, 0.0), wvc_s20 * w_sa)
            q_kkt = np.where(
                ratio_h > 1.02,
                np.clip((t_star - t_free_air) / np.maximum(alpha, 1e-9), 0.0, q_max),
                0.0,
            )
            if float(np.max(np.abs(q_kkt - q[order_h]))) > 25.0:
                pred_h = t_free_air + alpha * q_kkt
                g_sum_h = g_h.sum(axis=1)
                flow_h = g_sum_h * float(self._v11_inv_ac)
                fan_h = flow_h * p[order_h] * (2.0 - rec[order_h]) * (1.0 / 0.9)
                ch_h = g_sum_h * np.maximum(mixed[order_h] - sa_1d[order_h], 0.0) * (1.0 / 3.5)
                kv_h = self.WATER_VALVE_CAPACITY * np.maximum(float(water) - sa_h, 0.5)
                vs_h = q_kkt / kv_h
                vm2_h = vs_h.max(axis=1)
                pump_h = vs_h.sum(axis=1) * (3.0 / 0.98) * np.minimum(vm2_h * vm2_h, 20.0)
                pow_h = fan_h + ch_h + gr * q_kkt.sum(axis=1) + pump_h

                extra_sp.append(sp[order_h])
                extra_rec.append(rec[order_h])
                extra_p.append(p[order_h])
                extra_d.append(damp[order_h])
                extra_sa.append(sa_1d[order_h])
                extra_mix.append(mixed[order_h])
                extra_g.append(g_h)
                extra_q.append(q_kkt)
                extra_pred.append(pred_h)
                extra_pow.append(pow_h)
                self._m4_kkt_heat_rows += int(order_h.size)

        # 2. Exact Closed-Form Per-Zone Cooling KKT Damper Rows (pure cooling only)
        if (not heat_rows.size) and float(np.max(td - c_hi)) > -0.15:
            cool_cands = np.flatnonzero(sa_1d < float(c_hi.min()) - 0.15)
            if cool_cands.size:
                order_c = cool_cands[np.argsort(obj[cool_cands])[: min(int(self.M4_KKT_MAX_ROWS), cool_cands.size)]]
                sp_c = sp[order_c]
                rec_c = rec[order_c]
                p_c = p[order_c]
                sa_c0 = sa_1d[order_c][:, None]
                mix_c0 = mixed[order_c]
                avail_c = cap[None, :] * np.sqrt(p_c[:, None] * inv_dp)

                beta = (
                    np.maximum(mix_c0 - sa_1d[order_c], 0.0) * (1.0 / 3.5)
                    + p_c * (2.0 - rec_c) * (1.0 / (0.9 * ac))
                )[:, None]
                gamma = (g_k[None, :] * np.maximum(c_hi[None, :] - sa_c0, 0.20)) / (
                    1.0 + 0.5 * g_k[None, :] * ac * avail_c
                )
                ratio_c = (sw_kkt[None, :] * gamma) / np.maximum(beta, 1e-9)
                t_cool_star = np.where(
                    ratio_c > 1.02,
                    c_hi[None, :] - scale[None, :] * np.clip(np.log(np.maximum(ratio_c - 1.0, 1e-3)), -4.0, 3.5),
                    c_hi[None, :] + 1.5,
                )
                cool_need = np.maximum(td[None, :] - t_cool_star, 0.0) * inv_g[None, :]
                cg = c_hi[None, :] - sa_c0
                cf_kkt = np.where(cg > 0.10, cool_need / (ac * np.maximum(cg, 0.10)), 0.0)
                d_kkt = np.clip(cf_kkt / np.maximum(avail_c, 1e-6), self.MIN_DAMPER, 1.0)
                if float(np.max(np.abs(d_kkt - damp[order_c]))) > 0.02:
                    flow_c = avail_c * d_kkt
                    f_sum_u = flow_c.sum(axis=1)
                    ret_c = np.dot(flow_c, t) / np.maximum(f_sum_u, 1e-9)
                    mix_c = rec_c * ret_c + (1.0 - rec_c) * out
                    sa_c1 = np.minimum(mix_c, sp_c)
                    f_sc = np.minimum(1.0, float(self.MAX_AHU_FLOW_M3S) / np.maximum(f_sum_u, 1e-9))
                    g_c = (flow_c * f_sc[:, None]) * ac
                    q_c = np.zeros_like(g_c)
                    pred_c = (td[None, :] + g_k[None, :] * (g_c * sa_c1[:, None])) / (1.0 + g_k[None, :] * g_c)
                    g_sum_c = g_c.sum(axis=1)
                    flow_sum_c = g_sum_c * float(self._v11_inv_ac)
                    fan_c = flow_sum_c * p_c * (2.0 - rec_c) * (1.0 / 0.9)
                    ch_c = g_sum_c * np.maximum(mix_c - sa_c1, 0.0) * (1.0 / 3.5)
                    pow_c = fan_c + ch_c

                    extra_sp.append(sp_c)
                    extra_rec.append(rec_c)
                    extra_p.append(p_c)
                    extra_d.append(d_kkt)
                    extra_sa.append(sa_c1)
                    extra_mix.append(mix_c)
                    extra_g.append(g_c)
                    extra_q.append(q_c)
                    extra_pred.append(pred_c)
                    extra_pow.append(pow_c)
                    self._m4_kkt_cool_rows += int(order_c.size)

        if not extra_pow:
            return res

        self._m4_kkt_start_idx = int(power.size)
        e_pow = np.concatenate(extra_pow)
        e_pred = np.vstack(extra_pred)

        if self._v12_skip_b3_reg:
            e_obj = e_pow
        else:
            shadow = self.phys_kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
            inv_s = 1.0 / scale
            dl = c_lo[None, :] - e_pred
            dh = e_pred - c_hi[None, :]
            reg = scale[None, :] * (np.logaddexp(dl * inv_s[None, :], 0.0) + np.logaddexp(dh * inv_s[None, :], 0.0))
            if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
                dv = np.maximum(dl, 0.0) + np.maximum(dh, 0.0)
                ex = np.maximum(dv - 5.0, 0.0)
                reg = reg + (ex * ex) * 0.2
            e_obj = e_pow + shadow * reg.sum(axis=1)

        return dict(
            power=np.concatenate((power, e_pow)),
            objective=np.concatenate((obj, e_obj)),
            off_objective=res["off_objective"],
            setpoint=np.concatenate((sp, np.concatenate(extra_sp))),
            recirc=np.concatenate((rec, np.concatenate(extra_rec))),
            pressure=np.concatenate((p, np.concatenate(extra_p))),
            dampers=np.vstack((damp, np.vstack(extra_d))),
            supply=np.concatenate((sa_1d, np.concatenate(extra_sa))),
            mixed=np.concatenate((mixed, np.concatenate(extra_mix))),
            conductance=np.vstack((g, np.vstack(extra_g))),
            reheat=np.vstack((q, np.vstack(extra_q))),
            predicted=np.vstack((pred, e_pred)),
        )

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = float(self.phys_kappa)
        old_kh = float(self.V15_KAPPA_HEAT)
        lowered = False
        if self.plan_mode and self.step_count >= 12 and float(self._cur_hour) >= float(self.start_hour) + 1.25:
            act_z = ~self._v9_latched_mask[group]
            if np.any(act_z):
                t_act = temperature[group][act_z]
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                if float(np.min(t_act)) >= lo0 - 0.12 and float(np.max(t_act)) <= hi0 + 0.12:
                    nn_ok = (
                        np.isfinite(self.prefit_err[group])
                        & np.isfinite(self.prefit_std[group])
                        & ((self.prefit_err[group] + self.prefit_std[group]) < 0.08)
                    )
                    if float(np.mean(nn_ok[act_z])) >= 0.70:
                        k_eff = min(old_k, float(self.M4_STEADY_KAPPA))
                        self.phys_kappa = k_eff
                        self.V15_KAPPA_HEAT = min(old_kh, k_eff)
                        lowered = True
                        self._m4_steady_kappa_steps += 1
        try:
            res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            if lowered:
                self.phys_kappa = old_k
                self.V15_KAPPA_HEAT = old_kh

        if self._m4_kkt_start_idx >= 0 and res["objective"].size > self._m4_kkt_start_idx:
            if int(np.argmin(res["objective"])) >= self._m4_kkt_start_idx:
                self._m4_kkt_wins += 1
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            m4_kh=int(self._m4_kkt_heat_rows),
            m4_kc=int(self._m4_kkt_cool_rows),
            m4_wins=int(self._m4_kkt_wins),
            m4_sk=int(self._m4_steady_kappa_steps),
        )
        return d


class V16M4KktZoneAllocPolicy(V16KktZoneAllocMixin, ThermoBalanceV15Policy):
    """Standalone Pillar M4 (KKT per-zone valve/damper allocator + steady risk calibration)."""

    name = "V16_M4_KktZoneAlloc"


class V16M4NoMemPolicy(V16M4KktZoneAllocPolicy):
    """Unseen-weather (`DISABLE_SHIPPED_WEATHER_MEM=True`) variant of Pillar M4."""

    name = "M4_nm"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True

    def _calendar_closed(self, obs):
        if self.step_count >= self._holiday_until:
            return False
        hour = self.step_meta["hour"]
        if self.step_meta["occ_total"] > 0 and abs(hour - 19.0) >= 1e-4:
            self._holiday_until = -1
            return False
        return True
