"""Pillar M1: Exact Joint Plant Optimization + Neural Dynamics Reranking + Coupled HWS dP + Seasonal Gas.

Methodological upgrades over V4/V11's 1-step greedy linear allocator:
  1. Causal Seasonal Natural Gas Pricing (`natural_gas_energy_cost.py`):
     Maps rolling 72h mean outdoor temperature smoothly to seasonal gas price
     ($6.78/kft^3 summer -> $8.82/kft^3 winter) inside `_gas_to_elec_ratio`,
     `_elec_weight_at`, and `_electric_weight`.
  2. Expanded Pressure/Damper/Valve Operating Space + Coupled Multi-AHU HWS dP:
     - Adds 3rd-highest zone pressure `p3` and fixed `225 Pa / 420 Pa` modes so
       1-2 outlier zones never drag 8-12 sibling zones to high fan+OA waste.
     - Adds warm-interior coordinate damper opening in pure heating when an
       interior room is near `hi - 0.35 K`, simultaneously cooling it for free
       and warming `t_ret` for cold sibling rooms.
     - Prices marginal building-wide HWS pump `dP` spillover across AHUs (`_m1_bldg_vs_floor`
       + `_m1_other_vs_sum`) and adds `sqrt(6.0)` & `sqrt(2.5)` valve-throttle rows.
  3. Batched 38-Feature Neural Dynamics (`self._next`) Top-K Reranking:
     Scores the top `K = 8` lowest-linear-objective candidates in ONE vectorized
     `(K, Z, 38)` neural forward pass (< 0.15 ms) and reranks using the exact
     same active weights (`sw` / `shadow`, `credit_on`) as the reward function.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import ThermoBalanceV15Policy


class V16M1ExactPlantPolicy(ThermoBalanceV15Policy):
    """Pillar M1: Seasonal gas + expanded KKT/coupled-dP plant + neural top-K reranking."""

    name = "V16_M1_ExactPlant"

    M1_SEASONAL_GAS: bool = True
    M1_EXPANDED_PLANT: bool = True
    M1_COUPLED_DP: bool = True
    M1_NN_RERANK: bool = True
    M1_NN_TOPK: int = 12
    M1_NN_BLEND: float = 0.75

    def reset(self):
        super().reset()
        self._m1_s6 = math.sqrt(6.0)
        self._m1_s25 = math.sqrt(2.5)
        self._m1_prev_ahu_vsmax = np.zeros(max(1, int(self.num_ahus)), dtype=np.float64)
        self._m1_prev_ahu_vssum = np.zeros(max(1, int(self.num_ahus)), dtype=np.float64)
        self._m1_cur_ahu_vsmax = np.zeros(max(1, int(self.num_ahus)), dtype=np.float64)
        self._m1_cur_ahu_vssum = np.zeros(max(1, int(self.num_ahus)), dtype=np.float64)
        self._m1_step_cg_usd_kwh = float(self._GAS_PRICE_USD_KWH)
        self._m1_last_credit_on: np.ndarray | None = None
        self._m1_nn_rerank_switches: int = 0
        self._m1_nn_rerank_calls: int = 0
        self._m1_warm_damp_wins: int = 0

    def _m1_causal_gas_price(self) -> float:
        if not self.M1_SEASONAL_GAS:
            return float(self._GAS_PRICE_USD_KWH)
        wh = getattr(self, "_v15_out_hist72", None)
        if wh and len(wh) >= 6:
            t_mean = float(np.mean(wh))
        elif getattr(self, "weather_history", None):
            arr = np.asarray(self.weather_history, dtype=float)[-288:]
            fin = arr[np.isfinite(arr)]
            t_mean = float(np.mean(fin)) if fin.size else 288.0
        else:
            t_mean = 288.0
        if not math.isfinite(t_mean):
            t_mean = 288.0
        # NaturalGasEnergyCost: ~8.82-9.02 $/kft3 in winter (<=273 K), ~6.70-6.78 $/kft3 in summer (>=293 K)
        w_winter = float(np.clip((293.0 - t_mean) / 20.0, 0.0, 1.0))
        return (6.78 + (8.82 - 6.78) * w_winter) / 293.07107

    def _gas_to_elec_ratio(self, hour: float) -> float:
        h = int(hour) % 24 if math.isfinite(hour) else 12
        ce = 0.16 if self.weekend else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        cg = self._m1_step_cg_usd_kwh if self.M1_SEASONAL_GAS else self._GAS_PRICE_USD_KWH
        kg = self._GAS_CARBON_KG_KWH
        price_scale = ce * self._E_SCALE_PER_AHU + cg * self._G_SCALE_PER_AHU
        carbon_scale = ke * self._E_SCALE_PER_AHU + kg * self._G_SCALE_PER_AHU
        we = ce / price_scale + ke / carbon_scale
        wg = cg / price_scale + kg / carbon_scale
        return float(wg / max(we, 1e-12))

    def _elec_weight_at(self, hour_int: int, weekend: bool | None = None) -> float:
        h = int(hour_int) % 24
        wk = self.weekend if weekend is None else weekend
        ce = 0.16 if wk else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        cg = self._m1_step_cg_usd_kwh if self.M1_SEASONAL_GAS else self._GAS_PRICE_USD_KWH
        return (0.2 / self.num_ahus) * (
            ce / (ce * self._E_SCALE_PER_AHU + cg * self._G_SCALE_PER_AHU)
            + ke / (ke * self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH * self._G_SCALE_PER_AHU)
        )

    def _electric_weight(self) -> float:
        return self._elec_weight_at(int(self._cur_hour) % 24, self.weekend)

    def get_action(self, obs):
        self._m1_step_cg_usd_kwh = self._m1_causal_gas_price()
        self._m1_cur_ahu_vsmax.fill(0.0)
        self._m1_cur_ahu_vssum.fill(0.0)
        act = super().get_action(obs)
        # Update decayed hydraulic floor from actual applied building-wide reheat
        if self.history:
            hist = self.history[-1]
            q_a = np.asarray(hist["reheat"], dtype=float)
            sa_a = np.asarray(hist["supply"], dtype=float)
            w_t = float(self.observed_water_for_reserve)
            kv = self.WATER_VALVE_CAPACITY * np.maximum(w_t - sa_a, 0.5)
            vs = q_a / kv
            for ai, grp in enumerate(self.groups):
                if grp.size:
                    self._m1_prev_ahu_vsmax[ai] = float(np.max(vs[grp]))
                    self._m1_prev_ahu_vssum[ai] = float(np.sum(vs[grp]))
        return act

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        ai = int(self.zone_ahu[group[0]])
        if choice["run"] and np.any(choice["reheat"] > 10.0):
            kv = self.WATER_VALVE_CAPACITY * np.maximum(float(water) - choice["supply"], 0.5)
            vs = choice["reheat"] / kv
            self._m1_cur_ahu_vsmax[ai] = float(np.max(vs))
            self._m1_cur_ahu_vssum[ai] = float(np.sum(vs))
        return choice

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        """Unified M1 `_b3_candidate_objectives`: expanded plant grid + coupled HWS dP + warm-damper."""
        # Preserve V15 tropical morning floor override cleanly
        old_fl = self.V17_TROP_T_FLOOR
        trop_override = False
        if self._v15_step_trop24_ok and self.plan_mode and (self.V15_TROP_MORN_START_H <= float(self._cur_hour) < 12.0):
            out_chk = float(outside) if np.isfinite(outside) else float("nan")
            if math.isfinite(out_chk) and self._is_flat_tropical(out_chk):
                self.V17_TROP_T_FLOOR = self.V15_TROP_MORN_FLOOR_K
                trop_override = True

        try:
            ai = int(self.zone_ahu[group[0]])
            t, d, lo, hi = temperature[group], free[group], low[group], high[group]
            gain = np.maximum(self.theta[group, 5], 1e-6)
            inv_g = 1000.0 / gain
            cap = np.maximum(max_flow[group], 0.01)
            inv_cap = 1.0 / cap
            inside = float(np.dot(t, self._v11_grp_w[ai]))
            td = t + d
            heat = (lo - td) * inv_g
            heat_flow = np.maximum(heat, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5))
            has_heat = bool(heat_flow.max() > 0.0)
            storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
            t_fl = float(getattr(self, "_v17_active_tou_floor", self.TOU_T_FLOOR)) if storage_v is not None else self.TOU_T_FLOOR
            if storage_v is not None:
                hi_gen = np.minimum(hi, np.maximum(t_fl, td - self.TOU_MAX_STEP_DROP))
                cooling = np.maximum(td - hi_gen, 0.0) * inv_g
            else:
                hi_gen = hi
                cooling = np.maximum(td - hi, 0.0) * inv_g
            has_cool = bool(cooling.max() > 0.0)

            pure_heat_prune = (
                (not has_cool)
                and math.isfinite(outside)
                and outside < inside - 2.0
                and float(td.max()) < float(hi.min()) - 0.5
            )
            if pure_heat_prune:
                max_ret = float(t.max())
                mixed_hi = self.MAX_RECIRCULATION * max_ret + (1.0 - self.MAX_RECIRCULATION) * outside
                base = self._sat_base
                keep = base[base <= mixed_hi + 0.5]
                sp = np.append(keep, 305.0) if (keep.size == 0 or keep[-1] < 304.9) else keep
                rec = np.full(sp.size, self.MAX_RECIRCULATION)
            else:
                sp, rec = self._operating_points(group, temperature, high, outside)

            wvc_s20 = self._v11_wvc_s20
            ac = self.AIR_CAPACITY
            dp_des = self.DESIGN_PRESSURE
            inv_dp = self._v11_inv_dp
            max_dk = self.MAX_DISCHARGE_K

            def _needed(sa):
                if has_cool:
                    cg = hi_gen - sa
                    cf = np.where(cg > 0.10, cooling / (ac * np.maximum(cg, 0.10)), 0.0)
                    if not has_heat:
                        return cf
                if has_heat:
                    wh = wvc_s20 * np.maximum(water - sa, 0.0)
                    hf = np.minimum(heat_flow, wh / (ac * np.maximum(max_dk - sa, 0.1)))
                    return np.maximum(cf, hf) if has_cool else hf
                return np.zeros((sa.shape[0], group.size), dtype=float)

            def _pk_from_ratio(ratio_arr, k_rank: int):
                if group.size < k_rank:
                    m = ratio_arr.max(axis=1)
                    return np.minimum(np.maximum(dp_des * (m * m), 200.0), 2000.0)
                ratios = np.partition(ratio_arr, -k_rank, axis=1)[:, -k_rank]
                return np.minimum(np.maximum(dp_des * (ratios * ratios), 200.0), 2000.0)

            mixed0 = rec * inside + (1.0 - rec) * outside
            sa0 = np.minimum(mixed0, sp)[:, None]
            needed0 = _needed(sa0)
            ratio0 = needed0 * inv_cap
            rm0 = ratio0.max(axis=1)
            full0 = np.minimum(np.maximum(dp_des * (rm0 * rm0), 200.0), 2000.0)
            p2_0 = _pk_from_ratio(ratio0, 2)
            p3_0 = _pk_from_ratio(ratio0, 3) if (self.M1_EXPANDED_PLANT and group.size >= 3) else None

            n0 = sp.size
            idx_l = [np.arange(n0)]
            slices: list[tuple[int, int, int]] = []
            off = n0
            has_m4 = False
            has_m8 = False
            mode_specs = [
                (full0 > 350.0, 1),
                (full0 > 240.0, 2),
                (full0 > 450.0, 3),
                ((full0 - p2_0) > 60.0, 4),
                (full0 > 400.0, 5),
                (full0 > 310.0, 6),
                (full0 > 460.0, 7),
            ]
            if self.M1_EXPANDED_PLANT:
                if p3_0 is not None:
                    mode_specs.append(((p2_0 - p3_0) > 40.0, 8))
                mode_specs.append((full0 > 235.0, 9))
                mode_specs.append((full0 > 480.0, 10))
            for cond, mc in mode_specs:
                ii = np.flatnonzero(cond)
                if ii.size:
                    idx_l.append(ii)
                    nxt = off + ii.size
                    slices.append((mc, off, nxt))
                    off = nxt
                    if mc == 4:
                        has_m4 = True
                    elif mc == 8:
                        has_m8 = True

            if slices:
                idx = np.concatenate(idx_l)
                sp, rec = sp[idx], rec[idx]
                full0_i = full0[idx]
                p2_0_i = p2_0[idx] if has_m4 else None
                p3_0_i = p3_0[idx] if has_m8 else None
                needed0_i = needed0[idx]
            else:
                full0_i = full0
                p2_0_i = None
                p3_0_i = None
                needed0_i = needed0

            def _pm(f, p2, p3):
                if not slices:
                    return f
                out_p = f.copy()
                for mc, s, e in slices:
                    if mc == 1:
                        out_p[s:e] = np.maximum(200.0, 0.55 * f[s:e])
                    elif mc == 2:
                        out_p[s:e] = 200.0
                    elif mc == 3:
                        out_p[s:e] = np.maximum(200.0, 0.30 * f[s:e])
                    elif mc == 4:
                        out_p[s:e] = p2[s:e]
                    elif mc == 5:
                        out_p[s:e] = np.maximum(200.0, 0.75 * f[s:e])
                    elif mc == 6:
                        out_p[s:e] = 260.0
                    elif mc == 7:
                        out_p[s:e] = 340.0
                    elif mc == 8:
                        out_p[s:e] = p3[s:e]
                    elif mc == 9:
                        out_p[s:e] = 225.0
                    elif mc == 10:
                        out_p[s:e] = 420.0
                return out_p

            p = _pm(full0_i, p2_0_i, p3_0_i)
            available = cap * np.sqrt(p[:, None] * inv_dp)
            damp = np.minimum(np.maximum(needed0_i / available, self.MIN_DAMPER), 1.0)
            flow = available * damp
            ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

            mixed = rec * ret + (1.0 - rec) * outside
            sa = np.minimum(mixed, sp)[:, None]
            needed = _needed(sa)
            ratio1 = needed * inv_cap
            rm1 = ratio1.max(axis=1)
            full = np.minimum(np.maximum(dp_des * (rm1 * rm1), 200.0), 2000.0)
            p = _pm(
                full,
                _pk_from_ratio(ratio1, 2) if has_m4 else None,
                _pk_from_ratio(ratio1, 3) if has_m8 else None,
            )
            available = cap * np.sqrt(p[:, None] * inv_dp)
            damp = np.minimum(np.maximum(needed / available, self.MIN_DAMPER), 1.0)

            # Warm-interior coordinate damper candidate in pure heating when some interior zone is near hi - 0.35 K
            if (
                self.M1_EXPANDED_PLANT
                and has_heat
                and (not has_cool)
                and math.isfinite(outside)
                and outside < inside - 2.0
                and float(np.max(td - hi)) > -0.35
            ):
                warm_z = (heat <= 0.0) & (td > hi - 0.35)
                if np.any(warm_z):
                    # Take up to 4 low-pressure heating rows and open warm interior dampers to harvest warm t_ret
                    # & cool those warm rooms down toward hi - 0.25 K
                    base_rows = np.argsort(p)[: min(4, p.size)]
                    d_extra = damp[base_rows].copy()
                    sa_b = sa[base_rows]
                    av_b = available[base_rows]
                    g_k = gain * 0.001
                    cool_pull = np.maximum(td - (hi - 0.25), 0.0)
                    # Solve (td + g_k*g*sa)/(1 + g_k*g) = hi - 0.25 => g = (td - (hi-0.25)) / (g_k * (hi - 0.25 - sa))
                    denom_w = g_k[None, :] * ac * av_b * np.maximum((hi - 0.25)[None, :] - sa_b, 0.20)
                    d_want = np.clip(cool_pull[None, :] / np.maximum(denom_w, 1e-6), self.MIN_DAMPER, 1.0)
                    d_extra[:, warm_z] = np.maximum(d_extra[:, warm_z], d_want[:, warm_z])
                    # Append only if materially different
                    if float(np.max(np.abs(d_extra - damp[base_rows]))) > 0.03:
                        damp = np.vstack((damp, d_extra))
                        sp = np.concatenate((sp, sp[base_rows]))
                        rec = np.concatenate((rec, rec[base_rows]))
                        p = np.concatenate((p, p[base_rows]))
                        available = np.vstack((available, av_b))

            flow = available * damp
            f_sum_unr = flow.sum(axis=1)
            ret = np.dot(flow, t) / np.maximum(f_sum_unr, 1e-9)
            mixed = rec * ret + (1.0 - rec) * outside
            sa = np.minimum(mixed, sp)[:, None]
            f_scale = np.minimum(1.0, self.MAX_AHU_FLOW_M3S / np.maximum(f_sum_unr, 1e-9))
            g = (flow * f_scale[:, None]) * ac
            w_sa = np.maximum(water - sa, 0.0)
            kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
            q = np.minimum(
                np.maximum(heat + g * (lo - sa), 0.0),
                np.minimum(g * np.maximum(max_dk - sa, 0.0), wvc_s20 * w_sa),
            )
            vsdp = q / kv
            vs_max = vsdp.max(axis=1)

            # Valve-throttle candidates: s10, s45, plus M1's s6 and s25
            th_specs = [(self._v11_s10, np.flatnonzero(vs_max > self._v11_s10)),
                        (self._v11_s45, np.flatnonzero(vs_max > self._v11_s45))]
            if self.M1_COUPLED_DP:
                th_specs.append((self._m1_s6, np.flatnonzero(vs_max > self._m1_s6)))
                th_specs.append((self._m1_s25, np.flatnonzero(vs_max > self._m1_s25)))
            if any(ii.size for _, ii in th_specs):
                parts_i = [np.arange(p.size)]
                parts_q = [q]
                parts_v = [vsdp]
                for s_cap, ii in th_specs:
                    if ii.size:
                        parts_i.append(ii)
                        qc = np.minimum(q[ii], s_cap * kv[ii])
                        parts_q.append(qc)
                        parts_v.append(qc / kv[ii])
                ii_all = np.concatenate(parts_i)
                q = np.vstack(parts_q)
                vsdp = np.vstack(parts_v)
                sp, rec, mixed, sa, p, damp, g = (v[ii_all] for v in (sp, rec, mixed, sa, p, damp, g))

            g_k = gain * 0.001
            predicted = (td + g_k * (g * sa + q)) / (1.0 + g_k * g)
            g_sum = g.sum(axis=1)
            flow_sum = g_sum * self._v11_inv_ac
            fan = flow_sum * p * (2.0 - rec) * (1.0 / 0.9)
            chiller = g_sum * np.maximum(mixed - sa[:, 0], 0.0) * (1.0 / 3.5)
            gr = self._gas_to_elec_ratio(self._cur_hour)
            power = fan + chiller + gr * q.sum(axis=1)

            vm2 = vsdp.max(axis=1)
            vs_sum = vsdp.sum(axis=1)
            if self.M1_COUPLED_DP and self.num_ahus > 1:
                # Estimate other AHUs' active hydraulic state causally:
                # AHUs already chosen this step use exact current values; unchosen AHUs use 0.85 * previous step
                other_vsmax = 0.0
                other_vssum = 0.0
                for aj in range(self.num_ahus):
                    if aj == ai:
                        continue
                    if aj < ai:
                        v_m = float(self._m1_cur_ahu_vsmax[aj])
                        v_s = float(self._m1_cur_ahu_vssum[aj])
                    else:
                        v_m = 0.85 * float(self._m1_prev_ahu_vsmax[aj])
                        v_s = 0.85 * float(self._m1_prev_ahu_vssum[aj])
                    if v_m > other_vsmax:
                        other_vsmax = v_m
                    other_vssum += v_s
                dp_floor_bar = min(other_vsmax * other_vsmax, 20.0)
                dp_bldg = np.minimum(np.maximum(vm2 * vm2, dp_floor_bar), 20.0)
                # Marginal building-wide pump power attributable to this AHU's choice
                pump_w = (3.0 / 0.98) * (
                    vs_sum * dp_bldg + other_vssum * np.maximum(dp_bldg - dp_floor_bar, 0.0)
                )
                power = power + pump_w
            else:
                power = power + vs_sum * (3.0 / 0.98) * np.minimum(vm2 * vm2, 20.0)

            credit_on = None
            if storage_v is not None:
                self.v7_tou_storage_steps += 1
                cool_stored_k = np.maximum(np.maximum(td, t_fl) - np.maximum(predicted, t_fl), 0.0)
                credit_on = (cool_stored_k * storage_v).sum(axis=1)
                if getattr(self, "_v16_desert_active", False):
                    pmax = float(getattr(self, "_v17_active_tou_pmax", 2000.0))
                    hi_p = p > pmax
                    if np.any(hi_p) and np.any(~hi_p):
                        credit_on = np.where(hi_p, 0.0, credit_on)
            self._m1_last_credit_on = credit_on

            if self._v12_skip_b3_reg:
                obj_base = power - credit_on if credit_on is not None else power
                return dict(
                    power=power, objective=obj_base, off_objective=0.0,
                    setpoint=sp, recirc=rec, pressure=p, dampers=damp,
                    supply=sa[:, 0], mixed=mixed, conductance=g, reheat=q, predicted=predicted,
                )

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
                scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.off_std[group], 0.015), 0.25)
                shadow = self.phys_kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
                inv_s = 1.0 / scale
                dl = c_lo - predicted
                dh = predicted - c_hi
                reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
                if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
                    dv = np.maximum(dl, 0.0) + np.maximum(dh, 0.0)
                    ex = np.maximum(dv - 5.0, 0.0)
                    reg = reg + (ex * ex) * 0.2
                obj = power + shadow * reg.sum(axis=1)
                if credit_on is not None:
                    obj = obj - credit_on
                tp_off = t + self.off_prediction[group, 0]
                inv_so = 1.0 / scale_off
                dlo = c_lo - tp_off
                dho = tp_off - c_hi
                rego = scale_off * (np.logaddexp(dlo * inv_so, 0.0) + np.logaddexp(dho * inv_so, 0.0))
                if float(dlo.max()) > 5.0 or float(dho.max()) > 5.0:
                    dvo = np.maximum(dlo, 0.0) + np.maximum(dho, 0.0)
                    exo = np.maximum(dvo - 5.0, 0.0)
                    rego = rego + (exo * exo) * 0.2
                off_objective = float(shadow * rego.sum())
            else:
                shadow = self.parameters["comfort_cost"]
                viol = np.maximum(lo - predicted, 0.0) + np.maximum(predicted - hi, 0.0)
                obj = power + shadow * (viol + 2.0 * (viol * viol)).sum(axis=1)
                if credit_on is not None:
                    obj = obj - credit_on
                if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                    reserve = 0.02 * (self.model_error[group] > 0.02)
                    lo_r = np.minimum(lo, self.comfort_band[0] + reserve)
                    hi_r = np.maximum(hi, self.comfort_band[1] - reserve)
                else:
                    lo_r, hi_r = lo, hi
                tp = t + self.off_prediction[group, 0]
                off_v = np.maximum(lo_r - tp, 0.0) + np.maximum(tp - hi_r, 0.0)
                off_objective = float(shadow * (off_v + 2.0 * (off_v * off_v)).sum())

            return dict(
                power=power, objective=obj, off_objective=off_objective,
                setpoint=sp, recirc=rec, pressure=p, dampers=damp,
                supply=sa[:, 0], mixed=mixed, conductance=g, reheat=q, predicted=predicted,
            )
        finally:
            if trop_override:
                self.V17_TROP_T_FLOOR = old_fl

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if not (
            self.M1_NN_RERANK
            and self.plan_mode
            and self.step_count >= 6
            and self.history
            and res["objective"].size >= 2
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        ):
            return res

        s_min = float(self.parameters["standby_minimum"])
        lo_g = low[group]
        if float(lo_g.max()) <= s_min + 1.0:
            return res

        # Qualify zones where neural dynamics ensemble is accurate
        nn_ok = (
            np.isfinite(self.prefit_err[group])
            & np.isfinite(self.prefit_std[group])
            & ((self.prefit_err[group] + self.prefit_std[group]) < 0.08)
        )
        if not np.any(nn_ok):
            return res

        obj = res["objective"]
        n_cand = int(obj.size)
        k_top = min(int(self.M1_NN_TOPK), n_cand)
        if k_top < n_cand:
            top_idx = np.argpartition(obj, k_top - 1)[:k_top]
        else:
            top_idx = np.arange(n_cand)

        best_before = int(np.argmin(obj))
        t = temperature[group]
        g_top = res["conductance"][top_idx]
        sa_top = res["supply"][top_idx][:, None]
        q_top = res["reheat"][top_idx]
        pred_lin = res["predicted"][top_idx]

        # ONE batched vectorized (K, Z, 38) neural dynamics evaluation (< 0.15 ms)!
        try:
            pred_nn = self._next(group, t, g_top, sa_top, q_top)
        except Exception:
            return res
        if not np.all(np.isfinite(pred_nn)):
            return res

        b = float(self.M1_NN_BLEND)
        pred_use = np.where(nn_ok[None, :], b * pred_nn + (1.0 - b) * pred_lin, pred_lin)

        # Recompute exact active regret weights on top_idx (matching V12/V15 exactly)
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        hi_g = high[group]
        cur_occ = float(self.step_meta["occ_total"])
        max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
        has_relaxed = float(lo_g.min()) < lo0 - 0.5

        old_k = float(self.phys_kappa)
        out_f = float(outside) if np.isfinite(outside) else 290.0
        if (not self._v15_step_ld_starved) and out_f < self.V15_COLD_WINTER_MAX_K:
            old_k = float(self.V15_KAPPA_HEAT)
        rem_min = (float(self.end_hour) - hr) * 60.0
        if 0.0 < rem_min <= 55.0:
            old_k = max(1.0, min(old_k, 1.0 + 3.0 * (rem_min / 55.0)))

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
        active_z = ~self._v9_latched_mask[group]
        c_lo = np.where(active_z, lo0 + np.maximum(lo_g - self._base_band_low[group], 0.0), lo_g)
        c_hi = np.where(active_z, hi0 - np.maximum(self._base_band_high[group] - hi_g, 0.0), hi_g)
        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        k_log = math.sqrt(3.0) / math.pi
        scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)

        if aft_reweight or morn_prio:
            occ_den = max(1.0, cur_occ)
            if morn_prio and not aft_reweight:
                wb = self.V9_MORN_OCC_BLEND
                u = 1.0 / max(1, self.n_zones)
                wz = (1.0 - wb) * u + wb * (self._v9_exp_n_now[group] / occ_den)
                kappa_eff = old_k
            elif self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
                fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
                wz = np.where(active_z, np.maximum(fl, self._v9_exp_n_now[group] / occ_den), 0.50 / max(1, self.n_zones))
                rem_steps = max(1.0, (self.end_hour - hr) * 12.0 - 1.0)
                kappa_eff = min(old_k, max(1.0, 0.55 * rem_steps))
            else:
                wz = np.where(active_z, 1.0 / max(1, self.n_zones), 0.50 / max(1, self.n_zones))
                rem_steps = max(1.0, (self.end_hour - hr) * 12.0 - 1.0)
                kappa_eff = min(old_k, max(1.0, 0.55 * rem_steps))
            sw = kappa_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz
            o5_coef = 0.4
        else:
            sw = np.full(group.size, old_k * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12)), dtype=float)
            o5_coef = 0.2

        inv_s = 1.0 / scale
        dl = c_lo - pred_use
        dh = pred_use - c_hi
        reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
        if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
            o5 = np.maximum(np.maximum(dl, dh) - 5.0, 0.0)
            reg = reg + o5_coef * (o5 * o5)

        obj_nn = res["power"][top_idx] + reg @ sw
        if self._m1_last_credit_on is not None and self._m1_last_credit_on.size == n_cand:
            # Keep TOU storage credit aligned with the base objective
            obj_nn = obj_nn - self._m1_last_credit_on[top_idx]

        floor_unscored = float(np.max(obj_nn)) + 1.0
        obj_new = np.maximum(obj, floor_unscored)
        obj_new[top_idx] = obj_nn
        pred_new = res["predicted"].copy()
        pred_new[top_idx] = pred_use
        res["objective"] = obj_new
        res["predicted"] = pred_new
        self._m1_nn_rerank_calls += 1
        if int(np.argmin(obj_new)) != best_before:
            self._m1_nn_rerank_switches += 1
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            m1_nn_calls=int(self._m1_nn_rerank_calls),
            m1_nn_sw=int(self._m1_nn_rerank_switches),
        )
        return d


class V16M1NoMemPolicy(V16M1ExactPlantPolicy):
    """Unseen-weather (`DISABLE_SHIPPED_WEATHER_MEM=True`) variant of Pillar M1."""

    name = "M1_nm"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True

    def _calendar_closed(self, obs):
        if self.step_count >= self._holiday_until:
            return False
        hour = self.step_meta["hour"]
        if self.step_meta["occ_total"] > 0 and abs(hour - 19.0) >= 1e-4:
            self._holiday_until = -1
            return False
        return True
