"""Phase 8B: Physically Grounded Multi-Zone Coupled-PDE Breakthrough Policies (`R*_nm`).

Built cleanly on top of `V16G1OptimalEconFlushNoMemPolicy` (`G1_nm`, `DISABLE_SHIPPED_WEATHER_MEM = True`),
using strictly Python `stdlib + numpy`, strictly causal online observations, and zero ID hardcoding:

  - `R1_nm` (`V16R1CoolPreTouCleanNoMemPolicy`):
      Eliminates 00:00-04:45 unoccupied mechanical TOU over-subcooling (`T_out > T_in`) and tightens
      unoccupied cooling prestart JIT (`B1_MAX_COOL_PRESTART_H = 4.25h`, with an un-shrunk extreme-heat
      guard up to `5.50h` when `excess >= 4.2 K` and `1.18 * k_cool >= rem_steps`) while preserving
      `G1_nm`'s `P = 200 Pa` free-OA night flush 100% intact. Captures Phase 8A's `-95..-101e-5`
      (`-6.9%`) cooling prestart breakthrough without `G2_nm`'s `c_scale=0.58` morning starvation.
  - `R2_nm` (`V16R2NeighborAssistNoMemPolicy`):
      Vectorized Fixed-`MIN_DAMPER` Partition/Doorway Neighbor Idle-Reheat Thermal Assist
      (`g_edge = 0.5 * g_iw + g_door >= 40 W/K`, unchanged AHU `(run, P, sp, rec)` and zero extra
      fan/cold-OA intake, gated strictly on genuinely coil-starved zones in cold winter `out < lo0 - 12 K`)
      + Per-AHU Latched Deep-Starved Prestart (fixes `280.08 K` 97-bounce unlatching bug)
      + Clean Prestart Sibling Cold-OA Depletion Pricing (`eta = 0.65`, zero `comfort_cost` discounting).
  - `R3_nm` (`V16R3TankAwareWinterCapNoMemPolicy`):
      Tank-Ramp-Aware 4-Node PDE Forward-Shooting Winter Prestart Cap strictly gated on Day-2+
      non-deep, empirically non-starved AHUs (`tier >= 2`), modeling exact `2.5 K/step` boiler tank
      warmup from observed `water_target_observed` plus adaptive `06:00` landing safety feedback,
      and extending safe Tier-2/3 prestart compression to moderate winter mornings (`out < 288 K`).
  - `R12_nm` (`R1 + R2`), `R13_nm` (`R1 + R3`), `R123_nm` (`R1 + R2 + R3`):
      Clean MRO-disjoint compositions.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from experiments.v16_phase4b_methods import V16G1OptimalEconFlushNoMemPolicy


# ==========================================================================
# Helper: Exact Kink-Capped Heating & Tank-Ramp-Aware 4-Node PDE Shooting
# ==========================================================================
def _kink_max_heat_w(
    policy, t_z: np.ndarray, out_z: np.ndarray, max_flow: np.ndarray, water_k: float
) -> np.ndarray:
    """Exact `vav.py` discharge-capped (`308.15 K`) & water-coil-kinked max net heating power (W)."""
    ac = float(policy.AIR_CAPACITY)
    max_dk = float(policy.MAX_DISCHARGE_K)
    wvc_s20 = float(policy.WATER_VALVE_CAPACITY) * math.sqrt(20.0)
    rec = float(policy.MAX_RECIRCULATION)
    t_grp = policy._group_temperature(t_z)
    sa = rec * t_grp + (1.0 - rec) * out_z
    q_water_max = wvc_s20 * np.maximum(water_k - sa, 0.0)
    f_kink = q_water_max / (ac * np.maximum(max_dk - sa, 0.5))
    f_opt = np.minimum(max_flow, f_kink)
    for grp in policy.groups:
        if grp.size:
            fs = float(np.sum(f_opt[grp]))
            if fs > float(policy.MAX_AHU_FLOW_M3S):
                f_opt[grp] *= float(policy.MAX_AHU_FLOW_M3S) / fs
    c_air = f_opt * ac
    q_coil = np.minimum(q_water_max, c_air * np.maximum(max_dk - sa, 0.0))
    return c_air * (sa - t_z) + q_coil


def _pde_shoot_heat_steps_tank_aware(
    policy,
    t_now: np.ndarray,
    out_z: np.ndarray,
    max_flow: np.ndarray,
    water_start_k: float,
    max_steps: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll calibrated 4-node PDE forward with realistic `2.5 K/step` boiler tank ramp."""
    pde = policy.v9_pde
    target_lo = float(policy.comfort_band[0]) + 0.08
    n_z = policy.n_zones
    k_zone = np.full(n_z, max_steps + 1, dtype=np.int32)
    already = t_now >= target_lo
    k_zone[already] = 0
    if np.all(already) or (pde.t_m is None) or (not pde.geom.valid):
        k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
        return k_zone, k_ahu

    (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
     g_iw, c_iw_r, inv_iw, g_door) = pde._rates
    eu, ev = pde.geom.edge_u, pde.geom.edge_v
    has_e = pde.e > 0
    c_air = pde.c_air_rate
    diag_n = np.zeros(n_z, dtype=np.float64)
    if has_e:
        g_e = g_iw + g_door
        np.add.at(diag_n, eu, g_e)
        np.add.at(diag_n, ev, g_e)
    denom = np.maximum(c_air + g_m_eff + g_ew_in + diag_n - g_ew_in * g_ew_in * inv_ew, 1e-6)

    ta = t_now.copy()
    tm = pde.t_m.copy()
    tew = pde.t_ew.copy()
    tiw = pde.t_iw.copy()
    tout = float(np.mean(out_z))
    q_int = pde.q_int_off
    tw = float(np.clip(water_start_k, 310.0, 350.0))
    tw_target = float(getattr(policy, "PREHEAT_TANK_TARGET_K", 345.0))

    for step in range(1, max_steps + 1):
        need = ta < target_lo + 0.05
        if not np.any(need):
            break
        tw = min(tw_target, tw + 2.5)  # 0.5 K/min * 5 min = 2.5 K/step boiler ramp
        q_max = _kink_max_heat_w(policy, ta, out_z, max_flow, tw)
        qh = np.where(need, q_max, 0.0)
        tew_rhs = (c_ew_r * tew + g_ew_out * tout) * inv_ew
        rhs = c_air * ta + g_m_eff * tm + g_ew_in * tew_rhs + qh + q_int
        if has_e:
            rhs += pde._fast_edge_sum(
                eu, ev,
                g_iw * tiw + g_door * ta[ev],
                g_iw * tiw + g_door * ta[eu],
            )
        t_next = np.clip(rhs / denom, ta - 4.0, ta + 4.0)
        tm = m_ret * tm + m_gain * t_next
        tew = (c_ew_r * tew + g_ew_in * t_next + g_ew_out * tout) * inv_ew
        if has_e:
            tiw = (c_iw_r * tiw + g_iw * (t_next[eu] + t_next[ev])) * inv_iw
        ta = t_next
        hit = (k_zone > max_steps) & (ta >= target_lo)
        if np.any(hit):
            k_zone[hit] = step
        if np.all(k_zone <= max_steps):
            break

    k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
    return k_zone, k_ahu


# ==========================================================================
# Pillar R1: Unoccupied Pre-04:45 Mechanical TOU Gate + Clean Cooling JIT
# ==========================================================================
class V16R1CoolPreTouCleanMixin:
    """Eliminates 00:00-04:45 unoccupied mechanical over-subcooling while guarding giant hot desert zones."""

    B1_MAX_COOL_PRESTART_H: float = 4.25
    R1_EXTREME_COOL_MAX_H: float = 5.50
    R1_EXTREME_EXCESS_K: float = 4.20
    R1_UNOCC_TOU_START_H: float = 4.75
    V9_DESERT_PRECOOL_MAX_H: float = 0.0
    B1_COOL_ARRIVAL_BUFFER_K: float = 0.08

    def reset(self):
        super().reset()
        self._r1_tou_blk: int = 0
        self._r1_ext_guard: int = 0

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if (not self.plan_mode) and float(self._cur_hour) < float(self.R1_UNOCC_TOU_START_H):
            self._r1_tou_blk += 1
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        # Extreme-heat guard for giant hot desert rooms (e.g. >301 K at 00:30): allow up to 5.5h ONLY if truly needed
        if (
            (not soon)
            and (float(self.B1_MAX_COOL_PRESTART_H) < rem_h <= float(self.R1_EXTREME_COOL_MAX_H))
            and np.all(np.isfinite(t))
        ):
            outside_z = np.array([
                self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                for i in self.outside_obs
            ])[self.zone_ahu]
            if np.any(np.isfinite(outside_z) & (outside_z >= self.B1_MIN_OUTSIDE_COOL_JIT_K)):
                max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
                k_cool, excess = self._first_law_cool_steps(t, outside_z, max_flow)
                rem_steps = max(1, int(round(rem_h * 12.0)))
                ext_urg = (excess >= float(self.R1_EXTREME_EXCESS_K)) & (1.18 * k_cool >= rem_steps)
                if np.any(ext_urg):
                    if self._standby_all_off or self.off_prediction is None:
                        self._standby_all_off = False
                        fd = self._free_drift(t, outside_z, False)
                        self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                        self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                    hi_goal = float(self.comfort_band[1]) - float(self.B1_COOL_ARRIVAL_BUFFER_K)
                    step_hi = np.maximum(hi_goal, t - 1.08 * excess / float(rem_steps))
                    high = np.where(ext_urg, np.minimum(high, step_hi), high)
                    self._r1_ext_guard += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(r1_tblk=int(self._r1_tou_blk), r1_ext=int(self._r1_ext_guard))
        return d


class V16R1CoolPreTouCleanNoMemPolicy(V16R1CoolPreTouCleanMixin, V16G1OptimalEconFlushNoMemPolicy):
    """Pillar R1 standalone on top of G1_nm."""

    name = "R1_nm"


# ==========================================================================
# Pillar R2: Vectorized Fixed-MIN_DAMPER Neighbor Idle-Reheat Thermal Assist
#            + Latched Deep-Starved Prestart + Prestart Sibling Depletion Pricing
# ==========================================================================
class V16R2NeighborAssistMixin:
    """Neighbor idle-reheat assist at unchanged MIN_DAMPER + latched deep prestart + sibling depl_pen."""

    R2_NBR_MIN_G_W_PER_K: float = 40.0
    R2_NBR_MIN_SCORE: float = 25.0
    R2_NBR_MAX_DAMP: float = 0.16
    R2_NBR_OUT_DELTA_K: float = 12.0
    R2_PRE_DEPL_ETA: float = 0.65

    def reset(self):
        super().reset()
        self._r2_deep_latched = np.zeros(self.num_ahus, dtype=bool)
        self._r2_nbr_steps: int = 0
        self._r2_dlat: int = 0
        self._r2_pdep: int = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode:
            self._r2_deep_latched[:] = False
            return low, high, mode

        hr = float(self.step_meta.get("hour", 0.0))
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if rem_h > 8.5 or soon or (not np.all(np.isfinite(t))):
            if rem_h > 8.5:
                self._r2_deep_latched[:] = False
            return low, high, mode

        # Latch deep prestart per AHU once triggered inside 4.0 < rem_h <= 7.5 (stops 97-bounce cycling!)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        if 4.0 < rem_h <= max(4.0, float(self.V9_STARVED_DEEP_PRE_H)):
            changed = False
            new_low = low.copy()
            req_raw = None
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if np.any(low[grp] > s_min + 1.0):
                    self._r2_deep_latched[ai] = True
                elif self._r2_deep_latched[ai]:
                    if req_raw is None:
                        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
                        rem_steps = max(1, int(round(rem_h * 12.0)))
                        target_lo = lo0 + 0.08
                    if float(np.max(deficit[grp])) >= 2.0:
                        alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 0.68)
                        max_lift = deficit[grp] / np.maximum(req_raw[grp], 0.5)
                        cap_floor = target_lo - 0.85 * max_lift * (rem_steps - 1.0)
                        st = np.minimum(target_lo, np.maximum(t[grp] + 1.05 * alpha_h * deficit[grp], cap_floor))
                        urg = deficit[grp] >= 1.5
                        if np.any(urg):
                            new_low[grp] = np.where(urg, np.maximum(new_low[grp], st), new_low[grp])
                            changed = True
                            self._r2_dlat += 1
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

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode or self._standby_all_off:
            return res
        s_min = float(self.parameters["standby_minimum"])
        if not np.any(low[group] > s_min + 1.0):
            return res
        out_f = float(outside)
        t = temperature[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        p = res["pressure"]
        q = res["reheat"]
        if math.isfinite(out_f) and out_f < inside - 4.0 and np.any(p > 210.0) and float(np.max(q)) > 20.0:
            hi0 = float(self.comfort_band[1])
            heat_reg = (t + free[group]) < (hi0 - 0.80)
            if np.any(heat_reg):
                cap = np.maximum(max_flow[group], 0.01)
                g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                g_exc = np.maximum(res["conductance"] - g_min200[None, :], 0.0)
                t_use = np.minimum(t, hi0 - 0.80)[None, :]
                q_strip = np.where((q <= 1.0) & heat_reg[None, :], g_exc * np.maximum(t_use - res["supply"][:, None], 0.0), 0.0)
                if float(np.max(q_strip)) > 5.0:
                    gr = self._gas_to_elec_ratio(self._cur_hour)
                    res["objective"] = res["objective"] + (float(self.R2_PRE_DEPL_ETA) * gr) * q_strip.sum(axis=1)
                    self._r2_pdep += 1
        return res

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ch = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not ch["run"]) or (not self.v9_geom.valid) or self.v9_pde.e <= 0:
            return ch
        if float(water) < 342.0:
            return ch
        out_f = float(outside)
        lo0 = float(self.comfort_band[0])
        if (not math.isfinite(out_f)) or (out_f >= lo0 - float(self.R2_NBR_OUT_DELTA_K)):
            return ch
        hr = float(self._cur_hour)
        if not (self.plan_mode or (3.5 <= hr < float(self.start_hour))):
            return ch

        s_min = float(self.parameters["standby_minimum"])
        t_all = temperature
        ref_lo = np.minimum(lo0, low)
        # Strictly target genuinely coil-starved cold zones (zero firing on mild non-starved Denver mornings!)
        deep_cold = t_all < (ref_lo - 0.85)
        if self._v9_ap_q:
            last_valves = self._v9_ap_q[-1]["valves"]
            sat_cold = (t_all < (ref_lo - 0.35)) & (last_valves >= 0.90)
        else:
            sat_cold = np.zeros(self.n_zones, dtype=bool)
        starved = (low > s_min + 1.0) & (deep_cold | sat_cold)
        if not np.any(starved):
            return ch

        # Vectorized O(E) neighbor thermal coupling score
        (_, _, _, _, _, _, _, g_iw, _, _, g_door) = self.v9_pde._rates
        g_edge = 0.5 * g_iw + g_door
        strong = g_edge >= float(self.R2_NBR_MIN_G_W_PER_K)
        if not np.any(strong):
            return ch
        eu = self.v9_geom.edge_u[strong]
        ev = self.v9_geom.edge_v[strong]
        ge = g_edge[strong]
        su = starved[eu]
        sv = starved[ev]
        wu = np.where(sv & (~su), ge * np.maximum(0.0, lo0 - t_all[ev]), 0.0)
        wv = np.where(su & (~sv), ge * np.maximum(0.0, lo0 - t_all[eu]), 0.0)
        nbr_score = np.bincount(eu, weights=wu, minlength=self.n_zones) + np.bincount(ev, weights=wv, minlength=self.n_zones)

        grp_scores = nbr_score[group]
        if not np.any(grp_scores > float(self.R2_NBR_MIN_SCORE)):
            return ch

        # Fixed-MIN_DAMPER idle reheat assist: AHU (run, P, sp, rec) and damper are 100% UNCHANGED!
        damp = np.asarray(ch["damper"], dtype=np.float64)
        g = np.asarray(ch["conductance"], dtype=np.float64)
        sa = np.asarray(ch["supply"], dtype=np.float64)
        q = np.asarray(ch["reheat"], dtype=np.float64).copy()
        t_g = temperature[group]
        d_g = free[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        wvc_s20 = float(self.WATER_VALVE_CAPACITY) * math.sqrt(20.0)
        max_dk = float(self.MAX_DISCHARGE_K)
        t_cap = min(float(self.comfort_band[1]) - 0.85, 296.15)

        elig = (
            (grp_scores > float(self.R2_NBR_MIN_SCORE))
            & (damp <= float(self.R2_NBR_MAX_DAMP))
            & (t_g < t_cap - 0.05)
        )
        if self.plan_mode:
            elig &= ~self._v9_latched_mask[group]
        idx_e = np.flatnonzero(elig)
        if not idx_e.size:
            return ch

        g_e = g[idx_e]
        sa_e = sa[idx_e]
        q_lim = np.minimum(g_e * np.maximum(max_dk - sa_e, 0.0), wvc_s20 * np.maximum(float(water) - sa_e, 0.0))
        gk_s = gain[idx_e] * 0.001
        q_tgt = (t_cap * (1.0 + gk_s * g_e) - (t_g[idx_e] + d_g[idx_e]) - gk_s * g_e * sa_e) / np.maximum(gk_s, 1e-6)
        q_new = np.clip(np.maximum(q[idx_e], q_tgt), q[idx_e], q_lim)
        dq = q_new - q[idx_e]
        add_m = dq > 50.0
        if np.any(add_m):
            sel = idx_e[add_m]
            q[sel] = q_new[add_m]
            self.eb_active_reheat_w += float(np.sum(dq[add_m]))
            self._r2_nbr_steps += int(sel.size)
            ch = dict(ch)
            ch["reheat"] = q
            active = np.isfinite(q) & np.isfinite(sa) & (q > 10.0)
            if np.any(active):
                self._active_q.append(q[active])
                self._active_sa.append(sa[active])
        return ch

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(r2_nbr=int(self._r2_nbr_steps), r2_dlat=int(self._r2_dlat), r2_pdep=int(self._r2_pdep))
        return d


class V16R2NeighborAssistNoMemPolicy(V16R2NeighborAssistMixin, V16G1OptimalEconFlushNoMemPolicy):
    """Pillar R2 standalone on top of G1_nm."""

    name = "R2_nm"


# ==========================================================================
# Pillar R3: Tank-Ramp-Aware 4-Node PDE Prestart Cap (Non-Starved AHUs Only)
#            + Moderate-Winter Safe Tier-2/3 Extension
# ==========================================================================
class V16R3TankAwareWinterCapMixin:
    """Tank-ramp-aware 4-node PDE winter prestart cap strictly gated on Day-2+ non-starved AHUs."""

    R3_MILD_MAX_OUT_K: float = 288.0
    R3_INIT_MULT: float = 1.32
    R3_MIN_MULT: float = 1.16
    R3_MAX_MULT: float = 1.75
    R3_CUSHION_STEPS: int = 5

    def reset(self):
        super().reset()
        self._r3_mult = np.full(self.num_ahus, float(self.R3_INIT_MULT), dtype=np.float64)
        self._r3_cap_steps: int = 0
        self._r3_mild_steps: int = 0

    def _band(self, obs, t):
        was_prev_mode = bool(self._v15_prev_mode)
        low, high, mode = super()._band(obs, t)

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        hr = float(self.step_meta.get("hour", 0.0))
        lo0 = float(self.comfort_band[0])

        # Day-2+ Tue-Fri 06:00 landing feedback for R3 safety multiplier & moderate-winter Tier-2/3
        if (
            mode
            and (not was_prev_mode)
            and (not self.weekend)
            and abs(hr - self.start_hour) < 0.15
            and self.step_count >= 288
            and (not self._v15_was_deep)
            and np.all(np.isfinite(t))
            and (not self._standby_all_off)
            and math.isfinite(out_now)
            and out_now < float(self.R3_MILD_MAX_OUT_K)
        ):
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                tier = self._v15_get_ahu_tier(ai)
                w_miss = float(np.max(lo0 - t[grp]))
                if w_miss > 0.12:
                    self._r3_mult[ai] = min(float(self.R3_MAX_MULT), float(self._r3_mult[ai]) + 0.16)
                elif w_miss < -0.15:
                    self._r3_mult[ai] = max(float(self.R3_MIN_MULT), float(self._r3_mult[ai]) - 0.04)
                if self.V15_COLD_WINTER_MAX_K <= out_now < float(self.R3_MILD_MAX_OUT_K):
                    if tier == 2 and w_miss > self.V15_T2_MISS_GROW_K:
                        self._v15_ahu_t2_tf[ai] = min(4.0, float(self._v15_ahu_t2_tf[ai]) + 0.75)
                    elif tier == 3:
                        if w_miss > self.V15_T3_MISS_BIG_K:
                            self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 3)
                        elif w_miss > self.V15_T3_MISS_SMALL_K:
                            self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 2)
                        elif w_miss < self.V15_T3_SHRINK_K:
                            self._v15_t3_steps[ai] = max(self.V15_T3_MIN_STEPS, int(self._v15_t3_steps[ai]) - 1)

        if (
            mode
            or self._standby_all_off
            or (not np.all(np.isfinite(t)))
            or self.step_count < 288
            or (not math.isfinite(out_now))
            or out_now >= float(self.R3_MILD_MAX_OUT_K)
        ):
            return low, high, mode

        # Never compress Monday / post-holiday deep cold-soaks!
        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        if is_deep:
            return low, high, mode

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = int(round(rem_h * 12.0)) if rem_h < 200.0 else 9999
        if not (6 < rem_steps <= 108):
            return low, high, mode

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if not np.any(low > s_min + 1.0):
            return low, high, mode

        new_low = low.copy()
        suppressed = False
        any_tank = False
        k_ahu = None
        req_raw = None

        for ai, grp in enumerate(self.groups):
            if not grp.size or (not np.any(low[grp] > s_min + 1.0)):
                continue
            tier = self._v15_get_ahu_tier(ai)
            if tier < 2 or self._is_bldg_or_ahu_starved_for_cut(ai):
                continue

            if out_now < self.V15_COLD_WINTER_MAX_K:
                # Cold winter Day-2+ non-starved AHU: tank-ramp-aware 4-node PDE forward shooting cap!
                if k_ahu is None:
                    out_z = np.array([
                        self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                        for i in self.outside_obs
                    ])[self.zone_ahu]
                    max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
                    obs_tw = (
                        float(self.water_target_observed)
                        if math.isfinite(float(getattr(self, "water_target_observed", float("nan"))))
                        else 315.0
                    )
                    _, k_ahu = _pde_shoot_heat_steps_tank_aware(
                        self, t, out_z, max_flow, obs_tw, max_steps=min(108, rem_steps + 6)
                    )
                trig = int(math.ceil(float(self._r3_mult[ai]) * float(k_ahu[ai]))) + int(self.R3_CUSHION_STEPS)
                if rem_steps > trig:
                    new_low[grp] = s_min
                    suppressed = True
                    self._r3_cap_steps += 1
                    if rem_steps <= trig + 5 and float(np.min(t[grp])) < lo0 - 0.5:
                        any_tank = True
            else:
                # Moderate winter (276 <= out < 288 K): clean Tier-2/3 V15 feedback cap
                if tier == 2:
                    cap_h = float(self._v15_ahu_t2_tf[ai])
                    if cap_h < 7.4 and rem_h > cap_h:
                        new_low[grp] = s_min
                        suppressed = True
                        self._r3_mild_steps += 1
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
                        self._r3_mild_steps += 1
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

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(r3_cap=int(self._r3_cap_steps), r3_mild=int(self._r3_mild_steps))
        return d


class V16R3TankAwareWinterCapNoMemPolicy(V16R3TankAwareWinterCapMixin, V16G1OptimalEconFlushNoMemPolicy):
    """Pillar R3 standalone on top of G1_nm."""

    name = "R3_nm"


# ==========================================================================
# Clean MRO-Disjoint Compositions
# ==========================================================================
class V16R12SynthNoMemPolicy(
    V16R1CoolPreTouCleanMixin,
    V16R2NeighborAssistMixin,
    V16G1OptimalEconFlushNoMemPolicy,
):
    """Composition: G1_nm + R1 (Clean Cooling JIT/TOU) + R2 (Neighbor Idle-Reheat + Latched Prestart)."""

    name = "R12_nm"


class V16R13SynthNoMemPolicy(
    V16R1CoolPreTouCleanMixin,
    V16R3TankAwareWinterCapMixin,
    V16G1OptimalEconFlushNoMemPolicy,
):
    """Composition: G1_nm + R1 (Clean Cooling JIT/TOU) + R3 (Tank-Aware Non-Starved Winter Cap)."""

    name = "R13_nm"


class V16R123SynthNoMemPolicy(
    V16R1CoolPreTouCleanMixin,
    V16R2NeighborAssistMixin,
    V16R3TankAwareWinterCapMixin,
    V16G1OptimalEconFlushNoMemPolicy,
):
    """Composition: G1_nm + R1 + R2 + R3."""

    name = "R123_nm"
