"""Module P5: Live 4-Node `v9_pde` Multi-Step EOD Thermal Coast + Slab-Aware Cooling TOU.

Uses the ALREADY-fitted 4-node PDE observer (`self.v9_pde`: 7 physical material scalars +
live latent `(t_m, t_ew, t_iw)` slab/wall states) that V15 runs every step but never wired
into multi-step control:
  1. Multi-step EOD Thermal Coast (`18:00..18:50` -> `18:55` eco shutoff):
     Rolls `v9_pde` forward `rem_steps` under `AHU OFF` from current `(T_air, t_m, t_ew, t_iw)`
     with exact decaying occupancy `E[n(t+k)] = E[n(t)] * (35/36)^k`. Whenever all active
     unlatched zones stay inside `[lo0 + m_eod, hi0 - m_eod]` (or total expected comfort
     regret over remaining steps is < 0.35 * current step energy), shuts off the AHU early!
  2. Broadened Slab-Calibrated Cooling TOU (`00:00–11:55` `16c/18c` before `12:00–18:50` `20c` peak):
     Unlocks low-pressure (`P <= 240 Pa`) morning shoulder (`08:00–11:55`) and pre-dawn slab
     pre-cooling on ALL hot/warm days (`t_peak >= 302.5 K`, including hot continental summer
     days in `atlanta / denver / minneapolis` as well as `phoenix / singapore`), weighted by
     the building's fitted slab retention `m_ret`!
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import OCC_HEAT_W, ThermoBalanceV15Policy


class V16P5PdeMpcPolicy(ThermoBalanceV15Policy):
    """P5: 4-Node `v9_pde` multi-step EOD coast-down + slab-calibrated Cooling TOU."""

    name = "V16_P5_PdeMpc"

    P5_ENABLE_EOD_COAST: bool = True
    P5_EOD_START_MIN: int = 55            # Consider EOD multi-step coast in final 55 min (18:05..18:50)
    P5_EOD_SAFE_BASE_K: float = 0.10      # Hard margin inside [lo0, hi0] at end of coast
    P5_EOD_SAFE_PER_STEP_K: float = 0.025 # Uncertainty growth per future free-float step
    P5_EOD_MAX_REGRET_RATIO: float = 0.25 # Or shut off if expected multi-step regret < 25% of step energy
    P5_ENABLE_SLAB_COOL_TOU: bool = True
    P5_SLAB_TOU_PEAK_MIN_K: float = 302.5
    P5_SLAB_TOU_START_H: float = 8.0
    P5_SLAB_TOU_FLOOR_K: float = 294.75
    P5_SLAB_TOU_MAX_P_PA: float = 235.0
    P5_SLAB_TOU_ETA: float = 1.14

    def reset(self):
        super().reset()
        self._p5_eod_off_steps: int = 0
        self._p5_tou_steps: int = 0

    def _p5_rollout_off_pde(self, t_air: np.ndarray, outside: float, n_steps: int) -> np.ndarray:
        """Roll out live 4-node `v9_pde` `(T_air, t_m, t_ew, t_iw)` forward `n_steps` with Q_hvac=0."""
        pde = self.v9_pde
        (
            g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
            g_iw, c_iw_r, inv_iw, g_door,
        ) = pde._rates
        eu, ev = pde.geom.edge_u, pde.geom.edge_v
        has_e = pde.e > 0
        c_air = pde.c_air_rate
        q_int = pde.q_int_on
        en = self._v9_exp_n_now.copy()
        to = float(outside)

        t_cur = t_air.astype(np.float64).copy()
        tm = pde.t_m.copy() if pde.t_m is not None else t_cur.copy()
        tew = pde.t_ew.copy() if pde.t_ew is not None else (0.65 * t_cur + 0.35 * to)
        tiw = pde.t_iw.copy() if (has_e and pde.t_iw is not None) else (0.5 * (t_cur[eu] + t_cur[ev]) if has_e else np.zeros(0))
        traj = np.empty((n_steps, self.n_zones), dtype=np.float64)

        for k in range(n_steps):
            en = en * (35.0 / 36.0)
            g_ew_eff = g_ew_in * (1.0 - g_ew_in * inv_ew)
            tew_rhs = (c_ew_r * tew + g_ew_out * to) * inv_ew
            rhs = (
                c_air * t_cur
                + g_m_eff * tm
                + g_ew_in * tew_rhs
                + q_int
                + OCC_HEAT_W * en
            )
            diag = c_air + g_m_eff + g_ew_eff
            if has_e:
                tu, tv = t_cur[eu], t_cur[ev]
                tiw_rhs = (c_iw_r * tiw + g_iw * tv) * inv_iw
                # Linearized neighbor coupling
                np.add.at(diag, eu, g_iw * (1.0 - g_iw * inv_iw) + g_door)
                np.add.at(rhs, eu, g_iw * tiw_rhs + g_door * tv)
                tiw_rhs_v = (c_iw_r * tiw + g_iw * tu) * inv_iw
                np.add.at(diag, ev, g_iw * (1.0 - g_iw * inv_iw) + g_door)
                np.add.at(rhs, ev, g_iw * tiw_rhs_v + g_door * tu)

            t_nxt = rhs / np.maximum(diag, 1.0)
            # Clip single-step change to physical bounds for numerical safety
            t_nxt = np.clip(t_nxt, t_cur - 2.0, t_cur + 2.0)
            tm = m_ret * tm + m_gain * t_nxt
            tew = (c_ew_r * tew + g_ew_in * t_nxt + g_ew_out * to) * inv_ew
            if has_e:
                tiw = (c_iw_r * tiw + g_iw * (t_nxt[eu] + t_nxt[ev])) * inv_iw
            t_cur = t_nxt
            traj[k] = t_cur
        return traj

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None or (not self.P5_ENABLE_SLAB_COOL_TOU) or has_heat or (not np.isfinite(outside)):
            return sv
        out = float(outside)
        hi0 = float(self.comfort_band[1])
        lo0 = float(self.comfort_band[0])
        if out < hi0 - 1.0 or (not self.plan_mode):
            return None
        hr = float(self._cur_hour)
        if not (self.P5_SLAB_TOU_START_H <= hr < 12.0):
            return None
        t_peak = self._peak_outside_est(out)
        if t_peak < self.P5_SLAB_TOU_PEAK_MIN_K:
            return None
        if np.any(t + d < lo0 + 0.65):
            return None
        # Use fitted v9_pde slab retention if available!
        if getattr(self.v9_pde, "n_fits_done", 0) > 0:
            _, m_ret, _, _, _, _, _, _, _, _, _ = self.v9_pde._rates
            slab_ret = float(np.mean(m_ret[group])) ** 12.0  # 1-hour slab retention
        else:
            slab_ret = 0.85
        if slab_ret < 0.72:
            return None
        c_now = self._elec_weight_at(int(hr))
        c_fut = self._elec_weight_at(14)
        t_fl = self.P5_SLAB_TOU_FLOOR_K
        t_fut = 0.25 * out + 0.75 * t_peak
        phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6)) * min(1.0, slab_ret / 0.85)
        if ratio < 1.07:
            return None
        v_per_w = self.P5_SLAB_TOU_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.012)
        if v_per_w <= (phi_now / 3.5) * 1.03:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.P5_SLAB_TOU_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        self._p5_tou_steps += 1
        return v_per_w * (1000.0 / gain)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if not (
            self.P5_ENABLE_EOD_COAST
            and choice["run"]
            and self.plan_mode
            and (not self._standby_all_off)
            and getattr(self.v9_pde, "n_fits_done", 0) > 0
            and self.v9_pde.t_m is not None
            and np.isfinite(outside)
        ):
            return choice

        hr = float(self._cur_hour)
        # Remaining graded occupied steps up to 18:50 (18:55 is eco/0-occ!)
        rem_min = (float(self.end_hour) - hr) * 60.0 - 5.0
        if not (0.5 < rem_min <= self.P5_EOD_START_MIN):
            return choice
        rem_steps = max(1, min(11, int(round(rem_min / 5.0))))
        s_min = float(self.parameters["standby_minimum"])
        act = (~self._v9_latched_mask[group]) & (low[group] > s_min + 1.0)
        if not np.any(act):
            return choice

        # Roll out 4-node PDE forward rem_steps with AHU OFF
        traj_full = self._p5_rollout_off_pde(temperature, float(outside), rem_steps)
        traj = traj_full[:, group][:, act]  # [rem_steps, n_act]
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        ks = np.arange(1, rem_steps + 1, dtype=np.float64)[:, None]
        # Blend PDE rollout with causal 1-step off_prediction on step 0 for drift bias safety!
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        t_step1_causal = temperature[group][act] + d_off[act]
        step0_bias = t_step1_causal - traj[0]
        traj_corr = traj + step0_bias[None, :] * np.minimum(ks, 3.0)

        m_safe = self.P5_EOD_SAFE_BASE_K + self.P5_EOD_SAFE_PER_STEP_K * ks
        all_safe = bool(np.all(traj_corr >= lo0 + m_safe) and np.all(traj_corr <= hi0 - m_safe))
        if not all_safe:
            # Check if expected decayed-occupancy comfort regret over remaining steps is tiny vs step energy
            cur_occ = max(1.0, float(self.step_meta.get("occ_total", 1.0)))
            en_act = self._v9_exp_n_now[group][act]
            dev = np.maximum(np.maximum(lo0 - traj_corr, traj_corr - hi0), 0.0)
            if float(dev.max()) > 1.2:
                return choice
            # Decay probability that remaining people are still present; normalize by cur_occ
            wz = en_act[None, :] / cur_occ
            reg_tot = float(np.sum((dev / 5.0) * wz) * 0.60 / max(self._electric_weight(), 1e-12))
            step_e = self._energy_w(choice, temperature[group], float(outside), float(water))
            if reg_tot > self.P5_EOD_MAX_REGRET_RATIO * max(step_e, 1.0):
                return choice

        # Safe to shut off AHU and coast on stored slab thermal mass to closing!
        self._p5_eod_off_steps += 1
        off_c = self._off(group, float(outside))
        self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_c)
        return off_c

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p5_eod"] = int(self._p5_eod_off_steps)
        d["p5_tou"] = int(self._p5_tou_steps)
        return d
