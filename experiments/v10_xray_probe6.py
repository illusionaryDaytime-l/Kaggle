"""ThermoBalance V10 Probe 6: Complete PreAll_Opt/DeepCut + NF_CleanCut + NoV6Advisor + Oracle Ceiling + 24h X-ray!

30 fast 7-day (`2,016`-step) Colab tasks (~10 min, ~0.20 CU):
  1. `V10_PreAll_Opt` & `V10_PreAll_DeepCut` (remaining 5 heating eps -> full 8/8 heating scoreboard!).
  2. `V10_NF_CleanCut` (4 cooling eps: `phx5, sg5, atl4, phx7`) — tests Revelation #2:
     killing wasteful `NF_EVENING` (`19:00-24:00`) + raising `NF_ROI_NIGHT/MORN = 2.60` + disabling
     `NF_ADAPTIVE_DEEP` + per-AHU `12h > 12 kW` gate + safe `CoolClean` (`307 K / 5.2 K`).
  3. `V10_NoV6Advisor` (6 monster eps) — measures exact impact of legacy V6 `advisor_pre_v3`.
  4. `Diag_OracleOcc_Aft` (6 monster eps, PURE DIAGNOSTIC ONLY — NEVER for submission!) — injects
     ground-truth afternoon (`13:00-18:55`) zone occupancy into `V9_v23` to measure the EXACT
     remaining afternoon occupancy headroom (`1e-5`)!
  5. `Diag_Xray_V9` (4 monster eps: `ood_b4/fb1, ood_b0/mp1, ood_b0/phx5, ood_b2/atl4`) — identical
     to `V9_v23`, records full 24-hour (`h = 0..23`) physics/energy/comfort/actuator profile!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v23_champ import V9v23ChampPolicy
from experiments.v10_probe2 import _clean_nf_mixin_try
from experiments.v10_probe5 import V10PreAllDeepCutPolicy, V10PreAllOptPolicy


class V10NFCleanCutPolicy(V9v23ChampPolicy):
    """Revelation #2: Kill leaky evening `NF_Free` (`19-24h`), raise `NF_ROI` (`1.85/2.20 -> 2.60/2.60`),
    disable sub-294K `NF_ADAPTIVE_DEEP`, per-AHU `12h > 12 kW` gate, safe `CoolClean` (`307.0 K / 5.2 K`)."""

    name = "V10_NF_CleanCut"
    V9_NF_EVENING = False
    V9_NF_ADAPTIVE_DEEP = False
    V9_NF_ROI_NIGHT = 2.60
    V9_NF_ROI_MORN = 2.60
    V9_NF_MARGIN_K = 0.45
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_ETA = 1.26

    def reset(self):
        super().reset()
        self._v10_ahu_rh_step = np.full(max(1, int(self.num_ahus)), -99999, dtype=np.int64)

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside, cooldown_steps=144)


class V10NoV6AdvisorPolicy(V9v23ChampPolicy):
    """Ablation: disables legacy V6 `advisor_pre_v3` (`_advisor_band`) to measure whether it helps or hurts V9."""

    name = "V10_NoV6Advisor"

    def _advisor_band(self, t, outside, low, high, mode):
        return self._ordered_band(low, high)


class DiagOracleOccAftPolicy(V9v23ChampPolicy):
    """PURE DIAGNOSTIC ONLY (NOT A POLICY): replaces afternoon HMM posterior with exact ground-truth
    zone occupancy (`_diag_true_occ` injected by eval worker) to quantify exact remaining occupancy ceiling!"""

    name = "Diag_OracleOcc_Aft"

    def reset(self):
        super().reset()
        self._diag_true_occ: np.ndarray | None = None

    def _apply_afternoon_hmm_band(self, low, high, mode):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        t_occ = self._diag_true_occ
        if not (mode and not self._standby_all_off and t_occ is not None):
            return low, high
        hr = float(self.step_meta.get("hour", 0.0))
        if not (13.05 <= hr < float(self.end_hour) - 0.08):
            return low, high
        emp = t_occ <= 0.0
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        self._v9_p_vac_now = np.where(emp, 1.0, 0.0)
        self._v9_exp_n_now = t_occ.astype(np.float64).copy()
        self._v9_latched_mask = emp.copy()
        # Reset non-empty zones back to normal comfort band (undo any HMM mistakes), relax ALL empty zones!
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        low = np.where(emp, s_min, np.maximum(low, lo0))
        high = np.where(emp, s_max, np.minimum(high, hi0))
        # Exact AHU shutoff whenever ALL zones on an AHU are truly empty (respecting Arctic floor)
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        cur_t = self.previous_observed
        self._v9_ahu_off[:] = False
        for ai, grp in enumerate(self.groups):
            if grp.size and bool(np.all(emp[grp])):
                if cur_t is not None and out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                    continue
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
        return low, high


class DiagXrayV9Policy(V9v23ChampPolicy):
    """Bit-exact V9_v23 with rich 24-hour physics/control/advisor X-ray logging."""

    name = "Diag_Xray_V9"

    def reset(self):
        super().reset()
        self._xr_adv_zl = np.zeros(24, dtype=np.float64)
        self._xr_adv_zh = np.zeros(24, dtype=np.float64)
        self._xr_adv_n = np.zeros(24, dtype=np.int64)
        self._xr_prefit_mk = np.zeros(24, dtype=np.float64)
        self._xr_prefit_n = np.zeros(24, dtype=np.int64)
        self._xr_tw = np.zeros(24, dtype=np.float64)
        self._xr_tw_n = np.zeros(24, dtype=np.int64)
        self._xr_p_sum = np.zeros(24, dtype=np.float64)
        self._xr_p_on = np.zeros(24, dtype=np.int64)
        self._xr_p_tot = np.zeros(24, dtype=np.int64)
        self._xr_tou_h = np.zeros(24, dtype=np.int64)
        self._xr_nf_h = np.zeros(24, dtype=np.int64)

    def _advisor_band(self, t, outside, low, high, mode):
        lo_b, hi_b = low.copy(), high.copy()
        lo_a, hi_a = super()._advisor_band(t, outside, low, high, mode)
        h = int(self._cur_hour) % 24
        self._xr_adv_zl[h] += float(np.mean(lo_a - lo_b))
        self._xr_adv_zh[h] += float(np.mean(hi_a - hi_b))
        self._xr_adv_n[h] += 1
        return lo_a, hi_a

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        tou0 = int(self.v7_tou_storage_steps)
        nf0 = int(self._v9_nf_night + self._v9_nf_morn + self._v9_nf_eve)
        ch = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        h = int(self._cur_hour) % 24
        self._xr_p_tot[h] += 1
        if ch["run"]:
            self._xr_p_on[h] += 1
            self._xr_p_sum[h] += float(ch["pressure"])
        if self.v7_tou_storage_steps > tou0:
            self._xr_tou_h[h] += 1
        if (self._v9_nf_night + self._v9_nf_morn + self._v9_nf_eve) > nf0:
            self._xr_nf_h[h] += 1
        return ch

    def get_action(self, obs):
        act = super().get_action(obs)
        h = int(self._cur_hour) % 24
        if np.isfinite(self.water_target_observed):
            self._xr_tw[h] += float(self.water_target_observed)
            self._xr_tw_n[h] += 1
        if np.all(np.isfinite(self.prefit_err)):
            self._xr_prefit_mk[h] += float(np.median(self.prefit_err)) * 1000.0
            self._xr_prefit_n[h] += 1
        return act

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["xr_hourly_pol"] = {
            str(h): dict(
                p_on=round(float(self._xr_p_sum[h] / max(1, self._xr_p_on[h])), 1),
                on_frac=round(float(self._xr_p_on[h] / max(1, self._xr_p_tot[h])), 3),
                tw=round(float(self._xr_tw[h] / max(1, self._xr_tw_n[h])), 1),
                pf_mk=round(float(self._xr_prefit_mk[h] / max(1, self._xr_prefit_n[h])), 1),
                adv_zl=round(float(self._xr_adv_zl[h] / max(1, self._xr_adv_n[h])), 3),
                adv_zh=round(float(self._xr_adv_zh[h] / max(1, self._xr_adv_n[h])), 3),
                tou=int(self._xr_tou_h[h]),
                nf=int(self._xr_nf_h[h]),
            )
            for h in range(24)
        }
        return d


V10_PROBE6_VARIANTS: dict[str, type] = {
    "V10_PreAll_Opt": V10PreAllOptPolicy,
    "V10_PreAll_DeepCut": V10PreAllDeepCutPolicy,
    "V10_NF_CleanCut": V10NFCleanCutPolicy,
    "V10_NoV6Advisor": V10NoV6AdvisorPolicy,
    "Diag_OracleOcc_Aft": DiagOracleOccAftPolicy,
    "Diag_Xray_V9": DiagXrayV9Policy,
}
