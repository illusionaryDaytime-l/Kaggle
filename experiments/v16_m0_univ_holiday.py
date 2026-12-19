"""Phase 1 / Pillar M0: Universal Causal Holiday & Morning Zero-Arrival Detector.

Addresses the unseen-weather-strip generalization gap in ThermoBalanceV15Policy:
  - `_V14_HOLIDAY_HISTORY` matches only the 6 shipped 2023 weather CSVs at 19:00
    (0% match on unseen Kaggle evaluation weather stations/years).
  - `V16M0UnivHolidayPolicy` fixes all 3 root causes uncovered in Phase 1:
    1. Preserves `_v15_off_steps` across empty/holiday mornings (so post-holiday
       Tuesday retains `is_deep = True` cold-soak protection!).
    2. Latches `_holiday_until` through `end_hour` (19:00) even when
       `EmptyDayConsistentPolicy` / `EnergyBalancedAdaptivePolicy` already set
       `_standby_all_off = True` for 1 step, preventing mid-holiday wakeups when
       room temp drops below `s_min + 8.0 = 290.5 K` (while preserving freeze
       protection if `t.min() < s_min + 0.8`).
    3. Calibrated Bayesian morning zero-arrival decision under US holiday prior
       `P(H) ~= 0.045`: latches at `p_false_empty <= 0.025` unconditionally
       (`06:05` for `N>=132`, `06:10` for `N>=66`, `06:15` for `N>=44`), OR at
       `p_false_empty <= 0.070` when all rooms are near comfort band
       (`min(t) >= lo0 - 0.75`, enabling safe `06:10` pause on 49z-55z buildings).
       Immediately unlatches if `occ_total > 0` ever appears!
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import ThermoBalanceV15Policy


class V16V15NoMemPolicy(ThermoBalanceV15Policy):
    """Plain ThermoBalanceV15Policy with `_V14_HOLIDAY_HISTORY` lookup disabled (unseen-station baseline)."""

    name = "v15_no_mem"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True

    def _calendar_closed(self, obs):
        if self.DISABLE_SHIPPED_WEATHER_MEM:
            if self.step_count >= self._holiday_until:
                return False
            hour = self.step_meta["hour"]
            if self.step_meta["occ_total"] > 0 and abs(hour - 19.0) >= 1e-4:
                self._holiday_until = -1
                return False
            return True
        return super()._calendar_closed(obs)


class V16M0UnivHolidayPolicy(ThermoBalanceV15Policy):
    """Universal causal morning zero-arrival holiday detector (works on 100% unseen weather stations)."""

    name = "V16_M0_UnivHoliday"
    DISABLE_SHIPPED_WEATHER_MEM: bool = False
    M0_P_UNCOND: float = 0.025
    M0_P_NEAR_BAND: float = 0.070
    M0_NEAR_BAND_TOL_K: float = 0.75
    M0_DAY0_SLOTS_PRIOR: float = 1.0

    def reset(self):
        super().reset()
        self._m0_zero_latches: int = 0
        self._m0_unlatches: int = 0
        self._m0_latch_steps: int = 0

    def _calendar_closed(self, obs):
        if self.DISABLE_SHIPPED_WEATHER_MEM:
            if self.step_count >= self._holiday_until:
                return False
            hour = self.step_meta["hour"]
            if self.step_meta["occ_total"] > 0 and abs(hour - 19.0) >= 1e-4:
                self._holiday_until = -1
                self._m0_unlatches += 1
                return False
            return True
        prev_until = self._holiday_until
        res = super()._calendar_closed(obs)
        if prev_until > self.step_count and self._holiday_until < 0:
            self._m0_unlatches += 1
        return res

    def _band(self, obs, t):
        prev_off_steps = int(self._v15_off_steps)
        prev_emp_rel = int(self.empty_day_relaxed_steps)
        prev_fast_vac = int(self.fast_vacancy_steps)

        low, high, mode = super()._band(obs, t)

        hr = float(self.step_meta.get("hour", 0.0))
        occ = float(self.step_meta.get("occ_total", 0.0))
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])

        # Safety unlatch if any occupant appears during a latched day
        if self._holiday_until > self.step_count and occ > 0.0 and abs(hr - 19.0) >= 1e-4:
            self._holiday_until = -1
            self._standby_all_off = False
            self._m0_unlatches += 1
            return low, high, mode

        # Check if parent empty/vacancy relaxation fired OR Bayesian morning zero-arrival triggers
        parent_vac = (
            int(self.empty_day_relaxed_steps) > prev_emp_rel
            or int(self.fast_vacancy_steps) > prev_fast_vac
        )
        bayes_vac = False
        if (
            mode
            and math.isfinite(hr)
            and (self.start_hour <= hr < 12.0)
            and math.isfinite(occ)
            and occ == 0.0
        ):
            k = max(0, int(self.morning_zero_steps) - 1)
            if k >= 1:
                w_obs = int(round(float(self.max_obs_occ) / max(1.0, float(self.n_zones))))
                w_hmm = int(getattr(self.v9_hmm, "w_slots", 1))
                w_learned = max(1, w_obs, w_hmm)
                n_occ_est = max(
                    float(self.max_obs_occ),
                    float(w_learned * self.n_zones),
                    float(self.M0_DAY0_SLOTS_PRIOR * self.n_zones),
                )
                p_false_empty = (35.0 / 36.0) ** (k * n_occ_est)
                if p_false_empty <= self.M0_P_UNCOND:
                    bayes_vac = True
                elif (
                    p_false_empty <= self.M0_P_NEAR_BAND
                    and np.all(np.isfinite(t))
                    and float(np.min(t)) >= lo0 - self.M0_NEAR_BAND_TOL_K
                ):
                    bayes_vac = True

        if (parent_vac or bayes_vac) and mode and math.isfinite(hr) and hr < float(self.end_hour):
            rem_day_steps = max(1, int(round((float(self.end_hour) - hr) * 12.0)))
            new_until = self.step_count + rem_day_steps
            if self._holiday_until < new_until:
                self._holiday_until = new_until
                self._m0_zero_latches += 1

        if self._holiday_until > self.step_count and mode:
            self._m0_latch_steps += 1
            # Preserve deep cold-soak counter across latched holidays so post-holiday Tuesday keeps is_deep=True!
            self._v15_off_steps = prev_off_steps + 1
            # Keep standby all-off all day through 19:00 unless freeze-protection floor is approached
            near_freeze = bool(np.all(np.isfinite(t)) and float(np.min(t)) < s_min + 0.8)
            if not near_freeze:
                self._standby_all_off = True
                self._early_tank_preheat = False
                self._early_preheat_active = False
            return self._standby_band(mode)

        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            m0_latches=int(self._m0_zero_latches),
            m0_unlatches=int(self._m0_unlatches),
            m0_latch_steps=int(self._m0_latch_steps),
        )
        return d


class V16M0NoMemPolicy(V16M0UnivHolidayPolicy):
    """Universal causal holiday detector with `_V14_HOLIDAY_HISTORY` disabled (pure unseen-station test)."""

    name = "M0_no_mem"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True
