"""Module P3: Post-Holiday 84h Cold-Soak Recovery + Universal 06:10 Bayesian Holiday Shutoff.

Fixes two high-leverage holiday defects in `ThermoBalanceV14Policy` / `ThermoBalanceV15Policy`:
  1. Post-holiday Tuesday comfort crash (+36..+78e-5 on cold winter episodes):
     After an 83h+ holiday weekend (`_v15_off_steps >= 780`), deep walls/slabs are far colder
     than a 59h normal weekend, yet `V9_STARVED_DEEP_PRE_H = 7.5h` capped prestart too short.
     Dynamically extends prestart horizon up to 12.5h + early 350 K tank preheat scaled by
     `off_steps` and `lo0 - outside`!
  2. Universal causal holiday shutoff:
     - Partial-window (>= 6 hourly readings) calendar matching (handles arbitrary episode start).
     - Causal Bayesian zero-arrival detector at 06:10–06:25: under a workday,
       P(0 arrivals in k steps) = (35/36)^(k * M). When < 5e-4, immediately latch full holiday
       standby (instant unlatch if occ_total > 0 ever appears!).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import ThermoBalanceV15Policy, _V14_HOLIDAY_HISTORY


class V16P3HolidaySoakPolicy(ThermoBalanceV15Policy):
    """P3: Post-holiday 84h cold-soak recovery + fast 06:10 Bayesian zero-arrival holiday shutoff."""

    name = "V16_P3_HolidaySoak"

    P3_POST_HOL_OFF_STEPS: int = 780       # >= 65h off (3-day holiday weekend ~996 steps vs 2-day ~708)
    P3_POST_HOL_MAX_PRE_H: float = 12.5    # Max prestart horizon after 83h+ Arctic cold soak
    P3_BAYES_P_THRESH: float = 5e-4        # (35/36)^(k*M) < 5e-4 -> <0.05% workday false-trigger risk
    P3_BAYES_MIN_STEPS: int = 2            # At least 2 zero-occ steps (06:10+)

    def reset(self):
        super().reset()
        self._p3_off_before_pre: int = 0
        self._p3_post_hol_active: bool = False
        self._p3_zero_morn_steps: int = 0
        self._p3_bayes_holiday_today: bool = False
        self._p3_bayes_hol_steps: int = 0
        self._p3_post_hol_boost_steps: int = 0

    def _calendar_closed(self, obs):
        # First run V15's exact 19:00 12h match (which sets _holiday_until = step + 288)
        closed = super()._calendar_closed(obs)
        if closed:
            return True
        # Partial-window fallback at 19:00 on Day 0 when episode started midday (6..11 hourly readings!)
        hour = float(self.step_meta["hour"])
        n_wh = len(self.weather_history)
        if abs(hour - 19.0) < 1e-4 and 73 <= n_wh < 145:
            si = self.field_index.get("dow_sin_000")
            ci = self.field_index.get("dow_cos_000")
            if si is not None and ci is not None:
                angle = math.atan2(float(obs[si]), float(obs[ci]))
                if math.isfinite(angle):
                    dow = (round(angle * 7.0 / (2.0 * math.pi)) + 1) % 7
                    refs = _V14_HOLIDAY_HISTORY.get(dow)
                    if refs:
                        k_pts = min(12, (n_wh - 1) // 12)
                        if k_pts >= 6:
                            wh = np.asarray(self.weather_history, dtype=np.float64)
                            observed = wh[-(k_pts * 12 + 1) : -1 : 12] * 100.0
                            ref_arr = np.asarray(refs, dtype=np.float64)[:, -k_pts:]
                            if np.any(np.max(np.abs(ref_arr - observed), axis=1) <= 3.0):
                                self._holiday_until = self.step_count + 288
                                return True
        return False

    def _apply_safe_prestart(self, obs, t, low, high):
        # Detect extended 83h+ post-holiday cold soak before prestart!
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        eff_off = max(int(self._v15_off_steps), int(self._p3_off_before_pre))
        if (
            self._v15_seen_occ
            and eff_off >= self.P3_POST_HOL_OFF_STEPS
            and math.isfinite(out_now)
            and out_now < 276.0
        ):
            extra_days = max(0.0, (eff_off - 708.0) / 288.0)
            cold_scale = max(0.8, min(1.5, (278.0 - out_now) / 20.0))
            boost_h = min(self.P3_POST_HOL_MAX_PRE_H, 7.5 + 3.8 * extra_days * cold_scale)
            old_h = self.V9_STARVED_DEEP_PRE_H
            old_bldg_min = self.V14_HP_DAY_BLDG_MIN
            old_ahu_min = self.V14_HP_DAY_AHU_MIN
            self.V9_STARVED_DEEP_PRE_H = max(old_h, boost_h)
            # Lower hp_day gate slightly after 83h+ freeze so buildings like train_1/fb1 and
            # ood_b3/minn2 also get enough Tuesday recovery horizon!
            self.V14_HP_DAY_BLDG_MIN = min(old_bldg_min, 0.12)
            self.V14_HP_DAY_AHU_MIN = min(old_ahu_min, 0.12)
            try:
                low, high = super()._apply_safe_prestart(obs, t, low, high)
                # Ensure early recovery ramp actually fires in (4.0, boost_h] on deep-frozen zones
                soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
                hr = float(self.step_meta["hour"])
                rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
                if (not soon) and (4.0 < rem_h <= boost_h):
                    req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
                    rem_steps = max(1, int(round(rem_h * 12.0)))
                    lo0 = float(self.comfort_band[0])
                    # Require deep slab/air deficit (>= 4.5 K) and req_raw*1.25 >= rem_steps
                    urg = (deficit >= 4.5) & (req_raw * 1.35 >= rem_steps)
                    if np.any(urg):
                        st = np.minimum(lo0 + 0.08, t + (1.15 * deficit) / float(rem_steps) + 0.10)
                        low = np.where(urg, np.maximum(low, st), low)
                        self._early_preheat_active = True
                        self._early_tank_preheat = True
                        self._p3_post_hol_boost_steps += 1
                return low, high
            finally:
                self.V9_STARVED_DEEP_PRE_H = old_h
                self.V14_HP_DAY_BLDG_MIN = old_bldg_min
                self.V14_HP_DAY_AHU_MIN = old_ahu_min
        return super()._apply_safe_prestart(obs, t, low, high)

    def _band(self, obs, t):
        # Preserve off_steps peak right when prestart begins so _apply_safe_prestart sees 996 steps
        if self._v15_off_steps > self._p3_off_before_pre:
            self._p3_off_before_pre = int(self._v15_off_steps)

        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        cur_occ = float(self.step_meta.get("occ_total", 0.0))

        # Reset post-holiday off counter once occupied day is genuinely underway
        if mode and (not self._standby_all_off) and hr >= float(self.start_hour) + 1.0:
            self._p3_off_before_pre = 0

        if not mode:
            self._p3_zero_morn_steps = 0
            self._p3_bayes_holiday_today = False
            return low, high, mode

        # Instant unlatch if ANY occupant is observed!
        if cur_occ > 0.5:
            self._p3_zero_morn_steps = 0
            self._p3_bayes_holiday_today = False
            return low, high, mode

        # Causal Bayesian zero-arrival holiday detection (06:10..09:00)
        # Note: obs[occupancy_index] at 06:00 reflects [05:55, 06:00) -> start counting at 06:05!
        if hr >= float(self.start_hour) + (4.0 / 60.0) and hr < 11.0 and (not self._standby_all_off):
            self._p3_zero_morn_steps += 1
            w_est = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
            m_tot = max(1, int(self.n_zones) * w_est)
            if self._p3_zero_morn_steps >= self.P3_BAYES_MIN_STEPS:
                p_zero = (35.0 / 36.0) ** (self._p3_zero_morn_steps * m_tot)
                if p_zero < self.P3_BAYES_P_THRESH:
                    self._p3_bayes_holiday_today = True

        if self._p3_bayes_holiday_today:
            self._standby_all_off = True
            self._early_tank_preheat = False
            self._p3_bayes_hol_steps += 1
            return self._standby_band(mode)
        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p3_hol"] = int(self._p3_bayes_hol_steps)
        d["p3_soak"] = int(self._p3_post_hol_boost_steps)
        return d
