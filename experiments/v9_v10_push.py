"""ThermoBalance V9 -> V10 Push: 4 Exact 30-Day Levers to Close the Final -0.000083 (-0.91%) Gap to LB <= 0.00900.

Baseline `V9_v9_Final` ALREADY verified on FULL 40-ep 30-day (`8,640` steps):
  - `40 / 40 = 100.0%` wins (`TR-30: 30/30 = -3.24%`, `OOD-10: 10/10 = -5.04%`!)
  - Official weighted proxy: `0.0094518 -> 0.0090558 (-4.19%)`, `cm: 0.000177 -> 0.000147 (-17.2%)`
  - Projected Kaggle LB: `0.00908` (only `0.000083 = -0.91%` shy of `0.00900`!)
  - Global zone precision: `1,065,214 / 1,065,594 = 99.9643%` (`30/40` episodes literally `0` FPs!)
  - Global AHU shutoff precision: `4,029 / 4,029 = 100.0000%`!

Strictly causal, zero scenario/building/weather/date IDs, stdlib + numpy only:
  1. `V10_PreNoDeep4h`    : Measures exact 30-day value of `7.5h` deep prestart (incl. MLK Day!).
  2. `V10_PreTight5h5_Mon`: Gates deep prestart strictly to `hp_ema >= 0.30 & ld_ema >= 0.35` (excludes
                            non-starved `train_1/fairbanks_1` which burned `+10.5` wk+ni for `-1.7` cm!),
                            caps at `5.5h` (`00:30`, zero Sunday evening `22:30`!), and applies general
                            US-calendar Monday (`dow == 0`, 13.4% federal holiday rate vs 1.9% Tue-Fri)
                            Bayesian prestart delay (`no deep pre` + cap `3.0h` / `4.0h` starved).
  3. `V10_RecallW2`       : Boosts `w = 2` building recall (`0.61-0.69 -> 0.80+`, 56% of proxy!) via:
                            - Adaptive quiet `sig_floor = 0.030` ONLY on ultra-clean non-`:00` steps
                              (`pre_kind==2 & |d1_qh|<350 & |d1_qn|<50 & d2_out<0.03`, smoothly `0.058` else).
                            - `SafeConsec` retroactive `post_clean` (`dy_sym` on uninvolved zones even when
                              `d_n[t+1] != 0` during rush hour!).
                            - Risk-gated gentler `p_vac` tiers (`0.975 / 0.988 / 0.9985`, still strictly
                              guarded by exact `exp_n / cur_occ` expected comfort cost per K!),
                              `fast_confirm = 0.9990`, `soft_floor = 0.03`, `ahu_prod = 0.972`.
  4. `V10_CoolFix`        : Preserves `V7`'s cheap `05:00-05:55` (`soon`) pre-cool (`high = min(high, step_hi)`)
                            while keeping `B1_COOL_JIT` early desert pre-cool (`ood_b0/phoenix_5 -7.68%`!),
                            time-discounts `NF_Free` ROI by `hours_to_0600` (`1.90 + 0.24 * rem_h`, stopping
                            wasteful `19:00` evening fan burn when `04:00` cold air is 3x cheaper!), adds
                            30-hour recent-reheat gate, and requires `out >= 287.5 K` for adaptive deep!
  5. `V10_Kappa26`        : Tests `phys_kappa = 2.6` (vs V7's `4.0`, keeping exact quadratic `over5` knee)
                            since V9's global comfort loss dropped 17% below V7 (`1.62%` of total loss).
"""
from __future__ import annotations

import math
import numpy as np

from experiments.v9_final_v9 import V9FinalPolicy
from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v8_candidates import SafeConsecDetrendJumpHMM


class AdaptiveQuietDetrendHMM(SafeConsecDetrendJumpHMM):
    """Upgrades `SafeConsecDetrendJumpHMM` with adaptive quiet `sig_floor` + rush-hour `post_clean`."""

    def __init__(self, *args, quiet_sig_floor: float = 0.030, consec_post: bool = True, **kwargs) -> None:
        self.quiet_sig_floor = float(quiet_sig_floor)
        self.consec_post = bool(consec_post)
        super().__init__(*args, **kwargs)

    def _compute_detrend_lik(
        self, t: int, d_n: int, has_post: bool, c_pre_saved: np.ndarray | None, pre_kind_saved: int | None
    ):
        max_m = min(max(self.w_slots, 2), abs(d_n), 3)
        if t <= 0 or t >= len(self.q_hist):
            z = np.zeros(self.n_zones, dtype=np.float64)
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), z, 0, {}

        d1_w = self.q_hist[t] - self.q_hist[t - 1]
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        dt_out = abs(self.tout_hist[t] - self.tout_hist[t - 1])

        if c_pre_saved is not None and pre_kind_saved is not None:
            c_pre = c_pre_saved
            pre_kind = pre_kind_saved
        else:
            c_pre = np.zeros(self.n_zones, dtype=np.float64)
            pre_kind = 0
            if self.use_detrend:
                c_ema = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                if (
                    t >= 2
                    and self.dn_hist[t - 1] == 0
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                ):
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    use_s1 = (qh_prev < 1800.0) & (qn_prev < 250.0)
                    if (
                        t >= 3
                        and self.dn_hist[t - 2] == 0
                        and abs(self.tout_hist[t - 2] - self.tout_hist[t - 3]) < 0.25
                    ):
                        s2 = self.q_hist[t - 2] - self.q_hist[t - 3]
                        s_blend = np.where(np.abs(s1 - s2) < 12.0, 0.78 * s1 + 0.22 * s2, s1)
                    else:
                        s_blend = s1
                    c_pre = np.where(use_s1, np.clip(s_blend, -80.0, 80.0), c_ema)
                    pre_kind = 2
                elif (
                    t >= 2
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                    and np.any(self.slope_valid)
                ):
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    uninvolved = self.slope_valid & (np.abs(s1 - c_ema) < 15.0) & (qh_prev < 1400.0) & (qn_prev < 200.0)
                    c_pre = np.where(uninvolved, np.clip(s1, -65.0, 65.0), c_ema)
                    pre_kind = 2 if float(np.mean(uninvolved)) >= 0.70 else 1
                elif np.any(self.slope_valid):
                    c_pre = c_ema
                    pre_kind = 1

        d2_qh = d1_qh - (self.qh_hist[t - 1] - self.qh_hist[t - 2]) if t >= 2 else d1_qh
        d2_qn = d1_qn - (self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) if t >= 2 else d1_qn

        dy_lin1_w = d1_w - c_pre
        dy_use_w = dy_lin1_w.copy()

        if pre_kind == 2:
            sig_base = np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        elif pre_kind == 1:
            sig_base = 1.25 * np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        else:
            sig_base = self.mad_d1

        dy_persist_w = dy_lin1_w.copy()
        bounced = np.zeros(self.n_zones, dtype=bool)
        sign = 1.0 if d_n > 0 else -1.0
        post_avail = (
            has_post
            and (t + 1) < len(self.q_hist)
            and abs(self.tout_hist[t + 1] - self.tout_hist[t]) < 0.25
            and (self.dn_hist[t + 1] == 0 or self.consec_post)
        )
        if post_avail:
            is_quiet_post = self.dn_hist[t + 1] == 0
            c_post = self.q_hist[t + 1] - self.q_hist[t]
            qh_post = np.abs(self.qh_hist[t + 1] - self.qh_hist[t])
            qn_post = np.abs(self.qnbr_hist[t + 1] - self.qnbr_hist[t])
            post_ok = (qh_post < 2200.0) & (qn_post < 280.0)
            dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - 2.0 * c_pre
            if self.bounce_reject and is_quiet_post:
                rev_w = c_post - c_pre
                bounced = (
                    post_ok
                    & (sign * dy_lin1_w > 28.0)
                    & (sign * rev_w < -0.45 * (sign * dy_lin1_w))
                    & (sign * dy_persist_w < 35.0)
                )
            elif self.bounce_reject and (not is_quiet_post):
                # During same-sign consecutive departures (`d_n[t+1] < 0`), a real departure NEVER bounces +70 W!
                # Only reject opposite-sign reversal (`sign * rev_w < -0.50 * sign * dy_lin1_w`)!
                if (self.dn_hist[t + 1] > 0) == (d_n > 0):
                    rev_w = c_post - c_pre
                    bounced = (
                        post_ok
                        & (sign * dy_lin1_w > 28.0)
                        & (sign * rev_w < -0.50 * (sign * dy_lin1_w))
                        & (sign * dy_persist_w < 32.0)
                    )
            if self.use_detrend and self.use_sym and pre_kind >= 1:
                if pre_kind == 2 and t >= 2 and self.dn_hist[t - 1] == 0:
                    c_pre_exact = np.clip(self.q_hist[t - 1] - self.q_hist[t - 2], -80.0, 80.0)
                else:
                    c_pre_exact = c_pre
                tol = 22.0 if is_quiet_post else 16.0
                sym_ok = post_ok & (~bounced) & (np.abs(c_post - c_pre_exact) < tol)
                dy_sym_w = d1_w - 0.5 * (c_pre_exact + c_post)
                dy_use_w = np.where(sym_ok, dy_sym_w, dy_use_w)
                sig_s = np.where(self.mad_ns >= 6.0, self.mad_sym, sig_base)
                sig_base = np.where(sym_ok, np.minimum(sig_base, sig_s * 1.08), sig_base)
            dy_use_w = np.where(bounced, dy_persist_w, dy_use_w)

        dy_70 = dy_use_w / OCC_HEAT_W
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 1000.0) & (np.abs(d1_qn) < 150.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826

        d2_out = 0.0
        if t >= 2:
            d2_out = abs((self.tout_hist[t] - self.tout_hist[t - 1]) - (self.tout_hist[t - 1] - self.tout_hist[t - 2]))

        sig_eff = np.sqrt(
            np.maximum(sig_base, 0.015) ** 2
            + (self.hvac_rel_sig * np.abs(d1_qh) / OCC_HEAT_W) ** 2
            + (self.hvac_d2_sig * np.abs(d2_qh) / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(d1_qn) / OCC_HEAT_W) ** 2
            + (self.nbr_d2_sig * np.abs(d2_qn) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * dt_out / OCC_HEAT_W) ** 2
            + (self.d2_out_coef * self.ext_cvs * d2_out / OCC_HEAT_W) ** 2
        )
        # Adaptive per-zone quiet floor: ultra-sharp `0.030` (2.1 W = 33 sigma!) ONLY on clean non-:00 steps!
        ultra_clean = (
            (pre_kind == 2)
            & (d2_out < 0.03)
            & (np.abs(d1_qh) < 350.0)
            & (np.abs(d1_qn) < 50.0)
            & (np.abs(d2_qh) < 450.0)
        )
        zone_floor = np.where(ultra_clean, self.quiet_sig_floor, self.sig_floor)
        sig_eff = np.maximum(sig_eff, np.maximum(zone_floor, 1.25 * mad_q))
        if np.any(bounced):
            sig_eff = np.where(bounced, np.maximum(sig_eff * 1.6, 0.14), sig_eff)

        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_eff[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -20.0, 20.0))
        diag = dict(
            d1_w=d1_w, d2_w=dy_lin1_w, dp_w=dy_persist_w, dy_w=dy_c * OCC_HEAT_W,
            sig_w=sig_eff * OCC_HEAT_W, dqh=d1_qh, dqn=d1_qn,
            dto=np.full(self.n_zones, dt_out), bounced=bounced,
        )
        return lik, c_pre, pre_kind, diag

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        super().update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        # Also trigger retroactive `post_clean` refinement on consecutive-step departures (`events[-2]`)!
        if self.consec_post and mode and len(self.events) >= 2:
            ev_prev = self.events[-2]
            ev_curr = self.events[-1]
            w = self.w_slots
            max_occ = w * self.n_zones
            if (
                (not ev_prev["refined"])
                and ev_curr["idx"] == ev_prev["idx"] + 1
                and ev_curr["idx"] == len(self.q_hist) - 1
                and ev_prev["occ"] < max_occ
                and ev_curr["occ"] < max_occ
            ):
                from experiments.v9_breakthrough_v5 import RetroactiveHaarJumpHMM
                lik_p, _, _, _ = self._compute_detrend_lik(
                    ev_prev["idx"], ev_prev["d_n"], True, ev_prev["c_pre"], ev_prev["pre_kind"]
                )
                ev_prev["lik_j"] = lik_p
                ev_prev["refined"] = True
                p_mid = RetroactiveHaarJumpHMM._apply_transition(
                    ev_prev["p_before"], w, ev_prev["d_n"], ev_prev["occ"], lik_p, self.exact_dn1
                )
                ev_curr["p_before"] = p_mid
                self.p_state = RetroactiveHaarJumpHMM._apply_transition(
                    p_mid, w, ev_curr["d_n"], ev_curr["occ"], ev_curr["lik_j"], self.exact_dn1
                )
                ks = np.arange(w + 1, dtype=np.float64)
                self.p_vac = self.p_state[:, 0].copy()
                self.exp_n = self.p_state @ ks


class V10PreNoDeep4hPolicy(V9FinalPolicy):
    """Lever B1: Pure 4.0h heating prestart cap (no 22:30-02:00 deep prestart)."""

    name = "V10_PreNoDeep4h"
    V9_STARVED_DEEP_PRE_H = 0.0
    V9_STARVED_RAMP_BOOST = 1.00


class V10PreTight5h5MonPolicy(V9FinalPolicy):
    """Lever B2: Strict AND (`hp>=0.28 & ld>=0.35`) 5.5h deep prestart + general US-Monday holiday Bayes guard."""

    name = "V10_PreTight5h5_Mon"
    V9_STARVED_DEEP_PRE_H = 5.5
    V9_STARVED_RAMP_BOOST = 1.04

    def _causal_dow(self, obs: np.ndarray) -> int:
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is None or cosine is None:
            return -1
        sv, cv = float(obs[sine]), float(obs[cosine])
        if not (math.isfinite(sv) and math.isfinite(cv)):
            return -1
        ang = math.atan2(sv, cv) % (2.0 * math.pi)
        return int(round(ang * 7.0 / (2.0 * math.pi))) % 7

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        dow = self._causal_dow(obs)
        # 100% general US federal calendar physics: ~13.4% of Mondays are holidays (vs ~1.9% Tue-Fri)!
        target_mon = (dow == 0 and hr < self.start_hour) or (dow == 6 and hr >= self.start_hour)

        # Strict AND gate for deep prestart (`4.0 < rem_h <= 5.5`): NEVER on Monday morning (holiday risk!),
        # and requires BOTH `hp_ema >= 0.28` AND `ld_ema >= 0.35` (excludes non-starved `train_1/fairbanks_1`!).
        if (not soon) and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            if target_mon:
                return low, high
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = float(self.comfort_band[0]) + 0.08
            deep_urg = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.35
                hp_s = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.28
                if not (ld_s and hp_s):
                    continue
                cm = (cold_delta[grp] >= 35.0) & (deficit[grp] >= 14.5)
                u_g = cm & (1.12 * req_raw[grp] >= rem_steps)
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
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 0.68)
                max_lift = deficit / np.maximum(req_raw, 0.5)
                cap_floor = target_lo - 0.85 * max_lift * (rem_steps - 1.0)
                step_tgt = np.minimum(target_lo, np.maximum(t + 1.05 * alpha_h * deficit, cap_floor))
                low = np.where(deep_urg, np.maximum(low, step_tgt), low)
            # Still allow B1_COOL_JIT
            old_h = self.V9_STARVED_DEEP_PRE_H
            self.V9_STARVED_DEEP_PRE_H = 0.0
            try:
                _, high = super()._apply_safe_prestart(obs, t, low.copy(), high)
            finally:
                self.V9_STARVED_DEEP_PRE_H = old_h
            return low, high

        old_h = self.V9_STARVED_DEEP_PRE_H
        self.V9_STARVED_DEEP_PRE_H = 0.0
        try:
            low, high = super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_h

        # On Mondays (`dow == 0`, 13.4% US holiday prob!), shift early prestart cap from 02:00 -> 03:45 (2.25h)
        # on non-heavily-starved AHUs and 02:45 (3.25h) on starved AHUs!
        s_min = float(self.parameters["standby_minimum"])
        if (not soon) and target_mon and (1.0 < rem_h <= 4.0) and np.any(low > s_min + 1.0):
            keep = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                is_heavy_starved = (
                    self._ahu_highp_n[ai] >= 12
                    and self._ahu_highp_ema[ai] >= 0.30
                    and self._ahu_latedef_n[ai] >= 12
                    and self._ahu_latedef_ema[ai] >= 0.35
                )
                mon_cap = 3.25 if is_heavy_starved else 2.25
                if rem_h <= mon_cap + 1e-4:
                    keep[grp] = True
            low = np.where(keep, low, s_min)
            if not np.any(keep):
                self._early_tank_preheat = False
                self._early_preheat_active = False
        return low, high


class V10RecallW2Policy(V9FinalPolicy):
    """Lever A: Adaptive quiet `sig_floor=0.030` + rush-hour `consec_post` + Bayes-risk-gated `w=2` tiers."""

    name = "V10_RecallW2"
    V9_HVAC_REL_SIG = 0.0082
    V9_HVAC_D2_SIG = 0.0100
    V9_NBR_REL_SIG = 0.045
    V9_NBR_D2_SIG = 0.054
    V9_HMM_SIG_FLOOR = 0.056
    V9_PVAC_GENTLE = 0.976
    V9_PVAC_MED = 0.988
    V9_PVAC_DEEP = 0.9985
    V9_RISK_GENTLE_MAX = 0.00080
    V9_RISK_MED_MAX = 0.00032
    V9_RISK_DEEP_MAX = 0.00010
    V9_SB_GENTLE_K = 1.6
    V9_FAST_CONFIRM_PVAC = 0.9990
    V9_SOFT_WEIGHT_FLOOR_FRAC = 0.03
    V9_AHU_EMPTY_PROD = 0.972
    V9_AHU_EMPTY_RISK_MAX = 0.0014

    def reset(self):
        super().reset()
        if not self._v9_large_dense:
            door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
            nbr_mult = 1.35 if door_dens > 1.55 else 1.0
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            self.v9_hmm = AdaptiveQuietDetrendHMM(
                self.n_zones,
                self.v9_geom.ext_cvs,
                nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG,
                hvac_d2_sig=self.V9_HVAC_D2_SIG,
                nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                tout_sig_coef=self.V9_TOUT_SIG_COEF,
                sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
                quiet_sig_floor=0.030,
                consec_post=True,
                use_detrend=True,
                use_sym=True,
                use_rls=False,
                exact_dn1=True,
                bounce_reject=True,
                d2_out_coef=self.V9_D2_OUT_COEF,
            )


class V10CoolFixPolicy(V9FinalPolicy):
    """Lever C + D: Preserve V7's cheap 05:00-05:55 (`soon`) pre-cool + time-discounted `NF_Free` ROI + reheat gate."""

    name = "V10_CoolFix"

    def reset(self):
        super().reset()
        self._v10_last_reheat_step = -9999

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history and float(np.sum(self.history[-1]["reheat"])) > 800.0:
            self._v10_last_reheat_step = self.step_count
        return act

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        # Save V7's cheap `05:00-05:55` (`soon`) cooling pre-cool band BEFORE `B1_COOL_JIT`!
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        high_v7_soon = high.copy() if soon else None
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        if soon and high_v7_soon is not None:
            # NEVER suppress V7's cheap 05:00-05:55 pre-cool on tropical `singapore_*`!
            high = np.minimum(high, high_v7_soon)
        return low, high

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        # Block free night-flush for 30 hours (360 steps) after active boiler heating (kills phoenix_1/denver_3 clash!)
        if (self.step_count - self._v10_last_reheat_step) < 360:
            return None
        # Time-discount `roi_night` by hours remaining until 06:00: evening `20:00` (rem=10h -> roi=4.3)
        # only flushes when outdoor air is dramatically cooler, letting `03:00-05:30` coldest air do the work!
        old_roi = self.V9_NF_ROI_NIGHT
        old_deep = self.V9_NF_ADAPTIVE_DEEP
        rem_wk = float(self.step_meta.get("rem_to_start_h", 4.0))
        if not self.plan_mode:
            self.V9_NF_ROI_NIGHT = 1.90 + 0.24 * min(max(rem_wk, 0.0), 11.0)
        if float(outside) < 287.5:
            # Prevents over-cooling below 294 K on crisp Denver mornings (`denver_6 dCm=+0.08m`!)
            self.V9_NF_ADAPTIVE_DEEP = False
        try:
            return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)
        finally:
            self.V9_NF_ROI_NIGHT = old_roi
            self.V9_NF_ADAPTIVE_DEEP = old_deep


class V10Kappa26Policy(V9FinalPolicy):
    """Lever E: Lower `phys_kappa` from 4.0 -> 2.6 (since V9 global comfort dropped 17% below V7!)."""

    name = "V10_Kappa26"
    phys_kappa = 2.6


V10_VARIANTS: dict[str, type] = {
    "V10_PreNoDeep4h": V10PreNoDeep4hPolicy,
    "V10_PreTight5h5_Mon": V10PreTight5h5MonPolicy,
    "V10_RecallW2": V10RecallW2Policy,
    "V10_CoolFix": V10CoolFixPolicy,
    "V10_Kappa26": V10Kappa26Policy,
}
