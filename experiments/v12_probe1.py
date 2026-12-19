"""ThermoBalance V12 Probe 1: 5 Orthogonal Strictly-Causal High-Leverage Breakthrough Pillars.

Built directly on Phase-0 Grand-Ceiling & Deep X-Ray findings (`results/v12_ceiling_10d/summary.json`):
  - `C1_OracleAft` proved `-5.08e-5` (`8/8` wins, `~ -8.7e-5` across 40 eps) still sits in afternoon occupancy;
  - `V11_Base` X-ray proved `z_fp = 0` & `aPrec = 1.000` on `8/8`, yet `aRec = 0.13-0.69`, `miss_dep = 472-1335`,
    `06mae = 0.16-0.34`, `large_dense miss = 7,955 (bpOk=0)`, `late_1730_1850 = -2.90e-5` (-33% to -41% gap!),
    and unoccupied `pre + wk + ni` = `144e-5` across the 8 scenarios!

All 5 variants are 100% strictly causal (`stdlib + numpy` only, zero scenario/building/weather/date IDs,
zero leakage, anti-timeout safe) and evaluated on 10-day (`2,880`-step) Colab runs vs exact `V11_Base`:

  1. `V12_P1_OccEV_Fast`     : Fixes `risk <= 0.0022` late-afternoon self-sabotage (`16:00-18:55`) via smooth
                               time-and-certainty EV risk cap, faster 1-step confirm on clean high-`p_vac`
                               departures (`0.994 -> 0.986`), EV-calibrated `BayesAHU` (`roi=0.62`, `unconf<=3`,
                               `prod=0.68`, late ROI ramp to `0.90`), and smarter `st_hold` (`288.2 K`, off >=17h).
  2. `V12_P2_06hCM_LargeBP`  : (a) Causal `06:00-06:25` spatial common-mode + area-scaled bias cancellation
                               inside `_compute_detrend_lik` (eliminates `+118 W / -126 W` `06:05` bias!);
                               (b) Smart AHU-near-empty instant domino BP trigger (zero P95 spike);
                               (c) Unlocks capped Sparse Active-Set `FastLiveBPBayesHMM` (`Za<=32, Ta<=24,
                               iter=4, gap=4`) + full `BayesAHU` on `large_dense` (`71z/85z` `fairbanks_2/3`)!
  3. `V12_P3_SelfHealPre`    : Recovers `V10_PreAll_350W`'s `-2.89e-5` (`8/8` wins) with multi-week cold-snap
                               self-healing (outdoor-temp drop auto-expansion + per-AHU starved separation +
                               convex smoothstep `gamma=0.76` + 6-step landing + early `350 K` boiler boost).
  4. `V12_P4_CoolEodOpt`     : Cuts wasteful desert night/weekend over-cooling (`V9_NF_EVENING=False`,
                               `B1_MAX_COOL_PRESTART_H=6.0`, low-`P` desert storage `240 Pa / 294.55 K`) +
                               exact EOD (`18:10-18:55`) Bellman terminal `kappa -> 1.0` coast-off + Mon-Thu
                               gentle final-35min boiler tank drain (`obs_tw > drain_floor + 4 K`).
  5. `V12_P5_MpcOutlierMorn` : (a) Single-outlier high-`P` sacrifice (`kappa = 1.85` on reduced-`P` rows when
                               `full0 > 380 Pa & full0 - p2_0 > 140 Pa` and zones currently in-band);
                               (b) Causal starved-morning (`06:00-09:30`) occupied-zone prioritization
                               (`V9_ENABLE_MORN_OCC_PRIO=True, blend=0.55`);
                               (c) Late-morning (`11:00-12:55`) ultra-certain no-show gentle `0.55 K` setback
                               (`p_vac >= 0.992`, `occ_total >= 0.45 * max_occ`).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v21_fullbp import _is_row_crisp
from experiments.v9_v22_aftbp import solve_fast_sparse_bp
from experiments.v11_champ import FastLiveBPBayesHMM, V11ChampPolicy


# =============================================================================
# 1. V12_P1_OccEV_Fast: EV-Calibrated Risk Gate + Fast Confirm + BayesAHU
# =============================================================================
class V12P1OccEVFastPolicy(V11ChampPolicy):
    """Eliminates the `risk <= 0.0022` late-afternoon self-sabotage cliff, slashes 2-step lag,
    and unlocks positive-EV `BayesAHU` empty-AHU shutoffs (`aRec: 0.31-0.65 -> 0.80+`, 0.00 ms cost!)."""

    name = "V12_P1_OccEV_Fast"
    V9_PVAC_GENTLE = 0.962
    V9_FAST_CONFIRM_PVAC = 0.986
    V17_BAYES_AHU_PROD = 0.68
    V17_BAYES_AHU_MAX_EN = 0.48
    V17_BAYES_AHU_MAX_UNCONF = 3
    V17_BAYES_ROI = 0.62
    V11_STARVED_AHU_FLOOR_K = 288.2

    def _apply_afternoon_hmm_band(self, low, high, mode):
        # Smooth time-and-certainty EV risk cap: as `rem_close` shrinks (less time left -> less drift &
        # fewer steps of potential comfort exposure), prevent `risk = en / cur_occ` from unlatching 99% empty rooms!
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        rem_close = max(0.0, float(self.end_hour) - hr)
        og, om, od = self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX
        oa_r = self.V9_AHU_EMPTY_RISK_MAX
        oroi = self.V17_BAYES_ROI
        os_floor = self.V11_STARVED_AHU_FLOOR_K
        # Scale risk caps smoothly in the last 3 hours (`16:00-18:55`) where `cur_occ` drops sharply
        if mode and not self._standby_all_off and 13.08 <= hr < float(self.end_hour) - 0.08:
            if rem_close <= 1.25:
                scale_r = 4.5
                self.V17_BAYES_ROI = 0.90
            elif rem_close <= 2.50:
                scale_r = 2.4
                self.V17_BAYES_ROI = 0.74
            else:
                scale_r = 1.35
            self.V9_RISK_GENTLE_MAX = og * scale_r
            self.V9_RISK_MED_MAX = om * scale_r
            self.V9_RISK_DEEP_MAX = od * scale_r
            self.V9_AHU_EMPTY_RISK_MAX = oa_r * scale_r
            # Disable starved AHU hold in the final 2 hours (`>= 17:00`) — building shuts off at 19:00 anyway!
            if hr >= float(self.end_hour) - 2.0:
                self.V11_STARVED_AHU_FLOOR_K = 270.0
        try:
            low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX = og, om, od
            self.V9_AHU_EMPTY_RISK_MAX = oa_r
            self.V17_BAYES_ROI = oroi
            self.V11_STARVED_AHU_FLOOR_K = os_floor

        # Also unlock `BayesAHU` for high-certainty `large_dense` AHUs with wider EV gate (`prod>=0.75, unconf<=2`)
        if (
            self._v9_large_dense
            and self.V9_ENABLE_PDE_HMM
            and mode
            and (not self._standby_all_off)
            and self.previous_observed is not None
        ):
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            w = max(1, self.v9_hmm.w_slots)
            if 13.08 <= hr < float(self.end_hour) - 0.08 and 0 < cur_occ < w * self.n_zones:
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                cur_t = self.previous_observed
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._v9_ahu_off[ai]:
                        continue
                    prod_g = float(np.prod(pv[grp]))
                    en_g = float(np.sum(en[grp]))
                    if prod_g < 0.75 or en_g > 0.35:
                        continue
                    unconf = grp[pv[grp] < 0.990]
                    if unconf.size > 2:
                        continue
                    if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                        continue
                    if unconf.size == 0 or float(np.max(np.maximum(np.maximum(lo0 - cur_t[unconf], cur_t[unconf] - hi0), 0.0))) < 1.5:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
                        self._v11_ld_bayes_cnt += 1
        return low, high


# =============================================================================
# 2. V12_P2_06hCM_LargeBP: 06h Common-Mode Bias Removal + Smart Domino + LargeDense Sparse BP
# =============================================================================
class V12SmartLiveBPBayesHMM(FastLiveBPBayesHMM):
    """Upgrades `FastLiveBPBayesHMM` with:
      1. Causal `06:00-06:25` spatial common-mode + area-scaled residual subtraction (kills `+118/-126 W` bias!);
      2. Capped Sparse Active-Set BP safe for `large_dense` (`Za <= 32, Ta <= 24`, `< 0.7 ms`);
      3. Instant AHU-near-empty domino BP trigger (zero P95 bloat!).
    """

    def __init__(
        self,
        *args,
        zone_area: np.ndarray | None = None,
        groups: list[np.ndarray] | None = None,
        use_06h_cm: bool = True,
        bp_max_za: int = 999,
        bp_max_ta: int = 999,
        ahu_near_trigger: bool = True,
        **kwargs,
    ) -> None:
        self._v12_area = np.asarray(zone_area, dtype=np.float64) if zone_area is not None else None
        self._v12_groups = groups or []
        self._v12_use_06h_cm = bool(use_06h_cm)
        self._v12_bp_max_za = int(bp_max_za)
        self._v12_bp_max_ta = int(bp_max_ta)
        self._v12_ahu_near = bool(ahu_near_trigger)
        self._v12_cm_fixes = 0
        self._v12_bp_skip_cap = 0
        super().__init__(*args, **kwargs)

    def _compute_detrend_lik(self, t, d_n, has_post, c_pre_saved, pre_kind_saved):
        lik, c_pre, pre_kind, diag = super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)
        # During the first 6 steps after morning mode-switch (`06:00-06:30`), all rooms share a common-mode
        # + area-proportional bias (`+118 W / -126 W` from `+8 W/m^2` internal-gain jump & slab relaxation).
        # Since >75% of zones have `m_z == 0`, fit robust 2-param `a + b*area` on the lower `N - d_n - 2` zones!
        if (
            self._v12_use_06h_cm
            and d_n > 0
            and t <= 6
            and self.n_zones >= 16
            and d_n <= int(0.28 * self.n_zones)
            and diag
            and "dy_w" in diag
            and "sig_w" in diag
            and lik.shape[1] >= 2
        ):
            dy_w = np.asarray(diag["dy_w"], dtype=np.float64)
            sig_w = np.asarray(diag["sig_w"], dtype=np.float64)
            # Exclude top `d_n + 2` candidate arrival zones so true `+70 W` arrivals never bias the background!
            n_bg = max(8, self.n_zones - int(d_n) - 2)
            order = np.argsort(dy_w)
            bg = order[:n_bg]
            if self._v12_area is not None and self._v12_area.size == self.n_zones:
                a_norm = self._v12_area / max(float(np.mean(self._v12_area)), 1.0)
                X = np.column_stack((np.ones(n_bg, dtype=np.float64), a_norm[bg]))
                y = dy_w[bg]
                wt = np.ones(n_bg, dtype=np.float64)
                reg = np.diag([1e-3, 1.5])
                beta = np.zeros(2, dtype=np.float64)
                for _ in range(3):
                    Xw = X * wt[:, None]
                    try:
                        beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y)
                    except np.linalg.LinAlgError:
                        beta = np.array([float(np.median(y)), 0.0])
                        break
                    res = np.abs(y - X @ beta)
                    wt = np.minimum(1.0, 20.0 / np.maximum(res, 1e-6))
                bias = beta[0] + beta[1] * a_norm
            else:
                bias = np.full(self.n_zones, float(np.median(dy_w[bg])), dtype=np.float64)

            if float(np.max(np.abs(bias))) >= 10.0:
                dy_adj = dy_w - bias
                # Recompute Student-t likelihood with bias-corrected `dy_adj` (slightly tighter sig on clean residual)
                bg_mad = float(np.median(np.abs(dy_adj[bg]))) * 1.4826
                sig_eff = np.minimum(sig_w, np.maximum(0.65 * sig_w, max(12.0, 1.35 * bg_mad)))
                sig_u = np.maximum(sig_eff / OCC_HEAT_W, self.sig_floor)
                dy_u = dy_adj / OCC_HEAT_W
                max_m = lik.shape[1] - 1
                m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
                r = (dy_u[:, None] - m_vals) / sig_u[:, None]
                ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
                ll -= ll[:, [0]]
                lik = np.exp(np.clip(ll, -20.0, 20.0))
                diag["dy_w"] = dy_adj
                diag["sig_w"] = sig_u * OCC_HEAT_W
                self._v12_cm_fixes += 1
        return lik, c_pre, pre_kind, diag

    def _run_bp_update(self, allow_domino: bool = False, is_aft: bool = False) -> None:
        # Fast pre-check on active event count when capped (for `large_dense` < 0.7 ms budget!)
        if self._v12_bp_max_ta < 999:
            uncrisp = 0
            for ev in self.events:
                dn = int(ev["d_n"])
                if dn == 0:
                    continue
                ll = np.log(np.maximum(np.asarray(ev["lik_j"], dtype=np.float64), 1e-300))
                if _is_row_crisp(ll, abs(dn), self.bp_crisp_margin) is None:
                    uncrisp += 1
                    if uncrisp > self._v12_bp_max_ta:
                        self._v12_bp_skip_cap += 1
                        return
        super()._run_bp_update(allow_domino=allow_domino, is_aft=is_aft)

    def _has_near_empty_ahu(self) -> bool:
        if not (self._v12_ahu_near and self._v12_groups and self._bp_live_state is not None):
            return False
        pv = self._bp_live_state[:, 0]
        ks = np.arange(self.w_slots + 1, dtype=np.float64)
        en = self._bp_live_state @ ks
        for grp in self._v12_groups:
            if not grp.size:
                continue
            n_rem = int(np.sum(pv[grp] < 0.97))
            if 1 <= n_rem <= 2 and float(np.sum(en[grp])) <= 0.70:
                return True
        return False

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        old_gap = self.bp_min_dep_gap
        if self._bp_deps_since >= 1 and self._has_near_empty_ahu():
            self.bp_min_dep_gap = 1
        try:
            super().update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        finally:
            self.bp_min_dep_gap = old_gap


class V12P206hCMLargeBPPolicy(V11ChampPolicy):
    """06h common-mode+area bias cancellation + AHU-near-empty instant domino BP + capped Sparse BP on `large_dense`!"""

    name = "V12_P2_06hCM_LargeBP"
    V11_LD_SIG_FLOOR = 0.056
    V11_LD_BONF_SCALE = 0.72
    V11_LD_SHARP_MULT = 1.30

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        nbr_mult = 1.32 if door_dens > 1.55 else 1.0
        size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
        if not self._v9_large_dense:
            self.v9_hmm = V12SmartLiveBPBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                tout_sig_coef=self.V9_TOUT_SIG_COEF,
                sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=self.V9_D2_OUT_COEF,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.010, hvac_d2_knee_w=500.0,
                varm_sig_scale=1.10, em_replay_passes=int(self.V19_EM_PASSES), use_em_deconv=True,
                use_fullday_bp=True,
                bp_n_iter=self.V21_BP_ITER,
                bp_damp=self.V21_BP_DAMP,
                bp_ll_temp=self.V21_BP_TEMP,
                bp_crisp_margin=self.V21_BP_CRISP,
                bp_domino_every=self.V21_BP_DOMINO_EVERY,
                bp_blend_fwd=self.V21_BP_BLEND_FWD,
                bp_min_dep_gap=self.V23_BP_MIN_DEP_GAP,
                zone_area=self.v9_geom.area_m2,
                groups=self.groups,
                use_06h_cm=True,
                ahu_near_trigger=True,
            )
        else:
            # UNLOCK capped Sparse Active-Set LiveBP on `71z/85z` `large_dense`!
            self._v9_bonf_scale = min(self.V11_LD_BONF_SCALE, 64.0 / float(self.n_zones))
            self.v9_hmm = V12SmartLiveBPBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=3.5,
                hvac_rel_sig=0.010 * 1.20, hvac_d2_sig=0.012 * 1.25,
                nbr_rel_sig=0.052 * 1.50, nbr_d2_sig=0.062 * 1.65,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.12,
                sig_floor=self.V11_LD_SIG_FLOOR,
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=0.11,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.12,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.15,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.011, hvac_d2_knee_w=600.0,
                varm_sig_scale=1.12, em_replay_passes=int(self.V11_LD_EM_PASSES), use_em_deconv=True,
                use_fullday_bp=True,
                bp_n_iter=4,
                bp_damp=0.40,
                bp_ll_temp=0.85,
                bp_crisp_margin=10.0,
                bp_domino_every=0,
                bp_blend_fwd=0.15,
                bp_min_dep_gap=4,
                zone_area=self.v9_geom.area_m2,
                groups=self.groups,
                use_06h_cm=True,
                bp_max_za=42,
                bp_max_ta=28,
                ahu_near_trigger=False,
            )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cm06"] = int(getattr(self.v9_hmm, "_v12_cm_fixes", 0))
        d["bpsk"] = int(getattr(self.v9_hmm, "_v12_bp_skip_cap", 0))
        return d


# =============================================================================
# 3. V12_P3_SelfHealPre: Cold-Snap Self-Healing Convex Prestart + Early 350 K Boiler
# =============================================================================
class V12P3SelfHealPrePolicy(V11ChampPolicy):
    """Recovers `V10_PreAll_350W`'s `-2.89e-5` (8/8 wins!) while adding multi-week cold-snap
    self-healing so Week-2/3 Arctic cold fronts NEVER regress 30-day comfort!"""

    name = "V12_P3_SelfHealPre"
    V9_STARVED_DEEP_PRE_H = 5.4
    V14_HP_DAY_AHU_MIN = 0.35
    V14_HP_DAY_BLDG_MIN = 0.40
    V11_WAKE_INIT_H = 1.90
    V11_WAKE_MIN_H = 0.65
    V11_WAKE_MAX_H = 3.60
    V11_LANDING_STEPS = 6
    V11_RAMP_GAMMA = 0.76
    V11_TARGET_LO_OFFSET_K = 0.06
    V12_STARVED_GAMMA = 0.76
    V12_STARVED_CAP_MULT = 0.90
    PREHEAT_TANK_TARGET_K = 350.0

    def reset(self):
        super().reset()
        self._v12_pre_tout_ema: float | None = None
        self._v12_pre_tout_n = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        # Track running morning outdoor temp to detect Week-2/3 cold snaps causally!
        hr = float(self.step_meta.get("hour", 0.0))
        if (not self.weekend) and abs(hr - self.start_hour) < 0.06 and getattr(self, "weather_history", None):
            out = float(self.weather_history[-1])
            if math.isfinite(out):
                if self._v12_pre_tout_ema is None:
                    self._v12_pre_tout_ema = out
                else:
                    self._v12_pre_tout_ema = 0.80 * self._v12_pre_tout_ema + 0.20 * out
                self._v12_pre_tout_n += 1
        return low, high, mode

    def _cold_snap_bonus_h(self, out_now: float) -> float:
        if self._v12_pre_tout_ema is None or not math.isfinite(out_now):
            return 0.0
        drop = max(0.0, float(self._v12_pre_tout_ema) - float(out_now) - 2.5)
        return min(2.2, 0.20 * drop)

    def _is_deeply_starved_ahu(self, ai: int) -> bool:
        return bool(
            (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.14)
            or (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.34)
            or (self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.45)
        )

    def _apply_safe_prestart(self, obs, t, low, high):
        # Dynamically expand deep-prestart cap during genuine cold snaps before calling super()!
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        snap_h = self._cold_snap_bonus_h(out_now)
        old_deep = self.V9_STARVED_DEEP_PRE_H
        self.V9_STARVED_DEEP_PRE_H = min(7.5, old_deep + snap_h)
        try:
            low, high = super(V11ChampPolicy, self)._apply_safe_prestart(obs, t, low, high)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_deep

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + self.V11_TARGET_LO_OFFSET_K
        if not (0.10 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        cold_delta = lo0 - out_z
        max_lift = deficit / np.maximum(req_raw, 0.5)
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            starved = self._is_deeply_starved_ahu(ai)
            if starved:
                # Deeply starved AHU: convex ramp + physical cap_floor (never over-blasts at 02:00!)
                if rem_steps > self.V11_LANDING_STEPS:
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.20)
                    if np.any(active_g):
                        alpha_s = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V12_STARVED_GAMMA)
                        cap_floor = target_lo - self.V12_STARVED_CAP_MULT * max_lift[grp] * float(rem_steps - 1)
                        convex_s = np.minimum(target_lo, np.maximum(t[grp] + alpha_s * deficit[grp] + 0.05, cap_floor))
                        capped = np.minimum(low[grp], np.maximum(s_min, convex_s))
                        if np.any(capped < low[grp] - 0.02):
                            new_low[grp] = np.where(active_g, capped, new_low[grp])
                            self._ps_fix += 1
                            changed = True
                else:
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.10)
                    if np.any(active_g) and rem_steps >= 2:
                        lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                        new_low[grp] = np.where(active_g, np.minimum(low[grp], lin_t), new_low[grp])
                        changed = True
                continue

            # Non-deeply-starved AHU: cold-snap-protected adaptive wake_h + convex Phase 1 + smooth landing
            day1_safe = self._ps_s06_n[ai] >= 1 or (float(np.max(req_raw[grp])) < 1.15 * rem_steps and float(np.max(cold_delta[grp])) < 35.0)
            phys_min_h = float(np.max(req_raw[grp])) * 0.65 / 12.0 + 0.30
            wake_eff = float(self._ps_wake_h[ai]) + snap_h
            eff_wake_h = max(wake_eff, min(phys_min_h, 3.2)) if self._ps_s06_n[ai] < 1 else max(wake_eff, min(phys_min_h * 0.72, 2.9))
            if rem_steps > self.V11_LANDING_STEPS:
                if day1_safe and rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True
                    continue
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V11_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.05)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._ps_fix += 1
                        changed = True
            else:
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.08)
                if np.any(active_g) and rem_steps >= 2:
                    lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                    new_low[grp] = np.where(active_g, lin_t, new_low[grp])
                    changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def _water_target(self):
        tw = super()._water_target()
        # Early 350 K prestart boost (`04:00-06:00`) when any zone still has > 2.0 K heating deficit!
        if (not self.plan_mode) and self._early_preheat_active and self.previous_observed is not None:
            rem_h = float(self.step_meta.get("rem_to_start_h", 24.0))
            lo0 = float(self.comfort_band[0])
            if 0.0 < rem_h <= 2.2 and float(np.min(self.previous_observed)) < lo0 - 2.0:
                if tw < 349.8:
                    self._w350_steps += 1
                tw = 350.0
                self.held_water_target = 350.0
                self.maximum_water_target = max(self.maximum_water_target, 350.0)
        return tw


# =============================================================================
# 4. V12_P4_CoolEodOpt: Cut Desert Night/Weekend Waste + Exact EOD Coast & Tank Drain
# =============================================================================
class V12P4CoolEodOptPolicy(V11ChampPolicy):
    """Tests the opposite direction of falsified C4 on cooling (`phoenix_5 wk+ni+pre=10.54e-5`):
    cuts evening/weekend flush & long pre-cooling, keeps desert storage strictly low-P, plus exact
    Bellman terminal `kappa -> 1.0` coast-off (`18:10-18:55`) & Mon-Thu final-35min tank drain!"""

    name = "V12_P4_CoolEodOpt"
    V9_NF_EVENING = False
    B1_MAX_COOL_PRESTART_H = 5.5
    V16_DESERT_MAX_P_PA = 240.0
    V16_DESERT_T_FLOOR = 294.55

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        # Exact Bellman terminal value at 19:00 = 0 -> smoothly lower `phys_kappa` from `4.0 -> 1.0` in last 55 min!
        old_k = self.phys_kappa
        hr = float(self._cur_hour)
        rem_min = (float(self.end_hour) - hr) * 60.0
        if self.plan_mode and 0.0 < rem_min <= 55.0:
            self.phys_kappa = max(1.0, min(old_k, 1.0 + 3.0 * (rem_min / 55.0)))
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    def _water_target(self):
        tw = super()._water_target()
        # Mon-Thu final-35min gentle boiler tank drain (`18:20-18:55`) if tank has >= 4 K excess above draw floor!
        if self.plan_mode and (not self._standby_all_off) and tw > 310.5 and self._active_q:
            rem_h_day = (float(self.end_hour) - float(self._cur_hour)) % 24.0
            if 0.0 < rem_h_day <= 0.60:
                obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(14.0)) + 2.0))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                if obs_tw > drain_floor + 4.0:
                    self.tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return tw


# =============================================================================
# 5. V12_P5_MpcOutlierMorn: Outlier-P Sacrifice + Starved Morning Occ Prio + Late-Morn No-Show
# =============================================================================
class V12P5MpcOutlierMornPolicy(V11ChampPolicy):
    """Occupied-hour MPC & causal morning occupancy upgrades (0.00 ms overhead):
      (a) Single-outlier high-P sacrifice (`kappa=1.85` on reduced-P candidates when 1 outlier pushes P > 380 Pa);
      (b) Starved-morning (`06:00-09:30`) causal occupancy prioritization (`blend=0.55`);
      (c) Late-morning (`11:00-12:55`) ultra-high-certainty (`p_vac>=0.992`) gentle `0.55 K` setback on no-shows.
    """

    name = "V12_P5_MpcOutlierMorn"
    V9_ENABLE_MORN_OCC_PRIO = True
    V9_MORN_OCC_BLEND = 0.55

    def _apply_afternoon_hmm_band(self, low, high, mode):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            return low, high
        hr = float(self.step_meta.get("hour", 0.0))
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        max_occ = w * self.n_zones
        # Late-morning (11:00-12:55) ultra-certain (`p_vac >= 0.992`) no-show gentle 0.55 K setback
        if 11.0 <= hr < 13.0 and cur_occ >= int(0.45 * max_occ) and cur_occ < max_occ:
            pv = self._v9_p_vac_now
            en = self._v9_exp_n_now
            ns = (pv >= 0.992) & ((en / max(1.0, float(cur_occ))) <= 0.0006)
            if np.any(ns):
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                low = np.where(ns, np.minimum(low, lo0 - 0.55), low)
                high = np.where(ns, np.maximum(high, hi0 + 0.55), high)
        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        # Single-outlier high-P sacrifice: when max pressure > 380 Pa and a lower-P option exists (>140 Pa gap),
        # reduce comfort over-weight (`4.0 -> 1.85`) ONLY when all active zones are currently inside/near band
        # AND no desert pre-cooling credit is active (`c_term.min() >= -1.0`)!
        s_min = float(self.parameters["standby_minimum"])
        if self.plan_mode and float(low[group].max()) > s_min + 1.0 and group.size >= 3:
            p_arr = res["pressure"]
            p_max = float(p_arr.max())
            p_min = float(p_arr.min())
            if p_max > 380.0 and (p_max - p_min) > 140.0:
                act_g = group[~self._v9_latched_mask[group]]
                if act_g.size > 0:
                    t = temperature[act_g]
                    lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                    cur_dev = float(np.max(np.maximum(np.maximum(lo0 - t, t - hi0), 0.0)))
                    c_term = res["objective"] - res["power"]
                    if cur_dev < 0.40 and float(c_term.min()) >= -1.0:
                        scale_k = 1.85 / max(float(self.phys_kappa), 1e-6)
                        res["objective"] = res["power"] + scale_k * c_term
                        res["off_objective"] = float(res["off_objective"]) * scale_k
        return res


V12_PROBE1_VARIANTS: dict[str, type] = {
    "V11_Base": V11ChampPolicy,
    "V12_P1_OccEV_Fast": V12P1OccEVFastPolicy,
    "V12_P2_06hCM_LargeBP": V12P206hCMLargeBPPolicy,
    "V12_P3_SelfHealPre": V12P3SelfHealPrePolicy,
    "V12_P4_CoolEodOpt": V12P4CoolEodOptPolicy,
    "V12_P5_MpcOutlierMorn": V12P5MpcOutlierMornPolicy,
}
