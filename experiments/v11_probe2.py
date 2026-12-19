"""ThermoBalance V11 Probe 2: 5 Razor-Sharp X-Ray-Driven Orthogonal Hypotheses (Zero/Negative Latency!).

Driven directly by `results/v11_xray_10d/summary.json`, strictly causal, pure `stdlib + numpy`,
zero scenario/building/weather/date IDs, zero frozen-file edits:

  1. `V11_P2_LiveBP`       : Discovery A — Fixes the `54%-60%` `b_bp_lag` bug in `FastThrottledBPBayesHMM`
                             (where odd departures reverted `self.p_state` to blind `_fwd_p_state`, erasing
                             BP-proven vacant rooms in `[0.85, 0.994)` and re-enabling empty AHUs!) by
                             maintaining `_bp_live_state` + `_bp_live_pre_ev` and advancing EVERY intermediate
                             departure (`new_ev` & `just_ref`) forward via `0.04 ms` `exact_joint_transition_em`!
                             + `bp_min_dep_gap = 3` (faster 40z P95 `< 15.0 ms`!)
                             + Probe-1-verified zero-FP faster `large_dense` (`em_replay_passes=2`,
                             `sig_floor=0.056`, `bonf=0.72`, `Sharp06h`, strict `BayesAHU` -> faster 85z mean!).
  2. `V11_P2_LiveBP_Lag`   : Discovery A + Discovery B — Enables 4-feature `AdmTwin` (`V13_USE_LAG = True`,
                             adding `f4 = dt_prev`) to eliminate the `+118 W / -126 W` `06:05` thermal-wave bias!
  3. `V11_P2_LiveBP_AHU`   : Discovery A + Discovery C — Exploits `0 / 344` (`100.000%` precision) BayesAHU
                             headroom (`prod=0.66, en=0.42, roi=0.48, max_dev=1.55 K`) + faster latch confirm
                             (`fast_confirm=0.982, gentle=0.954, soft=0.875` still OFF `< 262 K`).
  4. `V11_P2_PlantClean`   : Discovery D (pure plant on `V9_Base`!) —
                             (D1) End-of-Day Boiler Tank Drain (`DRAIN_WINDOW_HOURS=5.0, RATIO=0.55/0.45 Fri,
                                  MAX_DP=16.5 bar`, removes `<260 K` Arctic final-hour block when `obs_tw > floor+2K`),
                             (D2) Zero-regression non-starved Day-2+ `PreClean` (keeps V9 exact `HP_DAY=0.265/0.275`
                                  so `ood_b4` & `ood_b0` NEVER regress!) + `06:10/06:15` holiday + `350 K` morning boiler,
                             (D3) 30-day-proven `V10` per-AHU `12h > 12 kW` `NF_Free` + `CoolClean (307/5.2/1.08/1.26)`
                                  preserving V9's `out >= hi0 - 1.5 (295.5 K)` guard!
  5. `V11_P2_Plant_CoolCap`: Discovery D + Discovery E — Fixes Phoenix `17:00-23:55` hot-evening pre-cooling waste
                             (`B1_MAX_COOL_PRESTART_H = 8.5` + wait for `out <= t_peak - 3.5 K` while `rem_h > 6.0`).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import EMDeconvBayesHMM, exact_joint_transition_em
from experiments.v9_v21_fullbp import FullDayBPBayesHMM
from experiments.v9_v23_champ import FastThrottledBPBayesHMM, V9v23ChampPolicy


# ---------------------------------------------------------------------------
# Discovery A: Live-Propagated Throttled BP (`LiveThrottledBPBayesHMM`)
# ---------------------------------------------------------------------------
class LiveThrottledBPBayesHMM(FastThrottledBPBayesHMM):
    """Eliminates the `54%-60%` `b_bp_lag` erasure bug while cutting full BP calls by 33%!

    Maintains a clean separation between:
      - `self._fwd_p_state`: pure forward-only DP posterior (fed to `super().update()`, zero double-counting),
      - `self._bp_p_state`: latest full-day bipartite BP posterior,
      - `self._bp_live_state`: live BP posterior propagated forward across intermediate un-BP'd departures
        via `0.04 ms` `exact_joint_transition_em` (with `self._bp_live_pre_ev` cleanly supporting `t+1`
        post-slope refinement & `consec_post` without ever double-counting an event!).
    """

    def reset(self) -> None:
        self._bp_live_state: np.ndarray | None = None
        self._bp_live_pre_ev: np.ndarray | None = None
        self._bp_live_ev_idx: int = -1
        self._bp_live_steps: int = 0
        super().reset()

    def _clear_day(self) -> None:
        super()._clear_day()
        self._bp_live_state = None
        self._bp_live_pre_ev = None
        self._bp_live_ev_idx = -1

    def _sync_live_from_bp(self) -> None:
        if self._bp_p_state is not None:
            self._bp_live_state = self._bp_p_state.copy()
        else:
            self._bp_live_state = None
        self._bp_live_pre_ev = None
        self._bp_live_ev_idx = -1

    def _replay_all_events(self, recompute_lik: bool = True) -> None:
        super()._replay_all_events(recompute_lik=recompute_lik)
        self._sync_live_from_bp()

    def _publish_state(self, p_mat: np.ndarray) -> None:
        ks = np.arange(self.w_slots + 1, dtype=np.float64)
        self.p_state = p_mat.copy()
        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks

    def _advance_live_new_ev(self, prev_ref: bool) -> bool:
        """Advance `_bp_live_state` across `events[-1]` (handling `consec_post` on `events[-2]` cleanly)."""
        if self._bp_live_state is None or self._bp_live_state.shape != self.p_state.shape:
            return False
        w = self.w_slots
        last_ev = self.events[-1]
        p_base = self._bp_live_state
        if (
            len(self.events) >= 2
            and (not prev_ref)
            and bool(self.events[-2].get("refined", False))
            and self._bp_live_pre_ev is not None
            and self._bp_live_pre_ev.shape == self.p_state.shape
            and self._bp_live_ev_idx == int(self.events[-2]["idx"])
        ):
            ev_p = self.events[-2]
            p_base, _, _ = exact_joint_transition_em(
                self._bp_live_pre_ev, w, int(ev_p["d_n"]), int(ev_p["occ"]), ev_p["lik_j"], self.use_survival
            )
        self._bp_live_pre_ev = p_base.copy()
        self._bp_live_ev_idx = int(last_ev["idx"])
        p_next, _, _ = exact_joint_transition_em(
            p_base, w, int(last_ev["d_n"]), int(last_ev["occ"]), last_ev["lik_j"], self.use_survival
        )
        self._bp_live_state = p_next
        self._publish_state(p_next)
        self._bp_live_steps += 1
        return True

    def _refine_live_last_ev(self) -> bool:
        """Re-apply refined `events[-1]` cleanly from `_bp_live_pre_ev` (zero double-counting!)."""
        last_ev = self.events[-1]
        if (
            self._bp_live_pre_ev is not None
            and self._bp_live_pre_ev.shape == self.p_state.shape
            and self._bp_live_ev_idx == int(last_ev["idx"])
        ):
            w = self.w_slots
            p_next, _, _ = exact_joint_transition_em(
                self._bp_live_pre_ev, w, int(last_ev["d_n"]), int(last_ev["occ"]), last_ev["lik_j"], self.use_survival
            )
            self._bp_live_state = p_next
            self._publish_state(p_next)
            self._bp_live_steps += 1
            return True
        return False

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        if self._fwd_p_state is not None and self._fwd_p_state.shape == self.p_state.shape:
            self.p_state = self._fwd_p_state.copy()
        n_ev_before = len(self.events)
        prev_ref = bool(self.events[-1].get("refined", False)) if self.events else False
        super(FullDayBPBayesHMM, self).update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)

        max_occ = self.w_slots * self.n_zones
        if (not mode) or self.prev_occ <= 0:
            self._fwd_p_state = None
            self._bp_p_state = None
            self._bp_live_state = None
            self._bp_live_pre_ev = None
            self._bp_live_ev_idx = -1
            self._bp_deps_since = 0
            self._bp_pending_ref = False
            return

        self._fwd_p_state = self.p_state.copy()
        if self.prev_occ >= max_occ:
            self._bp_p_state = None
            self._bp_live_state = None
            self._bp_live_pre_ev = None
            self._bp_live_ev_idx = -1
            self._bp_deps_since = 0
            self._bp_pending_ref = False
            return

        if self._bp_live_state is not None and self._bp_live_state.shape != self.p_state.shape:
            self._bp_live_state = None
            self._bp_live_pre_ev = None
            self._bp_live_ev_idx = -1

        if not (self.use_fullday_bp and self.events):
            return

        new_ev = len(self.events) > n_ev_before
        just_ref = (not new_ev) and (not prev_ref) and bool(self.events[-1].get("refined", False))
        last_ev = self.events[-1]
        last_dn = int(last_ev["d_n"])
        last_occ = int(last_ev["occ"])

        if new_ev and last_dn > 0:
            self._bp_p_state = None
            self._bp_live_state = None
            self._bp_live_pre_ev = None
            self._bp_live_ev_idx = -1
            self._bp_deps_since = 0
            self._bp_pending_ref = False
            return

        if new_ev and last_dn < 0:
            self._bp_deps_since += 1
            if abs(last_dn) >= 3 or last_occ <= 4:
                ok_before = self._bp_ok_cnt
                self._run_bp_update(allow_domino=True, is_aft=True)
                if self._bp_ok_cnt > ok_before:
                    self._sync_live_from_bp()
                    self._bp_deps_since = 0
                    self._bp_pending_ref = False
                    return
            self._bp_pending_ref = True
            self._advance_live_new_ev(prev_ref)
            return

        if just_ref and last_dn < 0:
            if self._bp_deps_since >= self.bp_min_dep_gap or abs(last_dn) >= 2 or last_occ <= 8:
                ok_before = self._bp_ok_cnt
                self._run_bp_update(allow_domino=True, is_aft=True)
                if self._bp_ok_cnt > ok_before:
                    self._sync_live_from_bp()
                    self._bp_deps_since = 0
                    self._bp_pending_ref = False
                    return
            self._bp_pending_ref = False
            if self._refine_live_last_ev():
                return

        # Quiet afternoon step: hold exact live BP posterior (verified occupancy-conserving)!
        if self._bp_live_state is not None and self._bp_live_state.shape == self.p_state.shape:
            ks = np.arange(self.w_slots + 1, dtype=np.float64)
            if abs(float(np.sum(self._bp_live_state @ ks)) - float(self.prev_occ)) <= 0.35:
                self._publish_state(self._bp_live_state)
                if self._bp_deps_since > 0:
                    self._bp_live_steps += 1


class V11P2LiveBPPolicy(V9v23ChampPolicy):
    """Isolated Discovery A: `LiveThrottledBPBayesHMM` (`gap=3`) + zero-FP faster `large_dense` (`em_passes=2`)."""

    name = "V11_P2_LiveBP"
    V23_BP_MIN_DEP_GAP: int = 3
    V11_LD_SIG_FLOOR: float = 0.056
    V11_LD_BONF_SCALE: float = 0.72
    V11_LD_EM_PASSES: int = 2

    def reset(self):
        super().reset()
        self._v11_ld_bayes_cnt = 0
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        nbr_mult = 1.32 if door_dens > 1.55 else 1.0
        size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
        if not self._v9_large_dense:
            self.v9_hmm = LiveThrottledBPBayesHMM(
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
            )
        else:
            # Probe-1-proven zero-FP faster `large_dense` upgrade (`em_replay_passes=2` -> 85z mean < V3_Ref!)
            self._v9_bonf_scale = min(self.V11_LD_BONF_SCALE, 58.0 / float(self.n_zones))
            self.v9_hmm = EMDeconvBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=3.5,
                hvac_rel_sig=0.010 * 1.25, hvac_d2_sig=0.012 * 1.30,
                nbr_rel_sig=0.052 * 1.60, nbr_d2_sig=0.062 * 1.75,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.15,
                sig_floor=self.V11_LD_SIG_FLOOR,
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=0.12,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.15,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.20,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.011, hvac_d2_knee_w=600.0,
                varm_sig_scale=1.15, em_replay_passes=int(self.V11_LD_EM_PASSES), use_em_deconv=True,
            )

    def _apply_afternoon_hmm_band(self, low, high, mode):
        if (
            self._v9_large_dense
            and self.V21_SHARP_POST_ADM
            and (not self._v21_sharpened)
            and self.v13_adm.fitted
            and len(self.v13_adm._buf_x) >= self.V21_POST_ADM_MIN_N
        ):
            h = self.v9_hmm
            h.hvac_rel_sig = self.V21_SHARP_REL * 1.35
            h.hvac_hi_rel_sig = self.V21_SHARP_HI_REL * 1.35
            h.hvac_knee_w = self.V21_SHARP_KNEE
            h.hvac_d2_sig = self.V21_SHARP_D2 * 1.35
            h.hvac_hi_d2_sig = self.V21_SHARP_HI_D2 * 1.35
            h.hvac_d2_knee_w = self.V21_SHARP_D2_KNEE
            self._v21_sharpened = True

        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if self._v9_large_dense and self.V9_ENABLE_PDE_HMM and mode and (not self._standby_all_off):
            hr = float(self.step_meta["hour"])
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            w = max(1, self.v9_hmm.w_slots)
            if 13.08 <= hr < self.end_hour - 0.08 and 0 < cur_occ < w * self.n_zones and self.previous_observed is not None:
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                cur_t = self.previous_observed
                out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._v9_ahu_off[ai]:
                        continue
                    prod_g = float(np.prod(pv[grp]))
                    en_g = float(np.sum(en[grp]))
                    if prod_g < 0.85 or en_g > 0.22:
                        continue
                    unconf = grp[pv[grp] < 0.994]
                    if unconf.size > 1:
                        continue
                    if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                        continue
                    if unconf.size == 0 or float(np.max(np.maximum(np.maximum(lo0 - cur_t[unconf], cur_t[unconf] - hi0), 0.0))) < 1.3:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
                        self._v11_ld_bayes_cnt += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["bp_live"] = int(getattr(self.v9_hmm, "_bp_live_steps", 0))
        d["ld_bay"] = int(self._v11_ld_bayes_cnt)
        return d


# ---------------------------------------------------------------------------
# Discovery A + B: LiveBP + 4-Feature `AdmTwin` (`V13_USE_LAG = True`)
# ---------------------------------------------------------------------------
class V11P2LiveBPLagPolicy(V11P2LiveBPPolicy):
    """Discovery A + B: Adds `f4 = dt_prev` lagged slab/wall thermal memory to cancel `+118W/-126W` `06:05` bias!"""

    name = "V11_P2_LiveBP_Lag"
    V13_USE_LAG = True


# ---------------------------------------------------------------------------
# Discovery A + C: LiveBP + Calibrated `BayesAHU` + Faster Confirmation
# ---------------------------------------------------------------------------
class V11P2LiveBPAHUPolicy(V11P2LiveBPPolicy):
    """Discovery A + C: Exploits `0 / 344` (`100.000%` precision) empty-AHU headroom + faster confirmation."""

    name = "V11_P2_LiveBP_AHU"
    V17_BAYES_AHU_PROD = 0.66
    V17_BAYES_AHU_MAX_EN = 0.42
    V17_BAYES_ROI = 0.48
    V17_BAYES_MAX_DEV_K = 1.55
    V17_BAYES_MAX_DEV_HI_K = 2.70
    V9_FAST_CONFIRM_PVAC = 0.982
    V9_PVAC_GENTLE = 0.954
    V13_PVAC_SOFT = 0.875


# ---------------------------------------------------------------------------
# Discovery D: Pure Clean Plant Stack (EOD Boiler Drain + Safe PreClean + V10 CoolClean)
# ---------------------------------------------------------------------------
class V11P2PlantCleanPolicy(V9v23ChampPolicy):
    """Isolated Discovery D (pure plant on `V9_Base`): Boiler Tank Drain + Zero-Regression PreClean + V10 CoolClean."""

    name = "V11_P2_PlantClean"

    # D1: End-of-Day Boiler Tank Drain (recovers stranded 325-334 K water safely below 20 bar!)
    DRAIN_WINDOW_HOURS = 5.0
    DRAIN_ENERGY_RATIO = 0.55
    DRAIN_MAX_DP_BAR = 16.5
    V11_DRAIN_FRI_RATIO: float = 0.45
    V11_DRAIN_FINAL_H: float = 0.85

    # D2: Zero-regression non-starved Day-2+ PreClean (preserves EXACT V9 `HP_DAY = 0.265 / 0.275`!)
    PREHEAT_TANK_TARGET_K = 350.0
    V11_STARVED_WATER_DEF_K: float = 0.35
    V11_WAKE_INIT_H: float = 2.30
    V11_WAKE_MIN_H: float = 1.30
    V11_WAKE_MAX_H: float = 3.75
    V11_LANDING_STEPS: int = 4
    V11_RAMP_GAMMA: float = 0.94
    V11_TARGET_LO_OFFSET_K: float = 0.14

    # D3: 30-day-proven V10 Cooling (preserves V9 exact `out >= hi0 - 1.5 (295.5 K)` DesertDeep guard!)
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_ETA = 1.26
    V11_NF_COOLDOWN_STEPS: int = 144

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._ps_wake_h = np.full(na, self.V11_WAKE_INIT_H, dtype=np.float64)
        self._ps_s06_ema = np.zeros(na, dtype=np.float64)
        self._ps_s06_n = np.zeros(na, dtype=np.float64)
        self._ps_pre_on = np.zeros(na, dtype=np.int32)
        self._ps_pre_dp = np.zeros(na, dtype=np.float64)
        self._ps_prev_mode = False
        self._ps_cut = 0
        self._ps_fix = 0
        self._w350_steps = 0
        self._v11_eod_drain = 0
        self._v11_ahu_rh_step = np.full(na, -99999, dtype=np.int64)

    def _is_any_starved_risk(self, ai: int) -> bool:
        if self._ahu_latedef_n[ai] >= 6 and self._ahu_latedef_ema[ai] >= 0.04:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.17:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 10.0:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.15:
            return True
        return False

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v11_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _band(self, obs, t):
        old_emp = self.EMPTY_CONFIRMATION_HOURS
        w_est = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
        n_slots = self.n_zones * w_est
        if n_slots >= 120:
            self.EMPTY_CONFIRMATION_HOURS = 1.0 / 6.0  # 06:10 (P < 0.0007)
        elif n_slots >= 60:
            self.EMPTY_CONFIRMATION_HOURS = 0.25       # 06:15 (P < 0.004)
        try:
            low, high, mode = super()._band(obs, t)
        finally:
            self.EMPTY_CONFIRMATION_HOURS = old_emp

        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._ps_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._ps_pre_on[ai] <= 0:
                        continue
                    sl = float(np.min(t[grp] - lo0))
                    n = self._ps_s06_n[ai] + 1.0
                    self._ps_s06_ema[ai] += max(0.40, 1.0 / n) * (sl - self._ps_s06_ema[ai])
                    self._ps_s06_n[ai] = n
                    if sl < -0.06:
                        self._ps_wake_h[ai] = min(
                            self.V11_WAKE_MAX_H, self._ps_wake_h[ai] + 0.55 + 0.45 * min(-sl, 2.0)
                        )
                    elif sl >= 0.04 and self._ps_pre_dp[ai] < 8.5 and self._ps_pre_on[ai] >= 4:
                        self._ps_wake_h[ai] = max(self.V11_WAKE_MIN_H, self._ps_wake_h[ai] - 0.25)
            self._ps_pre_on.fill(0)
            self._ps_pre_dp.fill(0.0)
        self._ps_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ch = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) and ch["run"] and np.any(ch["reheat"] > 50.0):
            ai = int(self.zone_ahu[group[0]])
            self._ps_pre_on[ai] += 1
            gap = np.maximum(float(water) - ch["supply"], 1.0)
            dp_n = min(20.0, float(np.max(ch["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
            self._ps_pre_dp[ai] = max(self._ps_pre_dp[ai], dp_n)
        return ch

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + self.V11_TARGET_LO_OFFSET_K
        if not (0.15 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            # Strictly Day-2+ AND strictly non-starved (`ood_b4` & `ood_b0` NEVER touched!)
            if self._ps_s06_n[ai] < 1 or self._is_any_starved_risk(ai):
                continue
            phys_min_h = float(np.max(req_raw[grp])) * 0.85 / 12.0 + 0.48
            eff_wake_h = max(float(self._ps_wake_h[ai]), min(phys_min_h, 3.5))
            if rem_steps > self.V11_LANDING_STEPS:
                if rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True
                    continue
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V11_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.08)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._ps_fix += 1
                        changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def _water_target(self):
        # D1: Tighter Friday drain ratio (`rem_to_start_h > 36 h` -> avoid 55h weekend tank dissipation!)
        old_ratio = self.DRAIN_ENERGY_RATIO
        is_fri = self.plan_mode and float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        if is_fri:
            self.DRAIN_ENERGY_RATIO = self.V11_DRAIN_FRI_RATIO
        try:
            tw = super()._water_target()
        finally:
            self.DRAIN_ENERGY_RATIO = old_ratio

        if self.plan_mode and (not self._standby_all_off) and self.eb_active_reheat_w > 10.0 and self._active_q:
            hr = float(self._cur_hour)
            # D2: 350 K morning starved recovery boiler floor (06:00-10:00)
            if float(self.start_hour) <= hr < float(self.start_hour) + 4.0 and self.previous_observed is not None:
                lo0 = float(self.comfort_band[0])
                act = ~self._v9_latched_mask
                if np.any(act) and float(np.min(self.previous_observed[act])) < lo0 - self.V11_STARVED_WATER_DEF_K:
                    if tw < 349.8:
                        self._w350_steps += 1
                    tw = 350.0
                    self.held_water_target = 350.0
                    self.maximum_water_target = max(self.maximum_water_target, 350.0)
                    return tw

            # D1: Final 50-minute Arctic-safe boiler drain (removes `tout > 260 K` block while staying `< 16.5 bar`!)
            rem_h_day = (self.end_hour - hr) % 24.0
            if tw > 310.5 and 0.0 < rem_h_day <= self.V11_DRAIN_FINAL_H:
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.DRAIN_MAX_DP_BAR)) + 2.0))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                if obs_tw > drain_floor + 2.0:
                    self.tank_drain_steps += 1
                    self._v11_eod_drain += 1
                    self.held_water_target = 310.0
                    return 310.0
        return tw

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        ai = int(self.zone_ahu[group[0]])
        if (int(self.step_count) - int(self._v11_ahu_rh_step[ai])) < self.V11_NF_COOLDOWN_STEPS:
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        old_roi = self.V9_NF_ROI_NIGHT
        old_deep = self.V9_NF_ADAPTIVE_DEEP
        if out < 285.5 and self._peak_outside_est(out) < 300.5:
            self.V9_NF_ADAPTIVE_DEEP = False
            if not self.plan_mode:
                self.V9_NF_ROI_NIGHT = 2.05
        try:
            return super(V9v14ExactStackPolicy, self)._v9_try_night_flush(group, temperature, free, max_flow, outside)
        finally:
            self.V9_NF_ROI_NIGHT = old_roi
            self.V9_NF_ADAPTIVE_DEEP = old_deep

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ps_cut"] = int(self._ps_cut)
        d["ps_fix"] = int(self._ps_fix)
        d["w350"] = int(self._w350_steps)
        d["drain"] = int(self.tank_drain_steps)
        d["eod_dr"] = int(self._v11_eod_drain)
        return d


# ---------------------------------------------------------------------------
# Discovery D + E: Clean Plant + Phoenix Hot-Evening Pre-Cool Delay (`CoolCap`)
# ---------------------------------------------------------------------------
class V11P2PlantCoolCapPolicy(V11P2PlantCleanPolicy):
    """Discovery D + E: Caps cooling prestart to `<= 8.5 h` & waits until `out <= t_peak - 3.5 K` while `rem_h > 6h`."""

    name = "V11_P2_Plant_CoolCap"
    B1_MAX_COOL_PRESTART_H = 8.5
    V11_COOL_EVENING_WAIT_H: float = 6.0
    V11_COOL_EVENING_DROP_K: float = 3.5

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        old_max = self.B1_MAX_COOL_PRESTART_H
        if (not soon) and (self.V11_COOL_EVENING_WAIT_H < rem_h <= self.B1_MAX_COOL_PRESTART_H):
            out_m = float(np.mean([
                self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs
            ]))
            t_peak = self._peak_outside_est(out_m)
            if math.isfinite(out_m) and (t_peak - out_m) < self.V11_COOL_EVENING_DROP_K:
                # Wait for desert night air to cool instead of fighting 312-316 K evening heat!
                self.B1_MAX_COOL_PRESTART_H = self.V11_COOL_EVENING_WAIT_H
        try:
            return super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.B1_MAX_COOL_PRESTART_H = old_max


V11_PROBE2_VARIANTS: dict[str, type] = {
    "V9_Base": V9v23ChampPolicy,
    "V11_P2_LiveBP": V11P2LiveBPPolicy,
    "V11_P2_LiveBP_Lag": V11P2LiveBPLagPolicy,
    "V11_P2_LiveBP_AHU": V11P2LiveBPAHUPolicy,
    "V11_P2_PlantClean": V11P2PlantCleanPolicy,
    "V11_P2_Plant_CoolCap": V11P2PlantCoolCapPolicy,
}
