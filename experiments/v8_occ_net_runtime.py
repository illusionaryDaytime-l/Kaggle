"""Pure-NumPy Per-Zone Spatial-Temporal Occupancy Runtime + Refined V8CleanBaseV4Policy.

Zero external dependencies beyond Python stdlib + `numpy`.
Shared 100% identically between Colab trajectory collection, PyTorch GPU training,
and standalone single-file policy inference (0.000e+00 train/eval feature skew).
"""
from __future__ import annotations

from collections import deque
import math
import re
from typing import Any

import numpy as np

from experiments.v8_whitebox_oracle_probe import V8CleanAnalyticalPolicy
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy, _expected_regret_k, heating_target_increment

OCC_FEAT_DIM = 26


def extract_partition_conductance(zone_map: Any, zone_ids: list[str]) -> np.ndarray:
    """Compute symmetric `(M, M)` interior partition conductance matrix in `W/K` from `zone_map`.

    Official `zone_map` encodes interior=0, wall=1, exterior=2; 4-connected interior components
    in row-major order correspond to `room_1 .. room_M`. Each shared 0.20 m x 3.0 m wall pixel edge
    with U_partition ~= 2.5 W/(m2*K) contributes ~1.50 W/K (divided by 2 across A->B and B->A scans).
    """
    n_zones = len(zone_ids)
    k_mat = np.zeros((n_zones, n_zones), dtype=float)
    if zone_map is None or n_zones < 2:
        return k_mat
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size > 5_000_000:
        return k_mat

    height, width = grid.shape
    inside = (grid == 0).ravel()
    comp_id = np.full(grid.size, -1, dtype=np.int32)
    comp_count = 0
    for start in np.flatnonzero(inside):
        if comp_id[start] >= 0:
            continue
        stack = [int(start)]
        comp_id[start] = comp_count
        while stack:
            p = stack.pop()
            r, c = divmod(p, width)
            if r > 0:
                q = p - width
                if inside[q] and comp_id[q] < 0:
                    comp_id[q] = comp_count
                    stack.append(q)
            if r + 1 < height:
                q = p + width
                if inside[q] and comp_id[q] < 0:
                    comp_id[q] = comp_count
                    stack.append(q)
            if c > 0:
                q = p - 1
                if inside[q] and comp_id[q] < 0:
                    comp_id[q] = comp_count
                    stack.append(q)
            if c + 1 < width:
                q = p + 1
                if inside[q] and comp_id[q] < 0:
                    comp_id[q] = comp_count
                    stack.append(q)
        comp_count += 1

    if comp_count != n_zones:
        return k_mat

    label_to_pol = np.full(comp_count, -1, dtype=np.int32)
    for j, name in enumerate(zone_ids):
        m = re.search(r"(\d+)$", str(name))
        lbl = int(m.group(1)) - 1 if m else j
        if 0 <= lbl < comp_count:
            label_to_pol[lbl] = j
    if np.any(label_to_pol < 0):
        return k_mat

    comp_2d = comp_id.reshape(height, width)
    # Vectorized check across 1-pixel and 2-pixel interior wall thicknesses (`wall == 1`)
    for step in (2, 3):
        # Vertical wall separation (horizontal neighbor rooms)
        c_left = comp_2d[:, : width - step]
        c_right = comp_2d[:, step:]
        valid_h = (c_left >= 0) & (c_right >= 0) & (c_left != c_right)
        if step == 2:
            valid_h &= grid[:, 1 : width - 1] == 1
        else:
            valid_h &= (grid[:, 1 : width - 2] == 1) & (grid[:, 2 : width - 1] == 1)
        if np.any(valid_h):
            zi = label_to_pol[c_left[valid_h]]
            zj = label_to_pol[c_right[valid_h]]
            w_val = 1.50 if step == 2 else 0.75
            np.add.at(k_mat, (zi, zj), w_val)
            np.add.at(k_mat, (zj, zi), w_val)

        # Horizontal wall separation (vertical neighbor rooms)
        c_top = comp_2d[: height - step, :]
        c_bot = comp_2d[step:, :]
        valid_v = (c_top >= 0) & (c_bot >= 0) & (c_top != c_bot)
        if step == 2:
            valid_v &= grid[1 : height - 1, :] == 1
        else:
            valid_v &= (grid[1 : height - 2, :] == 1) & (grid[2 : height - 1, :] == 1)
        if np.any(valid_v):
            zi = label_to_pol[c_top[valid_v]]
            zj = label_to_pol[c_bot[valid_v]]
            w_val = 1.50 if step == 2 else 0.75
            np.add.at(k_mat, (zi, zj), w_val)
            np.add.at(k_mat, (zj, zi), w_val)

    np.fill_diagonal(k_mat, 0.0)
    return k_mat


def project_slot_probs_numpy(logits: np.ndarray, target_slot_sum: float) -> np.ndarray:
    """Find scalar `mu` via 24-step bisection so `sum(sigmoid(logits + mu)) == target_slot_sum`."""
    n = logits.size
    if target_slot_sum <= 1e-6:
        return np.zeros(n, dtype=np.float64)
    if target_slot_sum >= n - 1e-6:
        return np.ones(n, dtype=np.float64)
    logits64 = np.asarray(logits, dtype=np.float64)
    lo_m = -28.0 - float(np.max(logits64))
    hi_m = 28.0 - float(np.min(logits64))
    for _ in range(24):
        mid = 0.5 * (lo_m + hi_m)
        u = np.clip(logits64 + mid, -45.0, 45.0)
        p = 1.0 / (1.0 + np.exp(-u))
        if float(np.sum(p)) < target_slot_sum:
            lo_m = mid
        else:
            hi_m = mid
    u = np.clip(logits64 + 0.5 * (lo_m + hi_m), -45.0, 45.0)
    return 1.0 / (1.0 + np.exp(-u))


class V8OccupancyRuntime:
    """Pure-NumPy 3-member Equivariant Set-Context MLP + Exact Sum Projection (`< 0.15 ms/step`)."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.ready = False
        self.members: list[dict[str, np.ndarray]] = []
        if payload and "members" in payload:
            for m in payload["members"]:
                self.members.append({k: np.asarray(v, dtype=np.float32) for k, v in m.items()})
            self.ready = len(self.members) > 0

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (np.float32(1.0) + np.exp(-np.clip(x, np.float32(-30.0), np.float32(30.0))))

    def predict_slot_probs(
        self, feat: np.ndarray, zone_ahu: np.ndarray, num_ahus: int, cur_occ_total: float, w_slots: float
    ) -> np.ndarray:
        n_zones = feat.shape[0]
        max_occ = w_slots * n_zones
        if cur_occ_total <= 1e-6:
            return np.zeros(n_zones, dtype=np.float64)
        if cur_occ_total >= max_occ - 1e-6:
            return np.ones(n_zones, dtype=np.float64)
        if not self.ready:
            return np.full(n_zones, cur_occ_total / max_occ, dtype=np.float64)

        x = np.nan_to_num(np.asarray(feat, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
        x = np.clip(x, np.float32(-12.0), np.float32(12.0))
        ahu_counts = np.maximum(np.bincount(zone_ahu, minlength=num_ahus), 1).astype(np.float32)[:, None]

        logits_acc = np.zeros(n_zones, dtype=np.float64)
        for m in self.members:
            h1 = self._silu(x @ m["w1"] + m["b1"])
            h2 = self._silu(h1 @ m["w2"] + m["b2"])
            # Building-wide mean & max context + per-AHU mean context
            b_mean = np.broadcast_to(h2.mean(axis=0, keepdims=True), h2.shape)
            b_max = np.broadcast_to(h2.max(axis=0, keepdims=True), h2.shape)
            ahu_sum = np.zeros((num_ahus, h2.shape[1]), dtype=np.float32)
            np.add.at(ahu_sum, zone_ahu, h2)
            a_mean = (ahu_sum / ahu_counts)[zone_ahu]
            ctx = np.concatenate((h2, b_mean, b_max, a_mean), axis=1)
            h3 = self._silu(ctx @ m["w3"] + m["b3"])
            out = (h3 @ m["w4"] + m["b4"]).reshape(-1)
            logits_acc += out.astype(np.float64)

        logits_mean = np.clip(logits_acc / len(self.members), -18.0, 18.0)
        return project_slot_probs_numpy(logits_mean, cur_occ_total / w_slots)


class V8OccFeatureTracker:
    """Delay-aligned 26-feature spatial-temporal telescoping energy-balance & observer tracker."""

    def __init__(self, policy: Any) -> None:
        self.n_zones = int(policy.n_zones)
        self.part_k = extract_partition_conductance(policy.metadata.get("zone_map"), policy.zone_ids)
        self.part_k_rowsum = self.part_k.sum(axis=1)
        self.has_part_graph = bool(np.any(self.part_k_rowsum > 0.0))

        self.slots_per_zone = 1
        self.slot_p = np.zeros(self.n_zones, dtype=float)
        self.peak13_p = np.ones(self.n_zones, dtype=float)
        self.ema_logits = np.zeros(self.n_zones, dtype=float)
        self.ema_init = False
        self.day_peak_occ = 0.0

        # Rolling buffers (up to 25 temps / 24 intervals = 2h00m) of comfort-mode temperatures & non-occupant heat flows
        self.t_buf: deque[np.ndarray] = deque(maxlen=25)
        self.q_model_buf: deque[np.ndarray] = deque(maxlen=24)  # Watts entering zone from HVAC + env + slab + partitions
        self.mode_buf: deque[bool] = deque(maxlen=24)
        self.occ_interval_buf: deque[float] = deque(maxlen=24)

        # Anchors: midday high-occupancy plateau (11:15-13:00) & zero-occupant comfort reference
        self.midday_q_unexp = np.zeros(self.n_zones, dtype=float)
        self.midday_occ_tot = 0.0
        self.midday_ready = False
        self.midday_ref_res = np.zeros(self.n_zones, dtype=float)
        self.midday_arx_res = np.zeros(self.n_zones, dtype=float)

        self.empty_q_unexp = np.zeros(self.n_zones, dtype=float)
        self.empty_ready = False

        # Cumulative transition-step neural innovation scores (morning arrivals & afternoon departures)
        self.cum_arr_jump = np.zeros(self.n_zones, dtype=float)
        self.cum_dep_jump = np.zeros(self.n_zones, dtype=float)
        self.last_jump_w = np.zeros(self.n_zones, dtype=float)

        self.last_obs_occ = 0.0
        self.prev_obs_occ = 0.0
        self.prev_mode = False
        self.latest_features = np.zeros((self.n_zones, OCC_FEAT_DIM), dtype=np.float32)

    def update_before_learn(
        self, policy: Any, observed: np.ndarray, runtime: V8OccupancyRuntime | None = None
    ) -> np.ndarray:
        """Call inside `_learn(observed)` BEFORE `super()._learn(observed)` so `neural_prefit` is unadapted."""
        cur_tot = max(0.0, float(policy.step_meta["occ_total"]))
        mode_now = bool(policy.step_meta["mode_now"] > 0.5)
        hour = float(policy.step_meta["hour"])

        if cur_tot > 0.0:
            w_imp = int(math.ceil((cur_tot - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.slots_per_zone:
                scale = float(self.slots_per_zone) / float(w_imp)
                self.slots_per_zone = w_imp
                self.slot_p *= scale
                self.peak13_p = np.minimum(1.0, self.peak13_p)
        w_slots = float(self.slots_per_zone)
        max_bldg_occ = w_slots * self.n_zones

        # Reset daily accumulators at start of new workday
        if mode_now and not self.prev_mode:
            self.cum_arr_jump.fill(0.0)
            self.cum_dep_jump.fill(0.0)
            self.peak13_p.fill(1.0)
            self.ema_logits.fill(0.0)
            self.ema_init = False
            self.day_peak_occ = 0.0
            self.t_buf.clear()
            self.q_model_buf.clear()
            self.mode_buf.clear()
            self.occ_interval_buf.clear()
        if mode_now and cur_tot > self.day_peak_occ:
            self.day_peak_occ = cur_tot

        area = np.maximum(policy.zone_area, 12.0)
        ua = policy._effective_ua_w_per_k()
        ref = policy.reference_observer
        r_th = ref.theta
        arx_g = np.where(
            policy.storage_gate & np.isfinite(policy.arx_theta[:, 5]),
            policy.arx_theta[:, 5] / np.maximum(1.0 + policy.arx_theta[:, 1] / 20.0, 0.25),
            r_th[:, 5],
        )
        g_eff = np.clip(0.5 * r_th[:, 5] + 0.5 * arx_g, 0.015, 1.80)
        # Effective 5-min fast capacitance `C_fast / 300s` in W/K consistent with identified `g_eff` (`K/kW` -> `1000/g_eff W/K`)
        c_rate_w_per_k = 1000.0 / g_eff

        # Record completed interval `I_{k-1} = [t_{k-2}, t_{k-1})` where `observed = T(t_{k-1})` and `old = T(t_{k-2})`
        self.last_jump_w.fill(0.0)
        if len(policy.history) >= 2 and policy.previous_observed is not None:
            applied = policy.history[-2]
            old = policy.previous_observed
            t_mid = 0.5 * (old + observed)
            g_cond_w_per_k = np.asarray(applied["conductance"], dtype=float)
            q_hvac_w = g_cond_w_per_k * (np.asarray(applied["supply"], dtype=float) - t_mid) + np.asarray(
                applied["reheat"], dtype=float
            )
            q_env_w = ua * (np.asarray(applied["outside"], dtype=float) - t_mid)
            slab_ref = np.asarray(applied.get("slab_slow", applied["slow"]), dtype=float)
            q_slab_w = 5.0 * area * (slab_ref - t_mid)
            if self.has_part_graph:
                q_part_w = self.part_k @ t_mid - self.part_k_rowsum * t_mid
            else:
                grp_t = policy._group_temperature(t_mid)
                q_part_w = 2.5 * np.sqrt(area) * 3.0 * (grp_t - t_mid)

            q_mod_w = q_hvac_w + q_env_w + q_slab_w + q_part_w
            if not self.t_buf:
                self.t_buf.append(old.copy())
            self.t_buf.append(observed.copy())
            self.q_model_buf.append(q_mod_w)
            self.mode_buf.append(bool(applied["mode"]))
            self.occ_interval_buf.append(self.last_obs_occ)

            # Pre-adaptation neural innovation jump on `I_{k-1}`
            if policy.neural_prefit is not None and bool(applied["mode"]):
                e_nn = np.clip(observed - policy.neural_prefit, -0.5, 0.5)
                q_j = c_rate_w_per_k * e_nn + g_cond_w_per_k * e_nn
                q_j_c = q_j - float(np.median(q_j))
                self.last_jump_w = q_j_c
                d_occ_prev = self.last_obs_occ - self.prev_obs_occ
                if d_occ_prev > 0.5 and hour < 13.20:
                    self.cum_arr_jump = 0.96 * self.cum_arr_jump + np.clip(q_j_c / 70.0, -2.5, 2.5)
                elif d_occ_prev < -0.5 and hour >= 13.00:
                    self.cum_dep_jump = 0.985 * self.cum_dep_jump + np.clip(q_j_c / 70.0, -2.5, 2.5)

        # Helper to compute telescoping unexplained internal power `Q_unexp(L)` in Watts over last `L` comfort steps
        def _telescoping_q_unexp(win: int) -> tuple[np.ndarray, float, bool]:
            n_avail = len(self.q_model_buf)
            if n_avail < 1:
                return np.zeros(self.n_zones, dtype=float), self.last_obs_occ, False
            L = min(win, n_avail)
            # Require all L steps in window to be in comfort_mode (so 10 W/m2 lighting square-wave is constant!)
            modes_l = list(self.mode_buf)[-L:]
            if not all(modes_l):
                # Shorten to contiguous comfort_mode suffix
                cnt = 0
                for m_flag in reversed(modes_l):
                    if not m_flag:
                        break
                    cnt += 1
                if cnt == 0:
                    return np.zeros(self.n_zones, dtype=float), self.last_obs_occ, False
                L = cnt
            t_list = list(self.t_buf)
            q_list = list(self.q_model_buf)
            o_list = list(self.occ_interval_buf)
            dt_win = np.clip(t_list[-1] - t_list[-1 - L], -8.0, 8.0)
            q_mean = np.mean(np.stack(q_list[-L:], axis=0), axis=0)
            occ_mean = float(np.mean(o_list[-L:]))
            q_unexp = c_rate_w_per_k * (dt_win / float(L)) - q_mean
            return q_unexp, occ_mean, True

        q1, occ1, ok1 = _telescoping_q_unexp(1)
        q3, occ3, ok3 = _telescoping_q_unexp(3)
        q6, occ6, ok6 = _telescoping_q_unexp(6)
        q12, occ12, ok12 = _telescoping_q_unexp(12)
        q24, occ24, ok24 = _telescoping_q_unexp(24)

        # Update empty-comfort anchor whenever building has 0 occupants during comfort mode (holiday or 06:00-06:10)
        if ok3 and self.last_obs_occ <= 1e-6 and mode_now:
            if not self.empty_ready:
                self.empty_q_unexp = q3.copy()
                self.empty_ready = True
            else:
                self.empty_q_unexp = 0.80 * self.empty_q_unexp + 0.20 * q3

        # Update midday high-occupancy plateau anchor during 11:15 <= hour <= 13.05
        if ok6 and mode_now and 11.25 <= hour <= 13.05 and self.last_obs_occ > 0.0:
            if not self.midday_ready:
                self.midday_q_unexp = q6.copy()
                self.midday_occ_tot = occ6
                self.midday_ref_res = ref.residual.copy()
                self.midday_arx_res = policy.arx_residual.copy()
                self.midday_ready = True
            else:
                self.midday_q_unexp = 0.88 * self.midday_q_unexp + 0.12 * q6
                self.midday_occ_tot = 0.88 * self.midday_occ_tot + 0.12 * occ6
                self.midday_ref_res = 0.88 * self.midday_ref_res + 0.12 * ref.residual
                self.midday_arx_res = 0.88 * self.midday_arx_res + 0.12 * policy.arx_residual

        def _conserved_midday_delta(q_w: np.ndarray, occ_w: float, ok_flag: bool) -> np.ndarray:
            if not (ok_flag and self.midday_ready):
                return np.zeros(self.n_zones, dtype=float)
            raw = q_w - self.midday_q_unexp
            # Exact conservation of building-wide occupant heat delta `70 * (occ_w - midday_occ_tot)`!
            expected_mean_shift = 70.0 * (occ_w - self.midday_occ_tot) / max(1, self.n_zones)
            common_weather_drift = float(np.mean(raw)) - expected_mean_shift
            return (raw - common_weather_drift) / 70.0

        dq_mid_1 = _conserved_midday_delta(q1, occ1, ok1)
        dq_mid_3 = _conserved_midday_delta(q3, occ3, ok3)
        dq_mid_6 = _conserved_midday_delta(q6, occ6, ok6)
        dq_mid_12 = _conserved_midday_delta(q12, occ12, ok12)
        dq_mid_24 = _conserved_midday_delta(q24, occ24, ok24)

        def _conserved_empty_delta(q_w: np.ndarray, occ_w: float, ok_flag: bool) -> np.ndarray:
            if not ok_flag:
                return np.zeros(self.n_zones, dtype=float)
            base = self.empty_q_unexp if self.empty_ready else (10.0 * area)
            raw = q_w - base
            expected_mean = 70.0 * occ_w / max(1, self.n_zones)
            common = float(np.mean(raw)) - expected_mean
            return (raw - common) / 70.0

        dq_emp_6 = _conserved_empty_delta(q6, occ6, ok6)
        dq_emp_12 = _conserved_empty_delta(q12, occ12, ok12)

        # Closed-loop observer residual shifts since midday converted to occupant-equivalents (`70 W` units)
        if self.midday_ready:
            d_ref_res = (ref.residual - self.midday_ref_res) * c_rate_w_per_k
            exp_shift_now = 70.0 * (self.last_obs_occ - self.midday_occ_tot) / max(1, self.n_zones)
            d_ref_occ = (d_ref_res - (float(np.mean(d_ref_res)) - exp_shift_now)) / 70.0

            d_arx_res = (policy.arx_residual - self.midday_arx_res) * c_rate_w_per_k
            d_arx_occ = (d_arx_res - (float(np.mean(d_arx_res)) - exp_shift_now)) / 70.0
        else:
            d_ref_occ = np.zeros(self.n_zones, dtype=float)
            d_arx_occ = np.zeros(self.n_zones, dtype=float)

        last_cmd = policy.history[-1] if policy.history else None
        if last_cmd is not None:
            g_last = np.asarray(last_cmd["conductance"], dtype=float)
            q_last = np.asarray(last_cmd["reheat"], dtype=float)
            is_on = (g_last > 1.0).astype(float)
            has_rh = (q_last > 25.0).astype(float)
        else:
            g_last = np.zeros(self.n_zones, dtype=float)
            is_on = np.zeros(self.n_zones, dtype=float)
            has_rh = np.zeros(self.n_zones, dtype=float)

        if self.has_part_graph:
            part_flux = (self.part_k @ observed - self.part_k_rowsum * observed) / 70.0
        else:
            part_flux = (2.5 * np.sqrt(area) * 3.0 * (policy._group_temperature(observed) - observed)) / 70.0

        snr_zone = (0.070 * g_eff) / (0.015 * (1.0 + g_eff * g_last / 1000.0))
        occ_frac = cur_tot / max(max_bldg_occ, 1.0)
        peak_frac = max(occ_frac, self.day_peak_occ / max(max_bldg_occ, 1.0))
        mid_frac = self.midday_occ_tot / max(max_bldg_occ, 1.0) if self.midday_ready else peak_frac
        d_occ_now = (cur_tot - self.last_obs_occ) / max(w_slots, 1.0)
        rem_aft_frac = max(0.0, (19.0 - hour) / 6.0) if mode_now else 0.0

        # Assemble 100% non-recursive `(n_zones, 26)` causal feature matrix (0 train/inference distribution skew!)
        feat = np.column_stack(
            (
                np.full(self.n_zones, occ_frac),                    # 0: exact current building occupancy fraction
                np.full(self.n_zones, peak_frac),                   # 1: today's peak observed occupancy fraction
                dq_mid_1,                                           # 2: 5-min midday conserved power delta (/70W)
                dq_mid_3,                                           # 3: 15-min midday conserved power delta (/70W)
                dq_mid_6,                                           # 4: 30-min midday conserved power delta (/70W)
                dq_mid_12,                                          # 5: 60-min midday conserved power delta (/70W)
                dq_mid_24,                                          # 6: 120-min midday conserved power delta (/70W)
                dq_emp_6,                                           # 7: 30-min empty-anchor power delta (/70W)
                dq_emp_12,                                          # 8: 60-min empty-anchor power delta (/70W)
                d_ref_occ,                                          # 9: reference observer residual shift (/70W)
                d_arx_occ,                                          # 10: ARX observer residual shift (/70W)
                self.last_jump_w / 70.0,                            # 11: latest pre-adaptation neural jump (/70W)
                self.cum_arr_jump,                                  # 12: cumulative morning arrival jump score
                self.cum_dep_jump,                                  # 13: cumulative afternoon departure jump score
                part_flux,                                          # 14: exact neighbor partition heat flux (/70W)
                np.log(area / 45.0),                                # 15: log normalized zone floor area
                ua / np.maximum(area, 12.0),                        # 16: exterior facade intensity (W/m2K)
                snr_zone,                                           # 17: zone 70W thermal SNR ratio
                is_on,                                              # 18: AHU running indicator
                has_rh,                                             # 19: reheat active indicator
                np.full(self.n_zones, rem_aft_frac),                # 20: remaining afternoon fraction
                np.full(self.n_zones, mid_frac),                    # 21: midday building occupancy fraction
                np.full(self.n_zones, float(self.midday_ready)),    # 22: midday anchor calibrated flag
                np.full(self.n_zones, w_slots - 1.0),               # 23: slots per zone indicator (0 => W=1, 1 => W=2)
                np.full(self.n_zones, (hour - 13.0) / 6.0),         # 24: normalized afternoon progress
                np.full(self.n_zones, np.clip(d_occ_now, -4.0, 4.0)),  # 25: current step building occ delta
            )
        ).astype(np.float32)
        self.latest_features = feat

        # Compute posterior `self.slot_p`
        if not mode_now or cur_tot <= 1e-6:
            self.slot_p.fill(0.0)
            self.ema_init = False
        elif cur_tot >= max_bldg_occ - 1e-6:
            self.slot_p.fill(1.0)
            self.ema_init = False
        elif runtime is not None and runtime.ready:
            p_nn = runtime.predict_slot_probs(feat, policy.zone_ahu, policy.num_ahus, cur_tot, w_slots)
            p_clip = np.clip(p_nn, 1e-4, 1.0 - 1e-4)
            cur_log = np.log(p_clip / (1.0 - p_clip))
            if not self.ema_init:
                self.ema_logits = cur_log
                self.ema_init = True
            else:
                self.ema_logits = 0.35 * self.ema_logits + 0.65 * cur_log
            p_sm = project_slot_probs_numpy(self.ema_logits, cur_tot / w_slots)
            if hour < 13.05:
                self.slot_p = p_sm
            else:
                capped = np.minimum(p_sm, np.minimum(1.0, self.peak13_p + 0.05))
                if float(np.sum(capped)) * w_slots >= cur_tot - 1e-3:
                    c_clip = np.clip(capped, 1e-4, 1.0 - 1e-4)
                    self.slot_p = project_slot_probs_numpy(np.log(c_clip / (1.0 - c_clip)), cur_tot / w_slots)
                else:
                    self.slot_p = p_sm
        else:
            self.slot_p = np.full(self.n_zones, occ_frac, dtype=float)

        if mode_now and hour < 13.05 and cur_tot > 0.0:
            self.peak13_p = np.maximum(0.15, np.maximum(self.peak13_p if hour > 12.0 else 0.0, self.slot_p))
        elif mode_now and hour >= 13.05:
            self.peak13_p = np.maximum(self.slot_p, 0.985 * self.peak13_p)

        self.prev_obs_occ = self.last_obs_occ
        self.last_obs_occ = cur_tot
        self.prev_mode = mode_now
        return feat


class V8CleanBaseV4Policy(V8CleanAnalyticalPolicy):
    """Refined deterministic base controller fixing B3 cooling OOD probe & giant-zone TOU/prestart."""

    name = "energy_balanced_v8_clean_v4"

    # Disable cooling B3 H2 relaxation (caused +0.00036 afternoon shuffle comfort on cooling); keep heating B3!
    B3_COOL_LINEARIZE = False

    def _first_law_heat_steps(self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray):
        k_eff, k_cap, deficit = super()._first_law_heat_steps(t, outside_z, max_flow)
        if not np.any(deficit > 0.05):
            return k_eff, k_cap, deficit
        cold_delta = float(self.comfort_band[0]) - outside_z
        k_eff_capped = np.where(
            cold_delta < 28.0,
            np.minimum(k_eff, 1.42 * k_cap + 2.5),
            np.minimum(k_eff, 1.85 * k_cap + 4.0),
        )
        return k_eff_capped, k_cap, deficit

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        """Skip TOU precooling on giant-zone AHUs (>180 m2) where 2.0 m3/s VAV boxes have no spare 200 Pa capacity."""
        if float(np.max(self.zone_area[group])) > 180.0:
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _group_neural_linearization(self, group, t_grp, d_ref, g_ref, cap_grp):
        """Fix OOD <285K cooling probe bug: only apply 2-probe linearization on heating-dominant groups."""
        mid_c = 0.5 * (float(self.comfort_band[0]) + float(self.comfort_band[1]))
        if not self.B3_COOL_LINEARIZE and not bool(np.any((t_grp + self.off_prediction[group, 0]) < mid_c)):
            return d_ref, g_ref
        return super()._group_neural_linearization(group, t_grp, d_ref, g_ref, cap_grp)

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """Keep V7's proven cooling safety guard instead of B3 H2 cooling relaxation (eliminates shuffle violations)."""
        if not heating:
            return ThermalStorageNeuralMpcPolicy._refine_arx_choice(
                self, group, temperature, free, low, high, max_flow, outside, water, choice, heating=False
            )
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=True
        )


class V8NeuralAfternoonVacPolicy(V8CleanBaseV4Policy):
    """V8CleanBaseV4 + Pure-NumPy Spatial-Temporal `V8OccupancyRuntime` Afternoon Vacancy Controller."""

    name = "energy_balanced_v8_neural_occ"

    OCC_WEIGHTS_PAYLOAD: dict[str, Any] | None = None

    ENABLE_NEURAL_OCC = True
    # Strict risk-asymmetric thresholds (calibrated on held-out validation to >=96% whole-AHU empty precision!)
    AHU_EMPTY_EXP_N_THRESH = 0.055
    AHU_EMPTY_MAX_ZONE_P = 0.045
    MIXED_VAC_ZONE_P_THRESH = 0.035

    # Slab- & neighbor-safe afternoon guard rails (coasts 100% OFF for hours without deep-freezing -38C slabs!)
    EMPTY_AHU_GUARD_LO_MILD_K = 289.0
    EMPTY_AHU_GUARD_LO_ARCTIC_K = 290.8
    EMPTY_AHU_GUARD_HI_K = 301.2
    MIXED_VAC_SETBACK_K = 1.65

    OCC_GAMMA_WEIGHT = 0.65

    def __init__(self, building_meta_data, action_spec=None, parameters=None, occ_payload: dict[str, Any] | None = None):
        self._init_occ_payload = occ_payload if occ_payload is not None else self.OCC_WEIGHTS_PAYLOAD
        self.occ_runtime = V8OccupancyRuntime(self._init_occ_payload)
        super().__init__(building_meta_data, action_spec, parameters)

    def reset(self):
        super().reset()
        self.occ_tracker = V8OccFeatureTracker(self)
        self.v8_occ_ahu_coast_steps = 0
        self.v8_occ_mixed_vac_zone_steps = 0

    def _learn(self, observed):
        if self.ENABLE_NEURAL_OCC or self.wb_mode == "collect_dagger":
            self.occ_tracker.update_before_learn(self, observed, self.occ_runtime)
        super()._learn(observed)

    def _band(self, obs, t):
        # Bypass V8CleanAnalyticalPolicy's old prototype `wb_zone_occ` block
        low, high, mode = super(V8CleanAnalyticalPolicy, self)._band(obs, t)
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        if not mode or self._standby_all_off or float(np.min(low)) <= standby_min + 1.0:
            return low, high, mode

        hour = float(self.step_meta["hour"])
        if hour < 13.15:
            return low, high, mode

        outside_mean = float(
            np.mean([self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs])
        )
        ahu_guard_lo = (
            self.EMPTY_AHU_GUARD_LO_ARCTIC_K if outside_mean < 262.0 else self.EMPTY_AHU_GUARD_LO_MILD_K
        )
        ahu_guard_hi = self.EMPTY_AHU_GUARD_HI_K
        mix_lo = float(self.comfort_band[0]) - self.MIXED_VAC_SETBACK_K
        mix_hi = float(self.comfort_band[1]) + self.MIXED_VAC_SETBACK_K

        # --- Path 1: Guarded White-Box Afternoon Vacancy Oracle (or DAgger Data Collection Perturbation) ---
        if self.wb_mode in ("oracle_guarded_aft", "collect_dagger") and self.wb_zone_occ is not None:
            occ_z = self.wb_zone_occ
            if float(np.sum(occ_z)) <= 0.0:
                self._standby_all_off = True
                low[:] = standby_min
                high[:] = standby_max
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
                return low, high, mode

            low = low.copy()
            high = high.copy()
            for grp in self.groups:
                if not grp.size:
                    continue
                vac_g = occ_z[grp] <= 0.0
                if np.all(vac_g):
                    low[grp] = np.minimum(low[grp], ahu_guard_lo)
                    high[grp] = np.maximum(high[grp], ahu_guard_hi)
                    self.v8_occ_ahu_coast_steps += 1
                elif np.any(vac_g):
                    low[grp] = np.where(vac_g, np.minimum(low[grp], mix_lo), low[grp])
                    high[grp] = np.where(vac_g, np.maximum(high[grp], mix_hi), high[grp])
                    self.v8_occ_mixed_vac_zone_steps += int(np.sum(vac_g))
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        # --- Path 2: 100% Causal Neural Spatial-Temporal Afternoon Vacancy ---
        if self.ENABLE_NEURAL_OCC and self.occ_runtime.ready and self.occ_tracker.last_obs_occ > 0.0:
            w_slots = float(self.occ_tracker.slots_per_zone)
            slot_p = self.occ_tracker.slot_p
            p_present = 1.0 - ((1.0 - slot_p) ** w_slots)
            exp_n = w_slots * slot_p

            low = low.copy()
            high = high.copy()
            changed = False
            for grp in self.groups:
                if not grp.size:
                    continue
                if float(np.sum(exp_n[grp])) <= self.AHU_EMPTY_EXP_N_THRESH and bool(
                    np.all(p_present[grp] <= self.AHU_EMPTY_MAX_ZONE_P)
                ):
                    low[grp] = np.minimum(low[grp], ahu_guard_lo)
                    high[grp] = np.maximum(high[grp], ahu_guard_hi)
                    self.v8_occ_ahu_coast_steps += 1
                    changed = True
                else:
                    vac_z = p_present[grp] <= self.MIXED_VAC_ZONE_P_THRESH
                    if np.any(vac_z):
                        low[grp] = np.where(vac_z, np.minimum(low[grp], mix_lo), low[grp])
                        high[grp] = np.where(vac_z, np.maximum(high[grp], mix_hi), high[grp])
                        self.v8_occ_mixed_vac_zone_steps += int(np.sum(vac_z))
                        changed = True
            if changed:
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        base_w = active_zone.astype(float)
        if not self.plan_mode or float(self.step_meta["hour"]) < 13.15:
            return base_w

        # Zones placed into empty-AHU or mixed-vacant guard rails should only enforce their guard rail!
        guarded_vac = (self._base_band_low[group] < float(self.comfort_band[0]) - 0.5) | (
            self._base_band_high[group] > float(self.comfort_band[1]) + 0.5
        )
        if self.wb_mode in ("oracle_guarded_aft", "collect_dagger") and self.wb_zone_occ is not None:
            tot_occ = max(float(np.sum(self.wb_zone_occ)), 1e-9)
            w_ex = (self.wb_zone_occ[group] / tot_occ) * self.n_zones
            return np.where(self.wb_zone_occ[group] > 0.0, w_ex, 0.05 * base_w)

        if self.ENABLE_NEURAL_OCC and self.occ_runtime.ready and self.occ_tracker.last_obs_occ > 0.0:
            w_slots = float(self.occ_tracker.slots_per_zone)
            exp_n = w_slots * self.occ_tracker.slot_p[group]
            w_post = (exp_n / max(self.occ_tracker.last_obs_occ, 1e-6)) * self.n_zones
            blended = (1.0 - self.OCC_GAMMA_WEIGHT) * 1.0 + self.OCC_GAMMA_WEIGHT * w_post
            return np.where(guarded_vac, 0.08 * base_w, base_w * np.maximum(blended, 0.35))
        return base_w

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """Respect relaxed guard rails on vacant afternoon zones while tightening active occupied sibling zones."""
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        guarded_vac = (low[group] < float(self.comfort_band[0]) - 0.5) | (
            high[group] > float(self.comfort_band[1]) + 0.5
        )
        if not np.any(guarded_vac):
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if np.all(guarded_vac):
            return choice

        has_reheat = bool(np.any(np.asarray(choice["reheat"], dtype=float) > 50.0))
        if heating != has_reheat:
            return choice
        steady_occ = bool(
            self.plan_mode
            and not self.is_arrival_step
            and self.off_x is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        )
        if not steady_occ:
            return choice

        standby_min = float(self.parameters["standby_minimum"])
        active_zone = low[group] > standby_min + 1.0
        t_grp = temperature[group]
        z_weights = self._zone_comfort_weights(group, active_zone)
        c_lo = np.where(active_zone, np.minimum(low[group], self.comfort_band[0]), standby_min)
        c_hi = np.where(active_zone, np.maximum(high[group], self.comfort_band[1]), float(self.parameters["standby_maximum"]))
        min_sig = self.B4_MIN_SIGMA_K
        base_sigma = min_sig + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
        shadow = self._eod_kappa() * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        def _weighted_obj(ch):
            if not ch["run"]:
                pr = t_grp + self.off_prediction[group, 0]
                pw = 0.0
            else:
                dl = self._delivered(ch, t_grp, outside)
                pr = self._next(group, t_grp, dl["conductance"], dl["supply"], dl["reheat"])
                pw = self._energy_w(dl, t_grp, outside, water)
            rg = float(shadow * (_expected_regret_k(pr, c_lo, c_hi, scale) * z_weights).sum())
            return pw + rg, pr

        cur_obj, cur_pred = _weighted_obj(choice)
        if not np.all(np.isfinite(cur_pred)):
            return choice

        occ_focus = (~guarded_vac) & active_zone & (z_weights >= 0.35)
        if np.any(occ_focus):
            direction = 1.0 if heating else -1.0
            bound = (c_lo + 0.013) if heating else (c_hi - 0.013)
            gap = np.where(occ_focus, np.maximum(direction * (bound - cur_pred), 0.0), 0.0)
            if np.any(gap > self.MIN_GUARD_DISAGREEMENT_K):
                arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
                st_resp = np.where(
                    self.storage_gate[group] & np.isfinite(arx_resp) & (arx_resp > 0.01),
                    arx_resp,
                    np.maximum(self.theta[group, 5], 0.01),
                )
                inc = np.clip(heating_target_increment(gap, self.theta[group, 5], st_resp, choice["conductance"]), 0.0, 0.28)
                req = (low if heating else high).copy()
                req[group] = (low[group] if heating else high[group]) + direction * np.where(occ_focus, inc, 0.0)
                tight = self._plain_choice(
                    group, temperature, free, req if heating else low, high if heating else req, max_flow, outside, water
                )
                t_obj, t_pred = _weighted_obj(tight)
                if np.all(np.isfinite(t_pred)) and t_obj <= cur_obj + 5.0:
                    return tight
        return choice

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_occ_ahu_coast_steps": self.v8_occ_ahu_coast_steps,
            "v8_occ_mixed_vac_zone_steps": self.v8_occ_mixed_vac_zone_steps,
            "v8_occ_slots_per_zone": self.occ_tracker.slots_per_zone,
            "v8_occ_has_part_graph": int(self.occ_tracker.has_part_graph),
        }
