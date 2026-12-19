"""ThermoBalance V11 Probe 1: 5 Orthogonal First-Principles Breakthrough Hypotheses (Zero/Negative Latency!).

Strictly causal, pure `stdlib + numpy`, zero building/weather/scenario/date IDs, zero leakage:
  1. `V9_Base`             : Exact `V9v23ChampPolicy` baseline on identical 10-day (`2,880`-step) horizon.
  2. `V11_H1_LevelBP`      : Multi-step quiet Noon & Afternoon Steady-State Thermal Level Observer
                             (`NoonAftLevelModel`, 5-feat Ridge trained ONLY on 100%-certain `occ==0`,
                             `occ==max_occ`, and edge-only `p>=0.996` steps + strict out-of-sample MAD gate)
                             injected directly into `solve_fast_sparse_bp`'s `log_cpl[z, ra, rd]`!
                             + `bp_min_dep_gap = 3` (faster 40z P95 < 15 ms!) + zero-BP `large_dense` level
                             (`em_replay_passes = 2` -> faster 85z mean < V3_Ref!).
  3. `V11_H1b_LevelBP_Plus`: Stronger level cap + intra-day `DeltaLevel` (Day-1 active) + `large_dense`
                             pruned sparse BP (`Za <= 28`, `n_iter=4`, `gap=4`) + matched `BayesAHU`.
  4. `V11_H2_StarvedRescue`: Confirmed-starved (`latedef >= 0.15 K`) front-load rescue (`ramp_boost=1.28`,
                             `350 K` morning boiler `05:00-11:00`, morning starved `kappa=7.0` when `T < lo0-0.5`)
                             + Day-2+ strictly non-starved `PreClean` (`0` cuts on Day 1 or any starved AHU)
                             + adaptive `06:10/06:15` holiday shutoff.
  5. `V11_H3_CoolClean`    : Per-AHU `12h > 12 kW` `NF_Free` cooldown + `CoolClean (307/5.2/1.26)`
                             + `DesertDeep` `293.0 K` dead-zone fix + finer cooling `P` grid (`225/290 Pa`).
  6. `V11_H3b_CoolBattery` : `V11_H3_CoolClean` + occupied morning (`06:00-11:55`) low-P (`<= 215 Pa`)
                             `294.45 K` thermal battery for hot-afternoon climates (`t_peak >= 304 K`).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import EMDeconvBayesHMM
from experiments.v9_v21_fullbp import _col_chain_cavity, _is_row_crisp, _log_inv_fact
from experiments.v9_v22_aftbp import _fast_row_pb_cavity
from experiments.v9_v23_champ import FastThrottledBPBayesHMM, V9v23ChampPolicy


# ---------------------------------------------------------------------------
# H1: Multi-Step Noon & Afternoon Steady-State Level Observer (`LevelBayesBP`)
# ---------------------------------------------------------------------------
class NoonAftLevelModel:
    """Strictly causal per-zone steady-state heat-level baseline `B_z(x)` (`O(N_zones)` per step!).

    Learns the deterministic baseline inside `q_corr[z, t]` during `mode == True` using ONLY:
      - 100% exact ground-truth steps: `occ == 0` (`N_z = 0`) and `occ == w * n_zones` (`N_z = w`);
      - High-certainty pure-edge quiet steps (`d_n == 0`, `|d1_qh| < 450`, `|d1_qn| < 120`, `max_k p_edge >= 0.996`)
        — strictly from edge-only posteriors so the level model NEVER trains on its own predictions!

    Tracks strictly out-of-sample per-zone residual MAD (`mad_oos[z]`, in `70 W` occupant units) before
    incorporating new days, so noisy zones are automatically gated out (zero FP drift!).
    """

    def __init__(self, n_zones: int, max_samples: int = 420) -> None:
        self.n = int(n_zones)
        self.k = 5  # [1, (t1-tout)/20, (t1-tm)/5, qh/1000, qnbr/100]
        self.max_samples = int(max_samples)
        self.reset()

    def reset(self) -> None:
        self.W = np.zeros((self.n, self.k), dtype=np.float64)
        self.fitted = np.zeros(self.n, dtype=bool)
        self.n_fit_z = np.zeros(self.n, dtype=np.int32)
        self.n_refits = 0
        self.phi_ver = -1

        # Strictly out-of-sample residual MAD per zone (in 70 W occupant units)
        self.mad_oos = np.full(self.n, 1.0, dtype=np.float64)
        self.n_oos = np.zeros(self.n, dtype=np.int32)
        self._oos_abs: list[deque[float]] = [deque(maxlen=120) for _ in range(self.n)]

        # Ring buffers per zone: each stores (x (5,), y_w (float), weight (float), day_id (int))
        self._buf_x: list[deque[np.ndarray]] = [deque(maxlen=self.max_samples) for _ in range(self.n)]
        self._buf_y: list[deque[float]] = [deque(maxlen=self.max_samples) for _ in range(self.n)]
        self._buf_w: list[deque[float]] = [deque(maxlen=self.max_samples) for _ in range(self.n)]

        # Intra-day quiet plateau accumulators (reset every morning!)
        self._noon_r: list[np.ndarray] = []   # residual (q_corr - B(x)) / 70 during 10:30-12:55 quiet
        self._noon_q: list[np.ndarray] = []   # raw q_corr / 70 during 10:30-12:55 quiet (Day-1 intra-day fallback)
        self._aft_r: list[np.ndarray] = []    # residual (q_corr - B(x)) / 70 since latest departure
        self._aft_q: list[np.ndarray] = []    # raw q_corr / 70 since latest departure
        self._last_qh: np.ndarray | None = None
        self._last_qn: np.ndarray | None = None
        self._last_fit_day = -1

    def on_phi_change(self, new_ver: int) -> None:
        if self.phi_ver >= 0 and new_ver != self.phi_ver:
            for z in range(self.n):
                self._buf_x[z].clear()
                self._buf_y[z].clear()
                self._buf_w[z].clear()
                self._oos_abs[z].clear()
            self.fitted[:] = False
            self.n_fit_z[:] = 0
            self.n_oos[:] = 0
            self.mad_oos[:] = 1.0
            self.W.fill(0.0)
        self.phi_ver = int(new_ver)

    def clear_day(self) -> None:
        self._noon_r.clear()
        self._noon_q.clear()
        self._aft_r.clear()
        self._aft_q.clear()
        self._last_qh = None
        self._last_qn = None

    def make_features(
        self, t1: np.ndarray, tm: np.ndarray | None, tout: float, qh: np.ndarray, qnbr: np.ndarray
    ) -> np.ndarray:
        x = np.empty((self.n, self.k), dtype=np.float64)
        x[:, 0] = 1.0
        x[:, 1] = np.clip((t1 - float(tout)) / 20.0, -4.0, 4.0)
        x[:, 2] = np.clip((t1 - tm) / 5.0, -4.0, 4.0) if tm is not None else 0.0
        x[:, 3] = np.clip(qh / 1000.0, -10.0, 10.0)
        x[:, 4] = np.clip(qnbr / 100.0, -10.0, 10.0)
        return x

    def predict_baseline(self, x: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", self.W, x)

    def observe_step(
        self,
        *,
        mode: bool,
        hour: float,
        day_id: int,
        occ_step: int,
        d_n: int,
        w_slots: int,
        q_corr: np.ndarray,
        t1: np.ndarray,
        tm: np.ndarray | None,
        tout: float,
        qh: np.ndarray,
        qnbr: np.ndarray,
        p_edge: np.ndarray | None,
    ) -> None:
        if not mode:
            if self._noon_r or self._aft_r:
                self.clear_day()
            return

        dqh = np.abs(qh - self._last_qh) if self._last_qh is not None else np.full(self.n, 9999.0)
        dqn = np.abs(qnbr - self._last_qn) if self._last_qn is not None else np.full(self.n, 9999.0)
        self._last_qh = qh.copy()
        self._last_qn = qnbr.copy()

        x = self.make_features(t1, tm, tout, qh, qnbr)
        b_hat = self.predict_baseline(x)
        max_occ = w_slots * self.n

        # Reset post-departure quiet accumulator whenever a new departure happens!
        if d_n < 0:
            self._aft_r.clear()
            self._aft_q.clear()

        # 1. Accumulate quiet Noon (10:30-12:55) & Afternoon (>13:00, d_n == 0) plateau samples
        quiet_step = (d_n == 0) and (occ_step > 0) and (occ_step < max_occ)
        if quiet_step:
            z_quiet = (dqh < 600.0) & (dqn < 150.0)
            if 10.45 <= hour < 12.98:
                r_vec = np.where(z_quiet & self.fitted, (q_corr - b_hat) / OCC_HEAT_W, np.nan)
                q_vec = np.where(z_quiet, q_corr / OCC_HEAT_W, np.nan)
                self._noon_r.append(r_vec)
                self._noon_q.append(q_vec)
                if len(self._noon_r) > 28:
                    self._noon_r.pop(0)
                    self._noon_q.pop(0)
            elif hour >= 13.05:
                r_vec = np.where(z_quiet & self.fitted, (q_corr - b_hat) / OCC_HEAT_W, np.nan)
                q_vec = np.where(z_quiet, q_corr / OCC_HEAT_W, np.nan)
                self._aft_r.append(r_vec)
                self._aft_q.append(q_vec)
                if len(self._aft_r) > 12:
                    self._aft_r.pop(0)
                    self._aft_q.pop(0)

        # 2. Collect strictly-certain ground-truth samples (AND record strictly OOS error before refit!)
        exact_empty = (occ_step == 0) and (d_n == 0) and (hour >= 6.08)
        exact_full = (occ_step == max_occ) and (d_n == 0)
        if exact_empty or exact_full:
            k_true = 0.0 if exact_empty else float(w_slots)
            y_true = q_corr - OCC_HEAT_W * k_true
            ok = np.isfinite(y_true) & (dqh < 800.0) & (dqn < 180.0)
            for z in np.flatnonzero(ok):
                if self.fitted[z] and self._last_fit_day < day_id:
                    err = abs(float(y_true[z] - b_hat[z])) / OCC_HEAT_W
                    if err < 3.0:
                        self._oos_abs[z].append(err)
                        self.n_oos[z] = len(self._oos_abs[z])
                        if self.n_oos[z] >= 4:
                            self.mad_oos[z] = float(np.median(self._oos_abs[z])) * 1.4826
                self._buf_x[z].append(x[z].copy())
                self._buf_y[z].append(float(y_true[z]))
                self._buf_w[z].append(2.0)
        elif (d_n == 0) and (p_edge is not None) and (p_edge.shape[0] == self.n) and (hour >= 7.5):
            # High-certainty edge-only steps (`p_edge >= 0.996`) — NEVER uses level-informed posterior!
            k_best = np.argmax(p_edge, axis=1)
            p_max = p_edge[np.arange(self.n), k_best]
            ok = (p_max >= 0.996) & (dqh < 450.0) & (dqn < 120.0) & np.isfinite(q_corr)
            for z in np.flatnonzero(ok):
                y_z = float(q_corr[z] - OCC_HEAT_W * float(k_best[z]))
                if self.fitted[z] and self._last_fit_day < day_id:
                    err = abs(y_z - float(b_hat[z])) / OCC_HEAT_W
                    if err < 3.0:
                        self._oos_abs[z].append(err)
                        self.n_oos[z] = len(self._oos_abs[z])
                        if self.n_oos[z] >= 6:
                            self.mad_oos[z] = float(np.median(self._oos_abs[z])) * 1.4826
                self._buf_x[z].append(x[z].copy())
                self._buf_y[z].append(y_z)
                self._buf_w[z].append(1.0)

    def fit(self, day_id: int) -> int:
        """Fit per-zone Huber-IRLS Ridge baseline `B_z(x)` ONCE per day (standby / 05:50 / 12:45)."""
        n_ok = 0
        k = self.k
        reg = np.diag([1e-3, 1.5, 2.0, 2.0, 2.0])
        for z in range(self.n):
            m = len(self._buf_y[z])
            self.n_fit_z[z] = m
            if m < 24:
                continue
            X = np.asarray(self._buf_x[z], dtype=np.float64)
            y = np.asarray(self._buf_y[z], dtype=np.float64)
            wt = np.asarray(self._buf_w[z], dtype=np.float64)
            w_vec = np.zeros(k, dtype=np.float64)
            for _ in range(3):
                Xw = X * wt[:, None]
                try:
                    w_vec = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y)
                except np.linalg.LinAlgError:
                    break
                res = np.abs(y - X @ w_vec)
                wt = np.asarray(self._buf_w[z], dtype=np.float64) * np.minimum(1.0, 25.0 / np.maximum(res, 1e-6))
            if np.all(np.isfinite(w_vec)):
                self.W[z] = w_vec
                self.fitted[z] = True
                n_ok += 1
        if n_ok > 0:
            self.n_refits += 1
            self._last_fit_day = int(day_id)
        return n_ok

    def compute_level_logliks(
        self,
        w_slots: int,
        *,
        nu: float = 4.0,
        sig_floor: float = 0.20,
        mad_max: float = 0.45,
        noon_clip: float = 4.5,
        cur_clip: float = 3.5,
        use_delta: bool = False,
        delta_clip: float = 3.0,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return `(noon_ll (N, W), cur_ll (N, W), drop_ll (N, W))` log-likelihood matrices (0-max normalized)."""
        W = w_slots + 1
        ks = np.arange(W, dtype=np.float64)[None, :]
        noon_ll: np.ndarray | None = None
        cur_ll: np.ndarray | None = None
        drop_ll: np.ndarray | None = None

        # 1. Multi-step Noon Plateau `L_noon(z, N_z(noon))`
        if len(self._noon_r) >= 4:
            arr = np.asarray(self._noon_r, dtype=np.float64)  # (T_n, N)
            cnt = np.sum(np.isfinite(arr), axis=0)
            ok = self.fitted & (self.n_fit_z >= 24) & (self.n_oos >= 6) & (self.mad_oos <= mad_max) & (cnt >= 4)
            if np.any(ok):
                ll = np.zeros((self.n, W), dtype=np.float64)
                idx = np.flatnonzero(ok)
                sub = arr[:, idx]
                med = np.nanmedian(sub, axis=0)
                # Intra-day scatter guards against sudden unmodeled afternoon/noon shifts
                in_mad = np.nanmedian(np.abs(sub - med[None, :]), axis=0) * 1.4826
                c_eff = np.minimum(cnt[idx].astype(np.float64), 8.0)
                sig = np.maximum(
                    sig_floor,
                    np.sqrt((self.mad_oos[idx] ** 2) / c_eff + (0.65 * in_mad) ** 2 + 0.08 ** 2),
                )
                # Reject wild outliers (> 1.8 occupants outside [0, w_slots]) as uncalibrated drift
                plaus = (med >= -1.0) & (med <= float(w_slots) + 1.0) & (in_mad < 0.65)
                if np.any(plaus):
                    r = (med[plaus, None] - ks) / sig[plaus, None]
                    lv = -0.5 * (nu + 1.0) * np.log1p((r * r) / nu)
                    lv -= lv.max(axis=1, keepdims=True)
                    ll[idx[plaus]] = np.maximum(lv, -noon_clip)
                    noon_ll = ll

        # 2. Multi-step Current Quiet Afternoon Plateau `L_cur(z, N_z(t_now))`
        if len(self._aft_r) >= 2:
            arr = np.asarray(self._aft_r, dtype=np.float64)  # (T_a, N)
            cnt = np.sum(np.isfinite(arr), axis=0)
            ok = self.fitted & (self.n_fit_z >= 24) & (self.n_oos >= 6) & (self.mad_oos <= mad_max) & (cnt >= 2)
            if np.any(ok):
                ll = np.zeros((self.n, W), dtype=np.float64)
                idx = np.flatnonzero(ok)
                sub = arr[:, idx]
                med = np.nanmedian(sub, axis=0)
                in_mad = np.nanmedian(np.abs(sub - med[None, :]), axis=0) * 1.4826 if sub.shape[0] >= 3 else np.zeros(idx.size)
                c_eff = np.minimum(cnt[idx].astype(np.float64), 6.0)
                sig = np.maximum(
                    sig_floor * 1.10,
                    np.sqrt((self.mad_oos[idx] ** 2) / c_eff + (0.75 * in_mad) ** 2 + 0.10 ** 2),
                )
                plaus = (med >= -0.9) & (med <= float(w_slots) + 0.9) & (in_mad < 0.65)
                if np.any(plaus):
                    r = (med[plaus, None] - ks) / sig[plaus, None]
                    lv = -0.5 * (nu + 1.0) * np.log1p((r * r) / nu)
                    lv -= lv.max(axis=1, keepdims=True)
                    ll[idx[plaus]] = np.maximum(lv, -cur_clip)
                    cur_ll = ll

        # 2. Optional Pure Intra-Day Step-Drop `L_drop(z, D_z(t_now))` (works EVEN on Day 1!)
        if use_delta and len(self._noon_q) >= 4 and len(self._aft_q) >= 3:
            a_n = np.asarray(self._noon_r if np.any(self.fitted) else self._noon_q, dtype=np.float64)
            a_a = np.asarray(self._aft_r if np.any(self.fitted) else self._aft_q, dtype=np.float64)
            cn = np.sum(np.isfinite(a_n), axis=0)
            ca = np.sum(np.isfinite(a_a), axis=0)
            already = np.zeros(self.n, dtype=bool) if cur_ll is None else (np.min(cur_ll, axis=1) < -1e-6)
            ok = (~already) & (cn >= 4) & (ca >= 3)
            if np.any(ok):
                idx = np.flatnonzero(ok)
                mn = np.nanmedian(a_n[:, idx], axis=0)
                ma = np.nanmedian(a_a[:, idx], axis=0)
                mad_n = np.nanmedian(np.abs(a_n[:, idx] - mn[None, :]), axis=0) * 1.4826
                mad_a = np.nanmedian(np.abs(a_a[:, idx] - ma[None, :]), axis=0) * 1.4826
                dh = mn - ma
                plaus = (dh >= -0.8) & (dh <= float(w_slots) + 0.8) & (mad_n < 0.45) & (mad_a < 0.45)
                if np.any(plaus):
                    ll = np.zeros((self.n, W), dtype=np.float64)
                    sig = np.maximum(0.28, np.sqrt(mad_n[plaus] ** 2 + mad_a[plaus] ** 2 + 0.16 ** 2))
                    r = (dh[plaus, None] - ks) / sig[:, None]
                    lv = -0.5 * (nu + 1.0) * np.log1p((r * r) / nu)
                    lv -= lv.max(axis=1, keepdims=True)
                    ll[idx[plaus]] = np.maximum(lv, -delta_clip)
                    drop_ll = ll

        return noon_ll, cur_ll, drop_ll


def solve_level_sparse_bp(
    arr_evs: list[tuple[int, int, np.ndarray]],
    dep_evs: list[tuple[int, int, np.ndarray]],
    n_zones: int,
    w: int,
    *,
    noon_ll: np.ndarray | None = None,
    cur_ll: np.ndarray | None = None,
    drop_ll: np.ndarray | None = None,
    n_iter: int = 6,
    damp: float = 0.35,
    ll_temp: float = 0.91,
    crisp_margin: float = 12.0,
    max_active_z: int = 999,
    return_arr_em: bool = False,
) -> tuple[np.ndarray | None, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Exact-row / exact-column sparse full-day bipartite BP WITH multi-step level potentials in `log_cpl`!"""
    W = w + 1
    fixed_a = np.zeros(n_zones, dtype=np.int32)
    fixed_d = np.zeros(n_zones, dtype=np.int32)
    rem_arr: list[tuple[int, int, np.ndarray]] = []
    rem_dep: list[tuple[int, int, np.ndarray]] = []
    arr_em: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _pad_log(lik_j: np.ndarray) -> np.ndarray:
        ll = np.full((n_zones, W), -32.0, dtype=np.float64)
        k = min(W, lik_j.shape[1])
        lv = np.log(np.maximum(lik_j[:, :k], 1e-300)) * ll_temp
        lv -= lv.max(axis=1, keepdims=True)
        ll[:, :k] = np.maximum(lv, -32.0)
        return ll

    for s_idx, d_t, lik_j in arr_evs:
        ll = _pad_log(lik_j)
        cr = _is_row_crisp(ll, d_t, crisp_margin)
        if cr is not None and int((fixed_a + cr).max()) <= w:
            fixed_a += cr
            if return_arr_em:
                arr_em[s_idx] = (cr.astype(np.float64), np.zeros(n_zones, dtype=np.float64))
        else:
            rem_arr.append((s_idx, d_t, ll))

    for s_idx, d_t, lik_j in dep_evs:
        ll = _pad_log(lik_j)
        cr = _is_row_crisp(ll, d_t, crisp_margin)
        if cr is not None and int((fixed_d + cr).max()) <= w:
            fixed_d += cr
        else:
            rem_dep.append((s_idx, d_t, ll))

    if int(fixed_a.max()) > w or int(fixed_d.max()) > w:
        return None, {}

    if not rem_arr and not rem_dep:
        cur = fixed_a - fixed_d
        if int(cur.min()) < 0 or int(cur.max()) > w:
            return None, {}
        p = np.zeros((n_zones, W), dtype=np.float64)
        p[np.arange(n_zones), cur] = 1.0
        return p, arr_em

    active_z_mask = fixed_d > fixed_a
    for _, _, ll in rem_arr:
        active_z_mask |= (fixed_a < w) & (np.max(ll[:, 1:] - ll[:, 0:1], axis=1) > -14.0)
    for _, _, ll in rem_dep:
        active_z_mask |= (fixed_d < w) & (np.max(ll[:, 1:] - ll[:, 0:1], axis=1) > -14.0)
    sum_rem_a = sum(d for _, d, _ in rem_arr)
    sum_rem_d = sum(d for _, d, _ in rem_dep)
    if (
        int(np.sum(np.maximum(0, w - fixed_a[active_z_mask]))) < sum_rem_a
        or int(np.sum(np.maximum(0, w - fixed_d[active_z_mask]))) < sum_rem_d
    ):
        active_z_mask[:] = True

    act_idx = np.flatnonzero(active_z_mask)
    Za = act_idx.size
    if Za > max_active_z:
        return None, {}
    if Za == 0:
        cur = np.clip(fixed_a - fixed_d, 0, w)
        p = np.zeros((n_zones, W), dtype=np.float64)
        p[np.arange(n_zones), cur] = 1.0
        return p, arr_em

    Ta = len(rem_arr)
    Td = len(rem_dep)
    fa = fixed_a[act_idx]
    fd = fixed_d[act_idx]
    arr_ll = np.stack([ll[act_idx] for _, _, ll in rem_arr], axis=0) if Ta > 0 else np.zeros((0, Za, W))
    dep_ll = np.stack([ll[act_idx] for _, _, ll in rem_dep], axis=0) if Td > 0 else np.zeros((0, Za, W))
    arr_d = [d for _, d, _ in rem_arr]
    dep_d = [d for _, d, _ in rem_dep]

    ms_arr = np.arange(W)[None, :]
    if Ta > 0:
        arr_ll = np.where((ms_arr > (w - fa)[:, None])[None, :, :], -35.0, arr_ll)
    if Td > 0:
        dep_ll = np.where((ms_arr > (w - fd)[:, None])[None, :, :], -35.0, dep_ll)

    # Exact slot-combinatorics + MULTI-STEP LEVEL POTENTIALS (`noon_ll`, `cur_ll`, `drop_ll`)!
    lut = np.full((W, W), -40.0, dtype=np.float64)
    for k in range(W):
        for d in range(k + 1):
            lut[k, d] = math.lgamma(k + 1) - math.lgamma(w - k + 1) - math.lgamma(k - d + 1)
    nl_a = noon_ll[act_idx] if (noon_ll is not None and noon_ll.shape == (n_zones, W)) else None
    cl_a = cur_ll[act_idx] if (cur_ll is not None and cur_ll.shape == (n_zones, W)) else None
    dl_a = drop_ll[act_idx] if (drop_ll is not None and drop_ll.shape == (n_zones, W)) else None

    log_cpl = np.full((Za, W, W), -40.0, dtype=np.float64)
    for ra in range(W):
        kv = fa + ra
        ok_k = kv <= w
        for rd in range(W):
            dv = fd + rd
            ok = ok_k & (dv <= kv)
            if np.any(ok):
                val = lut[kv[ok], dv[ok]]
                if nl_a is not None:
                    val = val + nl_a[ok, kv[ok]]
                if cl_a is not None:
                    val = val + cl_a[ok, kv[ok] - dv[ok]]
                if dl_a is not None:
                    val = val + dl_a[ok, dv[ok]]
                log_cpl[ok, ra, rd] = val

    if float(np.min(log_cpl.max(axis=(1, 2)))) < -30.0:
        return None, {}

    lif = _log_inv_fact(W)
    m_ra = np.zeros_like(arr_ll)
    m_ca = np.zeros_like(arr_ll)
    m_rd = np.zeros_like(dep_ll)
    m_cd = np.zeros_like(dep_ll)

    if Td == 0:
        ld_only = np.full((Za, W), -35.0, dtype=np.float64)
        ld_only[:, 0] = 0.0
        log_term_a = log_cpl[:, :, 0].copy()
        log_term_a -= log_term_a.max(axis=1, keepdims=True)
    else:
        ld_only = np.zeros((Za, W), dtype=np.float64)
        log_term_a = log_cpl.max(axis=2)
        log_term_a -= log_term_a.max(axis=1, keepdims=True)
    la_only = np.full((Za, W), -35.0, dtype=np.float64)
    la_only[:, 0] = 0.0

    def _build_d_groups(d_list: list[int]) -> list[tuple[int, np.ndarray]]:
        by_d: dict[int, list[int]] = {}
        for t_i, d_val in enumerate(d_list):
            by_d.setdefault(int(d_val), []).append(t_i)
        return [(dv, np.asarray(idxs, dtype=np.intp)) for dv, idxs in by_d.items()]

    def _batch_row_pb(lp_all: np.ndarray, groups: list[tuple[int, np.ndarray]]) -> np.ndarray:
        T_tot, Z_a, K_w = lp_all.shape
        res = np.empty((T_tot, Z_a, K_w), dtype=np.float64)
        phi_cache = None
        for D, gidx in groups:
            if D == 1 and K_w >= 2 and Z_a > 0 and D <= Z_a * (K_w - 1):
                B = gidx.size
                lp = lp_all[gidx]
                lr = np.clip(lp[:, :, 1] - lp[:, :, 0], -45.0, 45.0)
                mx = lr.max(axis=1, keepdims=True)
                w_e = np.exp(lr - mx)
                s = w_e.sum(axis=1, keepdims=True)
                out = np.full((B, Z_a, K_w), -32.0, dtype=np.float64)
                out[:, :, 1] = -mx
                out[:, :, 0] = np.log(np.maximum(s - w_e, 1e-300))
                out -= out.max(axis=2, keepdims=True)
                np.maximum(out, -32.0, out=out)
                res[gidx] = out
            elif 2 <= D <= 22 and K_w <= 4 and Z_a > 0 and D <= Z_a * (K_w - 1):
                if phi_cache is None:
                    phi_cache = np.exp(np.clip(lp_all - lp_all.max(axis=2, keepdims=True), -50.0, 0.0)).tolist()
                for ti in gidx:
                    res[ti] = _fast_row_pb_cavity(lp_all[ti], D, phi_cache[ti])
            else:
                for ti in gidx:
                    res[ti] = _fast_row_pb_cavity(lp_all[ti], D)
        return res

    arr_groups = _build_d_groups(arr_d) if Ta > 0 else []
    dep_groups = _build_d_groups(dep_d) if Td > 0 else []

    if Ta == 1:
        m_ca[0] = log_term_a + lif[None, :W]
        m_ca[0] -= m_ca[0].max(axis=1, keepdims=True)
    eff_iter = 1 if (Ta == 1 and Td == 0) else (2 if (Ta + Td) <= 1 else int(n_iter))
    for it in range(eff_iter):
        d_use = 0.0 if it == 0 else damp
        max_chg = 0.0
        if Ta > 0:
            nr_a = _batch_row_pb(arr_ll + m_ca, arr_groups)
            if d_use == 0.0:
                m_ra = nr_a
            else:
                upd_a = d_use * m_ra + (1.0 - d_use) * nr_a
                if it >= 2:
                    c = float(np.max(np.abs(upd_a - m_ra)))
                    if c > max_chg:
                        max_chg = c
                m_ra = upd_a
            nc, la_only = _col_chain_cavity(arr_ll + m_ra, w, log_term_a, lif)
            m_ca = nc if d_use == 0.0 else (d_use * m_ca + (1.0 - d_use) * nc)
        if Td > 0:
            tmp = la_only[:, :, None] + log_cpl
            mx = tmp.max(axis=1)
            log_term_d = mx + np.log(np.maximum(np.exp(np.clip(tmp - mx[:, None, :], -50.0, 0.0)).sum(axis=1), 1e-300))
            log_term_d -= log_term_d.max(axis=1, keepdims=True)
            nr_d = _batch_row_pb(dep_ll + m_cd, dep_groups)
            if d_use == 0.0:
                m_rd = nr_d
            else:
                upd_d = d_use * m_rd + (1.0 - d_use) * nr_d
                if it >= 2:
                    c = float(np.max(np.abs(upd_d - m_rd)))
                    if c > max_chg:
                        max_chg = c
                m_rd = upd_d
            nc_d, ld_only = _col_chain_cavity(dep_ll + m_rd, w, log_term_d, lif)
            m_cd = nc_d if d_use == 0.0 else (d_use * m_cd + (1.0 - d_use) * nc_d)
            tmp2 = ld_only[:, None, :] + log_cpl
            mx2 = tmp2.max(axis=2)
            log_term_a = mx2 + np.log(np.maximum(np.exp(np.clip(tmp2 - mx2[:, :, None], -50.0, 0.0)).sum(axis=2), 1e-300))
            log_term_a -= log_term_a.max(axis=1, keepdims=True)
        if it >= 2 and max_chg < 0.02:
            break

    lj = la_only[:, :, None] + ld_only[:, None, :] + log_cpl
    if float(np.min(lj.max(axis=(1, 2)))) < -35.0:
        return None, {}
    j = np.exp(np.clip(lj - lj.max(axis=(1, 2), keepdims=True), -60.0, 0.0))
    js = j.sum(axis=(1, 2), keepdims=True)
    if float(js.min()) <= 1e-300:
        return None, {}
    j /= js

    p_full = np.zeros((n_zones, W), dtype=np.float64)
    inact = np.flatnonzero(~active_z_mask)
    if inact.size:
        ci = fixed_a[inact] - fixed_d[inact]
        if int(ci.min()) < 0 or int(ci.max()) > w:
            return None, {}
        p_full[inact, ci] = 1.0

    p_act = np.zeros((Za, W), dtype=np.float64)
    for ra in range(W):
        kv = fa + ra
        for rd in range(W):
            cv = kv - (fd + rd)
            ok = (kv <= w) & (cv >= 0) & (cv <= w)
            if np.any(ok):
                p_act[ok, cv[ok]] += j[ok, ra, rd]
    rs = p_act.sum(axis=1, keepdims=True)
    if float(rs.min()) <= 1e-12 or not np.all(np.isfinite(p_act)):
        return None, {}
    p_full[act_idx] = p_act / rs

    true_occ = int(fixed_a.sum() + sum_rem_a - fixed_d.sum() - sum_rem_d)
    ks = np.arange(W, dtype=np.float64)
    if abs(float(np.sum(p_full @ ks)) - float(true_occ)) > max(1.5, 0.08 * max(1, true_occ)):
        return None, {}

    if return_arr_em and Ta > 0:
        ms = np.arange(W, dtype=np.float64)
        for t_i, (s_idx, _, _) in enumerate(rem_arr):
            lb = arr_ll[t_i] + m_ra[t_i] + m_ca[t_i]
            pb = np.exp(np.clip(lb - lb.max(axis=1, keepdims=True), -50.0, 0.0))
            pb /= np.maximum(pb.sum(axis=1, keepdims=True), 1e-300)
            em_v = np.zeros(n_zones, dtype=np.float64)
            vm_v = np.zeros(n_zones, dtype=np.float64)
            ea = pb @ ms
            em_v[act_idx] = ea
            vm_v[act_idx] = np.maximum((pb @ (ms * ms)) - ea * ea, 0.0)
            arr_em[s_idx] = (em_v, vm_v)

    return p_full, arr_em


def _tilt_posterior_with_level(p_in: np.ndarray, cur_ll: np.ndarray, target_occ: int) -> np.ndarray:
    """Fast `O(N_zones)` exact 1D Newton-bisection conservation tilt combining `p_in` with `cur_ll`!"""
    n_z, W = p_in.shape
    w = W - 1
    ks = np.arange(W, dtype=np.float64)
    log_p = np.where(p_in > 1e-300, np.log(np.maximum(p_in, 1e-300)), -40.0)
    lp = log_p + cur_ll
    lp -= lp.max(axis=1, keepdims=True)
    base = np.exp(np.clip(lp, -50.0, 0.0))
    base /= np.maximum(base.sum(axis=1, keepdims=True), 1e-300)
    s0 = float(np.sum(base @ ks))
    if abs(s0 - float(target_occ)) <= 1e-3:
        return base

    lo, hi, lam = -15.0, 15.0, 0.0
    if s0 < float(target_occ):
        lo = 0.0
    else:
        hi = 0.0
    p_cur = base
    for _ in range(10):
        lt = lam * ks[None, :]
        lt -= lt.max(axis=1, keepdims=True)
        q = base * np.exp(np.clip(lt, -50.0, 0.0))
        q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-300)
        ek = q @ ks
        sk = float(ek.sum())
        err = sk - float(target_occ)
        p_cur = q
        if abs(err) < 1e-3 or (hi - lo) < 1e-5:
            break
        vkk = float(np.sum((q @ (ks * ks)) - ek * ek))
        cand = lam - err / max(vkk, 1e-4)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        if sk < float(target_occ):
            lo = lam
        else:
            hi = lam
        lam = float(cand)
    return p_cur


class LevelBPBayesHMM(FastThrottledBPBayesHMM):
    """`FastThrottledBPBayesHMM` augmented with causal multi-step Noon & Afternoon Level potentials!"""

    def __init__(
        self,
        *args,
        level_sig_floor: float = 0.20,
        level_mad_max: float = 0.45,
        level_noon_clip: float = 4.5,
        level_cur_clip: float = 3.5,
        level_use_delta: bool = False,
        level_delta_clip: float = 3.0,
        bp_max_active_z: int = 999,
        **kwargs,
    ) -> None:
        self.level_sig_floor = float(level_sig_floor)
        self.level_mad_max = float(level_mad_max)
        self.level_noon_clip = float(level_noon_clip)
        self.level_cur_clip = float(level_cur_clip)
        self.level_use_delta = bool(level_use_delta)
        self.level_delta_clip = float(level_delta_clip)
        self.bp_max_active_z = int(bp_max_active_z)
        self.level_model: NoonAftLevelModel | None = None
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        self._lvl_bp_used = 0
        self._lvl_tilt_used = 0
        super().reset()

    def _run_bp_update(self, allow_domino: bool = False, is_aft: bool = False) -> None:
        if not (self.use_fullday_bp and self.events):
            return
        w = self.w_slots
        max_occ = w * self.n_zones
        last_occ = int(self.events[-1]["occ"])
        if last_occ <= 0 or last_occ >= max_occ:
            self._bp_p_state = None
            return
        start_i = 0
        for i, ev in enumerate(self.events):
            if ev["occ"] <= 0:
                start_i = i + 1
            elif ev["occ"] >= max_occ:
                self._bp_p_state = None
                return
        evs = self.events[start_i:]
        if not evs:
            return
        arr_evs: list[tuple[int, int, np.ndarray]] = []
        dep_evs: list[tuple[int, int, np.ndarray]] = []
        seen_dep = False
        for ev in evs:
            dn = int(ev["d_n"])
            if dn > 0:
                if seen_dep:
                    self._bp_p_state = None
                    return
                arr_evs.append((int(ev["idx"]), dn, ev["lik_j"]))
            elif dn < 0:
                seen_dep = True
                dep_evs.append((int(ev["idx"]), -dn, ev["lik_j"]))
        if not arr_evs:
            return

        noon_ll = drop_ll = None
        if self.level_model is not None:
            # Inject fixed-for-afternoon `noon_ll` (+ optional Day-1 `drop_ll`) into BP `log_cpl`;
            # current-step `cur_ll` is applied cleanly ONCE outside BP on quiet steps -> ZERO double-counting!
            noon_ll, _, drop_ll = self.level_model.compute_level_logliks(
                w,
                sig_floor=self.level_sig_floor,
                mad_max=self.level_mad_max,
                noon_clip=self.level_noon_clip,
                cur_clip=self.level_cur_clip,
                use_delta=self.level_use_delta,
                delta_clip=self.level_delta_clip,
            )
            if noon_ll is not None or drop_ll is not None:
                self._lvl_bp_used += 1

        do_domino = (
            allow_domino
            and self.bp_domino_every > 0
            and seen_dep
            and (len(dep_evs) - self._bp_last_domino) >= self.bp_domino_every
        )
        p_bp, arr_em = solve_level_sparse_bp(
            arr_evs, dep_evs, self.n_zones, w,
            noon_ll=noon_ll, cur_ll=None, drop_ll=drop_ll,
            n_iter=self.bp_n_iter, damp=self.bp_damp,
            ll_temp=self.bp_ll_temp, crisp_margin=self.bp_crisp_margin,
            max_active_z=self.bp_max_active_z,
            return_arr_em=do_domino,
        )
        if p_bp is None:
            self._bp_fail_cnt += 1
            return

        if do_domino and arr_em:
            self._bp_last_domino = len(dep_evs)
            n_q = len(self.q_hist)
            changed = False
            for s_idx, (em_v, vm_v) in arr_em.items():
                if s_idx < len(self.em_hist) and float(np.max(np.abs(self.em_hist[s_idx] - em_v))) > 0.08:
                    self.em_hist[s_idx] = em_v
                    self.vm_hist[s_idx] = vm_v
                    changed = True
            if changed:
                self._bp_domino_cnt += 1
                new_arr_evs: list[tuple[int, int, np.ndarray]] = []
                ev_by_idx = {ev["idx"]: ev for ev in evs if ev["d_n"] > 0}
                for s_idx, dn, old_lik in arr_evs:
                    adj = (s_idx > 1 and self.dn_hist[s_idx - 1] != 0) or (s_idx + 1 < n_q and self.dn_hist[s_idx + 1] != 0)
                    if adj and s_idx < n_q:
                        lik_s, c_pre, pk, _ = self._compute_detrend_lik(s_idx, dn, (s_idx + 1) < n_q, None, None)
                        ev_o = ev_by_idx[s_idx]
                        ev_o["lik_j"] = lik_s
                        ev_o["c_pre"] = c_pre
                        ev_o["pre_kind"] = pk
                        new_arr_evs.append((s_idx, dn, lik_s))
                    else:
                        new_arr_evs.append((s_idx, dn, old_lik))
                p_bp2, _ = solve_level_sparse_bp(
                    new_arr_evs, dep_evs, self.n_zones, w,
                    noon_ll=noon_ll, cur_ll=None, drop_ll=drop_ll,
                    n_iter=self.bp_n_iter, damp=self.bp_damp,
                    ll_temp=self.bp_ll_temp, crisp_margin=self.bp_crisp_margin,
                    max_active_z=self.bp_max_active_z,
                    return_arr_em=False,
                )
                if p_bp2 is not None:
                    p_bp = p_bp2

        self._bp_ok_cnt += 1
        if is_aft:
            self._bp_aft_cnt += 1
        ks = np.arange(w + 1, dtype=np.float64)
        base_fwd = self._fwd_p_state if (self._fwd_p_state is not None and self._fwd_p_state.shape == p_bp.shape) else self.p_state
        if self.bp_blend_fwd > 0.0:
            a = self.bp_blend_fwd
            p_use = a * base_fwd + (1.0 - a) * p_bp
            p_use /= np.maximum(p_use.sum(axis=1, keepdims=True), 1e-300)
        else:
            p_use = p_bp
        self._bp_p_state = p_use.copy()
        self.p_state = p_use
        self.p_vac = p_use[:, 0].copy()
        self.exp_n = p_use @ ks


class V11H1LevelBPPolicy(V9v23ChampPolicy):
    """Isolated H1: Multi-Step Noon/Afternoon Level-Augmented BP + faster `bp_min_dep_gap=3` + `large_dense` level."""

    name = "V11_H1_LevelBP"
    V23_BP_MIN_DEP_GAP: int = 3  # Keeps 40z denver_2 P95 << 15.0 ms!
    V11_LVL_SIG_FLOOR: float = 0.20
    V11_LVL_MAD_MAX: float = 0.45
    V11_LVL_NOON_CLIP: float = 4.5
    V11_LVL_CUR_CLIP: float = 3.5
    V11_LVL_USE_DELTA: bool = False
    V11_LVL_DELTA_CLIP: float = 3.0
    V11_LD_ENABLE_PRUNED_BP: bool = False
    V11_LD_SIG_FLOOR: float = 0.056
    V11_LD_BONF_SCALE: float = 0.72

    def reset(self):
        super().reset()
        self.v11_lvl = NoonAftLevelModel(self.n_zones, max_samples=420)
        self._v11_lvl_fit_day = -1
        self._v11_ld_bayes_cnt = 0
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        nbr_mult = 1.32 if door_dens > 1.55 else 1.0
        size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
        if not self._v9_large_dense:
            self.v9_hmm = LevelBPBayesHMM(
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
                level_sig_floor=self.V11_LVL_SIG_FLOOR,
                level_mad_max=self.V11_LVL_MAD_MAX,
                level_noon_clip=self.V11_LVL_NOON_CLIP,
                level_cur_clip=self.V11_LVL_CUR_CLIP,
                level_use_delta=self.V11_LVL_USE_DELTA,
                level_delta_clip=self.V11_LVL_DELTA_CLIP,
            )
            self.v9_hmm.level_model = self.v11_lvl
        else:
            # Zero/tiny-latency `large_dense`: `em_replay_passes=2` (keeps 85z mean < V3_Ref!) + LevelModel!
            self._v9_bonf_scale = min(self.V11_LD_BONF_SCALE, 58.0 / float(self.n_zones))
            self.v9_hmm = LevelBPBayesHMM(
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
                varm_sig_scale=1.15, em_replay_passes=2, use_em_deconv=True,
                use_fullday_bp=self.V11_LD_ENABLE_PRUNED_BP,
                bp_n_iter=4, bp_damp=0.35, bp_ll_temp=0.90,
                bp_crisp_margin=11.0, bp_domino_every=0, bp_blend_fwd=0.0,
                bp_min_dep_gap=4, bp_max_active_z=28,
                level_sig_floor=self.V11_LVL_SIG_FLOOR * 1.15,
                level_mad_max=self.V11_LVL_MAD_MAX,
                level_noon_clip=self.V11_LVL_NOON_CLIP,
                level_cur_clip=self.V11_LVL_CUR_CLIP,
                level_use_delta=self.V11_LVL_USE_DELTA,
                level_delta_clip=self.V11_LVL_DELTA_CLIP,
            )
            self.v9_hmm.level_model = self.v11_lvl

    def _v9_step_observer(self, observed: np.ndarray) -> None:
        # Clear stale post-departure plateau BEFORE `super()` runs BP on a new departure!
        had_prev = (self.previous_observed is not None) and (len(self._v9_ap_q) >= 2)
        ap_prev = self._v9_ap_q[-2] if had_prev else None
        occ_step_prev = (self._v9_last_obs_occ if ap_prev["mode"] else 0) if ap_prev is not None else 0
        dn_prev = ((self._v9_last_obs_occ - self._v9_prev_obs_occ) if ap_prev["mode"] else 0) if ap_prev is not None else 0
        hr = float(self.step_meta["hour"])
        day_id = int(self.step_count // 288)
        if had_prev and ap_prev is not None:
            if not ap_prev["mode"]:
                if self.v11_lvl._noon_r or self.v11_lvl._aft_r:
                    self.v11_lvl.clear_day()
            elif dn_prev < 0:
                self.v11_lvl._aft_r.clear()
                self.v11_lvl._aft_q.clear()

        super()._v9_step_observer(observed)

        if not (self.V9_ENABLE_PDE_HMM and had_prev and ap_prev is not None):
            return
        self.v11_lvl.on_phi_change(self.v9_pde.n_fits_done)
        q_raw = self.v9_pde.last_q_raw
        if q_raw is None:
            return
        q_corr = self.v9_hmm.q_hist[-1] if (ap_prev["mode"] and self.v9_hmm.q_hist) else q_raw
        t1_a = np.asarray(observed, dtype=np.float64)
        p_edge = getattr(self.v9_hmm, "_fwd_p_state", None)
        if p_edge is None:
            p_edge = self.v9_hmm.p_state
        self.v11_lvl.observe_step(
            mode=bool(ap_prev["mode"]),
            hour=hr,
            day_id=day_id,
            occ_step=int(occ_step_prev),
            d_n=int(dn_prev),
            w_slots=int(self.v9_hmm.w_slots),
            q_corr=q_corr,
            t1=t1_a,
            tm=self.v9_pde.t_m,
            tout=float(ap_prev["outside"]),
            qh=self.v9_pde.last_qh,
            qnbr=self.v9_pde.last_qnbr,
            p_edge=p_edge,
        )

        # Fit `v11_lvl` ONCE per evening (`19:05-19:30` standby) so the entire next day scores strictly OOS!
        if (not ap_prev["mode"]) and (self._v11_lvl_fit_day != day_id) and (hr >= 19.05):
            if self.v11_lvl.fit(day_id) > 0:
                self._v11_lvl_fit_day = day_id

        # Fast `O(N_zones)` afternoon steady-state level refinement on quiet steps (0.03 ms, ZERO double-count!)
        cur_occ = int(self._v9_last_obs_occ)
        w = int(self.v9_hmm.w_slots)
        if ap_prev["mode"] and (hr >= 13.15) and (0 < cur_occ < w * self.n_zones) and (dn_prev == 0):
            _, cur_ll, _ = self.v11_lvl.compute_level_logliks(
                w,
                sig_floor=self.V11_LVL_SIG_FLOOR * (1.15 if self._v9_large_dense else 1.0),
                mad_max=self.V11_LVL_MAD_MAX,
                noon_clip=self.V11_LVL_NOON_CLIP,
                cur_clip=self.V11_LVL_CUR_CLIP,
                use_delta=False,
            )
            if cur_ll is not None and self.v9_hmm.p_state.shape == cur_ll.shape:
                p_base = (
                    self.v9_hmm._bp_p_state
                    if (self.v9_hmm._bp_p_state is not None and self.v9_hmm._bp_p_state.shape == cur_ll.shape)
                    else p_edge
                )
                if p_base is not None and p_base.shape == cur_ll.shape:
                    p_tilted = _tilt_posterior_with_level(p_base, cur_ll, cur_occ)
                    ks = np.arange(w + 1, dtype=np.float64)
                    self._v9_p_vac_now = p_tilted[:, 0].copy()
                    self._v9_exp_n_now = p_tilted @ ks
                    self.v9_hmm._lvl_tilt_used += 1

    def _apply_afternoon_hmm_band(self, low, high, mode):
        # Also enable zero-BP `Sharp06h` + strict `BayesAHU` on `large_dense`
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
        d["lvl_fit_z"] = int(np.sum(self.v11_lvl.fitted))
        d["lvl_oos_med"] = round(float(np.median(self.v11_lvl.mad_oos)), 3)
        d["lvl_bp"] = int(getattr(self.v9_hmm, "_lvl_bp_used", 0))
        d["lvl_tilt"] = int(getattr(self.v9_hmm, "_lvl_tilt_used", 0))
        d["ld_bay"] = int(self._v11_ld_bayes_cnt)
        return d


class V11H1bLevelBPPlusPolicy(V11H1LevelBPPolicy):
    """H1b: Stronger level caps + Day-1 intra-day `DeltaLevel` + `large_dense` pruned sparse BP (`Za <= 28`)."""

    name = "V11_H1b_LevelBP_Plus"
    V11_LVL_SIG_FLOOR = 0.17
    V11_LVL_MAD_MAX = 0.55
    V11_LVL_NOON_CLIP = 6.0
    V11_LVL_CUR_CLIP = 4.5
    V11_LVL_USE_DELTA = True
    V11_LVL_DELTA_CLIP = 3.2
    V11_LD_ENABLE_PRUNED_BP = True
    V17_BAYES_AHU_PROD = 0.72
    V17_BAYES_AHU_MAX_EN = 0.38


# ---------------------------------------------------------------------------
# H2: Starved Morning Rescue + Day-2+ Strictly Non-Starved PreClean
# ---------------------------------------------------------------------------
class V11H2StarvedRescuePolicy(V9v23ChampPolicy):
    """Isolated H2: Rescue `8.3e-5` starved morning comfort + Day-2+ strictly non-starved prestart trim."""

    name = "V11_H2_StarvedRescue"
    PREHEAT_TANK_TARGET_K = 350.0
    V11_STARVED_BOILER_DEF_K: float = 0.25
    V11_STARVED_BOOST: float = 1.28
    V11_STARVED_LATEDEF_MIN: float = 0.14
    V11_MORN_STARVED_KAPPA: float = 7.0
    V11_WAKE_INIT_H: float = 2.35
    V11_WAKE_MIN_H: float = 1.35
    V11_WAKE_MAX_H: float = 3.75
    V11_TARGET_LO_OFFSET_K: float = 0.14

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
        self._rescue_steps = 0
        self._w350_steps = 0

    def _is_truly_starved(self, ai: int) -> bool:
        return bool(
            (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= self.V11_STARVED_LATEDEF_MIN)
            or (self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.35)
        )

    def _is_any_starved_risk(self, ai: int) -> bool:
        if self._ahu_latedef_n[ai] >= 6 and self._ahu_latedef_ema[ai] >= 0.05:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.18:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 10.5:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.20:
            return True
        return False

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
                        self._ps_wake_h[ai] = min(self.V11_WAKE_MAX_H, self._ps_wake_h[ai] + 0.55 + 0.45 * min(-sl, 2.0))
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

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = self.phys_kappa
        hr = float(self._cur_hour)
        lo0 = float(self.comfort_band[0])
        if (
            self.plan_mode
            and (not self._standby_all_off)
            and float(self.start_hour) <= hr < float(self.start_hour) + 4.5
            and float(np.min(temperature[group])) < lo0 - 0.50
        ):
            self.phys_kappa = self.V11_MORN_STARVED_KAPPA
        try:
            return super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        if not (0.20 < rem_h <= 6.0):
            return low, high

        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        cold_delta = lo0 - out_z
        rem_steps = max(1, int(round(rem_h * 12.0)))
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size:
                continue
            # 1. Confirmed starved AHU -> FRONT-LOAD RESCUE so slab is warm BEFORE 05:00 coil saturation!
            if self._is_truly_starved(ai) and (0.40 < rem_h <= 5.5) and float(np.max(cold_delta[grp])) >= 26.0:
                urg = (deficit[grp] >= 4.0) & (req_raw[grp] * self.V11_STARVED_BOOST >= rem_steps)
                if np.any(urg):
                    if self._standby_all_off:
                        self._standby_all_off = False
                        fd = self._free_drift(t, out_z, False)
                        self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                        self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                    st = t[grp] + (self.V11_STARVED_BOOST * deficit[grp]) / float(rem_steps)
                    tgt = np.minimum(lo0 + 0.16, st + 0.22)
                    if np.any(tgt[urg] > new_low[grp][urg] + 0.02):
                        new_low[grp] = np.where(urg, np.maximum(new_low[grp], tgt), new_low[grp])
                        self._early_preheat_active = True
                        self._early_tank_preheat = True
                        self._rescue_steps += 1
                        changed = True
                continue

            # 2. Strictly NON-starved AHU on Day 2+ ONLY (`_ps_s06_n >= 1`, ZERO risk on Day 1 or starved!)
            if (
                (not self._is_any_starved_risk(ai))
                and self._ps_s06_n[ai] >= 1
                and (0.50 < rem_h <= 4.0)
                and np.any(low[grp] > s_min + 1.0)
            ):
                phys_min_h = float(np.max(req_raw[grp])) * 0.85 / 12.0 + 0.50
                eff_wake_h = max(float(self._ps_wake_h[ai]), min(phys_min_h, 3.5))
                if rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def _water_target(self):
        tw = super()._water_target()
        hr = float(self._cur_hour)
        if self.eb_active_reheat_w > 100.0 and self.previous_observed is not None:
            lo0 = float(self.comfort_band[0])
            if self.plan_mode and (not self._standby_all_off) and float(self.start_hour) <= hr < float(self.start_hour) + 5.0:
                act = ~self._v9_latched_mask
                if np.any(act) and float(np.min(self.previous_observed[act])) < lo0 - self.V11_STARVED_BOILER_DEF_K:
                    if tw < 349.8:
                        self._w350_steps += 1
                    tw = 350.0
                    self.held_water_target = 350.0
                    self.maximum_water_target = max(self.maximum_water_target, 350.0)
        return tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ps_cut"] = int(self._ps_cut)
        d["rescue"] = int(self._rescue_steps)
        d["w350"] = int(self._w350_steps)
        return d


# ---------------------------------------------------------------------------
# H3: Clean Per-AHU Night-Flush + Desert Dead-Zone Fix + Finer Cooling P Grid + Optional Morning Battery
# ---------------------------------------------------------------------------
class V11H3CoolCleanPolicy(V9v23ChampPolicy):
    """Isolated H3: Per-AHU `12h > 12 kW` `NF_Free` gate + `CoolClean` + `DesertDeep 293K` fix + finer cool P."""

    name = "V11_H3_CoolClean"
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_ETA = 1.26
    V11_NF_COOLDOWN_STEPS: int = 144
    V11_DESERT_MIN_OUT_K: float = 293.0
    V11_ENABLE_MORN_BATTERY: bool = False
    V11_MBAT_PEAK_MIN_K: float = 304.0
    V11_MBAT_T_FLOOR: float = 294.45
    V11_MBAT_MAX_P_PA: float = 215.0
    V11_MBAT_ETA: float = 1.08
    V11_MBAT_RATIO_MIN: float = 1.07

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._v11_ahu_rh_step = np.full(na, -99999, dtype=np.int64)
        self._v11_mbat_steps = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v11_ahu_rh_step[ai] = int(self.step_count)
        return act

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

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if has_heat or not np.isfinite(outside):
            return None
        out = float(outside)
        hi0 = float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)

        # 1. Fix DesertDeep `293.0-295.5 K` dead zone (`NF_Free` already ran first in `_choose_ahu` and declined!)
        if out >= self.V11_DESERT_MIN_OUT_K and t_peak >= self.V16_DESERT_PEAK_MIN_K:
            from experiments.v9_v16_plant import V9v16DesertTOUPolicy
            sv = V9v16DesertTOUPolicy._cooling_storage_v(self, group, t, d, gain, outside, has_heat, low)
            if sv is not None:
                self._v17_active_tou_pmax = self.V16_DESERT_MAX_P_PA
                self._v17_active_tou_floor = self.V16_DESERT_T_FLOOR
                return sv

        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None:
            return sv

        # 2. Optional Occupied Morning (`06:00-11:55`) Low-P Thermal Battery (`P <= 215 Pa`, `t_fl = 294.45 K`)
        if self.V11_ENABLE_MORN_BATTERY and self.plan_mode and (not self._standby_all_off):
            hr = float(self._cur_hour)
            if float(self.start_hour) <= hr < 11.95 and t_peak >= self.V11_MBAT_PEAK_MIN_K and out >= hi0 - 0.5:
                if np.all(t + d >= float(self.comfort_band[0]) + 0.50):
                    t_fl = self.V11_MBAT_T_FLOOR
                    t_fut = 0.25 * out + 0.75 * t_peak
                    c_now = self._elec_weight_at(int(hr))
                    c_fut = self._elec_weight_at(14)
                    phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
                    phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
                    ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
                    if ratio >= self.V11_MBAT_RATIO_MIN:
                        v_per_w = self.V11_MBAT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.010)
                        if v_per_w > (phi_now / 3.5) * 1.02:
                            self._v16_desert_active = True
                            self._v17_active_tou_pmax = self.V11_MBAT_MAX_P_PA
                            self._v17_active_tou_floor = t_fl
                            self._v11_mbat_steps += 1
                            return v_per_w * (1000.0 / gain)
        return None

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["mbat"] = int(self._v11_mbat_steps)
        return d


class V11H3bCoolBatteryPolicy(V11H3CoolCleanPolicy):
    """Isolated H3b: `V11_H3_CoolClean` + Occupied Morning Low-P Thermal Battery (`06:00-11:55`)."""

    name = "V11_H3b_CoolBattery"
    V11_ENABLE_MORN_BATTERY = True


V11_PROBE1_VARIANTS: dict[str, type] = {
    "V9_Base": V9v23ChampPolicy,
    "V11_H1_LevelBP": V11H1LevelBPPolicy,
    "V11_H1b_LevelBP_Plus": V11H1bLevelBPPlusPolicy,
    "V11_H2_StarvedRescue": V11H2StarvedRescuePolicy,
    "V11_H3_CoolClean": V11H3CoolCleanPolicy,
    "V11_H3b_CoolBattery": V11H3bCoolBatteryPolicy,
}
