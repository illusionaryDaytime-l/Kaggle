"""Pure-NumPy 4-Node Coupled 2D-Floorplan Zone-Graph PDE Observer & Staircase Occupancy HMM.

Zero external dependencies (Python stdlib + numpy ONLY).
Directly exploits `building_meta_data["floor_plan"]` and `["zone_map"]` to model:
  1. Room air node `T_air[i]` (exact `C_air = 1.2 * 1005 * A * 3.0`)
  2. Room interior thermal mass / floor slab `T_m[i]` (exact `G_m = 15.0 * A / 3.0`, scalar `rho_m`)
  3. Lumped exterior wall node `T_ew[i]` (1D implicit backward Euler, global scalars `k_ext, h_ext, c_ext`)
  4. Shared solid partition wall nodes `T_iw[e]` (`fp == 1, zm == 1`, global scalars `k_iw, rho_iw`)
  5. Open doorways `G_door[e]` (`fp == 0, zm == 1`, `k_air = 50 W/mK` -> ~100x stronger than walls!)

Calibrates the 7 global physical scalars strictly on `known_occ` steps:
  - standby (`mode == 0`) -> `occ_z == 0` exact
  - `num_occupants == 0` -> `occ_z == 0` exact
  - `num_occupants == w_slots * n_zones` -> `occ_z == w_slots` exact for every room!

Produces an UNCONTAMINATED per-step occupant-heat estimate `y_i(t) = Q_occ_hat_i(t) / 70.0`
at EVERY 5-minute step (`d_n == 0` AND `d_n != 0`), feeding a dual level+jump monotonic
Bayesian staircase HMM (`0->1->2` morning arrival, `2->1->0` afternoon departure) constrained
to observed whole-building `num_occupants(t)`.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np


CV_SIZE_M = 0.20
FLOOR_HEIGHT_M = 3.0
DT_SEC = 300.0
AIR_RHO_CP = 1.2 * 1005.0          # interior CV material in config.gin
AIR_K = 50.0                       # W/mK interior CV conductivity
AIR_SIDE_RHO_CP = 1.2 * 1006.0     # simulator/constants.py air-side heat capacity
MASS_K = 15.0                      # W/mK interior mass conductivity
MASS_CP = 1000.0                   # J/kgK interior mass heat capacity
INT_WALL_CP = 900.0                # J/kgK interior wall heat capacity
INTERNAL_GAIN_W_M2 = 10.0          # W/m2 comfort mode (2.0 W/m2 standby)
STANDBY_FRAC = 0.2
OCC_HEAT_W = 70.0


class ZoneGraphGeometry:
    """Exact room areas, exterior wall CV counts, shared partition walls, and open doorways."""

    def __init__(
        self,
        n_zones: int,
        area_m2: np.ndarray,
        ext_cvs: np.ndarray,
        ext_amb_faces: np.ndarray,
        edge_u: np.ndarray,
        edge_v: np.ndarray,
        edge_wall_cvs: np.ndarray,
        edge_door_cvs: np.ndarray,
        valid: bool,
    ) -> None:
        self.n_zones = int(n_zones)
        self.area_m2 = area_m2.astype(np.float64)
        self.ext_cvs = ext_cvs.astype(np.float64)
        self.ext_amb_faces = ext_amb_faces.astype(np.float64)
        self.edge_u = edge_u.astype(np.int32)
        self.edge_v = edge_v.astype(np.int32)
        self.edge_wall_cvs = edge_wall_cvs.astype(np.float64)
        self.edge_door_cvs = edge_door_cvs.astype(np.float64)
        self.valid = bool(valid)
        self.n_edges = int(self.edge_u.size)

    @classmethod
    def from_maps(
        cls,
        floor_plan: Any,
        zone_map: Any,
        n_zones: int,
        fallback_area: np.ndarray | None = None,
        cv_m: float = CV_SIZE_M,
    ) -> "ZoneGraphGeometry":
        fb_area = (
            np.asarray(fallback_area, dtype=np.float64)
            if fallback_area is not None
            else np.full(n_zones, 100.0, dtype=np.float64)
        )
        empty = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float64)
        if zone_map is None and floor_plan is None:
            return cls(n_zones, fb_area, np.sqrt(fb_area) * 4.0, np.sqrt(fb_area) * 4.0,
                       empty, empty, empty_f, empty_f, False)

        zm = np.asarray(zone_map if zone_map is not None else floor_plan, dtype=np.int16)
        fp = np.asarray(floor_plan if floor_plan is not None else zm, dtype=np.int16)
        if zm.ndim != 2 or fp.shape != zm.shape or zm.size > 4_000_000:
            return cls(n_zones, fb_area, np.sqrt(fb_area) * 4.0, np.sqrt(fb_area) * 4.0,
                       empty, empty, empty_f, empty_f, False)

        h, w = zm.shape
        # Fast pure-NumPy 4-connected component labeling via horizontal run-length union-find!
        # Typically runs in ~5-15 ms even on an 858 x 342 grid (zero Python per-pixel loops!).
        inside = zm == 0
        # Find horizontal runs of True in every row
        padded = np.zeros((h, w + 2), dtype=np.int8)
        padded[:, 1:-1] = inside
        diff = padded[:, 1:] - padded[:, :-1]
        starts_r, starts_c = np.nonzero(diff == 1)
        _, ends_c = np.nonzero(diff == -1)
        n_runs = int(starts_r.size)
        if n_runs == 0:
            return cls(n_zones, fb_area, np.sqrt(fb_area) * 4.0, np.sqrt(fb_area) * 4.0,
                       empty, empty, empty_f, empty_f, False)

        parent = list(range(n_runs))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # Group run indices by row
        row_ptr = np.searchsorted(starts_r, np.arange(h + 1))
        sc_list = starts_c.tolist()
        ec_list = ends_c.tolist()
        rp_list = row_ptr.tolist()
        for r in range(h - 1):
            a, a_end = rp_list[r], rp_list[r + 1]
            b, b_end = rp_list[r + 1], rp_list[r + 2]
            while a < a_end and b < b_end:
                if ec_list[a] <= sc_list[b]:
                    a += 1
                elif ec_list[b] <= sc_list[a]:
                    b += 1
                else:
                    ra, rb = _find(a), _find(b)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
                    if ec_list[a] <= ec_list[b]:
                        a += 1
                    else:
                        b += 1

        # Map roots in row-major first-appearance order (matches building_utils room_1..room_N!)
        root_to_id: dict[int, int] = {}
        run_id = np.empty(n_runs, dtype=np.int32)
        for i in range(n_runs):
            rt = _find(i)
            cid = root_to_id.get(rt)
            if cid is None:
                cid = len(root_to_id)
                root_to_id[rt] = cid
            run_id[i] = cid

        n_comp = len(root_to_id)
        if n_comp != n_zones:
            # Mismatch (e.g. custom room dict or corridors): fall back safely
            return cls(n_zones, fb_area, np.sqrt(fb_area) * 4.0, np.sqrt(fb_area) * 4.0,
                       empty, empty, empty_f, empty_f, False)

        # Paint room_grid (-1 outside rooms, 0..N-1 inside rooms) vectorized via cumsum trick
        room_grid = np.full((h, w), -1, dtype=np.int32)
        run_lens = ends_c - starts_c
        area_cvs = np.bincount(run_id, weights=run_lens, minlength=n_zones).astype(np.float64)
        delta_grid = np.zeros((h, w + 1), dtype=np.int32)
        rid_p1 = run_id + 1
        delta_grid[starts_r, starts_c] += rid_p1
        delta_grid[starts_r, ends_c] -= rid_p1
        room_grid = np.cumsum(delta_grid[:, :-1], axis=1) - 1

        # Pad by 1 with exterior (-2 for fp==2, -1 otherwise) to inspect divider CVs (zm == 1)
        rg_p = np.full((h + 2, w + 2), -1, dtype=np.int32)
        rg_p[1:-1, 1:-1] = room_grid
        fp_p = np.full((h + 2, w + 2), 2, dtype=np.int16)
        fp_p[1:-1, 1:-1] = fp

        div_r, div_c = np.nonzero(zm == 1)
        dr_p = div_r + 1
        dc_p = div_c + 1
        nb_u = rg_p[dr_p - 1, dc_p]
        nb_d = rg_p[dr_p + 1, dc_p]
        nb_l = rg_p[dr_p, dc_p - 1]
        nb_r = rg_p[dr_p, dc_p + 1]
        fp_div = fp[div_r, div_c]  # 0 = OPEN DOORWAY, 1 = SOLID WALL

        # Count exterior faces (fp == 2) around each solid wall CV (4-neighbor)
        ext_nb_cnt = (
            (fp_p[dr_p - 1, dc_p] == 2).astype(np.int32)
            + (fp_p[dr_p + 1, dc_p] == 2).astype(np.int32)
            + (fp_p[dr_p, dc_p - 1] == 2).astype(np.int32)
            + (fp_p[dr_p, dc_p + 1] == 2).astype(np.int32)
        )
        # Also detect 2-CV enlarged exterior walls (solid wall CV touching a wall that touches ext)
        ext_mask_1 = np.zeros((h + 2, w + 2), dtype=bool)
        ext_mask_1[dr_p[ext_nb_cnt > 0], dc_p[ext_nb_cnt > 0]] = True

        ext_cvs = np.zeros(n_zones, dtype=np.float64)
        ext_amb_faces = np.zeros(n_zones, dtype=np.float64)
        # Direct exterior wall CVs touching room i and exterior (fp==2)
        is_ext_cv = (fp_div == 1) & (ext_nb_cnt > 0)
        for nb in (nb_u, nb_d, nb_l, nb_r):
            m = is_ext_cv & (nb >= 0)
            if np.any(m):
                np.add.at(ext_cvs, nb[m], 1.0)
                np.add.at(ext_amb_faces, nb[m], ext_nb_cnt[m].astype(np.float64))

        # Shared edges between distinct rooms (u < v) separated by 1 divider CV (zm == 1)
        # Check vertical bridge (nb_u <-> nb_d) and horizontal bridge (nb_l <-> nb_r)
        pair_pairs = [
            (nb_u, nb_d),
            (nb_l, nb_r),
            (nb_u, nb_l),
            (nb_u, nb_r),
            (nb_d, nb_l),
            (nb_d, nb_r),
        ]
        # Only use straight across bridges (u-d, l-r) with weight 1.0 to avoid double-counting wall corners
        wall_edges: dict[int, float] = {}
        door_edges: dict[int, float] = {}
        stride = n_zones
        for na, nb in pair_pairs[:2]:
            m = (na >= 0) & (nb >= 0) & (na != nb)
            if not np.any(m):
                continue
            u = np.minimum(na[m], nb[m]).astype(np.int64)
            v = np.maximum(na[m], nb[m]).astype(np.int64)
            keys = u * stride + v
            is_door = fp_div[m] == 0
            if np.any(~is_door):
                uk, cnt = np.unique(keys[~is_door], return_counts=True)
                for k, c in zip(uk.tolist(), cnt.tolist()):
                    wall_edges[k] = wall_edges.get(k, 0.0) + float(c)
            if np.any(is_door):
                uk, cnt = np.unique(keys[is_door], return_counts=True)
                for k, c in zip(uk.tolist(), cnt.tolist()):
                    door_edges[k] = door_edges.get(k, 0.0) + float(c)

        all_keys = sorted(set(wall_edges.keys()) | set(door_edges.keys()))
        if all_keys:
            eu = np.array([k // stride for k in all_keys], dtype=np.int32)
            ev = np.array([k % stride for k in all_keys], dtype=np.int32)
            ew = np.array([wall_edges.get(k, 0.0) for k in all_keys], dtype=np.float64)
            ed = np.array([door_edges.get(k, 0.0) for k in all_keys], dtype=np.float64)
        else:
            eu, ev, ew, ed = empty, empty, empty_f, empty_f

        area_m2 = area_cvs * (cv_m * cv_m)
        return cls(n_zones, area_m2, ext_cvs, ext_amb_faces, eu, ev, ew, ed, True)


class CoupledZoneGraphPdeObserver:
    """7-scalar global PDE reduced-order observer producing clean per-zone W residuals `y_i = Q_occ / 70`."""

    # Parameters in log space (bounded to physical `materials.py` ranges + slight 2D ROM slack):
    # 0: rho_mass   in [8.0, 50.0]     (true [10, 40])
    # 1: k_ext      in [0.08, 1.20]    (true [0.15, 0.55])
    # 2: h_ext      in [3.0, 50.0]     (wind convection film coeff W/m2K)
    # 3: c_ext_vol  in [2e5, 3.5e6]    (true rho*cp in [2.9e5, 2.4e6])
    # 4: k_iw       in [0.15, 1.50]    (true [0.45, 0.60])
    # 5: rho_iw     in [60.0, 1200.0]  (true [110, 700])
    # 6: door_scale in [0.05, 1.50]    (effective doorway conductance factor * 75 W/K per CV)
    BOUNDS_LO = np.log([8.0, 0.08, 3.0, 2.0e5, 0.15, 60.0, 0.05])
    BOUNDS_HI = np.log([50.0, 1.20, 50.0, 3.5e6, 1.50, 1200.0, 1.50])
    INIT_LOG = np.log([22.0, 0.28, 15.0, 9.0e5, 0.52, 300.0, 0.45])

    def __init__(self, geom: ZoneGraphGeometry, max_buf: int = 720) -> None:
        self.geom = geom
        self.n = geom.n_zones
        self.e = geom.n_edges
        self.max_buf = int(max_buf)

        # Precompute exact fixed geometric constants
        self.c_air_rate = AIR_RHO_CP * geom.area_m2 * FLOOR_HEIGHT_M / DT_SEC  # W/K
        self.g_mass = MASS_K * geom.area_m2 / FLOOR_HEIGHT_M                  # W/K
        self.vol_mass = geom.area_m2 * FLOOR_HEIGHT_M                         # m3
        self.face_ext = geom.ext_cvs * CV_SIZE_M * FLOOR_HEIGHT_M             # m2 inner face
        self.face_ext_amb = geom.ext_amb_faces * CV_SIZE_M * FLOOR_HEIGHT_M   # m2 outer face
        self.vol_ext = geom.ext_cvs * (CV_SIZE_M * CV_SIZE_M) * FLOOR_HEIGHT_M
        self.face_iw = geom.edge_wall_cvs * CV_SIZE_M * FLOOR_HEIGHT_M
        self.vol_iw = geom.edge_wall_cvs * (CV_SIZE_M * CV_SIZE_M) * FLOOR_HEIGHT_M
        self.base_g_door = geom.edge_door_cvs * (AIR_K * CV_SIZE_M * FLOOR_HEIGHT_M / (2.0 * CV_SIZE_M))
        self.q_int_on = INTERNAL_GAIN_W_M2 * geom.area_m2
        self.q_int_off = INTERNAL_GAIN_W_M2 * STANDBY_FRAC * geom.area_m2
        self.has_ext = geom.ext_cvs > 0.0
        self.has_iw = geom.edge_wall_cvs > 0.0
        self.reset()

    def reset(self) -> None:
        self.phi = self.INIT_LOG.copy()
        self.fitted = False
        self.n_known_seen = 0
        self.last_fit_step = -999
        self.step_idx = 0

        self.t_m: np.ndarray | None = None
        self.t_ew: np.ndarray | None = None
        self.t_iw: np.ndarray | None = None

        # Per-zone tiny linear static correction on known-occ residuals:
        #   q_corr[i] = bias[i] + beta_ext[i] * (T_i - T_out) + beta_hvac[i] * q_hvac[i]
        self.z_bias = np.zeros(self.n, dtype=np.float64)
        self.z_beta_ext = np.zeros(self.n, dtype=np.float64)
        self.z_beta_hvac = np.zeros(self.n, dtype=np.float64)

        # Midday full-occupancy daily anchor (cancels slow day-to-day drift right before 13:00!)
        self.midday_anchor = np.zeros(self.n, dtype=np.float64)
        self.midday_anchor_n = 0

        # Empirical per-zone residual std (in occupant = 70 W units)
        self.sigma_level = np.full(self.n, 0.55, dtype=np.float64)
        self.sigma_jump = np.full(self.n, 0.40, dtype=np.float64)
        self.last_y: np.ndarray | None = None
        self.last_y_raw: np.ndarray | None = None

        # Ring buffer of recent transitions for periodic 7-scalar Gauss-Newton fit
        self.buf_t0: deque[np.ndarray] = deque(maxlen=self.max_buf)
        self.buf_t1: deque[np.ndarray] = deque(maxlen=self.max_buf)
        self.buf_tout: deque[float] = deque(maxlen=self.max_buf)
        self.buf_mode: deque[bool] = deque(maxlen=self.max_buf)
        self.buf_qhvac: deque[np.ndarray] = deque(maxlen=self.max_buf)
        self.buf_known: deque[bool] = deque(maxlen=self.max_buf)
        self.buf_occ_val: deque[float] = deque(maxlen=self.max_buf)
        self.t_init_state: np.ndarray | None = None

    def _unpack_rates(self, phi: np.ndarray):
        rho_m, k_ext, h_ext, c_ext_vol, k_iw, rho_iw, door_scale = np.exp(phi)
        # 1. Slab node (exact finite_difference_solver.py:808-813)
        c_m_r = rho_m * MASS_CP * self.vol_mass / DT_SEC
        tot_m = c_m_r + self.g_mass
        inv_m = np.where(tot_m > 0.0, 1.0 / np.maximum(tot_m, 1e-12), 0.0)
        g_m_eff = c_m_r * self.g_mass * inv_m
        m_ret = c_m_r * inv_m
        m_gain = self.g_mass * inv_m

        # 2. Exterior wall node (1D series air->wall_center and wall_center->ambient)
        r_in = CV_SIZE_M / (2.0 * AIR_K) + CV_SIZE_M / (2.0 * k_ext)
        g_ew_in = self.face_ext / r_in
        g_ew_out = (h_ext * self.face_ext_amb) / (1.0 + h_ext * 0.5 * CV_SIZE_M / k_ext)
        c_ew_r = c_ext_vol * self.vol_ext / DT_SEC
        inv_ew = np.where(self.has_ext, 1.0 / np.maximum(c_ew_r + g_ew_in + g_ew_out, 1e-12), 0.0)

        # 3. Shared solid interior wall node
        r_iw = CV_SIZE_M / (2.0 * AIR_K) + CV_SIZE_M / (2.0 * k_iw)
        g_iw = self.face_iw / r_iw
        c_iw_r = rho_iw * INT_WALL_CP * self.vol_iw / DT_SEC
        inv_iw = np.where(self.has_iw, 1.0 / np.maximum(c_iw_r + 2.0 * g_iw, 1e-12), 0.0)

        # 4. Open doorway direct conduction
        g_door = door_scale * self.base_g_door
        return g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew, g_iw, c_iw_r, inv_iw, g_door

    def _rollout_residuals(
        self,
        phi: np.ndarray,
        t0_a: np.ndarray,
        t1_a: np.ndarray,
        tout_a: np.ndarray,
        mode_a: np.ndarray,
        qh_a: np.ndarray,
        known_mask: np.ndarray,
        occ_val_a: np.ndarray,
        return_states: bool = False,
    ):
        """Roll out latent (T_m, T_ew, T_iw) over T buffered transitions and compute raw Q_occ_hat [T, N]."""
        T = t0_a.shape[0]
        (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
         g_iw, c_iw_r, inv_iw, g_door) = self._unpack_rates(phi)

        tm = t0_a[0].copy()
        tew = 0.65 * t0_a[0] + 0.35 * tout_a[0]
        eu, ev = self.geom.edge_u, self.geom.edge_v
        tiw = 0.5 * (t0_a[0, eu] + t0_a[0, ev]) if self.e > 0 else np.zeros(0, dtype=np.float64)

        q_res = np.empty((T, self.n), dtype=np.float64)
        for s in range(T):
            t0 = t0_a[s]
            t1 = t1_a[s]
            to = tout_a[s]
            q_air_acc = self.c_air_rate * (t1 - t0)
            q_slab = g_m_eff * (t1 - tm)
            tm = m_ret * tm + m_gain * t1

            tew = (c_ew_r * tew + g_ew_in * t1 + g_ew_out * to) * inv_ew
            q_ew = g_ew_in * (t1 - tew)

            q_int = self.q_int_on if mode_a[s] else self.q_int_off
            q_tot = q_air_acc + q_slab + q_ew - qh_a[s] - q_int

            if self.e > 0:
                tu, tv = t1[eu], t1[ev]
                tiw = (c_iw_r * tiw + g_iw * (tu + tv)) * inv_iw
                qu_iw = g_iw * (tu - tiw)
                qv_iw = g_iw * (tv - tiw)
                qd = g_door * (tu - tv)
                np.add.at(q_tot, eu, qu_iw + qd)
                np.add.at(q_tot, ev, qv_iw - qd)

            q_res[s] = q_tot

        if return_states:
            return q_res, tm, tew, tiw
        # Skip first 16 warmup steps inside buffer so initial tew/tm transient dies out
        warm = min(16, max(0, T // 8))
        idx = np.flatnonzero(known_mask[warm:]) + warm
        if idx.size == 0:
            return np.zeros(1, dtype=np.float64)
        err = q_res[idx] - OCC_HEAT_W * occ_val_a[idx, None]
        # Scale by 1 / area so small and large rooms both inform the 7 global material scalars cleanly
        w_scale = 1.0 / np.maximum(self.geom.area_m2, 25.0)
        return (err * w_scale[None, :]).ravel()

    def _fit_global_params(self, n_iter: int = 8) -> None:
        T = len(self.buf_t0)
        if T < 40 or not self.geom.valid:
            return
        t0_a = np.asarray(self.buf_t0, dtype=np.float64)
        t1_a = np.asarray(self.buf_t1, dtype=np.float64)
        tout_a = np.asarray(self.buf_tout, dtype=np.float64)
        mode_a = np.asarray(self.buf_mode, dtype=bool)
        qh_a = np.asarray(self.buf_qhvac, dtype=np.float64)
        known_a = np.asarray(self.buf_known, dtype=bool)
        occ_a = np.asarray(self.buf_occ_val, dtype=np.float64)

        warm = min(16, max(0, T // 8))
        k_idx = np.flatnonzero(known_a[warm:]) + warm
        if k_idx.size < 20:
            return

        phi = self.phi.copy()
        r0 = self._rollout_residuals(phi, t0_a, t1_a, tout_a, mode_a, qh_a, known_a, occ_a)
        cost = float(np.dot(r0, r0))
        lam = 1e-2
        p_dim = phi.size
        eps = 1e-3
        # Weak prior toward center of physical material ranges so unexcited directions stay well-posed
        prior_w = 1e-3 * max(cost, 1.0) / p_dim

        for _ in range(n_iter):
            J = np.empty((r0.size, p_dim), dtype=np.float64)
            for j in range(p_dim):
                p_try = phi.copy()
                p_try[j] = min(self.BOUNDS_HI[j], phi[j] + eps)
                dp = p_try[j] - phi[j]
                if dp < 1e-6:
                    p_try[j] = max(self.BOUNDS_LO[j], phi[j] - eps)
                    dp = p_try[j] - phi[j]
                rj = self._rollout_residuals(p_try, t0_a, t1_a, tout_a, mode_a, qh_a, known_a, occ_a)
                J[:, j] = (rj - r0) / dp
            H = J.T @ J + (lam + prior_w) * np.eye(p_dim)
            g = J.T @ r0 + prior_w * (phi - self.INIT_LOG)
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            step = np.clip(step, -0.5, 0.5)
            p_new = np.clip(phi + step, self.BOUNDS_LO, self.BOUNDS_HI)
            r_new = self._rollout_residuals(p_new, t0_a, t1_a, tout_a, mode_a, qh_a, known_a, occ_a)
            c_new = float(np.dot(r_new, r_new))
            if c_new < cost:
                rel = (cost - c_new) / max(cost, 1e-12)
                phi, r0, cost = p_new, r_new, c_new
                lam = max(lam * 0.35, 1e-5)
                if rel < 1e-4:
                    break
            else:
                lam = min(lam * 4.0, 1e4)

        self.phi = phi
        # Final rollout to refresh latent states (T_m, T_ew, T_iw) AND fit tiny per-zone ridge corrections
        q_res, tm, tew, tiw = self._rollout_residuals(
            phi, t0_a, t1_a, tout_a, mode_a, qh_a, known_a, occ_a, return_states=True
        )
        self.t_m, self.t_ew, self.t_iw = tm, tew, tiw

        # Per-zone ridge regression on known-occ steps: err_i ~ b_i + beta_ext_i * (T1 - Tout) + beta_h_i * qh
        err_k = q_res[k_idx] - OCC_HEAT_W * occ_a[k_idx, None]  # [K, N]
        dt_k = (t1_a[k_idx] - tout_a[k_idx, None]) / 20.0       # scaled ~O(1)
        qh_k = qh_a[k_idx] / 2000.0                             # scaled ~O(1)
        K = k_idx.size
        reg = np.diag([4.0, 25.0, 25.0])
        for i in range(self.n):
            X = np.column_stack((np.ones(K), dt_k[:, i], qh_k[:, i]))
            w_i = np.linalg.solve(X.T @ X + reg, X.T @ err_k[:, i])
            self.z_bias[i] = float(np.clip(w_i[0], -400.0, 400.0))
            self.z_beta_ext[i] = float(np.clip(w_i[1] / 20.0, -30.0, 30.0))
            self.z_beta_hvac[i] = float(np.clip(w_i[2] / 2000.0, -0.15, 0.15))

        # Calibrate honest per-zone empirical residual std on occupied/known steps (in 70 W units!)
        corr = (
            self.z_bias[None, :]
            + self.z_beta_ext[None, :] * (t1_a[k_idx] - tout_a[k_idx, None])
            + self.z_beta_hvac[None, :] * qh_a[k_idx]
        )
        e_occ = (err_k - corr) / OCC_HEAT_W
        # Prefer known occupied steps when enough exist (midday full-occ matches afternoon HVAC state!)
        occ_sub = occ_a[k_idx] > 0.0
        src = e_occ[occ_sub] if int(np.sum(occ_sub)) >= 12 else e_occ
        mad_l = np.median(np.abs(src - np.median(src, axis=0, keepdims=True)), axis=0) / 0.6745
        self.sigma_level = np.clip(1.25 * mad_l, 0.08, 2.50)

        # Empirical 1-step jump noise on consecutive known steps with identical occupancy
        consec = (k_idx[1:] == k_idx[:-1] + 1) & (occ_a[k_idx[1:]] == occ_a[k_idx[:-1]])
        if int(np.sum(consec)) >= 12:
            de = e_occ[1:][consec] - e_occ[:-1][consec]
            mad_j = np.median(np.abs(de - np.median(de, axis=0, keepdims=True)), axis=0) / 0.6745
            self.sigma_jump = np.clip(1.25 * mad_j, 0.06, 2.00)
        else:
            self.sigma_jump = np.clip(0.85 * self.sigma_level, 0.06, 2.00)

        self.fitted = True
        self.last_fit_step = self.step_idx

    def observe_transition(
        self,
        t0: np.ndarray,
        t1: np.ndarray,
        outside: float,
        mode: bool,
        conductance: np.ndarray,
        supply_temp: np.ndarray,
        reheat_w: np.ndarray,
        occ_total_during_step: int,
        w_slots: int,
        hour_local: float,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Advance observer across one observed step `t0 -> t1`.

        Returns:
          (y_level, dy_jump) where `y_level[i] = Q_occ_hat_i / 70.0` (anchored to midday plateau)
          and `dy_jump[i] = y_raw[i](t) - y_raw[i](t-1)` (or None on first step).
        """
        t0 = np.asarray(t0, dtype=np.float64)
        t1 = np.asarray(t1, dtype=np.float64)
        g = np.asarray(conductance, dtype=np.float64)
        sa = np.asarray(supply_temp, dtype=np.float64)
        qh = g * (sa - t1) + np.asarray(reheat_w, dtype=np.float64)
        to = float(outside)

        max_occ = max(1, int(w_slots)) * self.n
        known = (not mode) or (occ_total_during_step <= 0) or (occ_total_during_step >= max_occ)
        occ_val = float(w_slots) if (mode and occ_total_during_step >= max_occ) else 0.0
        if known:
            self.n_known_seen += 1

        self.buf_t0.append(t0.copy())
        self.buf_t1.append(t1.copy())
        self.buf_tout.append(to)
        self.buf_mode.append(bool(mode))
        self.buf_qhvac.append(qh.copy())
        self.buf_known.append(bool(known))
        self.buf_occ_val.append(occ_val)

        if self.t_m is None:
            self.t_m = t0.copy()
            self.t_ew = 0.65 * t0 + 0.35 * to
            self.t_iw = (
                0.5 * (t0[self.geom.edge_u] + t0[self.geom.edge_v])
                if self.e > 0
                else np.zeros(0, dtype=np.float64)
            )

        # Reset daily midday anchor right before morning starts
        if not mode and hour_local < 5.0 and self.midday_anchor_n > 0:
            self.midday_anchor.fill(0.0)
            self.midday_anchor_n = 0

        # Periodically refit the 7 global physical scalars (at step 100, then ~every 144 steps / 12h,
        # and right at 12:55 before afternoon departures if stale!)
        need_fit = (
            self.geom.valid
            and self.n_known_seen >= 48
            and (
                (not self.fitted)
                or (self.step_idx - self.last_fit_step >= 144)
                or (12.75 <= hour_local <= 13.0 and self.step_idx - self.last_fit_step >= 48)
            )
        )
        if need_fit:
            self._fit_global_params(n_iter=10 if not self.fitted else 6)
            # Compute latest step raw y from updated parameters using second-to-last saved states
            q_last = self._step_q_raw(t0, t1, to, mode, qh, advance_state=False)
        else:
            q_last = self._step_q_raw(t0, t1, to, mode, qh, advance_state=True)

        corr = self.z_bias + self.z_beta_ext * (t1 - to) + self.z_beta_hvac * qh
        y_raw = (q_last - corr) / OCC_HEAT_W

        # Update midday full-occupancy anchor (`occ == max_occ` in 09:30-13:05) to remove ~few-watt drift!
        if mode and occ_total_during_step >= max_occ and 9.5 <= hour_local <= 13.05:
            err_mid = np.clip(y_raw - float(w_slots), -3.0, 3.0)
            self.midday_anchor_n += 1
            alpha = max(0.08, 1.0 / self.midday_anchor_n)
            self.midday_anchor += alpha * (err_mid - self.midday_anchor)

        y_lvl = y_raw - (self.midday_anchor if self.midday_anchor_n >= 3 else 0.0)
        dy = (y_raw - self.last_y_raw) if self.last_y_raw is not None else None
        self.last_y_raw = y_raw
        self.last_y = y_lvl
        self.step_idx += 1
        return y_lvl, dy

    def _step_q_raw(
        self,
        t0: np.ndarray,
        t1: np.ndarray,
        to: float,
        mode: bool,
        qh: np.ndarray,
        advance_state: bool = True,
    ) -> np.ndarray:
        (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
         g_iw, c_iw_r, inv_iw, g_door) = self._unpack_rates(self.phi)
        tm = self.t_m
        tew = self.t_ew
        tiw = self.t_iw

        if not advance_state:
            # `self.t_m, t_ew, t_iw` are ALREADY at post-step `t1`; invert 1 step for exact q_last
            tm_prev = (tm - m_gain * t1) / np.maximum(m_ret, 1e-12)
            q_slab = g_m_eff * (t1 - tm_prev)
            q_ew = g_ew_in * (t1 - tew)
            q_tot = self.c_air_rate * (t1 - t0) + q_slab + q_ew - qh - (self.q_int_on if mode else self.q_int_off)
            if self.e > 0:
                eu, ev = self.geom.edge_u, self.geom.edge_v
                tu, tv = t1[eu], t1[ev]
                np.add.at(q_tot, eu, g_iw * (tu - tiw) + g_door * (tu - tv))
                np.add.at(q_tot, ev, g_iw * (tv - tiw) - g_door * (tu - tv))
            return q_tot

        q_slab = g_m_eff * (t1 - tm)
        self.t_m = m_ret * tm + m_gain * t1
        self.t_ew = (c_ew_r * tew + g_ew_in * t1 + g_ew_out * to) * inv_ew
        q_ew = g_ew_in * (t1 - self.t_ew)
        q_tot = self.c_air_rate * (t1 - t0) + q_slab + q_ew - qh - (self.q_int_on if mode else self.q_int_off)
        if self.e > 0:
            eu, ev = self.geom.edge_u, self.geom.edge_v
            tu, tv = t1[eu], t1[ev]
            self.t_iw = (c_iw_r * tiw + g_iw * (tu + tv)) * inv_iw
            np.add.at(q_tot, eu, g_iw * (tu - self.t_iw) + g_door * (tu - tv))
            np.add.at(q_tot, ev, g_iw * (tv - self.t_iw) - g_door * (tu - tv))
        return q_tot

    def param_dict(self) -> dict[str, float]:
        vals = np.exp(self.phi)
        names = ("rho_mass", "k_ext", "h_ext", "c_ext_vol", "k_iw", "rho_iw", "door_scale")
        return {k: float(v) for k, v in zip(names, vals)}


class DualLevelJumpStaircaseHMM:
    """Exact discrete monotonic occupancy HMM fusing continuous PDE level + step-jump likelihoods.

    Maintains `p_state[z, k] = P(occ_z(t) == k)` for `k in {0, ..., w_slots}`:
      - Morning (06:00-12:55): monotonic arrival `k -> k + m`
      - Afternoon (13:00-18:55): monotonic departure `k -> k - m`
      - Every `d_n != 0` step applies jump likelihood `dy_z ~ N(sign * m, sig_jump_z^2)`
      - Every step (`d_n == 0` AND `d_n != 0`!) applies tempered level likelihood
        `y_z ~ N(k, sig_level_z^2 / level_weight)` and enforces exact `sum_z E[occ_z] == occ_total`!
    """

    def __init__(self, n_zones: int, level_weight: float = 0.25, jump_weight: float = 1.0) -> None:
        self.n_zones = int(n_zones)
        self.level_weight = float(level_weight)
        self.jump_weight = float(jump_weight)
        self.w_slots = 2  # auto-expands if obs occ > 2 * n_zones
        self.reset()

    def reset(self) -> None:
        self.w_slots = 1
        self.p_state = np.zeros((self.n_zones, 2), dtype=np.float64)
        self.p_state[:, 0] = 1.0
        self.p_vac = np.ones(self.n_zones, dtype=np.float64)
        self.exp_n = np.zeros(self.n_zones, dtype=np.float64)
        self.prev_occ = 0
        self.prev_mode = False
        self.latched_vac = np.zeros(self.n_zones, dtype=bool)

    def _expand_slots(self, new_w: int) -> None:
        old_w = self.w_slots
        if new_w <= old_w:
            return
        p_new = np.zeros((self.n_zones, new_w + 1), dtype=np.float64)
        p_new[:, : old_w + 1] = self.p_state
        self.w_slots = new_w
        self.p_state = p_new

    @staticmethod
    def _enforce_sum(log_p: np.ndarray, target_sum: float) -> np.ndarray:
        """Exponential tilting `p[z, k] proportional to exp(log_p[z, k] + mu * k)` so sum E[k] == target."""
        w = log_p.shape[1] - 1
        ks = np.arange(w + 1, dtype=np.float64)[None, :]
        n = log_p.shape[0]
        if target_sum <= 1e-6:
            out = np.zeros_like(log_p)
            out[:, 0] = 1.0
            return out
        if target_sum >= n * w - 1e-6:
            out = np.zeros_like(log_p)
            out[:, w] = 1.0
            return out
        lo, hi = -25.0, 25.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            lp = log_p + mid * ks
            lp -= np.max(lp, axis=1, keepdims=True)
            pr = np.exp(lp)
            pr /= np.maximum(np.sum(pr, axis=1, keepdims=True), 1e-30)
            s = float(np.sum(pr * ks))
            if s < target_sum:
                lo = mid
            else:
                hi = mid
        mid = 0.5 * (lo + hi)
        lp = log_p + mid * ks
        lp -= np.max(lp, axis=1, keepdims=True)
        pr = np.exp(lp)
        pr /= np.maximum(np.sum(pr, axis=1, keepdims=True), 1e-30)
        return pr

    def update(
        self,
        occ_total_step: int,
        mode: bool,
        hour_local: float,
        y_level: np.ndarray,
        dy_jump: np.ndarray | None,
        sig_level: np.ndarray,
        sig_jump: np.ndarray,
        use_level: bool = True,
    ) -> None:
        occ = max(0, int(round(occ_total_step)))
        if occ > 0:
            w_imp = int(math.ceil((occ - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.w_slots:
                self._expand_slots(w_imp)

        w = self.w_slots
        max_occ = w * self.n_zones

        if not mode or occ <= 0:
            self.p_state.fill(0.0)
            self.p_state[:, 0] = 1.0
            self.p_vac.fill(1.0)
            self.exp_n.fill(0.0)
            self.latched_vac[:] = False
            self.prev_occ = 0
            self.prev_mode = bool(mode)
            return

        if mode and not self.prev_mode:
            self.p_state.fill(0.0)
            self.p_state[:, 0] = 1.0
            self.latched_vac[:] = False
            self.prev_occ = 0

        if occ >= max_occ:
            self.p_state.fill(0.0)
            self.p_state[:, w] = 1.0
            self.p_vac.fill(0.0)
            self.exp_n.fill(float(w))
            self.latched_vac[:] = False
            self.prev_occ = max_occ
            self.prev_mode = True
            return

        if hour_local < 13.0:
            self.latched_vac[:] = False

        d_n = occ - self.prev_occ
        ks = np.arange(w + 1, dtype=np.float64)

        # 1. Monotonic Markov transition + jump likelihood whenever d_n != 0
        if d_n != 0:
            max_m = min(w, abs(d_n), 2)
            m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
            if dy_jump is not None and self.jump_weight > 0.0:
                # Center dy_jump to exact mean d_n / N to cancel common-mode ambient step spikes!
                dy_c = dy_jump - float(np.mean(dy_jump)) + float(d_n) / float(self.n_zones)
                sj = np.maximum(sig_jump, 0.12)
                sign = 1.0 if d_n > 0 else -1.0
                ll_j = -0.5 * self.jump_weight * ((dy_c[:, None] - sign * m_vals) / sj[:, None]) ** 2
                ll_j -= ll_j[:, [0]]
                lik_j = np.exp(np.clip(ll_j, -20.0, 20.0))
            else:
                lik_j = np.ones((self.n_zones, max_m + 1), dtype=np.float64)

            # Binomial transition tilted to hit exact target sum `occ`
            def _trans(logit_q: float) -> tuple[np.ndarray, float]:
                q = 1.0 / (1.0 + math.exp(-max(-22.0, min(22.0, logit_q))))
                pn = np.zeros_like(self.p_state)
                for k in range(w + 1):
                    avail = (w - k) if d_n > 0 else k
                    if avail == 0:
                        pn[:, k] += self.p_state[:, k]
                        continue
                    mm = min(avail, max_m)
                    un = np.empty((self.n_zones, mm + 1), dtype=np.float64)
                    for m in range(mm + 1):
                        un[:, m] = math.comb(avail, m) * (q ** m) * ((1.0 - q) ** (avail - m)) * lik_j[:, m]
                    un /= np.maximum(un.sum(axis=1, keepdims=True), 1e-30)
                    for m in range(mm + 1):
                        dest = (k + m) if d_n > 0 else (k - m)
                        pn[:, dest] += self.p_state[:, k] * un[:, m]
                return pn, float((pn @ ks).sum())

            lo_q, hi_q = -16.0, 16.0
            for _ in range(18):
                mq = 0.5 * (lo_q + hi_q)
                _, s_m = _trans(mq)
                if (s_m < occ) if d_n > 0 else (s_m > occ):
                    lo_q = mq
                else:
                    hi_q = mq
            self.p_state = _trans(0.5 * (lo_q + hi_q))[0]

        # 2. Continuous LEVEL likelihood at EVERY step (d_n == 0 AND d_n != 0!)
        if use_level and self.level_weight > 0.0:
            # Remove global common-mode residual so mean(y_c) == occ / N (eliminates any building-wide wind/weather bias!)
            y_c = y_level - float(np.mean(y_level)) + float(occ) / float(self.n_zones)
            # Robust Huber-like clip on per-step innovation to prevent a single HVAC spike from flipping a room
            sl = np.maximum(sig_level, 0.16)
            diff = np.clip((y_c[:, None] - ks[None, :]) / sl[:, None], -4.0, 4.0)
            ll_l = -0.5 * self.level_weight * (diff * diff)
            log_p = np.log(np.maximum(self.p_state, 1e-30)) + ll_l
            self.p_state = self._enforce_sum(log_p, float(occ))

        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks
        self.prev_occ = occ
        self.prev_mode = True
