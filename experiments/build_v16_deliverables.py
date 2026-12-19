"""Build standalone `policies/energy_balanced_v16.py` and synchronized v16 notebooks.

Preserves `policies/energy_balanced_v15.py` prefix verbatim, appends the exact standalone
inlined `R3_nm` (`M0_nm + M3f + B0 + F4 + G1 + R3`) class hierarchy with `stdlib + numpy`
only, backs up `smart-buildings-hot-loop-full-nov14.ipynb`, and writes byte-identical
`thermobalance_v16.ipynb` and `smart-buildings-hot-loop-full-nov14.ipynb`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
V15_PATH = ROOT / "policies/energy_balanced_v15.py"
V16_PATH = ROOT / "policies/energy_balanced_v16.py"
NB_V15_PATH = ROOT / "thermobalance_v15.ipynb"
NB_V16_PATH = ROOT / "thermobalance_v16.ipynb"
NB_SUB_PATH = ROOT / "smart-buildings-hot-loop-full-nov14.ipynb"
BACKUP_DIR = ROOT / "notebook_backups"
EXPECTED_PRE_V16_SHA = "073ab367a946c5b38be40edcaa882083a89842f1e2b6a95afe987f76c0077c90"

V16_APPENDIX = r'''

# ==========================================================================
# ThermoBalance v16: Unseen-Station Causal Holiday Detector (M0) +
# Large-Dense O(Z) Newton-Cavity LiveBP & Unlatched Guard (M3f) +
# Sub-285K Zero-Chiller Economizer, Defight/Depl & Afternoon Bellman Cooling (B0) +
# Cool-Night Desert TOU & Chiller-Confirmed Flush (F4) +
# Fan-Optimal Pre-Dawn & Marginal-Fan Occupied Free-OA Economizer (G1) +
# Tank-Ramp-Aware 4-Node Coupled-PDE Non-Starved Winter Prestart Cap (R3)
# ==========================================================================
_V16_ORIG_ROW_PB_CAVITY = _fast_row_pb_cavity


def _v16_newton_row_pb_cavity(log_phi: np.ndarray, D: int, _phi_l=None) -> np.ndarray:
    """Ultra-fast pure-NumPy O(Z) exact Poisson-binomial cavity for D=2,3 and pruned/vectorized D>=4."""
    Z, K = log_phi.shape
    if Z <= 28 or K > 4 or D <= 1 or D > Z * (K - 1):
        return _V16_ORIG_ROW_PB_CAVITY(log_phi, D, _phi_l)

    rmax = log_phi.max(axis=1, keepdims=True)
    phi = np.exp(np.clip(log_phi - rmax, -50.0, 0.0))

    if D in (2, 3) and K <= 3:
        w0 = phi[:, 0]
        if float(np.min(w0)) > 1e-6:
            u = phi[:, 1] / w0
            v = (phi[:, 2] / w0) if K >= 3 else np.zeros(Z, dtype=np.float64)
            if float(np.max(u)) < 1e5 and float(np.max(v)) < 1e5:
                e1 = float(np.sum(u))
                p2 = float(np.sum(u * u))
                s2 = float(np.sum(v))
                e1_ex = np.maximum(e1 - u, 0.0)
                p2_ex = np.maximum(p2 - u * u, 0.0)
                s2_ex = np.maximum(s2 - v, 0.0)
                e2_ex = np.maximum(0.5 * (e1_ex * e1_ex - p2_ex) + s2_ex, 0.0)
                out = np.full((Z, K), -32.0, dtype=np.float64)
                if D == 2:
                    out[:, 0] = np.where(e2_ex > 1e-300, np.log(np.maximum(e2_ex, 1e-300)), -32.0)
                    out[:, 1] = np.where(e1_ex > 1e-300, np.log(np.maximum(e1_ex, 1e-300)), -32.0)
                    if K >= 3:
                        out[:, 2] = 0.0
                else:
                    p3 = float(np.sum(u * u * u))
                    uv = float(np.sum(u * v))
                    p3_ex = np.maximum(p3 - u * u * u, 0.0)
                    uv_ex = np.maximum(uv - u * v, 0.0)
                    e3_ex = np.maximum(
                        (e1_ex * e1_ex * e1_ex - 3.0 * e1_ex * p2_ex + 2.0 * p3_ex) / 6.0
                        + (e1_ex * s2_ex - uv_ex),
                        0.0,
                    )
                    out[:, 0] = np.where(e3_ex > 1e-300, np.log(np.maximum(e3_ex, 1e-300)), -32.0)
                    out[:, 1] = np.where(e2_ex > 1e-300, np.log(np.maximum(e2_ex, 1e-300)), -32.0)
                    if K >= 3:
                        out[:, 2] = np.where(e1_ex > 1e-300, np.log(np.maximum(e1_ex, 1e-300)), -32.0)
                out -= out.max(axis=1, keepdims=True)
                np.maximum(out, -32.0, out=out)
                return out

    if Z > 42 and D >= 4:
        lr = np.max(log_phi[:, 1:] - log_phi[:, 0:1], axis=1)
        k_keep = min(Z, max(42, D + 6))
        if k_keep < Z:
            keep = np.argpartition(lr, -k_keep)[-k_keep:]
            sub = _v16_newton_row_pb_cavity(log_phi[keep], D, None)
            out = np.full((Z, K), -32.0, dtype=np.float64)
            out[:, 0] = 0.0
            out[keep] = sub
            return out

    m_lim = min(K, D + 1)
    dp1 = D + 1
    pref = np.zeros((Z + 1, dp1), dtype=np.float64)
    pref[0, 0] = 1.0
    cur = pref[0]
    for z in range(Z):
        nxt = cur * phi[z, 0]
        if m_lim >= 2 and phi[z, 1] > 0.0:
            nxt[1:] += cur[:-1] * phi[z, 1]
        if m_lim >= 3 and phi[z, 2] > 0.0:
            nxt[2:] += cur[:-2] * phi[z, 2]
        if m_lim >= 4 and phi[z, 3] > 0.0:
            nxt[3:] += cur[:-3] * phi[z, 3]
        mx = float(nxt.max())
        if mx > 0.0:
            nxt *= 1.0 / mx
        pref[z + 1] = nxt
        cur = nxt
    if pref[Z, D] <= 1e-300:
        return _V16_ORIG_ROW_PB_CAVITY(log_phi, D, _phi_l)

    suff = np.zeros((Z + 1, dp1), dtype=np.float64)
    suff[Z, 0] = 1.0
    cur = suff[Z]
    for z in range(Z - 1, -1, -1):
        nxt = cur * phi[z, 0]
        if m_lim >= 2 and phi[z, 1] > 0.0:
            nxt[1:] += cur[:-1] * phi[z, 1]
        if m_lim >= 3 and phi[z, 2] > 0.0:
            nxt[2:] += cur[:-2] * phi[z, 2]
        if m_lim >= 4 and phi[z, 3] > 0.0:
            nxt[3:] += cur[:-3] * phi[z, 3]
        mx = float(nxt.max())
        if mx > 0.0:
            nxt *= 1.0 / mx
        suff[z] = nxt
        cur = nxt

    out = np.full((Z, K), -32.0, dtype=np.float64)
    pz = pref[:-1]
    sz = suff[1:]
    for m in range(m_lim):
        r = D - m
        acc = np.einsum("ij,ij->i", pz[:, : r + 1], sz[:, r::-1])
        out[:, m] = np.where(acc > 1e-300, np.log(np.maximum(acc, 1e-300)), -32.0)
    out -= out.max(axis=1, keepdims=True)
    np.maximum(out, -32.0, out=out)
    return out


def _v16_append_sub285_economizer(policy, group, temperature, high, outside, sp, rec):
    inside = float(np.average(temperature[group], weights=policy.zone_area[group]))
    out = float(outside)
    if (
        math.isfinite(inside)
        and math.isfinite(out)
        and out < min(inside - 1.5, 285.5)
        and float(np.max(high[group])) < float(policy.parameters["standby_maximum"]) - 1.0
        and np.all(temperature[group] > float(policy.comfort_band[0]) + 0.70)
    ):
        ratios = policy._recirc_grid
        mixed = ratios * inside + (1.0 - ratios) * out
        sub285 = (ratios >= 0.0) & (ratios < policy.MAX_RECIRCULATION) & (mixed >= 278.0) & (mixed < 285.0)
        if np.any(sub285):
            r_add = ratios[sub285]
            present_305 = rec[sp >= 305.0 - 1e-12]
            if present_305.size:
                r_add = r_add[~np.any(np.abs(r_add[:, None] - present_305[None, :]) < 1e-12, axis=1)]
            if r_add.size:
                return np.concatenate((sp, np.full(r_add.size, 305.0))), np.concatenate((rec, r_add)), True
    return sp, rec, False


def _v16_apply_afternoon_cool_credit(policy, res, group, temperature, free, low, outside) -> bool:
    hr = float(policy._cur_hour)
    rem_h = float(policy.end_hour) - hr
    out_f = float(outside)
    if not (
        policy.plan_mode
        and (not policy._standby_all_off)
        and (12.0 <= hr < float(policy.end_hour) - 1.05)
        and math.isfinite(out_f)
        and out_f >= float(policy.comfort_band[1]) - 1.5
    ):
        return False
    if float(np.max(res["reheat"])) > 1.0 or not bool(np.any(res["mixed"] - res["supply"] > 0.25)):
        return False
    s_min = float(policy.parameters["standby_minimum"])
    act_cool = (~policy._v9_latched_mask[group]) & (free[group] > 0.005) & (low[group] > s_min + 1.0)
    if not np.any(act_cool):
        return False
    eta_aft = 0.86 * min(1.0, max(0.0, (rem_h - 0.85) / 2.0))
    if eta_aft <= 0.02:
        return False
    t_fl = 295.20
    t_free = temperature[group] + free[group]
    pred = res["predicted"]
    csk = np.where(act_cool[None, :], np.maximum(np.maximum(t_free[None, :], t_fl) - np.maximum(pred, t_fl), 0.0), 0.0)
    gain = np.maximum(policy.theta[group, 5], 1e-6)
    v_aft = (eta_aft / 3.5) * (1000.0 / gain)
    cred = np.minimum(csk @ v_aft, 0.75 * res["power"])
    res["objective"] = res["objective"] - cred
    return True


def _v16_kink_max_heat_w(
    policy, t_z: np.ndarray, out_z: np.ndarray, max_flow: np.ndarray, water_k: float
) -> np.ndarray:
    """Exact `vav.py` discharge-capped (308.15 K) & water-coil-kinked max net heating power (W)."""
    ac = float(policy.AIR_CAPACITY)
    max_dk = float(policy.MAX_DISCHARGE_K)
    wvc_s20 = float(policy.WATER_VALVE_CAPACITY) * math.sqrt(20.0)
    rec = float(policy.MAX_RECIRCULATION)
    t_grp = policy._group_temperature(t_z)
    sa = rec * t_grp + (1.0 - rec) * out_z
    q_water_max = wvc_s20 * np.maximum(water_k - sa, 0.0)
    f_kink = q_water_max / (ac * np.maximum(max_dk - sa, 0.5))
    f_opt = np.minimum(max_flow, f_kink)
    for grp in policy.groups:
        if grp.size:
            fs = float(np.sum(f_opt[grp]))
            if fs > float(policy.MAX_AHU_FLOW_M3S):
                f_opt[grp] *= float(policy.MAX_AHU_FLOW_M3S) / fs
    c_air = f_opt * ac
    q_coil = np.minimum(q_water_max, c_air * np.maximum(max_dk - sa, 0.0))
    return c_air * (sa - t_z) + q_coil


def _v16_pde_shoot_heat_steps_tank_aware(
    policy,
    t_now: np.ndarray,
    out_z: np.ndarray,
    max_flow: np.ndarray,
    water_start_k: float,
    max_steps: int = 96,
):
    """Roll calibrated 4-node PDE forward with realistic 2.5 K/step boiler tank ramp."""
    pde = policy.v9_pde
    target_lo = float(policy.comfort_band[0]) + 0.08
    n_z = policy.n_zones
    k_zone = np.full(n_z, max_steps + 1, dtype=np.int32)
    already = t_now >= target_lo
    k_zone[already] = 0
    if np.all(already) or (pde.t_m is None) or (not pde.geom.valid):
        k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
        return k_zone, k_ahu

    (g_m_eff, m_ret, m_gain, g_ew_in, g_ew_out, c_ew_r, inv_ew,
     g_iw, c_iw_r, inv_iw, g_door) = pde._rates
    eu, ev = pde.geom.edge_u, pde.geom.edge_v
    has_e = pde.e > 0
    c_air = pde.c_air_rate
    diag_n = np.zeros(n_z, dtype=np.float64)
    if has_e:
        g_e = g_iw + g_door
        np.add.at(diag_n, eu, g_e)
        np.add.at(diag_n, ev, g_e)
    denom = np.maximum(c_air + g_m_eff + g_ew_in + diag_n - g_ew_in * g_ew_in * inv_ew, 1e-6)

    ta = t_now.copy()
    tm = pde.t_m.copy()
    tew = pde.t_ew.copy()
    tiw = pde.t_iw.copy()
    tout = float(np.mean(out_z))
    q_int = pde.q_int_off
    tw = float(np.clip(water_start_k, 310.0, 350.0))
    tw_target = float(getattr(policy, "PREHEAT_TANK_TARGET_K", 345.0))

    for step in range(1, max_steps + 1):
        need = ta < target_lo + 0.05
        if not np.any(need):
            break
        tw = min(tw_target, tw + 2.5)
        q_max = _v16_kink_max_heat_w(policy, ta, out_z, max_flow, tw)
        qh = np.where(need, q_max, 0.0)
        tew_rhs = (c_ew_r * tew + g_ew_out * tout) * inv_ew
        rhs = c_air * ta + g_m_eff * tm + g_ew_in * tew_rhs + qh + q_int
        if has_e:
            rhs += pde._fast_edge_sum(
                eu, ev,
                g_iw * tiw + g_door * ta[ev],
                g_iw * tiw + g_door * ta[eu],
            )
        t_next = np.clip(rhs / denom, ta - 4.0, ta + 4.0)
        tm = m_ret * tm + m_gain * t_next
        tew = (c_ew_r * tew + g_ew_in * t_next + g_ew_out * tout) * inv_ew
        if has_e:
            tiw = (c_iw_r * tiw + g_iw * (t_next[eu] + t_next[ev])) * inv_iw
        ta = t_next
        hit = (k_zone > max_steps) & (ta >= target_lo)
        if np.any(hit):
            k_zone[hit] = step
        if np.all(k_zone <= max_steps):
            break

    k_ahu = np.array([int(np.max(k_zone[g])) if g.size else 0 for g in policy.groups], dtype=np.int32)
    return k_zone, k_ahu


class _V16M0UnivHolidayBase(ThermoBalanceV15Policy):
    """Universal causal morning zero-arrival holiday detector (unseen-station compliant)."""

    DISABLE_SHIPPED_WEATHER_MEM: bool = True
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

        if self._holiday_until > self.step_count and occ > 0.0 and abs(hr - 19.0) >= 1e-4:
            self._holiday_until = -1
            self._standby_all_off = False
            self._m0_unlatches += 1
            return low, high, mode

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
            self._v15_off_steps = prev_off_steps + 1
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


class _V16M3CleanSurgicalBase(_V16M0UnivHolidayBase):
    """Strictly-LD Fast LiveBP + Unlatched Neural Guard + Econ-Safe Zero-Load Off."""

    M3_UNLOCK_LD_ONLY: bool = True
    M3_UNLATCHED_GUARD: bool = True
    M3_ECON_SAFE_ZEROLOAD: bool = True

    def reset(self):
        super().reset()
        self._m3_zero_offs: int = 0
        self._m3_unlatched_guards: int = 0

        if self.M3_UNLOCK_LD_ONLY and self._v9_large_dense:
            globals()["_fast_row_pb_cavity"] = _v16_newton_row_pb_cavity
            door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
            nbr_mult = 1.0 + 0.28 * max(0.0, door_dens - 1.20)
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            bp_gap = 6 if self.n_zones >= 80 else 3
            bp_iter = 4 if self.n_zones >= 80 else 5
            crisp_m = 9.5 if self.n_zones >= 80 else self.V21_BP_CRISP
            self.v9_hmm = V12Clean06hLiveBPBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG * 1.18,
                hvac_d2_sig=self.V9_HVAC_D2_SIG * 1.18,
                nbr_rel_sig=self.V9_NBR_REL_SIG * min(1.85, nbr_mult),
                nbr_d2_sig=self.V9_NBR_D2_SIG * min(1.85, nbr_mult),
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.12,
                sig_floor=self.V9_HMM_SIG_FLOOR * min(1.45, size_mult),
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=self.V9_D2_OUT_COEF,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.15,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.18,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.011,
                hvac_d2_knee_w=500.0,
                varm_sig_scale=1.12, em_replay_passes=int(self.V19_EM_PASSES), use_em_deconv=True,
                use_fullday_bp=True,
                bp_n_iter=bp_iter,
                bp_damp=self.V21_BP_DAMP,
                bp_ll_temp=0.88,
                bp_crisp_margin=crisp_m,
                bp_domino_every=5 if self.n_zones >= 80 else self.V21_BP_DOMINO_EVERY,
                bp_blend_fwd=0.10,
                bp_min_dep_gap=bp_gap,
                zone_area=self.v9_geom.area_m2,
                groups=self.groups,
                use_06h_cm=True,
                cm_max_t=self.V12_CM_MAX_T,
                cm_min_tout_k=self.V12_CM_MIN_TOUT_K,
                cm_mad_ratio=self.V12_CM_MAD_RATIO,
                cm_use_ext=self.V12_CM_USE_EXT,
                ahu_near_trigger=True,
            )
            self._v9_bonf_scale = min(1.0, math.sqrt(55.0 / float(self.n_zones)))
            self.V9_LARGE_DENSE_SB_CAP_K = 14.0

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if not self.M3_UNLATCHED_GUARD:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if not self.plan_mode or not np.any(self._v9_latched_mask[group]):
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if np.all(self._v9_latched_mask[group]):
            return choice
        lat = self._v9_latched_mask[group]
        lat_idx = group[lat]
        saved_gate = self.storage_gate[lat_idx].copy()
        saved_perr = self.prefit_err[lat_idx].copy()
        self.storage_gate[lat_idx] = False
        self.prefit_err[lat_idx] = 10.0
        try:
            res = ThermalStorageNeuralMpcPolicy._refine_arx_choice(
                self, group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
            if res is not choice:
                self._m3_unlatched_guards += 1
            return res
        finally:
            self.storage_gate[lat_idx] = saved_gate
            self.prefit_err[lat_idx] = saved_perr

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if not self.M3_ECON_SAFE_ZEROLOAD:
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if not (self.plan_mode and choice["run"] and (not self._standby_all_off)):
            return choice

        q_sum = float(np.sum(choice["reheat"]))
        if q_sum > 1.0:
            return choice
        out = float(outside) if np.isfinite(outside) else float("nan")
        t_grp = temperature[group]
        t_ret = float(np.mean(t_grp))
        mix_t = float(choice.get("mixed", float(choice["recirc"]) * t_ret + (1.0 - float(choice["recirc"])) * (out if math.isfinite(out) else t_ret)))
        sa_mean = float(np.mean(choice["supply"]))
        if (mix_t - sa_mean) > 0.05:
            return choice

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        tp_off = t_grp + d_off
        if math.isfinite(out) and out < t_ret - 0.35:
            if float(np.max(tp_off)) > hi0 - 0.85 or self._peak_outside_est(out) >= hi0 + 0.40:
                return choice

        act_z = ~self._v9_latched_mask[group]
        if np.any(act_z):
            tp_act = tp_off[act_z]
            if float(np.min(tp_act)) < lo0 - 0.03 or float(np.max(tp_act)) > hi0 + 0.03:
                return choice

        g_sum = float(np.sum(choice["conductance"]))
        p_fan = (g_sum * self._v11_inv_ac) * float(choice["pressure"]) * (2.0 - float(choice["recirc"])) / 0.9
        if p_fan < 15.0:
            return choice

        off_choice = dict(
            run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
            damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
            conductance=np.zeros(group.size, dtype=float),
            supply=np.full(group.size, out if math.isfinite(out) else t_ret, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )
        self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_choice)
        self._m3_zero_offs += 1
        return off_choice

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            m3_zoff=int(self._m3_zero_offs),
            m3_uguard=int(self._m3_unlatched_guards),
        )
        return d


class _V16M3FixBase(_V16M3CleanSurgicalBase):
    """Zero-false-unlatch M0 holiday threshold + global O(Z) Newton-BP cavity."""

    M0_P_UNCOND: float = 0.0018
    M0_P_NEAR_BAND: float = 0.012
    M0_NEAR_BAND_TOL_K: float = -0.18

    def reset(self):
        super().reset()
        globals()["_fast_row_pb_cavity"] = _v16_newton_row_pb_cavity

    def _band(self, obs, t):
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        lo0 = float(self.comfort_band[0])
        old_nb = self.M0_P_NEAR_BAND
        if (not math.isfinite(out_now)) or out_now < lo0 - 6.0:
            self.M0_P_NEAR_BAND = self.M0_P_UNCOND
        try:
            return super()._band(obs, t)
        finally:
            self.M0_P_NEAR_BAND = old_nb


class _V16B0BankedBase(_V16M3FixBase):
    """Sub-285K Econ + Defight/Depl + Afternoon Bellman Cooling Credit + Daily/Terminal Boiler Drain."""

    V15_BOILER_EOD_HOLD_K: float = 310.0
    B0_USE_DEPL_PEN: bool = True
    B0_USE_AFT_COOL_CREDIT: bool = True

    def reset(self):
        super().reset()
        self._b0_sub285: int = 0
        self._b0_defight: int = 0
        self._b0_depl: int = 0
        self._b0_aft_cred: int = 0
        self._b0_last_had_tou: bool = False

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        self._b0_last_had_tou = sv is not None
        return sv

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        sp, rec, added = _v16_append_sub285_economizer(self, group, temperature, high, outside, sp, rec)
        if added:
            self._b0_sub285 += 1
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        self._b0_last_had_tou = False
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        out_f = float(outside)
        t = temperature[group]
        hi = high[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        sa = res["supply"]
        rec = res["recirc"]
        p = res["pressure"]
        g = res["conductance"]
        q = res["reheat"]
        q_sum = q.sum(axis=1)
        g_sum = g.sum(axis=1)
        gr = self._gas_to_elec_ratio(self._cur_hour)

        extra_pen = None
        if math.isfinite(out_f) and out_f < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * out_f
            if mixed_070 <= float(np.min(hi)) - 2.2:
                ch_w = g_sum * np.maximum(res["mixed"] - sa, 0.0) / 3.5
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (ch_w > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and (not np.all(fighting)):
                    extra_pen = np.where(fighting, 0.85 * gr * g_sum * np.maximum(mixed_070 - sa, 0.0), 0.0)
                    self._b0_defight += 1

        if (
            self.B0_USE_DEPL_PEN
            and self.plan_mode
            and (not self._standby_all_off)
            and math.isfinite(out_f)
            and out_f < inside - 3.5
            and np.any(p > 210.0)
            and np.any(q_sum > 20.0)
        ):
            hr = float(self._cur_hour)
            eta_depl = 0.68 * min(1.0, max(0.0, (float(self.end_hour) - hr - 0.35) / 1.5))
            if eta_depl > 0.02:
                act_z = ~self._v9_latched_mask[group]
                heat_reg = act_z & ((t + free[group]) < (hi - 0.80))
                if np.any(heat_reg):
                    cap = np.maximum(max_flow[group], 0.01)
                    g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                    g_exc = np.maximum(g - g_min200[None, :], 0.0)
                    t_use = np.minimum(t, hi - 0.80)[None, :]
                    q_strip = np.where((q <= 1.0) & heat_reg[None, :], g_exc * np.maximum(t_use - sa[:, None], 0.0), 0.0)
                    if np.any(q_strip > 5.0):
                        dp_pen = eta_depl * gr * q_strip.sum(axis=1)
                        extra_pen = dp_pen if extra_pen is None else (extra_pen + dp_pen)
                        self._b0_depl += 1

        if extra_pen is not None:
            res["objective"] = res["objective"] + extra_pen

        if self.B0_USE_AFT_COOL_CREDIT:
            if _v16_apply_afternoon_cool_credit(self, res, group, temperature, free, low, outside):
                self._b0_aft_cred += 1

        return res

    def _water_target(self):
        if self.step_count >= self.EPISODE_STEPS - 1:
            return 310.0
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        left = self.EPISODE_STEPS - self.step_count
        if self.plan_mode and (not self._standby_all_off) and (left <= 192 or (math.isfinite(out_now) and out_now > 256.0)):
            old_w = self.DRAIN_WINDOW_HOURS
            old_r = self.DRAIN_ENERGY_RATIO
            old_dp = self.DRAIN_MAX_DP_BAR
            self.DRAIN_WINDOW_HOURS = 4.5 if left <= 192 else 3.4
            self.DRAIN_ENERGY_RATIO = 0.45 if left <= 192 else 0.72
            self.DRAIN_MAX_DP_BAR = 16.0
            try:
                return super()._water_target()
            finally:
                self.DRAIN_WINDOW_HOURS = old_w
                self.DRAIN_ENERGY_RATIO = old_r
                self.DRAIN_MAX_DP_BAR = old_dp
        return super()._water_target()

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            b0_s285=int(self._b0_sub285),
            b0_df=int(self._b0_defight),
            b0_dp=int(self._b0_depl),
            b0_ac=int(self._b0_aft_cred),
        )
        return d


class _V16F4Mixin:
    """Cool-night desert TOU unlock + chiller-confirmed free OA night/morning flush."""

    F4_DESERT_OUT_MIN_K: float = 288.0
    F4_DESERT_MIN24_K: float = 286.0
    F4_DESERT_PEAK_K: float = 308.5
    F4_NF_PEAK_DROP_K: float = 2.2

    def reset(self):
        super().reset()
        self._f4_chiller_q: deque[int] = deque(maxlen=288)
        self._f4_reheat_q: deque[int] = deque(maxlen=288)
        self._f4_des_unlocks: int = 0
        self._f4_nf_unlocks: int = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        has_rh = 1 if self.eb_active_reheat_w > 100.0 else 0
        has_ch = 0
        if (not has_rh) and self.history:
            last = self.history[-1]
            g_a = np.asarray(last["conductance"], dtype=float)
            sa_a = np.asarray(last["supply"], dtype=float)
            out_a = np.asarray(last["outside"], dtype=float)
            if self.current_air is not None:
                mix_est = self.MAX_RECIRCULATION * np.asarray(self.current_air, dtype=float) + (1.0 - self.MAX_RECIRCULATION) * out_a
                ch_w = float(np.sum(g_a * np.maximum(mix_est - sa_a, 0.0))) / 3.5
                if ch_w > 500.0:
                    has_ch = 1
        self._f4_reheat_q.append(has_rh)
        self._f4_chiller_q.append(has_ch)
        return act

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not self._v15_step_min72_ok:
            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else float("nan")
            if (
                math.isfinite(out_now)
                and out_now >= self.F4_DESERT_OUT_MIN_K
                and (self.step_count - self.last_heating_step >= 288)
                and self._peak_outside_est(out_now) >= self.F4_DESERT_PEAK_K
            ):
                wh24 = np.asarray(self.weather_history, dtype=float)[-288:]
                fin = wh24[np.isfinite(wh24)]
                if fin.size >= 24 and float(np.min(fin)) >= self.F4_DESERT_MIN24_K:
                    self._v15_step_min72_ok = True
                    self._f4_des_unlocks += 1
        return low, high, mode

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        if sum(self._f4_chiller_q) >= 18 and sum(self._f4_reheat_q) == 0:
            old_n = self.V9_NF_MIN_PEAK_K
            old_m = self.V9_NF_MORN_MIN_PEAK_K
            self.V9_NF_MIN_PEAK_K = old_n - self.F4_NF_PEAK_DROP_K
            self.V9_NF_MORN_MIN_PEAK_K = old_m - self.F4_NF_PEAK_DROP_K
            try:
                res = super()._v9_try_night_flush(group, temperature, free, max_flow, outside)
                if res is not None:
                    self._f4_nf_unlocks += 1
                return res
            finally:
                self.V9_NF_MIN_PEAK_K = old_n
                self.V9_NF_MORN_MIN_PEAK_K = old_m
        return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            f4_des=int(self._f4_des_unlocks),
            f4_nf=int(self._f4_nf_unlocks),
        )
        return d


class _V16G1Mixin:
    """Fan-Optimal Pre-Dawn (02:45-05:30) + Marginal-Fan-Priced Occupied Free-OA Economizer."""

    def reset(self):
        super().reset()
        self._g1_nfe: int = 0
        self._g1_nfn: int = 0
        self._g1_nfo: int = 0

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside) -> dict | None:
        if (not self.V9_ENABLE_NIGHT_FLUSH) or (self.step_count < self._holiday_until):
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        ai = int(self.zone_ahu[group[0]])
        if (int(self.step_count) - int(self._v11_ahu_rh_step[ai])) < self.V11_NF_COOLDOWN_STEPS:
            return None
        if self.plan_mode and (self._standby_all_off or bool(self._v9_ahu_off[ai])):
            return None

        t = temperature[group]
        t_mean = float(np.mean(t))
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)
        d_off = (
            self.off_prediction[group, 0]
            if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None)
            else free[group]
        )
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)

        rh_recent = sum(self._f4_reheat_q)
        ch_recent = sum(self._f4_chiller_q)
        cool_conf = (rh_recent == 0) and (ch_recent >= 8)
        day0_warm = (
            self.step_count < 144
            and rh_recent == 0
            and self.eb_active_reheat_w <= 10.0
            and (self.step_count - self.last_heating_step) > 72
        )

        is_evening = False
        tgt = lo0 + self.V9_NF_MARGIN_K
        pred_floor = lo0 + self.V9_NF_PRED_MIN_K
        if (not self.plan_mode) and hr >= self.end_hour:
            rem_wk = float(self.step_meta.get("rem_to_start_h", 99.0))
            if (
                6.0 <= rem_wk <= 12.0
                and t_peak >= 306.0
                and t_mean >= hi0 - 0.10
                and out <= t_mean - 3.0
                and float(np.min(t)) > lo0 + 0.65
            ):
                is_evening = True
                tgt = lo0 + 0.80
                pred_floor = lo0 + 0.55

        is_predawn = False
        if (not self.plan_mode) and (not self.weekend) and (not is_evening):
            nf_start_h = 1.50 if (t_peak >= 304.5 or t_mean >= hi0 + 0.25) else 2.75
            min_pk_n = 294.8 if cool_conf else self.V9_NF_MIN_PEAK_K
            if (
                nf_start_h <= hr < self.start_hour - self.V9_NF_STOP_BEFORE_H - 1e-4
                and t_peak >= min_pk_n
                and out <= t_mean - self.V9_NF_MIN_DIFF_K
            ):
                if (
                    self.V9_NF_ADAPTIVE_DEEP
                    and hr < 4.25
                    and t_peak >= 302.5
                    and out >= 289.5
                    and rh_recent == 0
                    and float(np.min(d_off)) > 0.008
                ):
                    rebound_steps = max(0.0, (self.start_hour - 0.15 - hr) * 12.0)
                    safe_rebound = min(-self.V9_NF_DEEP_MIN_OFFSET_K + 0.35, 0.45 * float(np.min(d_off)) * rebound_steps)
                    tgt = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K, lo0 + 0.38 - safe_rebound)
                    pred_floor = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K - 0.15, tgt - 0.18)
                elif out < 289.5 or t_peak < 301.5:
                    tgt = lo0 + 0.55
                    pred_floor = lo0 + 0.40
                else:
                    tgt = lo0 + self.V9_NF_MARGIN_K
                    pred_floor = lo0 + self.V9_NF_PRED_MIN_K
                if t_mean > tgt + 0.10 and float(np.min(t)) > pred_floor:
                    is_predawn = True

        is_occ_econ = False
        if self.plan_mode and (self.start_hour <= hr < 15.5) and (rh_recent == 0):
            if cool_conf:
                min_pk_m = 293.5
            elif day0_warm and float(np.mean(d_off)) > 0.010 and t_mean >= 295.3:
                min_pk_m = 295.0
            else:
                min_pk_m = self.V9_NF_MORN_MIN_PEAK_K - (2.2 if ch_recent >= 4 else 0.0)
            if (
                t_peak >= min_pk_m
                and 283.5 <= out <= t_mean - 1.20
                and float(np.min(t + d_off)) >= lo0 + 0.28
                and float(np.max(t + d_off)) <= hi0 + 0.22
            ):
                is_occ_econ = True
                tgt = lo0 + (0.36 if hr < 12.0 else 0.50)
                pred_floor = lo0 + (0.24 if hr < 12.0 else 0.35)

        if not (is_predawn or is_evening or is_occ_econ):
            return None

        t_free = t + d_off
        t_max_f = float(np.max(t_free))
        if t_max_f <= tgt + 0.08:
            return None

        p = float(self.MIN_PRESSURE)
        r_cands = (0.0, 0.25, 0.50) if (is_occ_econ or float(np.min(t)) < pred_floor + 0.8) else (0.0,)
        if is_occ_econ:
            f_base = min(
                float(self.MAX_AHU_FLOW_M3S),
                float(np.sum(cap)) * math.sqrt(p / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER),
            )
            fan_sunk_w = f_base * p * (2.0 - float(self.MAX_RECIRCULATION)) / 0.9
            roi = 1.65 if hr < 12.5 else 1.95
        else:
            fan_sunk_w = 0.0
            roi = 2.25 if t_peak < 303.5 else 1.95

        avail = cap * math.sqrt(p / float(self.DESIGN_PRESSURE))
        best = None
        best_net = 0.0
        for rec in r_cands:
            sa_est = rec * t_mean + (1.0 - rec) * out
            if sa_est >= t_max_f - 0.8:
                continue
            tgt_eff = max(tgt, sa_est + 0.15)
            warm = t_free > (tgt_eff + 0.08)
            if not np.any(warm):
                continue
            req_q = np.where(warm, np.maximum(t_free - tgt_eff, 0.0) * 1000.0 / gain, 0.0)
            req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_eff - sa_est, 0.5))
            damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
            flow = avail * damp
            f_sum_u = float(np.sum(flow))
            if f_sum_u <= 1e-9:
                continue
            t_ret = float(np.dot(flow, t) / f_sum_u)
            sa = rec * t_ret + (1.0 - rec) * out
            if f_sum_u > self.MAX_AHU_FLOW_M3S:
                flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum_u)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            else:
                f_sum = f_sum_u
            g = flow * self.AIR_CAPACITY
            pred = (t_free + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
            if float(np.min(pred)) < pred_floor:
                continue
            if is_occ_econ and float(np.max(pred)) > hi0 - 0.02:
                continue
            cool_w = float(f_sum * (1.0 - rec) * self.AIR_CAPACITY * max(t_ret - out, 0.0))
            fan_w = f_sum * p * (2.0 - rec) / 0.9
            fan_cost_w = max(0.0, fan_w - fan_sunk_w) if is_occ_econ else fan_w
            net = (cool_w / 3.5) / roi - fan_cost_w
            if net > best_net:
                best_net = net
                best = (p, rec, damp, g, sa)

        if best is None:
            return None
        p, rec, damp, g, sa = best
        if is_predawn:
            self._v9_nf_night += 1
            self._g1_nfn += 1
        elif is_evening:
            self._v9_nf_eve += 1
            self._g1_nfe += 1
        else:
            self._v9_nf_morn += 1
            self._g1_nfo += 1
        if np.isfinite(out):
            self._outside_samples.append(out)
        return dict(
            run=1,
            pressure=float(p),
            setpoint=305.0,
            recirc=float(rec),
            damper=damp,
            conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(g1_nfe=int(self._g1_nfe), g1_nfn=int(self._g1_nfn), g1_nfo=int(self._g1_nfo))
        return d


class _V16R3TankAwareWinterCapMixin:
    """Tank-ramp-aware 4-node PDE winter prestart cap strictly gated on Day-2+ non-starved AHUs."""

    R3_MILD_MAX_OUT_K: float = 288.0
    R3_INIT_MULT: float = 1.32
    R3_MIN_MULT: float = 1.16
    R3_MAX_MULT: float = 1.75
    R3_CUSHION_STEPS: int = 5

    def reset(self):
        super().reset()
        self._r3_mult = np.full(self.num_ahus, float(self.R3_INIT_MULT), dtype=np.float64)
        self._r3_cap_steps: int = 0
        self._r3_mild_steps: int = 0

    def _band(self, obs, t):
        was_prev_mode = bool(self._v15_prev_mode)
        low, high, mode = super()._band(obs, t)

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        hr = float(self.step_meta.get("hour", 0.0))
        lo0 = float(self.comfort_band[0])

        if (
            mode
            and (not was_prev_mode)
            and (not self.weekend)
            and abs(hr - self.start_hour) < 0.15
            and self.step_count >= 288
            and (not self._v15_was_deep)
            and np.all(np.isfinite(t))
            and (not self._standby_all_off)
            and math.isfinite(out_now)
            and out_now < float(self.R3_MILD_MAX_OUT_K)
        ):
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                tier = self._v15_get_ahu_tier(ai)
                w_miss = float(np.max(lo0 - t[grp]))
                if w_miss > 0.12:
                    self._r3_mult[ai] = min(float(self.R3_MAX_MULT), float(self._r3_mult[ai]) + 0.16)
                elif w_miss < -0.15:
                    self._r3_mult[ai] = max(float(self.R3_MIN_MULT), float(self._r3_mult[ai]) - 0.04)
                if self.V15_COLD_WINTER_MAX_K <= out_now < float(self.R3_MILD_MAX_OUT_K):
                    if tier == 2 and w_miss > self.V15_T2_MISS_GROW_K:
                        self._v15_ahu_t2_tf[ai] = min(4.0, float(self._v15_ahu_t2_tf[ai]) + 0.75)
                    elif tier == 3:
                        if w_miss > self.V15_T3_MISS_BIG_K:
                            self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 3)
                        elif w_miss > self.V15_T3_MISS_SMALL_K:
                            self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 2)
                        elif w_miss < self.V15_T3_SHRINK_K:
                            self._v15_t3_steps[ai] = max(self.V15_T3_MIN_STEPS, int(self._v15_t3_steps[ai]) - 1)

        if (
            mode
            or self._standby_all_off
            or (not np.all(np.isfinite(t)))
            or self.step_count < 288
            or (not math.isfinite(out_now))
            or out_now >= float(self.R3_MILD_MAX_OUT_K)
        ):
            return low, high, mode

        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        if is_deep:
            return low, high, mode

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = int(round(rem_h * 12.0)) if rem_h < 200.0 else 9999
        if not (6 < rem_steps <= 108):
            return low, high, mode

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if not np.any(low > s_min + 1.0):
            return low, high, mode

        new_low = low.copy()
        suppressed = False
        any_tank = False
        k_ahu = None
        req_raw = None

        for ai, grp in enumerate(self.groups):
            if not grp.size or (not np.any(low[grp] > s_min + 1.0)):
                continue
            tier = self._v15_get_ahu_tier(ai)
            if tier < 2 or self._is_bldg_or_ahu_starved_for_cut(ai):
                continue

            if out_now < self.V15_COLD_WINTER_MAX_K:
                if k_ahu is None:
                    out_z = np.array([
                        self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                        for i in self.outside_obs
                    ])[self.zone_ahu]
                    max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
                    obs_tw = (
                        float(self.water_target_observed)
                        if math.isfinite(float(getattr(self, "water_target_observed", float("nan"))))
                        else 315.0
                    )
                    _, k_ahu = _v16_pde_shoot_heat_steps_tank_aware(
                        self, t, out_z, max_flow, obs_tw, max_steps=min(108, rem_steps + 6)
                    )
                trig = int(math.ceil(float(self._r3_mult[ai]) * float(k_ahu[ai]))) + int(self.R3_CUSHION_STEPS)
                if rem_steps > trig:
                    new_low[grp] = s_min
                    suppressed = True
                    self._r3_cap_steps += 1
                    if rem_steps <= trig + 5 and float(np.min(t[grp])) < lo0 - 0.5:
                        any_tank = True
            else:
                if tier == 2:
                    cap_h = float(self._v15_ahu_t2_tf[ai])
                    if cap_h < 7.4 and rem_h > cap_h:
                        new_low[grp] = s_min
                        suppressed = True
                        self._r3_mild_steps += 1
                        if rem_h <= cap_h + 0.45 and float(np.min(t[grp])) < lo0 - 0.5:
                            any_tank = True
                elif tier == 3:
                    if req_raw is None:
                        req_raw, _, _ = self._estimate_recovery_steps(obs, t)
                    phys_n = int(math.ceil(self.V15_T3_REQ_FLOOR_MULT * float(np.max(req_raw[grp]))))
                    cap_n = min(self.V15_T3_MAX_STEPS, max(int(self._v15_t3_steps[ai]), phys_n))
                    if rem_steps > cap_n:
                        new_low[grp] = s_min
                        suppressed = True
                        self._r3_mild_steps += 1
                        if rem_steps <= cap_n + self.V15_T3_TANK_LEAD and float(np.min(t[grp])) < lo0 - 0.5:
                            any_tank = True

        if suppressed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = bool(self._early_tank_preheat and any_tank)
                if float(np.min(high)) >= s_max - 1.0:
                    self._standby_all_off = True
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(r3_cap=int(self._r3_cap_steps), r3_mild=int(self._r3_mild_steps))
        return d


class ThermoBalanceV16Policy(
    _V16R3TankAwareWinterCapMixin,
    _V16G1Mixin,
    _V16F4Mixin,
    _V16B0BankedBase,
):
    """Standalone ThermoBalance v16 Policy (M0_nm + M3f + B0 + F4 + G1 + R3)."""

    name = "energy_balanced_v16"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True


Policy = ThermoBalanceV16Policy
'''

CELL0_MD = """# Smart Buildings · ThermoBalance v16

This standalone controller builds directly on ThermoBalance v15's online PDE-HMM, B3 thermal-storage MPC, and finite-horizon terminal rules, adding six strictly causal, unseen-weather-generalizing physical upgrades (`DISABLE_SHIPPED_WEATHER_MEM = True`):

1. **Universal Causal Holiday & Morning Zero-Arrival Detector (`M0` / `M3f`)**: Disables shipped-CSV weather lookup (`_V14_HOLIDAY_HISTORY`) and detects unseen-station federal holidays purely causally via calibrated Bayesian zero-arrival posterior (`p_false_empty <= 0.0018`, with immediate occupant unlatch and preserved `is_deep` post-holiday cold-soak counter).
2. **Large-Dense `O(Z)` Newton-Cavity LiveBP & Unlatched Neural Comfort Guard (`M3`)**: Unlocks full `06hCM + LiveBP` occupancy tracking on large open-plan buildings via closed-form `O(Z)` Newton power-sum cavities without latency spikes, fixes partial-AHU unlatched neural comfort refinement, and shuts off zero-thermal-load fan runs safely.
3. **First-Law Plant & Afternoon Bellman Cooling (`B0`)**: Adds sub-285 K zero-chiller outside-air economizer operating points, simultaneous economizer/reheat anti-fighting (`defight_pen`), sibling cold-OA enthalpy stripping pricing (`depl_pen`), afternoon (`12:00-17:55`) Bellman cooling continuation credit, and daily + terminal-day boiler tank drain (`V15_BOILER_EOD_HOLD_K = 310`).
4. **Cool-Night Desert TOU & Chiller-Confirmed Flush (`F4`)**: Unlocks desert TOU on hot-peak / cool-night desert strips (`t_peak >= 308.5 K`, `24h min >= 286 K`) and enables chiller-confirmed free outside-air night/morning flush.
5. **Fan-Optimal Pre-Dawn & Marginal-Fan Occupied Free-OA Economizer (`G1`)**: Shifts night flush to the coldest pre-dawn window (`02:45-05:30`, `01:30-05:30` on extreme hot nights), eliminates wasteful temperate evening fan runs, adds spring reheat-prevention floors, and unlocks marginal-fan-priced occupied (`06:00-15:30`) free-OA cooling.
6. **Tank-Ramp-Aware 4-Node Coupled-PDE Winter Prestart Cap (`R3`)**: On Day-2+ non-deep, empirically non-starved AHUs (`tier >= 2`), rolls the online-calibrated 4-node coupled zone-graph PDE forward with exact `vav.py` discharge-capped (`308.15 K`) kink heating and `2.5 K/step` boiler tank ramp + adaptive `06:00` landing feedback, while extending safe Tier-2/3 compression to moderate winter mornings (`out < 288 K`).

All policy code and weights are embedded (`stdlib + NumPy` only, single-thread BLAS guarded, strictly causal). Attach the Smart Buildings competition dataset and run with internet disabled."""


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _to_source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def main() -> None:
    # 1. Build standalone policies/energy_balanced_v16.py preserving v15_prefix verbatim
    v15_src = V15_PATH.read_text(encoding="utf-8")
    if "\nPolicy = ThermoBalanceV15Policy\n" not in v15_src:
        if v15_src.endswith("\nPolicy = ThermoBalanceV15Policy"):
            v15_prefix = v15_src.rsplit("\nPolicy = ThermoBalanceV15Policy", 1)[0]
        else:
            raise ValueError("Could not find Policy = ThermoBalanceV15Policy trailer in v15")
    else:
        v15_prefix = v15_src.rsplit("\nPolicy = ThermoBalanceV15Policy\n", 1)[0]

    v16_src = v15_prefix + V16_APPENDIX
    V16_PATH.write_text(v16_src, encoding="utf-8")
    print(f"[v16] Wrote {V16_PATH} ({len(v16_src):,} bytes, sha256={_sha256(V16_PATH)[:16]}...)")

    # 2. Backup smart-buildings-hot-loop-full-nov14.ipynb (only if not already backed up)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = BACKUP_DIR / "smart-buildings-hot-loop-full-nov14_pre_v16_20261217.ipynb"
    if not backup_path.exists():
        cur_sha = _sha256(NB_SUB_PATH)
        if cur_sha != EXPECTED_PRE_V16_SHA:
            raise ValueError(f"Unexpected pre-v16 notebook SHA: {cur_sha} != {EXPECTED_PRE_V16_SHA}")
        shutil.copy2(NB_SUB_PATH, backup_path)
        print(f"[backup] Saved {backup_path} (sha256={cur_sha})")
    else:
        print(f"[backup] Preserved existing {backup_path} (sha256={_sha256(backup_path)})")

    # 3. Build 4-cell thermobalance_v16.ipynb and sync byte-for-byte to smart-buildings-hot-loop-full-nov14.ipynb
    nb = json.loads(NB_V15_PATH.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4
    nb["cells"][0]["source"] = _to_source_lines(CELL0_MD)
    # Cell 1 preserved verbatim (single-thread BLAS guard + DATA_ROOT)
    nb["cells"][2]["source"] = _to_source_lines(v16_src)
    nb["cells"][2]["outputs"] = []
    nb["cells"][2]["execution_count"] = None
    cell3_src = "".join(nb["cells"][3]["source"]).replace("ThermoBalanceV15Policy", "ThermoBalanceV16Policy")
    nb["cells"][3]["source"] = _to_source_lines(cell3_src)
    nb["cells"][3]["outputs"] = []
    nb["cells"][3]["execution_count"] = None

    nb_bytes = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    NB_V16_PATH.write_bytes(nb_bytes)
    NB_SUB_PATH.write_bytes(nb_bytes)
    assert NB_V16_PATH.read_bytes() == NB_SUB_PATH.read_bytes()
    print(f"[nb] Wrote {NB_V16_PATH} & {NB_SUB_PATH} ({len(nb_bytes):,} bytes, sha256={_sha256(NB_V16_PATH)[:16]}...)")


if __name__ == "__main__":
    main()
