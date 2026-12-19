"""Fast 1-VM Colab Oracle Lower-Bound Audit + 2-Step Pre-Verified Strobe MPC Test.

Zero local simulation: executes 100% on 1 Colab high-mem CPU VM (~6-8 min) and shuts down cleanly.
1) Audits exact theoretical lower bounds & subsystem meter gaps on V7 across 8 diverse scenarios.
2) Tests `V8_Strobe2Step` (H2 Bidirectional Neural MPC + H4 Bellman DeFight/EOD + Friday Tank Drain
   + 2-Step Pre-Verified `[StrobeCharge, OFF]` Neural MPC that NEVER commits a charge step unless
   the exact 2-step `[charge, OFF]` neural rollout including ON->OFF slab snap beats `0.90 * P_normal`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v8_candidates import V8Stage3Policy, _deviation, _expected_regret_k

PANEL8 = [
    "building_train_2/denver_8",
    "ood_b1/fairbanks_3",
    "building_train_2/fairbanks_2",
    "ood_b2/atlanta_4",
    "building_train_4/singapore_3",
    "building_train_1/phoenix_5",
    "ood_b0/minneapolis_1",
    "building_train_1/fairbanks_1",
]


class V8Strobe2StepPolicy(V8Stage3Policy):
    """H2 + H4 + TankDrain + Pre-Verified 2-Step [StrobeCharge, OFF] Neural MPC."""

    name = "energy_balanced_v8_strobe2"
    ENABLE_H1_REWARD_DUTY_CYCLE = False
    ENABLE_H2_BIDIR_NEURAL_MPC = True
    ENABLE_H3_CALIB_MARGIN_PRESS = False
    ENABLE_H4_DEFIGHT_EOD = True
    ENABLE_OCC_AUTODECODE = True

    ENABLE_FRIDAY_TANK_DRAIN = True
    ENABLE_STROBE_2STEP = True
    STROBE_MIN_SAVING_FRAC = 0.10
    STROBE_KAPPA = 1.45
    STROBE_MAX_DEV_K = 0.18

    def reset(self):
        super().reset()
        self._strobe_expect_off = np.zeros(self.num_ahus, dtype=bool)
        self._strobe_ref_pwr = np.zeros(self.num_ahus, dtype=float)
        self.v8_strobe_charge_steps = 0
        self.v8_strobe_off_steps = 0

    def _water_target(self):
        if self.ENABLE_FRIDAY_TANK_DRAIN and self.eb_active_reheat_w > 10.0 and self._active_q:
            rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
            is_friday = self._cur_dow == 4
            drain_win = 5.5 if is_friday else self.DRAIN_WINDOW_HOURS
            if self.plan_mode and rem_h_day <= drain_win:
                tot_q = float(self.eb_active_reheat_w)
                est_ema = self._ema_reheat_w if self._ema_reheat_w > 1.0 else tot_q
                load_w = 0.75 * tot_q + 0.25 * min(tot_q, est_ema)
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
                e_rem_j = load_w * rem_sec
                max_dp = 15.0 if is_friday else self.DRAIN_MAX_DP_BAR
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(max_dp)) + 1.8))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
                ratio_req = 0.78 if is_friday else 0.86
                if obs_tw > drain_floor + 0.8 and e_avail_j >= ratio_req * e_rem_j:
                    self.eb_active_boiler_steps += 1
                    self._ema_reheat_w = tot_q if self._ema_reheat_w <= 1.0 else 0.85 * self._ema_reheat_w + 0.15 * tot_q
                    self.tank_drain_steps += 1
                    self.v8_friday_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return super()._water_target()

    def _make_strobe_charge(self, group, t_grp, d_grp, cap_grp, out, water, lo_c, hi_c, boost_k, kind):
        """Construct single-step P=200 Pa strobe charge command for exact 2-step [charge, OFF] check."""
        pressure = 200.0
        avail = cap_grp * math.sqrt(pressure / self.DESIGN_PRESSURE)
        gain = np.maximum(self.theta[group, 5], 1e-6)
        off1 = self.off_prediction[group, 0]

        if kind == "heat":
            recirc = self.MAX_RECIRCULATION
            sp = 305.0
            # Target just enough single-step air lift so post-snap t_{t+2} stays near lo_c!
            lo_goal = np.minimum(hi_c - 0.55, lo_c + np.maximum(-off1, 0.04) + boost_k)
            hi_core = hi_c - np.maximum(off1, 0.03) - 0.25

            damp = np.full(group.size, self.MIN_DAMPER, dtype=float)
            g_min = avail * self.MIN_DAMPER * self.AIR_CAPACITY
            ret = float(np.average(t_grp, weights=g_min))
            sa = min(sp, recirc * ret + (1.0 - recirc) * out)

            for _ in range(2):
                warm_core = (t_grp + off1) > (hi_c - 0.12)
                if np.any(warm_core) and sa < float(np.min(hi_core)) - 0.6:
                    cool_w = np.maximum(t_grp + d_grp - hi_core, 0.0) * 1000.0 / gain
                    flow_core = cool_w / (self.AIR_CAPACITY * np.maximum(hi_core - sa, 1.0))
                    damp = np.where(warm_core, np.clip(flow_core / avail, self.MIN_DAMPER, 0.90), damp)

                need_h = ~warm_core & (t_grp < lo_goal)
                if np.any(need_h):
                    q_net_h = np.maximum(lo_goal - t_grp - d_grp, 0.0) * 1000.0 / gain
                    flow_h = q_net_h / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo_goal, 1.5))
                    damp = np.where(need_h, np.clip(flow_h / avail, self.MIN_DAMPER, 0.85), damp)

                g = avail * damp * self.AIR_CAPACITY
                ret = float(np.average(t_grp, weights=g))
                sa = min(sp, recirc * ret + (1.0 - recirc) * out)

            kv = self.WATER_VALVE_CAPACITY * max(water - sa, 0.5)
            q_lim = np.minimum(g * max(self.MAX_DISCHARGE_K - sa, 0.0), math.sqrt(15.0) * kv)
            heat_w = (lo_goal - t_grp - d_grp) * 1000.0 / gain
            q = np.clip(heat_w + g * (lo_goal - sa), 0.0, q_lim)
            q = np.where((t_grp + off1) > (hi_c - 0.12), 0.0, q)
        else:
            recirc = 0.0 if (np.isfinite(out) and out < float(np.min(t_grp)) - 1.0) else self.MAX_RECIRCULATION
            sp = 285.0
            hi_goal = np.maximum(lo_c + 0.60, hi_c - np.maximum(off1, 0.04) - boost_k)
            damp = np.full(group.size, self.MIN_DAMPER, dtype=float)
            g = avail * damp * self.AIR_CAPACITY
            ret = float(np.average(t_grp, weights=g))
            sa = min(sp, recirc * ret + (1.0 - recirc) * out)

            cool_w = np.maximum(t_grp + d_grp - hi_goal, 0.0) * 1000.0 / gain
            flow_c = cool_w / (self.AIR_CAPACITY * np.maximum(hi_goal - sa, 1.0))
            damp = np.clip(flow_c / avail, self.MIN_DAMPER, 0.75)
            g = avail * damp * self.AIR_CAPACITY
            ret = float(np.average(t_grp, weights=g))
            sa = min(sp, recirc * ret + (1.0 - recirc) * out)
            q = np.zeros(group.size, dtype=float)

        return self._delivered(
            dict(
                run=1,
                setpoint=sp,
                recirc=recirc,
                pressure=pressure,
                damper=damp,
                conductance=g,
                supply=np.full(group.size, sa, dtype=float),
                reheat=q,
            ),
            t_grp,
            out,
        )

    def _pulse(self, group, t, low, cap, out, water, normal):
        # Run H4 terminal EOD shutoff first via parent
        res = super()._pulse(group, t, low, cap, out, water, normal)
        if res is not normal or not self.ENABLE_STROBE_2STEP:
            return res

        ahu_i = int(self.zone_ahu[group[0]])
        occupied_active = (
            self.plan_mode
            and not self.is_arrival_step
            and self.step_count >= 12
            and self.off_x is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
            and float(self.comfort_band[1] - self.comfort_band[0]) >= 2.2
        )
        if not occupied_active:
            self._strobe_expect_off[ahu_i] = False
            return normal

        err_grp = self.prefit_err[group] + self.off_std[group]
        if not np.all(np.isfinite(err_grp)) or float(np.mean(err_grp)) > 0.055:
            self._strobe_expect_off[ahu_i] = False
            return normal

        t_grp = t[group]
        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        off_cmd = self._off(group, out)
        p_norm = self._energy_w(self._delivered(normal, t_grp, out), t_grp, out, water) if normal["run"] else 0.0

        base_sigma = 0.010 + 0.5 * self.prefit_err[group]
        scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], 0.010, 0.25)
        w_per_k = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
        shadow_s = self.STROBE_KAPPA * w_per_k

        # 1) Harvest OFF step whenever 1-step OFF comfort cost is strictly cheaper than running!
        t_off1 = t_grp + self.off_prediction[group, 0]
        dev_off1 = float(np.max(_deviation(t_off1, lo_c, hi_c)))
        comf_off1_w = float(shadow_s * _expected_regret_k(t_off1, lo_c, hi_c, scale_off).sum())
        ref_p = max(p_norm, self._strobe_ref_pwr[ahu_i] if self._strobe_expect_off[ahu_i] else p_norm)

        if normal["run"] and dev_off1 <= self.STROBE_MAX_DEV_K and comf_off1_w <= 0.45 * ref_p and ref_p > 80.0:
            self._strobe_expect_off[ahu_i] = False
            self.v8_strobe_off_steps += 1
            return off_cmd

        self._strobe_expect_off[ahu_i] = False
        rem_steps = max(1, int(round(self.step_meta["rem_to_end_h"] * 12.0)))
        if not normal["run"] or rem_steps <= 3 or normal["pressure"] > 215.0 or p_norm <= 100.0:
            return normal
        if np.any(t_grp < lo_c - 0.03) or np.any(t_grp > hi_c + 0.03):
            return normal

        # 2) Pre-verify 2-step `[StrobeCharge, OFF]` rollout before committing a single watt!
        cap_grp = np.maximum(cap[group], 0.01)
        g_norm = normal["conductance"]
        g_sum = float(np.sum(g_norm))
        t_ret = float(np.dot(g_norm, t_grp) / max(g_sum, 1e-9))
        t_mix = normal["recirc"] * t_ret + (1.0 - normal["recirc"]) * out
        t_sa = min(t_mix, float(normal["setpoint"]))
        q_rh_sum = float(np.sum(normal["reheat"]))
        chiller_th = g_sum * max(t_mix - t_sa, 0.0)
        g_min_200 = 0.10 * cap_grp * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.AIR_CAPACITY

        kind = None
        if q_rh_sum > 50.0 and chiller_th <= 25.0 and np.isfinite(out) and out < t_ret - 2.5:
            q_vent = (1.0 - normal["recirc"]) * g_sum * max(t_ret - out, 0.0)
            q_net = max(0.0, q_rh_sum - q_vent)
            max_q_200 = float(np.sum(g_min_200 * np.maximum(self.MAX_DISCHARGE_K - t_grp, 0.5)))
            if (q_net / max(max_q_200, 1.0)) <= 0.48 and q_vent >= 0.45 * q_rh_sum:
                kind = "heat"
        elif q_rh_sum <= 10.0:
            q_cool = float(np.sum(g_norm * np.maximum(t_grp - t_sa, 0.0)))
            max_qc_200 = float(np.sum(g_min_200 * np.maximum(t_grp - 285.0, 0.5)))
            mostly_md = float(np.mean(np.asarray(normal["damper"]) <= 0.115)) >= 0.65
            if (q_cool / max(max_qc_200, 1.0)) <= 0.42 and (float(normal["setpoint"]) >= 286.5 or chiller_th <= 25.0 or mostly_md):
                kind = "cool"

        if kind is None:
            return normal

        d_grp = self._cur_free_drift[group] if self._cur_free_drift is not None else self.ref_drift[group]
        norm_deliv = self._delivered(normal, t_grp, out)
        pred_norm1 = self._next(group, t_grp, norm_deliv["conductance"], norm_deliv["supply"], norm_deliv["reheat"])
        j_norm_per_step = p_norm + float(shadow_s * _expected_regret_k(pred_norm1, lo_c, hi_c, scale_off).sum())

        best_cmd = None
        best_2step_avg = (1.0 - self.STROBE_MIN_SAVING_FRAC) * j_norm_per_step

        for boost_k in (0.12, 0.28, 0.48):
            chg = self._make_strobe_charge(group, t_grp, d_grp, cap_grp, out, water, lo_c, hi_c, boost_k, kind)
            p_chg = self._energy_w(chg, t_grp, out, water)
            # Necessary condition even with 0 comfort cost: p_chg / 2 < best_2step_avg!
            if 0.5 * p_chg >= best_2step_avg:
                continue
            path2 = self._trajectory(group, t, out, True, [chg, off_cmd])
            if not np.all(np.isfinite(path2)):
                continue
            # Step 1 (charge) and Step 2 (post-snap OFF) must both obey strict deviation cap!
            if float(np.max(_deviation(path2[0], lo_c, hi_c))) > 0.04:
                continue
            if float(np.max(_deviation(path2[1], lo_c, hi_c))) > self.STROBE_MAX_DEV_K:
                continue
            comf2 = float(shadow_s * _expected_regret_k(path2, lo_c, hi_c, scale_off[None, :]).sum())
            avg_cost = 0.5 * (p_chg + comf2)
            if avg_cost < best_2step_avg:
                best_2step_avg = avg_cost
                best_cmd = chg

        if best_cmd is not None:
            self._strobe_expect_off[ahu_i] = True
            self._strobe_ref_pwr[ahu_i] = p_norm
            self.v8_strobe_charge_steps += 1
            return best_cmd
        return normal

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_strobe_charge_steps": self.v8_strobe_charge_steps,
            "v8_strobe_off_steps": self.v8_strobe_off_steps,
        }


REMOTE_CODE = r'''
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
import numpy as np
from experiments import diag_v3_worker as diag
from experiments.v8_oracle_strobe_probe import V8Strobe2StepPolicy, PANEL8
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy

diag.remote_setup()


def eval_and_audit_one(scenario: str, v7_ref_score: float, steps: int = 2016) -> dict:
    from smart_buildings import evaluate as ev
    folder = diag.pair_directory(scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)

    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(V8Strobe2StepPolicy, meta, spec)
    obs, _ = env.reset()
    sim = env.building.simulator
    hvac = sim.hvac
    ahus = hvac.air_handler.ahus

    st = defaultdict(float)
    step_ms = []
    for _ in range(steps):
        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        loss = -float(reward)
        c_loss = -0.6 * float(rr.normalized_productivity_regret)
        e_loss = 0.2 * float(rr.normalized_energy_cost)
        cb_loss = 0.2 * float(rr.normalized_carbon_emission)
        st["total"] += loss
        st["comf"] += c_loss
        st["ec"] += e_loss + cb_loss

        we, wg = diag.marginal_weights(env.reward_function, info)
        fan_w = sum(a.blower_electrical_energy_rate for a in info.air_handler_reward_infos.values())
        chil_w = sum(abs(a.air_conditioning_electrical_energy_rate) for a in info.air_handler_reward_infos.values())
        pump_w = sum(b.pump_electrical_energy_rate for b in info.boiler_reward_infos.values())
        gas_w = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        st["fan_loss"] += we * fan_w
        st["chiller_loss"] += we * chil_w
        st["pump_loss"] += we * pump_w
        st["gas_loss"] += wg * gas_w

        if rr.total_occupancy > 0:
            disc = np.asarray(raw["discrete_action"])[: policy.num_ahus]
            st["occ_ahu_steps"] += len(disc)
            st["occ_ahu_on"] += float(np.sum(disc == 1))
            st["occ_loss"] += loss
            outside = sim._weather_controller.get_current_temp(sim.current_timestamp)
            ztemps = sim.building.get_zone_average_temps()
            for ai, ahu in enumerate(ahus):
                grp = policy.groups[ai]
                f_min = float(np.sum(0.10 * policy.step_meta["max_flow"][grp] * math.sqrt(200.0 / 2000.0)))
                fan_min_w = f_min * 200.0 * 1.3 / 0.9
                tz = np.array([ztemps[f"room_{policy.zone_ids[zi].split('_')[-1]}"] for zi in grp])
                t_ret = float(np.mean(tz))
                if gas_w > 50.0 and outside < t_ret:
                    vent_min_w = 0.30 * f_min * 1207.2 * (t_ret - outside)
                    st["occ_min_running_toll"] += we * fan_min_w + wg * vent_min_w
                elif chil_w > 50.0 and outside > t_ret:
                    vent_cool_w = 0.30 * f_min * 1207.2 * (outside - t_ret) / 3.5
                    st["occ_min_running_toll"] += we * (fan_min_w + vent_cool_w)
                else:
                    st["occ_min_running_toll"] += we * fan_min_w
        else:
            st["unocc_loss"] += loss

    v8_score = st["total"] / steps
    return dict(
        scenario=scenario,
        v7_score=v7_ref_score,
        v8_score=v8_score,
        delta_pct=100.0 * (v8_score - v7_ref_score) / v7_ref_score,
        comf=st["comf"] / steps,
        ec=st["ec"] / steps,
        fan=st["fan_loss"] / steps,
        chiller=st["chiller_loss"] / steps,
        pump=st["pump_loss"] / steps,
        gas=st["gas_loss"] / steps,
        occ_share=st["occ_loss"] / max(st["total"], 1e-12),
        unocc_share=st["unocc_loss"] / max(st["total"], 1e-12),
        min_running_toll_share=st["occ_min_running_toll"] / max(st["total"], 1e-12),
        occ_ahu_on=st["occ_ahu_on"] / max(1.0, st["occ_ahu_steps"]),
        ms_mean=float(np.mean(step_ms)),
        diag={k: v for k, v in policy.experiment_diagnostics().items() if k.startswith("v8_") and v},
    )


if __name__ == "__main__":
    v7_refs = json.loads(Path("/content/work/v8_strobe/v7_refs.json").read_text())
    for sc in PANEL8:
        if sc.startswith("ood_"):
            diag.pair_directory(sc)
    results = []
    with ProcessPoolExecutor(
        max_workers=min(len(PANEL8), os.cpu_count() or 4),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futs = {pool.submit(eval_and_audit_one, sc, float(v7_refs[sc]), 2016): sc for sc in PANEL8}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"DONE {r['scenario']:28s} V7={r['v7_score']:.6f} -> V8={r['v8_score']:.6f} "
                f"({r['delta_pct']:+.2f}%) occOn={r['occ_ahu_on']:.3f} "
                f"tollShare={r['min_running_toll_share']:.2f} unoccShare={r['unocc_share']:.2f} "
                f"{r['diag']}",
                flush=True,
            )
    results.sort(key=lambda x: x["scenario"])
    Path("/content/work/v8_strobe/results.json").write_text(json.dumps(results, indent=2))
    print("ALL_STROBE_ORACLE_DONE", flush=True)
'''


def main():
    from experiments.v8_colab_utils import account, bootstrap_session, cli, read_json, retry, stop_session
    s1_summary = read_json(ROOT / "results/v8_ablation/stage1/summary.json")
    v7_refs = s1_summary["V7_Baseline"]["per_scenario"]
    before = account()
    print("[before]", before, flush=True)
    session = "sbv8s_" + uuid.uuid4().hex[:6]
    out_dir = ROOT / "results/v8_strobe_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        print(cli("new", "-s", session, "--high-mem", timeout=180), flush=True)
        retry(lambda: bootstrap_session(session))
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "strobe.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                zf.write(ROOT / "experiments/v8_candidates.py", "experiments/v8_candidates.py")
                zf.write(ROOT / "experiments/v8_oracle_strobe_probe.py", "experiments/v8_oracle_strobe_probe.py")
                zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                zf.writestr("v8_strobe/worker.py", REMOTE_CODE)
                zf.writestr("v8_strobe/v7_refs.json", json.dumps(v7_refs))
            retry(lambda: cli("upload", "-s", session, zpath, "/content/strobe.zip"))

        launch = """
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/strobe.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_strobe'
cmd = f"{sys.executable} -Bu /content/work/v8_strobe/worker.py; echo $? > /content/work/v8_strobe/exit.tmp && mv /content/work/v8_strobe/exit.tmp /content/work/v8_strobe/exit.code"
with (stage / 'worker.log').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd=p, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print('LAUNCHED', proc.pid)
"""
        print(retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=launch, timeout=65)), flush=True)
        deadline = time.monotonic() + 2400
        seen = 0
        while time.monotonic() < deadline:
            names = set(retry(lambda: cli("ls", "-s", session, "/content/work/v8_strobe")).splitlines())
            log_txt = retry(
                lambda: cli(
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "30",
                    code="from pathlib import Path; p=Path('/content/work/v8_strobe/worker.log'); print(p.read_text() if p.exists() else '')",
                    timeout=55,
                )
            )
            lines = [ln for ln in log_txt.splitlines() if ln.strip()]
            if len(lines) > seen:
                for ln in lines[seen:]:
                    print("[remote]", ln, flush=True)
                seen = len(lines)
            if "exit.code" in names:
                rc = retry(
                    lambda: cli(
                        "exec",
                        "-s",
                        session,
                        "--timeout",
                        "20",
                        code="from pathlib import Path; print(Path('/content/work/v8_strobe/exit.code').read_text().strip())",
                        timeout=45,
                    )
                ).strip()
                if rc != "0":
                    raise RuntimeError(f"Remote failed rc={rc}:\n{log_txt}")
                break
            time.sleep(12)
        local_json = out_dir / "strobe_oracle_results.json"
        retry(lambda: cli("download", "-s", session, "/content/work/v8_strobe/results.json", local_json))
        print(f"Saved results to {local_json} in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        try:
            stop_session(session)
        except Exception as exc:  # noqa: BLE001
            print("Cleanup retry:", exc, flush=True)
        print("[after]", account(), flush=True)


if __name__ == "__main__":
    main()
