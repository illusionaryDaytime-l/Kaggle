"""Fast 1-VM (~8 min, ~0.05 CU) Colab Quick-Check for V11 Champion:
  1. Exact 40-zone `denver_2` P95 latency gate (`V9_Ref` vs `V11_Champ` vs `V11_Champ_Dedup`, target < 15.0 ms!)
  2. Exact 85-zone `denver_8` mean latency gate (`V3_Ref` vs `V9_Ref` vs `V11_Champ`, target < V3_Ref!)
  3. 10-day (`2,880`-step) head-to-head check on the 5 decisive scenarios (`ood_b4/fairbanks_1`,
     `ood_b0/minneapolis_1`, `ood_b0/phoenix_5`, `ood_b3/phoenix_7`, `ood_b4/singapore_5`) vs cached `V9_Base`!
100% Google Colab simulation / 0% local simulation.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v9_ablation_colab import (
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

QUICK_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
import json, os, random, re, shutil, sys, tempfile, time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v11_qc"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_latency_gates() -> dict:
    from threadpoolctl import threadpool_info, threadpool_limits
    from experiments import diag_v3_worker as diag, v6_latency as timing
    from policies.energy_balanced_v3 import ArcticWaterBalancedPolicy
    from policies.energy_balanced_v9 import ThermoBalanceV9Policy
    from experiments.v11_champ import V11ChampPolicy, V11ChampDedupPolicy
    from smart_buildings import evaluate as ev

    diag.remote_setup()
    # 1. 40-zone denver_2 paired latency
    timing.VARIANTS = {
        "V9_Ref": ThermoBalanceV9Policy,
        "V11_Champ": V11ChampPolicy,
        "V11_Champ_Dedup": V11ChampDedupPolicy,
    }
    with threadpool_limits(limits=1):
        traces = timing.capture()
        lat40 = timing.measure(traces)
    print("[QC] 40z denver_2:", json.dumps({k: {"med": round(v["median_ms"], 2), "p95": round(v["p95_ms"], 2)} for k, v in lat40.items()}), flush=True)

    # 2. 85-zone denver_8 single-process latency
    source = diag.TRAIN / "building_train_2/denver_8"
    lat85 = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "denver_8"
        shutil.copytree(source, folder)
        gin = folder / "config.gin"
        content = gin.read_text()
        found = re.search(r"^start_timestamp = '([^']+)'", content, flags=re.M)
        start = datetime.fromisoformat(found.group(1))
        days = (4 - start.weekday()) % 7 or 7
        friday = start + timedelta(days=days)
        gin.write_text(content[: found.start()] + f"start_timestamp = '{friday:%Y-%m-%d} 00:00'" + content[found.end() :])
        for name, cls in (("V3_Ref", ArcticWaterBalancedPolicy), ("V9_Ref", ThermoBalanceV9Policy), ("V11_Champ", V11ChampPolicy)):
            random.seed(0); np.random.seed(0)
            env = ev.load_hybrid_environment(gin)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta, spec = ev.create_building_meta_data(env, folder), env.action_spec()
            pol = cls(meta, spec)
            obs, _ = env.reset()
            pms = []
            for _ in range(600):
                t0 = time.perf_counter_ns()
                act = pol.get_action(obs)
                pms.append((time.perf_counter_ns() - t0) / 1e6)
                obs, r, d, tr, _ = env.step(ev.validate_action(act, spec))
            arr = np.asarray(pms[24:], dtype=float)
            lat85[name] = {"mean": round(float(arr.mean()), 3), "med": round(float(np.median(arr)), 3), "p95": round(float(np.percentile(arr, 95)), 3), "max": round(float(arr.max()), 3)}
    print("[QC] 85z denver_8:", json.dumps(lat85), flush=True)
    return {"lat40": lat40, "lat85": lat85}


def eval_10d(variant: str, scenario: str, steps: int = 2880) -> dict:
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments.v11_champ import V11_CHAMP_VARIANTS
    from smart_buildings import evaluate as ev

    diag.remote_setup()
    folder = diag.pair_directory(scenario)
    random.seed(0); np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(V11_CHAMP_VARIANTS[variant], meta, spec)
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)
    rnames = [sim.hvac.get_zones_for_vav(zid)[0] for zid in policy.zone_ids]

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0
    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)
        true_occ = None
        if 785 <= minute < 1135 and sim._occupancy is not None:
            te = ts + pd.Timedelta(sim._time_step_sec, unit="s")
            true_occ = np.array([float(sim._occupancy.average_zone_occupancy(rn, ts, te)) for rn in rnames], dtype=np.float64)
        raw = policy.get_action(obs)
        if true_occ is not None:
            tsum = float(np.sum(true_occ))
            mocc = policy.v9_hmm.w_slots * policy.n_zones
            if 1.0 <= tsum <= mocc - 1.0:
                emp = true_occ <= 0.0
                z_true_emp += int(np.sum(emp))
                lm = policy._v9_latched_mask
                if np.any(lm):
                    z_pred += int(np.sum(lm))
                    z_tp += int(np.sum(emp & lm))
                for ai, grp in enumerate(policy.groups):
                    if policy._v9_ahu_off[ai]:
                        a_pred += 1
                        if bool(np.all(emp[grp])):
                            a_tp += 1
        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)
        n_on = plant.record(fn, info, before, outside, en + cb)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp), info, reward, c, en + cb, n_on, before)
        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb

    subsystems, _ = plant.result(steps)
    vd = policy.v9_diagnostics()
    vd.update(z_rec=z_tp / max(1, z_true_emp), z_fp=int(z_pred - z_tp), a_prec=a_tp / max(1, a_pred), a_pred=a_pred)
    return dict(
        variant=variant, scenario=scenario, steps=steps,
        score=dict(total_score=total_loss / steps, comfort_score=comfort_loss / steps),
        subsystems=subsystems, v9_diag=vd,
    )


def main():
    lat = run_latency_gates()
    tasks = [
        ("V11_Champ", "ood_b4/fairbanks_1"),
        ("V11_Champ", "ood_b0/minneapolis_1"),
        ("V11_Champ", "ood_b0/phoenix_5"),
        ("V11_Champ", "ood_b3/phoenix_7"),
        ("V11_Champ", "ood_b4/singapore_5"),
        ("V11_Champ_Dedup", "ood_b4/fairbanks_1"),
        ("V11_Champ_Dedup", "ood_b0/minneapolis_1"),
        ("V11_Champ_Dedup", "ood_b0/phoenix_5"),
        ("V11_Champ_Dedup", "ood_b3/phoenix_7"),
        ("V11_Champ_Dedup", "ood_b4/singapore_5"),
    ]
    eps = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(eval_10d, v, sc): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            k = f"{res['variant']}__{res['scenario']}"
            eps[k] = res
            vd = res["v9_diag"]
            print(f"[QC] {res['variant']:16s} {res['scenario']:24s} tot={res['score']['total_score']:.6f} cm={res['score']['comfort_score']:.5f} r={vd['z_rec']:.3f} fp={vd['z_fp']} st_h={vd.get('st_hold',0)} bp_ok={vd.get('bp_ok',0)}", flush=True)
    (OUT_DIR / "qc_result.json").write_text(json.dumps({"latency": lat, "episodes": eps}, indent=2))


if __name__ == "__main__":
    main()
'''


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder_name in ("policies", "experiments", "colab_tools"):
            fd = ROOT / folder_name
            if fd.exists():
                for p in sorted(fd.glob("*.py")):
                    if folder_name == "experiments" and p.name.startswith("run_"):
                        if p.name not in ("run_v4_ablations_colab.py", "run_v5_pipeline_colab.py"):
                            continue
                    zf.write(p, f"{folder_name}/{p.name}")
        for extra_rel, arc_name in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("policies/v6_weights.json", "policies/v6_weights.json"),
        ):
            ep = ROOT / extra_rel
            if ep.exists():
                zf.write(ep, arc_name)
        zf.writestr("v11_qc/worker.py", worker_src)


def main() -> None:
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    compile(QUICK_WORKER, "worker_v11_qc.py", "exec")
    out_dir = ROOT / "results/v11_quickcheck"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "qc_result.json"

    print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
    sname = f"sbv11qc_{uuid.uuid4().hex[:5]}"
    remote_stage = "/content/work/v11_qc"
    t0 = time.monotonic()
    try:
        print(retry(lambda: cli("new", "-s", sname, "--high-mem", timeout=180), attempts=5, delay=5.0), flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "v11_qc.zip"
            _bundle_zip(zpath, QUICK_WORKER)
            retry(lambda: bootstrap_and_stage_vm(sname, zpath), attempts=3, delay=6.0)
        retry(lambda: launch_bg_job(sname, {}, "qc", remote_stage), attempts=6, delay=6.0)
        retry(lambda: wait_bg_job(sname, "qc", remote_stage, timeout_s=1800), attempts=3, delay=5.0)
        retry(lambda: cli("download", "-s", sname, f"{remote_stage}/out/qc_result.json", res_path), attempts=8, delay=5.0)
        print(f"[done] QuickCheck finished in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        try:
            retry(lambda: stop_session(sname), attempts=8, delay=5.0)
        except Exception as exc:
            print(f"[warn] stop {sname}: {exc}", flush=True)
        print("[after]", retry(account, attempts=8, delay=5.0), flush=True)

    data = read_json(res_path)
    print("\n=== LATENCY GATES ===", flush=True)
    for k, v in data["latency"]["lat40"].items():
        print(f"  40z denver_2 {k:18s}: med={v['median_ms']:.2f}ms  P95={v['p95_ms']:.2f}ms", flush=True)
    for k, v in data["latency"]["lat85"].items():
        print(f"  85z denver_8 {k:18s}: mean={v['mean']:.3f}ms  med={v['med']:.3f}ms  P95={v['p95']:.3f}ms", flush=True)

    p1_ep = ROOT / "results/v11_probe1_10d/episodes"
    w_od = 0.324 / 10.0
    scs = ["ood_b4/fairbanks_1", "ood_b0/minneapolis_1", "ood_b0/phoenix_5", "ood_b3/phoenix_7", "ood_b4/singapore_5"]
    for v in ("V11_Champ", "V11_Champ_Dedup"):
        print(f"\n=== 10D QUICKCHECK: {v} vs V9_Base ===", flush=True)
        sdp = sbu = sch = sbl = scm = 0.0
        wins = fp = 0
        for sc in scs:
            b = read_json(p1_ep / episode_fname("V9_Base", sc))
            d = data["episodes"][f"{v}__{sc}"]
            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
            dp = w_od * (tn - tb) * 1e5
            bu = w_od * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
            ch = w_od * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
            bl = w_od * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
            cm = w_od * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            vd, vdb = d["v9_diag"], b["v9_diag"]
            sdp += dp; sbu += bu; sch += ch; sbl += bl; scm += cm
            fp += int(vd.get("z_fp", 0))
            if dp < 0: wins += 1
            print(
                f"  {sc:24s} {(tn/tb-1)*100:+6.2f}% ({dp:+5.2f}) bu={bu:+5.2f} ch={ch:+5.2f} bl={bl:+5.2f} cm={cm:+5.2f} "
                f"r:{vdb['z_rec']:.3f}->{vd['z_rec']:.3f} fp={vd['z_fp']} bp={vd.get('bp_ok',0)} st_h={vd.get('st_hold',0)}",
                flush=True,
            )
        print(f"==> {v:16s}: {wins}/5 wins | dP={sdp:+6.2f}e-5 (bu={sbu:+.2f} ch={sch:+.2f} bl={sbl:+.2f} cm={scm:+.2f}) fp={fp}", flush=True)


if __name__ == "__main__":
    main()
