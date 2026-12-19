"""Fast 1-Wave 3-VM 9-Day (2,592-Step) Colab Ablation of V8 Deterministic Physics (D1-D4) + Discrete Bayes HMM (D5).

Executes 100% on 3 parallel Google Colab `--high-mem` VMs (`24` tasks = `8` tasks/VM = 1 single wave,
zero local simulation) and stops all Colab sessions cleanly in `finally:`.

Compares on `PROBE_SCENARIOS` (`2,592` steps = 9 full days):
  - `V7_Baseline`                 (cached frozen baseline)
  - `V8_CleanBase_v4`             (cached `-1.33%` previous deterministic reference)
  - `V8_Det_NoB3_TOU`             (`D1 + D2`: disable B3 heating/cooling distortion + restore/expand P<=210 Pa TOU)
  - `V8_Det_SibDepl_P3rd`        (`D1 + D2 + D3`: + First-Law Sibling Stored-Heat Depletion + p_3rd & dp<=4.5 valve grid)
  - `V8_Det_Full_v5`              (`D1 + D2 + D3 + D4`: + AHU-Group Prestart Gate + Pontryagin Convex Late-Ramp)
  - `V8_Master_BayesHMM`          (`D1 + D2 + D3 + D4 + D5`: + Zero-Training Discrete Per-Zone Bayesian Occupancy HMM)
  - `Oracle_Guarded_AfternoonVac` (cached white-box afternoon guard-rail ceiling)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v8_whitebox_oracle_probe import PROBE_SCENARIOS, PROBE_STEPS


REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

STAGE = WORK / "v8_det_hmm_9d"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=np.float32)
    if sim._occupancy is None:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
    return out


def eval_one(variant: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v8_deterministic_and_hmm as v8dh
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    if dest.exists():
        return fname

    folder = (diag.OOD / scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    cls = v8dh.DET_HMM_CANDIDATES[variant]
    policy = ev.initialize_policy(cls, meta, spec)

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []

    aft_corr_sum = 0.0
    aft_corr_n = 0
    zone_vac_true = 0
    zone_vac_total = 0
    ahu_emp_true = 0
    ahu_emp_total = 0

    is_hmm = variant == "V8_Master_BayesHMM"

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        true_occ = get_true_zone_occ(sim, policy) if (is_hmm and 790 <= minute < 1135) else None

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if is_hmm and true_occ is not None:
            t_sum = float(np.sum(true_occ))
            w_sl = policy.occ_hmm.w_slots
            max_occ = w_sl * policy.n_zones
            if 1.0 <= t_sum <= max_occ - 1.0:
                est_n = policy.occ_hmm.exp_n
                if np.std(true_occ) > 1e-6 and np.std(est_n) > 1e-6:
                    aft_corr_sum += float(np.corrcoef(true_occ, est_n)[0, 1])
                    aft_corr_n += 1
                cur_tot = policy.occ_hmm.last_obs_occ
                n_min_z = max(policy.HMM_ZONE_MIN_ABS_OCC, int(math.ceil(policy.HMM_ZONE_MIN_BLDG_OCC_FRAC * max_occ)))
                n_min_a = max(policy.HMM_AHU_MIN_ABS_OCC, int(math.ceil(policy.HMM_AHU_MIN_BLDG_OCC_FRAC * max_occ)))
                p_vac = policy.occ_hmm.p_vac
                if cur_tot >= n_min_z:
                    z_sel = p_vac >= policy.HMM_ZONE_PVAC_THRESH
                    if np.any(z_sel):
                        zone_vac_total += int(np.sum(z_sel))
                        zone_vac_true += int(np.sum(true_occ[z_sel] <= 0.0))
                if cur_tot >= n_min_a:
                    for grp in policy.groups:
                        if (
                            grp.size
                            and float(np.prod(p_vac[grp])) >= policy.HMM_AHU_PEMP_THRESH
                            and float(np.sum(est_n[grp])) <= policy.HMM_AHU_MAX_EXP_N
                        ):
                            ahu_emp_total += 1
                            if float(np.sum(true_occ[grp])) <= 0.0:
                                ahu_emp_true += 1

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)

        n_on = plant.record(fn, info, before, outside, en + cb)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp),
            info, reward, c, en + cb, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=en, carbon_loss=cb)

        total_loss += tot
        comfort_loss += c
        energy_loss += en
        carbon_loss += cb

    subsystems, control = plant.result(steps)
    control["ahu_on_frac_all"] = control["on_ahu_steps"] / max(1, steps * len(plant.ahus))
    comfort_res, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    pdiag = policy.experiment_diagnostics()
    if is_hmm:
        pdiag["live_aft_occ_corr"] = aft_corr_sum / max(1, aft_corr_n)
        pdiag["live_zone_vac_prec"] = zone_vac_true / max(1, zone_vac_total)
        pdiag["live_zone_vac_preds"] = zone_vac_total
        pdiag["live_ahu_empty_prec"] = ahu_emp_true / max(1, ahu_emp_total)
        pdiag["live_ahu_empty_preds"] = ahu_emp_total

    res_payload = dict(
        variant=variant,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        comfort=comfort_res,
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_diagnostics=pdiag,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(res_payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    tasks = plan["eval_tasks"]
    steps = int(plan["eval_steps"])
    for sc in sorted({sc for _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)

    workers = min(len(tasks), max(1, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, v, sc, steps): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            v, sc = futs[fut]
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(f"EVAL_DONE {v} {sc} tot={d['score']['total_score']:.6f} ms={d['policy_mean_ms']:.1f}", flush=True)
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def launch_bg_job(session: str, plan_dict: dict, tag: str, remote_stage: str) -> None:
    from experiments.v8_colab_utils import cli, retry
    plan_json = json.dumps(plan_dict)
    code = f"""
import os, subprocess, sys
from pathlib import Path
stage = Path('{remote_stage}')
stage.mkdir(parents=True, exist_ok=True)
plan_p = stage / 'plan_{tag}.json'
plan_p.write_text({plan_json!r})
for old in ('exit_{tag}.code', 'exit_{tag}.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {{plan_p}}; echo $? > {remote_stage}/exit_{tag}.tmp && mv {remote_stage}/exit_{tag}.tmp {remote_stage}/exit_{tag}.code"
with (stage / 'log_{tag}.txt').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=code, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session} ({tag}): launch failed: {ack}")
    print(f"[{session}] {tag}: {ack.strip()}", flush=True)


def wait_bg_job(session: str, tag: str, remote_stage: str, timeout_s: int = 3600) -> str:
    from experiments.v8_colab_utils import cli, retry
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if f"exit_{tag}.code" in names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit_{tag}.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
            log_txt = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "30",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/log_{tag}.txt').read_text()[-4500:])",
                    timeout=55,
                )
            )
            if rc != "0":
                raise RuntimeError(f"{session} ({tag}) failed rc={rc}:\n{log_txt}")
            return log_txt
        time.sleep(10)
    raise TimeoutError(f"{session} ({tag}) timed out")


def bootstrap_and_stage_vm(session: str, zpath: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, retry
    retry(lambda: bootstrap_session(session, timeout=180))
    retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_det_hmm_bundle.zip"))
    setup = """
import zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_det_hmm_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('STAGED_OK')
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=setup, timeout=65))
    if "STAGED_OK" not in ack:
        raise RuntimeError(f"{session}: stage failed: {ack}")


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v8_deterministic_and_hmm import DET_HMM_CANDIDATES

    for cname, cls in DET_HMM_CANDIDATES.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified {list(DET_HMM_CANDIDATES.keys())} (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v8_det_hmm_9d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Link cached V7_Baseline, V8_CleanBase_v4, and Oracle_Guarded_AfternoonVac for zero-cost comparison
    cache_sources = [
        ("V7_Baseline", ROOT / "results/v8_whitebox_probe/episodes"),
        ("V8_CleanBase_v4", ROOT / "results/v8_occ_gpu/episodes"),
        ("Oracle_Guarded_AfternoonVac", ROOT / "results/v8_occ_gpu/episodes"),
    ]
    for v_ref, src_dir in cache_sources:
        for sc in PROBE_SCENARIOS:
            fn = episode_fname(v_ref, sc)
            src = src_dir / fn
            dst = ep_dir / fn
            if src.exists() and not dst.exists():
                dst.write_text(src.read_text())

    eval_variants = list(DET_HMM_CANDIDATES.keys())
    eval_tasks = [
        (v, sc)
        for sc in PROBE_SCENARIOS
        for v in eval_variants
        if not (ep_dir / episode_fname(v, sc)).exists()
    ]
    print(f"[plan] Pending 9-day eval tasks: {len(eval_tasks)} (steps={PROBE_STEPS})", flush=True)

    if eval_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v8_det_hmm_9d"
        t0 = time.monotonic()

        try:
            n_vms = min(3, max(1, (len(eval_tasks) + 7) // 8))
            for i in range(n_vms):
                sname = f"sbv8dh_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v8_det_hmm_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                    zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                    zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
                    zf.write(ROOT / "experiments/v8_whitebox_oracle_probe.py", "experiments/v8_whitebox_oracle_probe.py")
                    zf.write(ROOT / "experiments/v8_deterministic_and_hmm.py", "experiments/v8_deterministic_and_hmm.py")
                    zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                    zf.writestr("v8_det_hmm_9d/worker.py", REMOTE_WORKER)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    futs = [pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]
                    for fut in as_completed(futs):
                        fut.result()
            print(f"[stage-init] {len(active)} Colab VMs bootstrapped & staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [eval_tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard: list[tuple[str, str]]):
                if not shard:
                    return
                launch_bg_job(sname, {"eval_tasks": shard, "eval_steps": PROBE_STEPS}, "eval", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        pdiag = d.get("policy_diagnostics", {})
                        extra = ""
                        if d["variant"] == "V8_Master_BayesHMM":
                            extra = (
                                f" corr={pdiag.get('live_aft_occ_corr', 0.0):.3f}"
                                f" zPrec={pdiag.get('live_zone_vac_prec', 0.0):.3f}({pdiag.get('live_zone_vac_preds', 0)})"
                                f" aPrec={pdiag.get('live_ahu_empty_prec', 0.0):.3f}({pdiag.get('live_ahu_empty_preds', 0)})"
                            )
                        print(
                            f"[{sname}] saved {fname} tot={d['score']['total_score']:.6f} "
                            f"comf={d['score']['comfort_score']:.6f} ms={d['policy_mean_ms']:.1f}{extra} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_eval.code" in st_names:
                        wait_bg_job(sname, "eval", remote_stage, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: still pending after exit_eval: {pending}")
                        break
                    time.sleep(12)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]
                for fut in as_completed(futs):
                    fut.result()
            print(f"[done] Completed {len(eval_tasks)} eval tasks in {time.monotonic()-t_run:.1f}s", flush=True)

        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception:
                    pass
            after = account()
            print("[after]", after, flush=True)

    all_variants = [
        "V7_Baseline",
        "V8_CleanBase_v4",
        *eval_variants,
        "Oracle_Guarded_AfternoonVac",
    ]
    table = {}
    for v in all_variants:
        tr, od, cf, ms_l = [], [], [], []
        per_sc = {}
        for sc in PROBE_SCENARIOS:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            val = float(d["score"]["total_score"])
            per_sc[sc] = val
            (od if sc.startswith("ood_") else tr).append(val)
            cf.append(float(d["score"]["comfort_score"]))
            ms_l.append(float(d.get("policy_mean_ms", 0.0)))
        if tr and od:
            kp = 0.676 * fmean(tr) + 0.324 * fmean(od)
            table[v] = dict(proxy=kp, train=fmean(tr), ood=fmean(od), comf=fmean(cf), mean_ms=fmean(ms_l), per_scenario=per_sc)

    b_kp = table["V7_Baseline"]["proxy"]
    print("\n================ 9-DAY V8 DETERMINISTIC PHYSICS & BAYES HMM ABLATION ================", flush=True)
    for v in all_variants:
        if v not in table:
            continue
        r = table[v]
        print(
            f"{v:28s} | proxy={r['proxy']:.6f} ({100*(r['proxy']-b_kp)/b_kp:+.2f}%) | "
            f"train={r['train']:.6f} | ood={r['ood']:.6f} | comf={r['comf']:.5f} | ms={r['mean_ms']:.1f}",
            flush=True,
        )
    print("\nPer-scenario relative delta vs V7_Baseline:", flush=True)
    for sc in PROBE_SCENARIOS:
        bv = table["V7_Baseline"]["per_scenario"][sc]
        row_s = " | ".join(
            f"{v.replace('Oracle_Guarded_AfternoonVac', 'OraGuard').replace('V8_', '')}={100*(table[v]['per_scenario'][sc]-bv)/bv:+.2f}%"
            for v in all_variants[1:] if v in table
        )
        print(f"  {sc:30s} V7={bv:.6f} | {row_s}", flush=True)
    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
