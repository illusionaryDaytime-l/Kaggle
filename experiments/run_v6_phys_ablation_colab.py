"""Task 011b. Run locally with the smart-buildings Python. All simulator entry points require Colab."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import sys
import tempfile
import time
import uuid

sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments import diag_v3_worker as diag
from experiments import run_v5_pipeline_colab as remote
from experiments import run_v6_pipeline_colab as prior
from experiments.v4_full_worker import input_hashes
from experiments.v6_phys_candidates import C2, D_VARIANTS, FILE_SHA, PAYLOAD_SHA, VARIANTS, verified_weights

OUT = ROOT / "results/v6_phys_ablation"
EPISODES = OUT / "episodes"
SELF = "experiments/run_v6_phys_ablation_colab.py"
CLI = "/opt/homebrew/Caskroom/miniconda/base/envs/smart-buildings/bin/colab"
FILES = list(dict.fromkeys([*prior.SIM_FILES, prior.SPEC, SELF, "experiments/v6_phys_candidates.py", "experiments/v6_latency.py"]))
TRAIN6 = [f"building_train_{s}" for s in ("1/fairbanks_1", "2/fairbanks_2", "1/phoenix_5", "4/singapore_3", "4/denver_2", "7/atlanta_8")]
EXTRA = ["building_train_7/singapore_6", "building_train_2/denver_8"]
OOD = ["ood_b0/minneapolis_1", "ood_b0/phoenix_5", "ood_b2/atlanta_4", "ood_b4/fairbanks_1"]
TRAIN8 = TRAIN6 + EXTRA
PANEL = TRAIN8 + OOD
REPRO = (C2, "building_train_4/singapore_3")
STEPS = 4032
JOBS = [REPRO, *((n, k) for k in PANEL for n in D_VARIANTS), *((n, k) for k in EXTRA for n in ("V5_Ref", C2))]
SLICES = (("02:00–04:55", 24, 59), ("05:00–05:50", 60, 70), ("05:55", 71, 71),
          ("06:00–06:55", 72, 83), ("07:00–18:55", 84, 227))
SCORES = ("total_score", "comfort_score", "energy_score", "carbon_score")
METERS = ("fan", "chiller", "pump", "gas")
OLD = ROOT / "results/v6_gpu_train"
BASES = ("V3", "V4_Ref", "V5_Ref", C2)


def read(path):
    return json.loads(path.read_text())


def row_file(name, key):
    return f"{name}__{key.replace('/', '__')}.json"


def require_colab():
    if ROOT != Path("/content/work") or sys.platform != "linux":
        raise RuntimeError("Simulation requires the deployed Google Colab workspace")
    import google.colab  # also require the Colab runtime
    diag.remote_setup()


def reference_data():
    """Join archives by exact scenario and check the provenance available for each reference."""
    verified_weights()
    if prior.digest(ROOT / prior.SPEC) != prior.SPEC_SHA:
        raise ValueError("Frozen OOD spec changed")
    archive = read(OLD / "ablation_summary.json")
    checkpoint = read(OLD / "ablation_checkpoint.json")
    spec = read(ROOT / prior.SPEC)
    if archive["ood_spec_sha256"] != prior.SPEC_SHA or archive["inputs"] != checkpoint["inputs"]:
        raise ValueError("Task 011 archived manifest mismatch")
    for f, expected in checkpoint["sha256"].items():
        if prior.digest(ROOT / f) != expected:
            raise ValueError(f"Task 011 source mismatch: {f}")
    records = {(r["variant"], r["scenario"]): r for r in archive["rows"] if r["variant"] in BASES}
    if set(records) != {(n, k) for k in TRAIN6+OOD for n in BASES}:
        raise ValueError("Task 011 reference coverage changed")
    inputs = dict(archive["inputs"])
    checked = {(r["variant"], r["scenario"]): r for r in checkpoint["rows"]}
    from experiments import run_v5_v2_ablate_colab as previous
    _, v3, v4 = previous.references()
    for k in TRAIN6+OOD:
        if records["V3", k] != v3[k] or records["V4_Ref", k] != v4[k]:
            raise ValueError(f"V3/V4 provenance mismatch: {k}")
        for n in ("V4_Ref", "V5_Ref", C2):
            row = records[n, k]
            if row["input_sha256"] != inputs[k] or row["steps"] != STEPS:
                raise ValueError(f"Reference input mismatch: {n}/{k}")
            if n != "V4_Ref" and row != checked[n, k]:
                raise ValueError(f"Reference checkpoint mismatch: {n}/{k}")
    for k in EXTRA:
        full = ROOT / "results/energy_balanced_v5_full" / k / "energy_balanced_v5/diagnostics.json"
        inputs[k] = read(full)["input_sha256"]
    for k in TRAIN8:
        if input_hashes(ROOT/"starter-kit/smart_buildings/training_scenarios"/k, ROOT/"starter-kit") != inputs[k]:
            raise ValueError(f"Training scenario changed: {k}")
    for k in OOD:
        pair = next(p for p in spec["pairs"] if p["building"]+"/"+p["weather"] == k)
        if inputs[k] != dict(pair["file_sha256"], weather_csv=pair["weather_csv_sha256"]):
            raise ValueError(f"OOD scenario changed: {k}")
    return inputs, records


def verified_folders():
    require_colab()
    verified_weights()
    if prior.digest(ROOT / prior.SPEC) != prior.SPEC_SHA:
        raise ValueError("Colab frozen OOD manifest mismatch")
    expected = read(ROOT / "provenance.json")
    for path, wanted in expected["files"].items():
        if prior.digest(ROOT/path) != wanted:
            raise ValueError(f"Colab deployment mismatch: {path}")
    folders = {}
    for key in PANEL:
        folder = diag.TRAIN/key if key in TRAIN8 else diag.pair_directory(key)
        if input_hashes(folder, diag.KIT) != expected["inputs"][key]:
            raise ValueError(f"Colab input mismatch: {key}")
        folders[key] = str(folder)
    remote.atomic_json(ROOT/"folders.json", folders)
    import platform
    return dict(inputs=expected["inputs"], files=expected["files"], manifest_sha256=prior.SPEC_SHA,
                weights_sha256=FILE_SHA, payload_sha256=PAYLOAD_SHA, python=platform.python_version(),
                numpy=np.__version__, cpus=len(os.sched_getaffinity(0)), hostname=platform.node(),
                memory_bytes=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES"))


def episode(name, key, folder, steps):
    require_colab()
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.conversion_utils import is_work_day
    from experiments.run_v4_ablations_colab import check_action
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder/"config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    spec = env.action_spec()
    policy = VARIANTS[name](ev.create_building_meta_data(env, folder), spec)
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    if (sim.time_step_sec, fn.productivity_weight, fn.energy_cost_weight, fn.carbon_emission_weight,
        fn._productivity_deviation_ref) != (300, .6, .2, .2, 5.):
        raise ValueError("Reward or simulation timestep changed")
    plant = diag.Plant(sim)
    sums, tod, daily, occ, morning_count = Counter(), Counter(), Counter(), Counter(), Counter()
    worst = reward_error = meter_error = 0.
    started = time.monotonic()
    for i in range(steps):
        obs = np.asarray(obs).reshape(-1)
        if not np.isfinite(obs).all():
            raise ValueError(f"Nonfinite observation {key}/{i}")
        tick = round(policy._hour(obs)*12)
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)
        raw = policy.get_action(obs)
        check_action(raw, spec)
        plant.start()
        previous = [plant.sums[m+"_reward_loss"] for m in diag.METERS]
        obs, reward, done, trunc, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        vals = (-float(reward), -.6*rr.normalized_productivity_regret,
                .2*rr.normalized_energy_cost, .2*rr.normalized_carbon_emission)
        if not all(np.isfinite(v) and v >= 0. for v in vals):
            raise ValueError(f"Invalid graded step {key}/{i}")
        total, comfort, energy, carbon = vals
        reward_error = max(reward_error, abs(total-comfort-energy-carbon), abs(reward-rr.agent_reward_value))
        plant.record(fn, info, before, outside, energy+carbon)
        meters = sum(plant.sums[m+"_reward_loss"]-v for m, v in zip(diag.METERS, previous))
        meter_error = max(meter_error, abs(meters-energy-carbon))
        if reward_error >= 1e-6 or meter_error >= 1e-6 or (i+1 < steps and (done or trunc)):
            raise ValueError(f"Invalid paired step {name}/{key}/{i}")
        sums.update(dict(zip(SCORES, vals)))
        for label, first, last in SLICES:
            if first <= tick <= last:
                tod[label] += total
        daily[local.date()] += total
        morning_count[local.date()] += int(7 <= local.hour < 12)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        for z in info.zone_reward_infos.values():
            if z.average_occupancy > 0:
                occ[graded.date()] += z.average_occupancy
                worst = max(worst, z.heating_setpoint_temperature-z.zone_air_temperature,
                            z.zone_air_temperature-z.cooling_setpoint_temperature)
    import pandas as pd
    holidays = [d for d in daily if d.weekday() >= 5 or
                (not occ[d] and (morning_count[d] == 60 or not is_work_day(pd.Timestamp(d))))]
    tod["weekend_or_holiday"] = sum(daily[d] for d in holidays)
    meters, _ = plant.result(steps)
    return dict(variant=name, scenario=key, steps=steps, bounded_action_steps=steps, finite_reward_steps=steps,
                **{k:v/steps for k,v in sums.items()}, **{k:meters[m+"_reward_loss"] for k,m in zip(METERS, diag.METERS)},
                simultaneous_reheat_kwh=meters["simultaneous_reheat_kwh"], worst_dev_k=worst,
                tod={k:v/steps for k,v in tod.items()}, nonworking_dates=sorted(d.isoformat() for d in holidays),
                max_reward_error=reward_error, max_meter_error=meter_error, wall_seconds=time.monotonic()-started)


def smoke():
    from smart_buildings import run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg
    import yaml
    with tempfile.TemporaryDirectory() as tmp:
        building = Path(tmp)/"building.yaml"
        building.write_text(yaml.safe_dump(fg.build_config(900, "phys_smoke", "composite")))
        folder = Path(sg.generate_scenario_from_config(sg.load_scenario_from_parts(str(building), "denver_2", tmp))["output_dir"])
        gin = folder/"config.gin"
        text, count = re.subn(r"^start_timestamp = '[^']+'", "start_timestamp = '2023-02-28 05:00'", gin.read_text(), count=1, flags=re.M)
        if count != 1:
            raise ValueError("Could not set Tuesday smoke start")
        gin.write_text(text)
        return {n:episode(n, "synthetic_tuesday_0500", folder, 24) for n in D_VARIANTS}


def timing():
    from experiments import v6_latency
    from threadpoolctl import threadpool_info, threadpool_limits
    # Both capture and replay read the same policy registry in this dedicated process.
    v6_latency.VARIANTS = VARIANTS
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        if any(p["num_threads"] != 1 for p in pools if p["user_api"] == "blas"):
            raise ValueError("BLAS thread limit failed")
        result = v6_latency.measure(v6_latency.capture())
    return dict(variants=result, zones=40, warmup=24, steps=288, passes=3, measured_steps_per_variant=864,
                seed=900, strip="denver_2", numpy=np.__version__, blas_threads=1, pools=pools,
                interleaved=True, bit_verified_actions=3*312*len(VARIANTS), weight_file_sha256=FILE_SHA,
                runtime="Google Colab high-memory CPU")


def worker(cmd, args):
    require_colab()
    dest = ROOT/"output"
    if cmd == "verify":
        remote.atomic_json(dest/("verification_"+args[0]+".json"), verified_folders())
    elif cmd == "episode":
        name, key = args
        if (name, key) not in JOBS:
            raise ValueError("Unscheduled episode")
        folder = Path(read(ROOT/"folders.json")[key])
        inputs = input_hashes(folder, diag.KIT)
        if inputs != read(ROOT/"provenance.json")["inputs"][key]:
            raise ValueError(f"Episode input mismatch: {key}")
        row = episode(name, key, folder, STEPS)
        row.update(input_sha256=inputs, weight_file_sha256=FILE_SHA, run_id=read(ROOT/"provenance.json")["run_id"],
                   session=os.environ["SB_PHYS_SESSION"])
        remote.atomic_json(dest/row_file(name, key), row)
    elif cmd == "smoke":
        remote.atomic_json(dest/"colab_smoke.json", smoke())
    elif cmd == "latency":
        remote.atomic_json(dest/"colab_latency.json", timing())
    else:
        raise ValueError(cmd)


@contextmanager
def machines(count):
    logs = []
    record = dict(start=time.time(), machines=logs, type="cpu", variant="highmem", usage_before=remote.cli("usage"))
    try:
        for _ in range(count):
            name = "sb011b_"+uuid.uuid4().hex[:9]
            item = dict(name=name)
            logs.append(item)
            item["allocation"] = remote.cli("new", "-s", name, "--high-mem")
            print("Allocated", name, flush=True)
        yield [m["name"] for m in logs]
    finally:
        errors = []
        for item in logs:
            name = item["name"]
            try:
                listing = remote.retry(lambda:remote.cli("sessions"))
                if "allocation" in item or name in listing:
                    item["stop"] = remote.retry(lambda:remote.cli("stop", "-s", name))
            except Exception as exc:
                errors.append(str(exc))
        sessions = remote.retry(lambda:remote.cli("sessions"))
        record.update(sessions=sessions, errors=errors, end=time.time(), usage_after=remote.cli("usage"))
        path = OUT/"compute.json"
        remote.atomic_json(path, [*(read(path) if path.exists() else []), record])
        print(sessions, flush=True)
        if errors or "No active sessions found on server." not in sessions:
            raise RuntimeError(f"Colab shutdown check: {errors}, {sessions}")


def validate(row, name, key, provenance, repro_score):
    from experiments.run_v5_v2_ablate_colab import validate_row
    validate_row(row, provenance["inputs"][key])
    if ((row["variant"], row["scenario"]) != (name,key) or row["run_id"] != provenance["run_id"]
            or row["weight_file_sha256"] != FILE_SHA or set(row["tod"]) != {s[0] for s in SLICES} | {"weekend_or_holiday"}):
        raise ValueError(f"Incompatible episode checkpoint: {name}/{key}")
    if (name, key) == REPRO and abs(row["total_score"]-repro_score) >= 1e-12:
        raise ValueError(f"C2 replay mismatch: {row['total_score']} vs {repro_score}")


def orchestrate():
    remote.COLAB = CLI
    EPISODES.mkdir(parents=True, exist_ok=True)
    inputs, refs = reference_data()
    provenance = dict(files={f:prior.digest(ROOT/f) for f in FILES}, inputs=inputs,
                      archive_sha256=prior.digest(OLD/"ablation_summary.json"))
    provenance["run_id"] = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    path = OUT/"provenance.json"
    if path.exists() and read(path) != provenance:
        raise ValueError("Checkpoint provenance differs from current inputs or deployed source")
    remote.atomic_json(path, provenance)
    pending = []
    for n,k in JOBS:
        file = EPISODES/row_file(n,k)
        if file.exists():
            validate(read(file), n, k, provenance, refs[REPRO]["total_score"])
        else:
            pending.append((n,k))
    needs_latency = not (OUT/"colab_latency.json").exists()
    needs_smoke = not (OUT/"colab_smoke.json").exists()
    if not (pending or needs_latency or needs_smoke):
        return
    # Spread each expensive geometry across hosts, then run the largest geometries early.
    def execute(i, host):
        tasks = pending[i::len(hosts)]
        remote.deploy(host, FILES, [(path, "provenance.json")])
        verify = "verification_"+host+".json"
        prep = f"""
os.environ['SB_PHYS_SESSION'] = {host!r}
(p/'ood10_spec.json').symlink_to(p/{prior.SPEC!r})
run({SELF!r}, 'verify', {host!r})
"""
        preflight = (i == 0 and needs_smoke)
        if preflight:
            prep += f"run({SELF!r}, 'smoke')\n"
        body = prep + f"""
def one(pair):
    run({SELF!r}, 'episode', *pair)
with ThreadPoolExecutor(min(10, len(os.sched_getaffinity(0)))) as pool:
    list(pool.map(one, {tasks!r}))
"""
        bench = i == 0 and needs_latency
        if bench:
            body += f"run({SELF!r}, 'latency')\n"
        prior.launch(host, body)
        expected = {row_file(n,k):(n,k) for n,k in tasks}
        files = [verify, *expected, *(["colab_smoke.json"] if preflight else []), *(["colab_latency.json"] if bench else [])]
        def accept(file):
            obj = read(dest/file)
            if file in expected:
                n, k = expected[file]
                validate(obj, n, k, provenance, refs[REPRO]["total_score"])
            elif file == verify and (obj["inputs"] != inputs or obj["files"] != provenance["files"]):
                raise ValueError("VM verification receipt changed")
            (dest/file).replace((EPISODES if file in expected else OUT)/file)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            dest = Path(tmp)
            remote.monitor(host, files, dest, accept)
    with machines(min(3, max(1, len(pending)))) as hosts:
        remote.distribute(hosts, execute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=["all", "run", "report", "verify", "episode", "smoke", "latency"], default="all")
    parser.add_argument("args", nargs="*")
    opt = parser.parse_args()
    if opt.stage in ("verify", "episode", "smoke", "latency"):
        worker(opt.stage, opt.args)
        return
    if opt.stage in ("all", "run"):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        orchestrate()
    if opt.stage in ("all", "report"):
        from experiments.v6_phys_report import report
        report()


if __name__ == "__main__":
    main()
