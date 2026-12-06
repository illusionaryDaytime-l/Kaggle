"""Run both fixed diagnostic cohorts on high-memory Colab CPUs, then verify and report.

Run with the smart-buildings Python. An existing ood10_spec.json is replayed.
Use --verify-only to validate downloaded data and regenerate the report offline.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from threading import Event
import uuid

from diag_v3_worker import (BUCKETS, METERS, OOD_KEYS, SLOTS, STEPS, TRAIN_KEYS,
                            close, digest, write_json)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "colab_tools"))
import run_colab_eval as colab

OUT = ROOT / "results/v3_diagnostic"
BASE = ROOT / "results/energy_balanced_v3_full"
WORKER = Path(__file__).with_name("diag_v3_worker.py")
POLICY = ROOT / "policies/energy_balanced_v3.py"
REMOTE = "/content/work/"


def command(*args):
    p = subprocess.run([colab.find_colab_bin(), *map(str, args)], capture_output=True, text=True)
    output = (p.stdout + p.stderr).strip()
    if p.returncode:
        raise RuntimeError(f"colab {args[0]} failed ({p.returncode}): {output}")
    return output


def execute(session, code, timeout=120):
    try:
        proc = colab.colab_exec_py(colab.find_colab_bin(), session, code, capture=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{session}: {(exc.stdout or '')[-2000:]} {(exc.stderr or '')[-2000:]}") from exc
    return proc.stdout + proc.stderr


def stop(session):
    for attempt in range(4):
        try:
            if f"[{session}]" not in command("sessions"):
                return
            print(command("stop", "-s", session), flush=True)
        except RuntimeError:
            if attempt == 3:
                raise
        time.sleep(2)
    if f"[{session}]" in command("sessions"):
        raise RuntimeError(f"Session still running: {session}")


def upload(session, source, dest):
    command("upload", "-s", session, source, REMOTE + dest)


def bootstrap(session):
    colab.bootstrap_remote(colab.find_colab_bin(), session)
    upload(session, WORKER, WORKER.name)
    upload(session, POLICY, POLICY.name)


def download(session, name, dest):
    command("download", "-s", session, REMOTE + name, dest)


def run_batch(session, keys, tmp, rows, cancelled):
    # A detached subprocess survives a transient Colab exec connection loss.
    args = ["python3", REMOTE + WORKER.name, "run", *keys]
    code = f"""
import subprocess, sys, pathlib, shlex
p = pathlib.Path('/content/work')
cmd = {args!r}
cmd[0] = sys.executable
script = shlex.join(cmd) + '; echo $? > /content/work/status'
with (p/'diag.log').open('w') as out:
    subprocess.Popen(['bash','-c',script], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
print('DIAG_LAUNCHED')
"""
    if "DIAG_LAUNCHED" not in execute(session, code):
        raise RuntimeError(f"{session}: launch not acknowledged")
    poll = """
import json, pathlib
p=pathlib.Path('/content/work')
log=(p/'diag.log')
with log.open('rb') as f:
    f.seek(max(0,log.stat().st_size-9000))
    lines=f.read().decode(errors='replace').splitlines()
print('DIAG_STATUS='+json.dumps(dict(status=(p/'status').read_text().strip() if (p/'status').exists() else None,
    completed=[f.name for f in (p/'diagnostics').glob('*.json')], tail=lines[-8:])))
"""
    previous = None
    failures = 0
    while not cancelled.is_set():
        try:
            output = execute(session, poll)
            status = json.loads(next(l.split("DIAG_STATUS=",1)[1] for l in output.splitlines() if "DIAG_STATUS=" in l))
            for key in keys:
                name = key.replace("/", "__") + ".json"
                if key not in rows and name in status["completed"]:
                    dest = tmp / name
                    download(session, "diagnostics/"+name, dest)
                    rows[key] = json.loads(dest.read_text())
            failures = 0
        except (RuntimeError, subprocess.CalledProcessError, StopIteration, ValueError) as exc:
            failures += 1
            if failures >= 5:
                raise
            print(session, "retrying status/download", str(exc)[:200], flush=True)
            time.sleep(8)
            continue
        if previous != status["tail"]:
            print(session, *status["tail"], sep="\n", flush=True)
            previous = status["tail"]
        if status["status"] is not None:
            if status["status"] != "0" or any(k not in rows for k in keys):
                raise RuntimeError(f"{session} rollout failed: {status['tail']}")
            return
        cancelled.wait(timeout=45)


def validate(train, ood, spec):
    reference = json.loads((BASE/"meta.json").read_text())
    originals = {r["scenario"]: r for r in reference["scenarios"]}
    deviations = {}
    if len(spec["buildings"]) != 5 or [p["building"]+"/"+p["weather"] for p in spec["pairs"]] != OOD_KEYS:
        raise ValueError("Incorrect frozen benchmark")
    selected = [r["seed"] for r in spec["scan"] if r["valid"] and r["grid_cvs"] <= spec["cv_limit"]][:5]
    if spec["steps"] != STEPS or selected != spec["selected_seeds"] or spec["cv_limit"] not in (450_000, 550_000):
        raise ValueError("Invalid OOD seed selection or horizon")
    for i, seed in enumerate(selected):
        geom = spec["buildings"][f"ood_b{i}"]
        if geom["config"]["seed"] != seed or math.prod(geom["grid_shape"]) != geom["grid_cvs"]:
            raise ValueError(f"Invalid frozen geometry for seed {seed}")
    for p in spec["pairs"]:
        weather_csv = ROOT / "starter-kit/smart_buildings/weather" / p["weather_config"]["weather_csv"]
        if digest(weather_csv) != p["weather_csv_sha256"]:
            raise ValueError(f"Archived and local weather differ for {p['weather']}")
    for cohort, keys in ((train, TRAIN_KEYS), (ood, OOD_KEYS)):
        if [r["scenario"] for r in cohort] != keys:
            raise ValueError("Scenario coverage mismatch")
        for r in cohort:
            k = r["scenario"]
            if r["steps"] != STEPS or r["finite_reward_steps"] != STEPS or r["policy_sha256"] != digest(POLICY):
                raise ValueError(f"{k}: rollout or policy mismatch")
            s = r["score"]
            close(s["total_score"], sum(s[f+"_score"] for f in ("comfort","energy","carbon")), k)
            close(sum(b["step_count"] for b in r["time_of_day"].values()), STEPS, k)
            close(sum(b["total_loss"] for b in r["time_of_day"].values())/STEPS, s["total_score"], k)
            close(sum(r["subsystems"][m+"_reward_loss"] for m in METERS), s["energy_score"]+s["carbon_score"], k)
            for first, second in (("linear", "quadratic"), ("hot", "cold")):
                close(sum(r["comfort"][term+"_comfort_loss"] for term in (first, second)), s["comfort_score"], k)
            for suffix in ("", "_0600_0630", "_1700_1855"):
                eligible = r["comfort"]["comfort_mode_steps"+suffix]
                empty = r["comfort"]["zero_occ_comfort_mode_steps"+suffix]
                if not eligible or not 0 <= empty <= eligible:
                    raise ValueError(f"{k}: invalid comfort-mode denominator {suffix}")
                close(r["comfort"]["pct_comfort_mode_steps_with_zero_occ"+suffix], 100*empty/eligible, k)
            if k in TRAIN_KEYS:
                deviations[k] = abs(s["total_score"] - originals[k]["mean_abs_reward"])
                close(s["total_score"], originals[k]["mean_abs_reward"], k, 1e-5)
            else:
                b = spec["buildings"][k.split("/")[0]]
                if any(r["geometry"][field] != b[field] for field in r["geometry"]) or b["grid_cvs"] > spec["cv_limit"]:
                    raise ValueError(f"{k}: frozen geometry mismatch")
    return deviations


def run(session_count):
    initial = {k: command(k) for k in ("sessions","usage")}
    print(*initial.values(), sep="\n", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = {}
    names = []
    try:
        with tempfile.TemporaryDirectory() as tmpdir, ExitStack() as owned:
            tmp = Path(tmpdir)
            for i in range(session_count):
                name = f"sb_diag{i+1}_{uuid.uuid4().hex[:6]}"
                owned.callback(stop, name)
                try:
                    print(command("new", "-s", name, "--high-mem"), flush=True)
                except RuntimeError as exc:
                    if not names:
                        raise
                    print("Continuing with provisioned sessions.", exc, flush=True)
                    break
                names.append(name)
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                list(pool.map(bootstrap, names))
            spec_path = OUT/"ood10_spec.json"
            if not spec_path.exists():
                code = f"import subprocess,sys\nsubprocess.run([sys.executable,{REMOTE+WORKER.name!r},'prepare'],check=True)\nprint('SPEC_READY')"
                response = execute(names[0], code, timeout=900)
                if "SPEC_READY" not in response:
                    raise RuntimeError(response[-3000:])
                download(names[0], "ood10_spec.json", tmp/"spec.json")
                write_json(spec_path, json.loads((tmp/"spec.json").read_text()))
            spec = json.loads(spec_path.read_text())
            print("Selected seeds", spec["selected_seeds"], flush=True)
            for name in names:
                upload(name, spec_path, "ood10_spec.json")
            # Interleave large and small buildings and split weather twins across VMs.
            ordered = OOD_KEYS + TRAIN_KEYS
            cancelled = Event()
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                futures = {pool.submit(run_batch, name, ordered[i::len(names)], tmp, rows, cancelled): name
                           for i, name in enumerate(names)}
                try:
                    for done in as_completed(futures):
                        done.result()
                        stop(futures[done])
                finally:
                    cancelled.set()
    finally:
        after = {k: command(k) for k in ("sessions", "usage")}
        print(*after.values(), sep="\n", flush=True)
        if any(f"[{name}]" in after["sessions"] for name in names):
            raise RuntimeError("An experiment session is still active after cleanup")
    accounting = dict(before=initial, after=after, elapsed_seconds=round(time.monotonic()-started, 2), sessions=names)
    for file, keys in (("train8", TRAIN_KEYS), ("ood10", OOD_KEYS)):
        write_json(OUT/f"{file}_diagnostics.json", dict(steps=STEPS, scenarios=[rows[k] for k in keys], colab=accounting))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=int, choices=[1,2,3], default=3)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        def terminate(*_):
            raise KeyboardInterrupt("termination requested")
        signal.signal(signal.SIGTERM, terminate)
        run(args.sessions)
    train, ood, spec = [json.loads((OUT / f).read_text()) for f in
                        ("train8_diagnostics.json", "ood10_diagnostics.json", "ood10_spec.json")]
    deltas = validate(train["scenarios"], ood["scenarios"], spec)
    write_json(OUT/"ood_buildings.json", {key: spec[key] for key in
        ("selected_seeds", "cv_limit", "material_rng_seed", "buildings")})
    report(train, ood, spec, deltas)
    print("Verified train8 max absolute difference", max(deltas.values()), "OOD 10 x 8640 finite steps")


def full_training():
    """Read the archived 30 full rollouts and their actual shipped geometry."""
    import numpy as np
    import yaml
    from diag_v3_worker import building_stats
    sys.path.insert(0, str(ROOT / "starter-kit"))
    kit = ROOT / "starter-kit/smart_buildings"
    meta = json.loads((BASE / "meta.json").read_text())
    geometry, scores = {}, []
    for r in meta["scenarios"]:
        key = r["scenario"]
        b = key.split("/")[0]
        summary = json.loads((BASE/key/meta["policy_name"]/"summary.json").read_text())
        n = summary["total_steps"]
        if n != STEPS:
            raise ValueError(f"Archived episode incomplete: {key}")
        if b not in geometry:
            cfg = yaml.safe_load((kit/f"buildings/{b}.yaml").read_text())
            grid = np.load(kit/"training_scenarios"/key/"zone_map.npy", mmap_mode="r")
            geometry[b] = building_stats(cfg, grid, summary["num_zone_temp_features"], summary["num_ahus"])
        scores.append(dict(total_score=r["mean_abs_reward"],
            comfort_score=.6*abs(summary["total_normalized_productivity_regret"])/n,
            energy_score=.2*summary["total_normalized_energy_cost"]/n,
            carbon_score=.2*summary["total_normalized_carbon_emission"]/n))
    return geometry, scores


def report(train, ood, spec, deltas):
    from statistics import mean
    t, o = train["scenarios"], ood["scenarios"]
    tg, archived = full_training()
    lines = ["# V3 physical diagnostics and unseen-building benchmark", ""]
    def para(message):
        lines.extend([message, ""])
    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"]*len(headers)) + "|")
        lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
        lines.append("")
    def label(r):
        return r["scenario"].replace("building_train_", "T").replace("ood_b", "B")
    def num(v, precision=6):
        return "—" if v is None else f"{v:.{precision}f}"
    def avg(rows, key):
        return mean(r[key] for r in rows)
    score_keys = ["total_score", "comfort_score", "energy_score", "carbon_score"]
    cohorts = [archived, [r["score"] for r in t], [r["score"] for r in o]]
    means = [[avg(rows, k) for k in score_keys] for rows in cohorts]
    a, b, c = means
    hidden = .00963
    para(f"V3 averaged **{a[0]:.6f}** across the 30 archived training pairs and **{c[0]:.6f}** on the ten frozen OOD pairs. "
         f"The supplied hidden leaderboard score was **{hidden:.5f}**. Lower loss is better. Each scenario contributes "
         f"8,640 five-minute rewards. The eight selected diagnostic scenarios average {b[0]:.6f}.")
    table(["Cohort", "Score", "Comfort", "Energy", "Carbon"],
          [[name, *map(num, values)] for name,values in zip(
              ["Train 30", "Diagnostic train 8", "OOD 10", "OOD 10 minus train 30"],
              [a,b,c,[x-y for x,y in zip(c,a)]])])
    para("## Training losses by scenario and subsystem")
    para("All score columns are mean loss per simulation step. The last four columns allocate energy and carbon together using the electricity and gas tariffs at each reward timestamp.")
    table(["Building / weather", "Score", "Comfort", "Energy", "Carbon", "Fan", "Chiller", "Pump", "Gas"],
          [[label(r), *[num(r["score"][k]) for k in score_keys],
            *[num(r["subsystems"][m+"_reward_loss"]) for m in METERS]] for r in t] +
          [["Train 8 mean", *map(num,b), *[num(mean(r["subsystems"][m+"_reward_loss"] for r in t)) for m in METERS]]])
    pk = ["blower_elec_kwh","chiller_elec_kwh","pump_elec_kwh","burner_gas_kwh","coil_reheat_kwh",
          "tank_loss_kwh","ventilation_heat_loss_kwh","ventilation_cool_load_kwh","simultaneous_reheat_kwh"]
    table(["30-day kWh", "Fan", "Chiller", "Pump", "Gas", "Coil", "Tank loss", "Vent heat", "Vent cool", "Concurrent reheat"],
          [[label(r), *[num(r["subsystems"][k],1) for k in pk]] for r in t]+
          [["Train 8 sum", *[num(sum(r["subsystems"][k] for r in t),1) for k in pk]]])
    para("Coil heat and tank dissipation are measured inside the applied thermal step. Ventilation is sensible heat exchange with outdoor air using the simulator’s flow-weighted return. These thermal columns overlap the meter accounting. Concurrent reheat counts AHUs with both coil heat and cooling electricity above 10 W in the applied interval.")
    para("## When train losses occur")
    def summarize(keys):
        totals = [sum(r["time_of_day"][k][field] for r in t for k in keys)
                  for field in ("step_count","comfort_loss","energy_carbon_loss","total_loss")]
        n, com, ec, total = totals
        return [int(n), num(com/n), num(ec/n), num(total/(len(t)*STEPS)), num(100*total/(sum(x["score"]["total_score"] for x in t)*STEPS),2)]
    row_labels = ["Weekend / holiday", "19:00–02:00", "02:00–05:00", "05:00–05:50", "05:55", "06:00–07:00",
                  "07:00–12:00", "12:00–17:30", "17:30–18:30", "18:30–18:55 (six actions)"]
    grouped = [[k] for k in BUCKETS if k not in SLOTS]+[SLOTS]
    table(["Local action time", "Steps", "Comfort / bucket step", "Energy+carbon / bucket step",
           "Score contribution", "Share %"], [[k,*summarize(slots)] for k,slots in zip(row_labels,grouped)])
    for window, keys in [("05:00 through 05:55", ["prestart_ramp","step_0555"]),
                         ("17:30 through 18:55", ["late_1730_1830", *SLOTS])]:
        vals = summarize(keys)
        para(f"{window} accounts for {vals[-1]}% of train-8 loss ({vals[-2]} score units).")
    para("Intervals use the action clock. The 05:55 action is graded at 06:00. Weekends and weekdays with zero occupancy through the observed working day are grouped first. Partial boundary days use the occupancy calendar. EOD temperatures are end-of-step room means. Each zone contributes equally within a building.")
    def slot_avg(key, field):
        rows = [r["eod_step_by_step"][key] for r in t]
        return sum(r[field]*r["step_count"] for r in rows if r[field] is not None)/sum(r["step_count"] for r in rows)
    table(["EOD action", "Steps", "Comfort / step", "Energy+carbon / step", "Below 294 K (K)", "Above 297 K (K)"],
          [[k, summarize([k])[0], *[num(slot_avg(k,f),6) for f in
              ("mean_comfort_loss","mean_energy_carbon_loss","mean_zone_delta_below_294_k","mean_zone_delta_above_297_k")]] for k in SLOTS])
    para("## Comfort, control and observed coasting")
    table(["Train pair","Linear","Quadratic","Cold","Hot","Worst occupied dev K","Violation %¹","Zero occupancy %²","06:00–06:25 %²","17:00–18:55 %²"],
          [[label(r), *[num(r["comfort"][k+"_comfort_loss"]) for k in ("linear","quadratic","cold","hot")],
            *[num(r["comfort"][k],2) for k in ("max_occupied_zone_dev_k","pct_occupied_steps_with_any_violation",
                 "pct_comfort_mode_steps_with_zero_occ","pct_comfort_mode_steps_with_zero_occ_0600_0630",
                 "pct_comfort_mode_steps_with_zero_occ_1700_1855")]] for r in t])
    para("¹ Occupied building steps with at least one violating occupied zone. ² Comfort-mode steps graded in that window with zero building occupancy.")
    table(["Train pair", "AHU on / occupied %", "Min pressure %", "Light load %", "Pressure outlier %", "Pump mean / P90 bar",
           "Valve max/mean", "Return MAE / max K", "Reference / ARX MAE K"],
          [[label(r), *[num(100*r["control"][k],1) if r["control"][k] is not None else "—" for k in
             ("ahu_on_frac_occupied","ahu_min_pressure_frac","ahu_light_zone_frac","ahu_pressure_outlier_frac")],
            " / ".join(num(r["control"][k],3) for k in ("pump_dp_mean_when_on","pump_dp_p90_when_on")),
            num(r["control"]["pump_outlier_ratio_mean"],2),
            " / ".join(num(r["control"][k],3) for k in ("t_ret_area_vs_flow_mae_k","t_ret_area_vs_flow_max_k")),
            " / ".join(num(r["control"][k],4) for k in ("obs_1step_ref_mae_k","obs_1step_arx_mae_k"))] for r in t])
    para("AHU occupancy is local to its served zones. Minimum pressure (≤220 Pa), light load (≤2 active terminals), pressure outliers and return-air errors use running AHUs. A pressure outlier exceeds 400 Pa with maximum damper >0.5 and median ≤0.15. Pump metrics use its run status. One-step errors use delayed observed zone temperatures and pre-fit coefficients.")
    worst_return = max(t, key=lambda r:r["control"]["t_ret_area_vs_flow_max_k"])
    total_on = sum(r["control"]["on_ahu_steps"] for r in t)
    light = sum(r["control"]["on_ahu_steps"]*r["control"]["ahu_light_zone_frac"] for r in t)/total_on
    quadratic = sum(r["comfort"]["quadratic_comfort_loss"] for r in t)/sum(r["score"]["comfort_score"] for r in t)
    para(f"The largest return-temperature discrepancy was {worst_return['control']['t_ret_area_vs_flow_max_k']:.2f} K "
         f"in {label(worst_return)}. Across running AHUs, {100*light:.2f}% of steps served at most two active zones. "
         f"Deviations above 5 K accounted for {100*quadratic:.2f}% of train-8 comfort loss.")
    table(["Train pair", "Off windows 5 / 30 / 60 min", "5 min abs ΔT K", "30 min ΔT K", "30 min abs ΔT K", "60 min ΔT K", "60 min abs ΔT K"],
          [[label(r), " / ".join(str(r["coast"][f"dT_{h}min"]["windows"]) for h in (5,30,60)),
            *[num(r["coast"][f"dT_{h}min"][k],3) for h,k in [(5,"mean_abs_k"),(30,"signed_mean_k"),(30,"mean_abs_k"),
                    (60,"signed_mean_k"),(60,"mean_abs_k")]]] for r in t])
    para("Each coast starts at the measured 18:55 room temperatures on an occupied weekday and requires all AHUs to stay off through the indicated horizon. Positive signed changes indicate warming. JSON includes the number with an on-to-off transition, directional drop/rise, extremes and sample counts.")
    para("## Frozen unseen-building benchmark")
    para(f"Seeds {', '.join(map(str,spec['selected_seeds']))} passed the zone-area test and the {spec['cv_limit']:,}-CV cutoff on the actual cropped 2D grid. Geometry uses DEFAULT_RANGES and composite footprints. Six independently stratified material properties use the selected seed list. Each building has two weather strips. All five buildings are new and {sum(not p['seen_in_train30'] for p in spec['pairs'])} of ten strips are absent from training. For V4/V5 replay, retain `ood10_spec.json`. The worker’s `pair_directory` rebuilds each pair on Colab and checks its floor plan, zone map, gin config and weather CSV against the frozen SHA-256 hashes.")
    floors = [g["config"]["floor_plan"]["num_floors"] for g in spec["buildings"].values()]
    para("The selected buildings have " + ", ".join(map(str, floors)) + " floors in seed order. "
         "The CV cutoff changes the geometry distribution and favors smaller grids.")
    table(["Building / weather", "CVs", "U", "C", "Mass ρ", "m²/AHU", "Occ/zone", "Score", "Comfort", "Energy", "Carbon"],
          [[label(r), f"{r['geometry']['grid_cvs']:,}", *[num(r["geometry"][k],2) for k in ("U","C_MJ_m3K","mass_rho")],
            num(r["geometry"]["area_per_ahu"],1), r["geometry"]["occ_per_zone"], *[num(r["score"][k]) for k in score_keys]]
           for r in o])
    table(["Building distribution", "Full train min–max", "OOD min–max"],
          [[name, *["–".join(num(f(l),prec) for f in (min,max)) for l in
            [[g[k] for g in tg.values()],[g[k] for g in spec["buildings"].values()]]]]
           for k,name,prec in (("U","Facade U (W/m²K)",3), ("C_MJ_m3K","Envelope C (MJ/m³K)",3),
             ("mass_rho","Interior mass density (kg/m³)",2),("area_per_ahu","Conditioned area per AHU (m²)",1),
             ("occ_per_zone","Occupants assigned per zone",0),("n_zones","Zone count",0),("n_ahus","AHU count",0),("grid_cvs","2D grid CVs",0))])
    para("## What the benchmark explains about the leaderboard gap")
    para(f"The hidden-minus-train difference is {hidden-a[0]:+.6f}. The measured OOD-minus-train difference is {c[0]-a[0]:+.6f}, with {c[1]-a[1]:+.6f} comfort, {c[2]-a[2]:+.6f} energy and {c[3]-a[3]:+.6f} carbon.")
    para(f"Energy and carbon together explain {100*((c[2]-a[2])+(c[3]-a[3]))/(c[0]-a[0]):.1f}% of the measured increase. "
         f"The stress benchmark exceeds the supplied hidden score by {c[0]-hidden:.6f}.")
    sorted_ood = sorted(o,key=lambda r: r["score"]["total_score"], reverse=True)
    top = sorted_ood[:3]
    para(f"{', '.join(label(r) for r in top)} account for {100*sum(r['score']['total_score'] for r in top)/(10*c[0]):.1f}% of OOD loss. The remaining seven pairs average {mean(r['score']['total_score'] for r in sorted_ood[3:]):.6f}.")
    extremes = []
    for r in top:
        meter = max(METERS, key=lambda m: r["subsystems"][m+"_reward_loss"])
        share = r["subsystems"][meter+"_reward_loss"]/r["score"]["total_score"]
        extremes.append([label(r), num(r["outdoor_k"]["mean"]-273.15,1), meter.title(), num(100*share,1),
                         num(r["subsystems"]["ventilation_heat_loss_kwh"],0), num(r["subsystems"]["ventilation_cool_load_kwh"],0)])
    table(["Highest-loss OOD pairs", "Mean outside °C", "Largest meter", "Meter / score %", "Vent heat kWh", "Vent cool kWh"],extremes)
    table(["OOD loss source", "Mean score contribution", "Share of OOD loss %"],
          [[name,num(value),num(100*value/c[0],1)] for name,value in
           [("Comfort", c[1]), *[(m.title(),mean(r["subsystems"][m+"_reward_loss"] for r in o)) for m in METERS]]])
    paired, paired_meters = [], []
    for p,r in zip(spec["pairs"],o):
        if p["seen_in_train30"]:
            base = next(x for x in t if x["scenario"].split("/")[1] == p["weather"])
            paired.append([p["weather"],label(base),label(r),num(base["score"]["total_score"]),num(r["score"]["total_score"]),
                *[num(r["score"][k]-base["score"][k]) for k in score_keys]])
            paired_meters.append([p["weather"],num(r["geometry"]["area_per_ahu"]-base["geometry"]["area_per_ahu"],1),
                *[num(r["subsystems"][m+"_reward_loss"]-base["subsystems"][m+"_reward_loss"]) for m in METERS]])
    table(["Matched strip", "Train pair", "OOD pair", "Train score", "OOD score", "Δ score", "Δ comfort", "Δ energy", "Δ carbon"],paired)
    table(["Matched strip", "Δ area per AHU (m²)", "Δ fan", "Δ chiller", "Δ pump", "Δ gas"],paired_meters)
    train_max = max(g["area_per_ahu"] for g in tg.values())
    exceeds = sum(g["area_per_ahu"] > train_max for g in spec["buildings"].values())
    para(f"{exceeds} of five OOD buildings serve more floor area per AHU than the training maximum of {train_max:,.0f} m². "
         "The reward normalizes electricity and gas to 80 kW and 205 kW per AHU, respectively. "
         "A larger conditioned area per handler therefore increases the score penalty for the same watts per square metre. "
         "The paired differences also include envelope construction, geometry, controls and occupancy.")
    para("These matched strips isolate the change of building on identical weather. The other eight pairs change building and strip together. The geometry cutoff, five-building sample and deliberately harsh weather mix limit extrapolation. The hidden aggregate alone cannot identify its weather mix, buildings or subsystem losses.")
    para("## Verification and compute")
    para(f"All 18 scenarios supplied 8,640 finite rewards ({18*STEPS:,} total). Every step passed reward and meter reconciliation to 10⁻⁶. "
         f"The maximum absolute score difference against the eight archived scenarios was {max(deltas.values()):.3g} (tolerance 10⁻⁵). "
         f"V3 SHA-256 was `{t[0]['policy_sha256']}`.")
    accounting = train["colab"]
    para(f"Elapsed time including provisioning, transfer and shutdown was {accounting['elapsed_seconds']/60:.1f} minutes on {len(accounting['sessions'])} high-memory CPU VMs. Scenario wall times ranged from {min(r['wall_seconds'] for r in t+o)/60:.1f} to {max(r['wall_seconds'] for r in t+o)/60:.1f} minutes.")
    if "occupancy_replay" in accounting:
        audit = accounting["occupancy_replay"]
        para(f"A separate {audit['elapsed_seconds']/60:.1f}-minute Colab occupancy replay corrected a double timezone conversion "
             "in the initial comfort-mode counters. It matched each original episode’s occupied building steps, occupied AHU "
             "steps and all original window counts before recomputing the percentages with the native schedule clock. "
             "The final account balance includes this replay.")
    for key in ("before","after"):
        para(f"**Colab {key}**")
        para("\n".join(["```text", accounting[key]["sessions"], accounting[key]["usage"], "```"]))
    (OUT/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
