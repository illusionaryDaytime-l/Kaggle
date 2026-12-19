"""Step 1 Colab Orchestrator: Fast 6-Climate Held-Out `Eval-18` + Historical Anchor X-Ray.

Runs 100% on 3 parallel `--high-mem` Google Colab VMs at `max_workers=7` (21 concurrent
workers, <15 GB / 51 GB RAM per VM, ZERO local simulation!):
  1. Builds `eval18_spec.json` (4 SHIPPED_RANGES + 2 DEFAULT_RANGES <= 535k CVs across all 6 climates).
  2. Runs `v9` (LB=0.00900), `v14` (LB=0.00894), and `v15` (LB=0.00894) across all 18 full 30-day
     episodes (`54` episodes total -> ~12–15 min wall-clock!).
  3. Collects full subsystem, holiday/post-holiday, light-AHU duty-cycle opportunity, sibling OA
     steal, 18:55 shutoff, and occupancy recall X-ray metrics; saves `xray_summary.json` and
     stops all Colab VMs in `finally:`.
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

from experiments.run_v9_ablation_colab import episode_fname, launch_bg_job
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm
from experiments.v16_benchmark_spec import EVAL18_KEYS, STEPS_30D


def _safe_wait_bg_job(session: str, tag: str, remote_stage: str, timeout_s: int = 3600) -> str:
    """SSL-blip-immune polling wrapper for detached Colab background jobs."""
    from experiments.v8_colab_utils import cli, retry

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            names = set(cli("ls", "-s", session, remote_stage, timeout=45).splitlines())
        except Exception as exc:  # noqa: BLE001
            print(f"[{session}] transient ls warn ({tag}): {exc}", flush=True)
            time.sleep(12.0)
            continue
        if f"exit_{tag}.code" in names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit_{tag}.code').read_text().strip())",
                    timeout=55,
                ),
                attempts=8,
                delay=4.0,
            ).strip()
            log_txt = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "30",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/log_{tag}.txt').read_text()[-4500:])",
                    timeout=60,
                ),
                attempts=8,
                delay=4.0,
            )
            if rc != "0":
                raise RuntimeError(f"{session} ({tag}) failed rc={rc}:\n{log_txt}")
            return log_txt
        time.sleep(12.0)
    raise TimeoutError(f"{session} ({tag}) timed out")

ANCHORS = [
    ("v9", "energy_balanced_v9", 0.00900),
    ("v14", "energy_balanced_v14", 0.00894),
    ("v15", "energy_balanced_v15", 0.00894),
]

OUT_DIR = ROOT / "results/v16_diagnostic"
EP_DIR = OUT_DIR / "eval18_anchors"
SPEC_LOCAL = OUT_DIR / "eval18_spec.json"

REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib, json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_xray"
OUT_DIR = STAGE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=np.float64)
    if sim._occupancy is None:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
    return out


def eval_one(tag: str, mod_name: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils import conversion_utils

    fname = f"{tag}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    if dest.exists():
        return fname

    folder = bspec.pair_directory_any(scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    mod = importlib.import_module(f"policies.{mod_name}")
    pol_cls = mod.Policy
    t_init0 = time.perf_counter()
    policy = ev.initialize_policy(pol_cls, meta, spec)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    is_v9 = hasattr(policy, "v9_diagnostics")

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)
    n_ahus = len(sim.hvac.air_handler._ahus)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []

    z_tp = z_pred = z_true_emp = a_tp = a_pred = a_true_emp = 0
    never_arr_aft_zh = never_arr_caught_zh = 0
    corr_list = []
    holiday_energy_loss = 0.0
    post_holiday_comfort_loss = 0.0
    normal_weekday_comfort_loss = 0.0
    step_1855_energy_loss = 0.0
    sibling_oa_steal_kwh = 0.0
    sibling_cool_over_kwh = 0.0
    coil_starved_high_p_steps = 0
    prev_day_was_holiday = False
    cur_date = None
    day_is_holiday = False
    day_ever_occ = np.zeros(policy.n_zones, dtype=bool)
    holiday_dates = set()
    post_holiday_dates = set()

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        d_now = local.date()
        if d_now != cur_date:
            if cur_date is not None:
                prev_day_was_holiday = day_is_holiday
            cur_date = d_now
            is_wd = conversion_utils.is_work_day(local)
            is_wknd = local.weekday() >= 5
            day_is_holiday = (not is_wknd) and (not is_wd)
            if day_is_holiday:
                holiday_dates.add(str(d_now))
            if prev_day_was_holiday and is_wd:
                post_holiday_dates.add(str(d_now))
            day_ever_occ[:] = False

        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = float(sim._weather_controller.get_current_temp(ts))
        water_now = float(sim.hvac.hot_water_system.supply_water_temperature_sensor)

        true_occ = get_true_zone_occ(sim, policy) if (360 <= minute < 1140) else None
        if true_occ is not None:
            day_ever_occ |= (true_occ > 0.0)

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if is_v9 and true_occ is not None:
            tsum = float(np.sum(true_occ))
            mocc = policy.v9_hmm.w_slots * policy.n_zones
            if 785 <= minute < 1135 and 1.0 <= tsum <= mocc - 1.0:
                en_est = policy._v9_exp_n_now
                if np.std(true_occ) > 1e-6 and np.std(en_est) > 1e-6:
                    corr_list.append(float(np.corrcoef(true_occ, en_est)[0, 1]))
                emp = true_occ <= 0.0
                z_true_emp += int(np.sum(emp))
                lm = policy._v9_latched_mask
                if np.any(lm):
                    z_pred += int(np.sum(lm))
                    z_tp += int(np.sum(emp & lm))
                na_mask = emp & (~day_ever_occ)
                never_arr_aft_zh += int(np.sum(na_mask))
                never_arr_caught_zh += int(np.sum(na_mask & lm))
                for ai, grp in enumerate(policy.groups):
                    all_emp = bool(np.all(emp[grp]))
                    if all_emp:
                        a_true_emp += 1
                    if policy._v9_ahu_off[ai]:
                        a_pred += 1
                        if all_emp:
                            a_tp += 1

        plant.start()
        validated = ev.validate_action(raw, spec)
        obs, reward, done, truncated, _ = env.step(validated)
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)

        n_on = plant.record(fn, info, before, outside, en + cb)

        # Read exact tapped plant.coils AFTER plant.record (zero mutation!)
        ac = 1207.2
        recirc_t = float(sim.building.temp.mean())
        ahu_by_id = {a.device_id(): a for a in sim.hvac.air_handler._ahus}
        for ai, ahu_id in enumerate(policy.ahu_ids):
            ahu = ahu_by_id.get(ahu_id, sim.hvac.air_handler._ahus[ai] if ai < len(sim.hvac.air_handler._ahus) else None)
            if ahu is None or float(getattr(ahu, "air_flow_rate", 0.0)) <= 1e-6:
                continue
            p_pa = float(getattr(ahu, "supply_air_static_pressure_sensor", 0.0))
            t_sa = float(ahu.get_supply_air_temp(recirc_t, outside))
            if outside < 292.0 and p_pa > 250.0 and water_now < 346.0:
                coil_starved_high_p_steps += 1
            for zi in policy.groups[ai]:
                zid = policy.zone_ids[int(zi)]
                vav = sim.hvac.vavs.get(zid)
                if vav is None:
                    continue
                fl = float(getattr(vav, "flow_rate_demand", 0.0))
                if fl <= 1e-6:
                    continue
                tz = float(before.get(sim.hvac.get_zones_for_vav(zid)[0], recirc_t))
                q_rh = float(plant.coils.get(zid, 0.0))
                q_net = fl * ac * (t_sa - tz) + q_rh
                if outside < 292.0 and q_net < -50.0:
                    sibling_oa_steal_kwh += (-q_net) * (300.0 / 3.6e6)
                elif outside > 297.5 and tz < 294.5 and q_net < -50.0:
                    sibling_cool_over_kwh += (-q_net) * (300.0 / 3.6e6)

        if day_is_holiday:
            holiday_energy_loss += (en + cb)
        elif str(d_now) in post_holiday_dates:
            post_holiday_comfort_loss += c
        elif local.weekday() < 5:
            normal_weekday_comfort_loss += c

        if minute == 1135 and (not day_is_holiday) and local.weekday() < 5:
            step_1855_energy_loss += (en + cb)

        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp),
            info, reward, c, en + cb, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=en, carbon_loss=cb)
        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb

    subsystems, control = plant.result(steps)
    _, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    v9d = policy.v9_diagnostics() if is_v9 else {}
    if is_v9:
        v9d.update(
            aft_corr=float(np.mean(corr_list)) if corr_list else 0.0,
            z_prec=z_tp / max(1, z_pred),
            z_rec=z_tp / max(1, z_true_emp),
            z_pred=z_pred,
            z_fp=int(z_pred - z_tp),
            a_prec=a_tp / max(1, a_pred),
            a_rec=a_tp / max(1, a_true_emp),
            a_pred=a_pred,
            a_true_emp=a_true_emp,
        )

    door_dens = float(np.sum(policy.v9_geom.edge_door_cvs)) / max(1.0, float(policy.n_zones)) if hasattr(policy, "v9_geom") else 0.0
    xray = dict(
        n_zones=int(policy.n_zones),
        n_ahus=int(n_ahus),
        w_slots=int(getattr(getattr(policy, "v9_hmm", None), "w_slots", 0)),
        large_dense=bool(getattr(policy, "_v9_large_dense", False)),
        door_dens=round(door_dens, 3),
        holiday_dates=sorted(holiday_dates),
        post_holiday_dates=sorted(post_holiday_dates),
        holiday_energy_loss=holiday_energy_loss / steps,
        post_holiday_comfort_loss=post_holiday_comfort_loss / steps,
        normal_weekday_comfort_loss=normal_weekday_comfort_loss / steps,
        step_1855_energy_loss=step_1855_energy_loss / steps,
        sibling_oa_steal_kwh=round(sibling_oa_steal_kwh, 2),
        sibling_cool_over_kwh=round(sibling_cool_over_kwh, 2),
        coil_starved_high_p_steps=int(coil_starved_high_p_steps),
        never_arr_aft_zh=int(never_arr_aft_zh),
        never_arr_caught_zh=int(never_arr_caught_zh),
        never_arr_caught_frac=never_arr_caught_zh / max(1, never_arr_aft_zh),
    )

    payload = dict(
        variant=tag,
        module=mod_name,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        policy_init_ms=float(init_ms),
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_p95_ms=float(np.percentile(arr_ms, 95)),
        policy_max_ms=float(np.max(arr_ms)),
        v9_diag=v9d,
        xray=xray,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    plan = json.loads(Path(sys.argv[1]).read_text())
    if plan.get("prepare_spec_only"):
        spec = bspec.prepare_eval18_on_colab()
        print("SPEC_PREPARED", json.dumps({
            k: {f: v[f] for f in ("seed", "source", "num_floors", "n_zones", "n_ahus", "grid_cvs", "occ_per_zone", "area_m2")}
            for k, v in spec["buildings"].items()
        }), flush=True)
        return

    tasks = plan["tasks"]
    steps = int(plan["steps"])
    for sc in sorted({sc for _, _, sc in tasks}):
        bspec.pair_directory_any(sc)

    max_w = int(plan.get("max_workers", 7))
    workers = min(len(tasks), max(1, min(max_w, os.cpu_count() or 7)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, tag, mod, sc, steps): (tag, sc) for tag, mod, sc in tasks}
        for fut in as_completed(futs):
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            x = d["xray"]
            print(
                f"DONE {d['variant']:4s} {d['scenario']:24s} tot={d['score']['total_score']:.6f} "
                f"cm={d['score']['comfort_score']:.5f} z={x['n_zones']:3d} ld={int(x['large_dense'])} "
                f"ms={d['policy_mean_ms']:.1f}(p95={d['policy_p95_ms']:.1f})",
                flush=True,
            )
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    keep_policies = {
        "__init__.py",
        "energy_balanced_v9.py",
        "energy_balanced_v14.py",
        "energy_balanced_v15.py",
    }
    keep_exps = {
        "__init__.py",
        "diag_v3_worker.py",
        "v16_benchmark_spec.py",
    }
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(keep_policies):
            p = ROOT / "policies" / name
            if p.exists():
                zf.write(p, f"policies/{name}")
        for name in sorted(keep_exps):
            p = ROOT / "experiments" / name
            if p.exists():
                zf.write(p, f"experiments/{name}")
        for rel, arc in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "eval18_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "results/v16_diagnostic/eval18_spec.json"),
        ):
            ep = ROOT / rel
            if ep.exists():
                zf.write(ep, arc)
        zf.writestr("v16_xray/worker.py", worker_src)


def _summarize_and_save() -> None:
    spec = json.loads(SPEC_LOCAL.read_text())
    by_tag: dict[str, dict[str, dict]] = {tag: {} for tag, _, _ in ANCHORS}
    for tag, _, _ in ANCHORS:
        for sc in EVAL18_KEYS:
            p = EP_DIR / episode_fname(tag, sc)
            if p.exists():
                by_tag[tag][sc] = json.loads(p.read_text())

    summary = {"buildings": {}, "anchors": {}, "v15_xray_breakdown": {}}
    for bname, binfo in spec["buildings"].items():
        summary["buildings"][bname] = {
            k: binfo[k]
            for k in ("seed", "source", "num_floors", "n_zones", "n_ahus", "grid_cvs", "occ_per_zone", "area_m2", "U", "C_MJ_m3K")
        }

    print("\n=== Eval-18 (6-Station Held-Out) Historical Anchor Calibration (30d = 8,640 steps) ===", flush=True)
    for tag, mod_name, lb in ANCHORS:
        eps = by_tag[tag]
        if not eps:
            continue
        tot = fmean(d["score"]["total_score"] for d in eps.values())
        cm = fmean(d["score"]["comfort_score"] for d in eps.values())
        ld_eps = [d for d in eps.values() if d["xray"]["large_dense"]]
        sm_eps = [d for d in eps.values() if not d["xray"]["large_dense"]]
        ld_tot = fmean(d["score"]["total_score"] for d in ld_eps) if ld_eps else 0.0
        sm_tot = fmean(d["score"]["total_score"] for d in sm_eps) if sm_eps else 0.0
        subs = {k: fmean(d["subsystems"][f"{k}_reward_loss"] for d in eps.values()) for k in ("burner", "chiller", "blower", "pump")}
        subs["comfort"] = cm
        summary["anchors"][tag] = dict(
            kaggle_lb=lb,
            n_eps=len(eps),
            eval18_total=tot,
            large_dense_count=len(ld_eps),
            large_dense_total=ld_tot,
            small_total=sm_tot,
            subsystems=subs,
            mean_ms=fmean(d["policy_mean_ms"] for d in eps.values()),
            max_p95_ms=max(d["policy_p95_ms"] for d in eps.values()),
        )
        print(
            f"  {tag:4s} | LB={lb:.5f} | Eval-18={tot:.6f} "
            f"(LD[{len(ld_eps)}]={ld_tot:.6f}, SM[{len(sm_eps)}]={sm_tot:.6f}) | "
            f"gas={subs['burner']*1e5:.1f} ch={subs['chiller']*1e5:.1f} fan={subs['blower']*1e5:.1f} "
            f"pm={subs['pump']*1e5:.1f} cm={cm*1e5:.1f} (e-5) | p95max={summary['anchors'][tag]['max_p95_ms']:.1f}ms",
            flush=True,
        )

    if len(by_tag["v15"]) == len(EVAL18_KEYS):
        v15_eps = list(by_tag["v15"].values())
        v15_x = dict(
            large_dense_frac=sum(1 for d in v15_eps if d["xray"]["large_dense"]) / len(v15_eps),
            post_holiday_comfort_e5=fmean(d["xray"]["post_holiday_comfort_loss"] for d in v15_eps) * 1e5,
            normal_weekday_comfort_e5=fmean(d["xray"]["normal_weekday_comfort_loss"] for d in v15_eps) * 1e5,
            holiday_energy_e5=fmean(d["xray"]["holiday_energy_loss"] for d in v15_eps) * 1e5,
            step_1855_energy_e5=fmean(d["xray"]["step_1855_energy_loss"] for d in v15_eps) * 1e5,
            mean_vent_heat_kwh=fmean(d["subsystems"]["ventilation_heat_loss_kwh"] for d in v15_eps),
            mean_vent_cool_kwh=fmean(d["subsystems"]["ventilation_cool_load_kwh"] for d in v15_eps),
            mean_coil_reheat_kwh=fmean(d["subsystems"]["coil_reheat_kwh"] for d in v15_eps),
            mean_min_p_frac=fmean(d["control"].get("minimum_pressure_fraction") or 0.0 for d in v15_eps),
            mean_light_ahu_frac=fmean(d["control"].get("light_ahu_fraction") or 0.0 for d in v15_eps),
            mean_sibling_oa_steal_kwh=fmean(d["xray"]["sibling_oa_steal_kwh"] for d in v15_eps),
            mean_sibling_cool_over_kwh=fmean(d["xray"]["sibling_cool_over_kwh"] for d in v15_eps),
            mean_z_rec_all=fmean(d["v9_diag"].get("z_rec", 0.0) for d in v15_eps),
            mean_a_rec_all=fmean(d["v9_diag"].get("a_rec", 0.0) for d in v15_eps),
            never_arr_caught_frac=fmean(d["xray"]["never_arr_caught_frac"] for d in v15_eps),
            per_episode={
                sc: {
                    "v9": by_tag["v9"][sc]["score"]["total_score"] if sc in by_tag["v9"] else None,
                    "v14": by_tag["v14"][sc]["score"]["total_score"] if sc in by_tag["v14"] else None,
                    "v15": by_tag["v15"][sc]["score"]["total_score"],
                    "v15_cm": by_tag["v15"][sc]["score"]["comfort_score"],
                    "v15_post_hol_cm": by_tag["v15"][sc]["xray"]["post_holiday_comfort_loss"],
                    "v15_1855_e5": by_tag["v15"][sc]["xray"]["step_1855_energy_loss"] * 1e5,
                    "vent_heat_kwh": by_tag["v15"][sc]["subsystems"]["ventilation_heat_loss_kwh"],
                    "coil_kwh": by_tag["v15"][sc]["subsystems"]["coil_reheat_kwh"],
                    "oa_steal_kwh": by_tag["v15"][sc]["xray"]["sibling_oa_steal_kwh"],
                    "n_zones": by_tag["v15"][sc]["xray"]["n_zones"],
                    "ld": by_tag["v15"][sc]["xray"]["large_dense"],
                }
                for sc in EVAL18_KEYS
            },
        )
        summary["v15_xray_breakdown"] = v15_x
        print("\n=== V15 X-Ray Opportunity Summary on Eval-18 ===", flush=True)
        for k, v in v15_x.items():
            if k != "per_episode":
                print(f"  {k:32s}: {v}", flush=True)

    (OUT_DIR / "xray_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved summary -> {OUT_DIR / 'xray_summary.json'}", flush=True)


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    compile(REMOTE_WORKER, "v16_xray_worker.py", "exec")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EP_DIR.mkdir(parents=True, exist_ok=True)

    pending = [
        (tag, mod, sc)
        for tag, mod, _ in ANCHORS
        for sc in EVAL18_KEYS
        if not (EP_DIR / episode_fname(tag, sc)).exists()
    ]
    need_spec = not SPEC_LOCAL.exists()
    print(f"[plan] need_spec={need_spec} | pending Eval-18 anchor episodes={len(pending)}/{len(ANCHORS)*len(EVAL18_KEYS)}", flush=True)

    if not pending and not need_spec:
        _summarize_and_save()
        return

    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_xray"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = 3
        for i in range(n_vms):
            sname = f"sbv16e_{run_tag}_{i+1}"
            attempted.append(sname)
            print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
            active.append(sname)
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_xray_bundle.zip"
            _bundle_zip(zpath, REMOTE_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_xray_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            if need_spec:
                s0 = active[0]
                launch_bg_job(s0, {"prepare_spec_only": True}, "spec", remote_stage)
                log_s = _safe_wait_bg_job(s0, "spec", remote_stage, timeout_s=600)
                print(f"[{s0}] spec log:\n{log_s[-1200:]}", flush=True)
                retry(lambda: cli("download", "-s", s0, "/content/work/eval18_spec.json", SPEC_LOCAL, timeout=90), attempts=8, delay=3.0)
                for sn in active[1:]:
                    retry(lambda s=sn: cli("upload", "-s", s, SPEC_LOCAL, "/content/work/eval18_spec.json", timeout=90), attempts=8, delay=3.0)

            spec = json.loads(SPEC_LOCAL.read_text())
            b_cvs = {bn: bi["grid_cvs"] for bn, bi in spec["buildings"].items()}
            print("\n=== Eval-18 Held-Out Buildings (4 Shipped-Range + 2 Medium Default) ===", flush=True)
            for bn, bi in spec["buildings"].items():
                print(
                    f"  {bn}: seed={bi['seed']} src={bi['source']:14s} floors={bi['num_floors']} zones={bi['n_zones']:3d} "
                    f"ahus={bi['n_ahus']:2d} occ/z={bi['occ_per_zone']} cvs={bi['grid_cvs']:,d} area={bi['area_m2']:.0f}m2",
                    flush=True,
                )

            pending.sort(key=lambda item: (-b_cvs.get(item[2].split("/")[0], 300000), item[2], item[0]))
            shards: list[list[tuple[str, str, str]]] = [[] for _ in active]
            for idx, item in enumerate(pending):
                shards[idx % len(active)].append(item)

            for sn, shard in zip(active, shards):
                if shard:
                    print(f"[{sn}] launching {len(shard)} 30d episodes (max_workers=5)", flush=True)
                    launch_bg_job(sn, {"tasks": shard, "steps": STEPS_30D, "max_workers": 5}, "run", remote_stage)

            def _wait_and_fetch(sn: str, shard: list[tuple[str, str, str]]) -> None:
                if not shard:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=3600)
                print(f"[{sn}] completed {len(shard)} eps. Tail:\n{log_txt[-1200:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_xray/out'); "
                    "z = Path('/content/work/v16_xray/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"out_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_xray/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(EP_DIR)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_and_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        print(f"\n[done] All Eval-18 anchor runs finished in {(time.monotonic()-t0)/60.0:.1f} min", flush=True)
        _summarize_and_save()
    finally:
        for sn in attempted:
            try:
                retry(lambda s=sn: stop_session(s), attempts=8, delay=5.0)
                print(f"[cleanup] stopped {sn}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[cleanup] warn stopping {sn}: {exc}", flush=True)
        try:
            print("[after]", retry(account, attempts=6, delay=4.0), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[after] warn: {exc}", flush=True)


if __name__ == "__main__":
    main()
