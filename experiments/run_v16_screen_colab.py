"""Fast 10-Day (`2,880`-Step) Colab Ablation Runner on `Screen-14` (3 VMs x 7 workers = 21 concurrent).

Evaluates any subset of candidate policy classes head-to-head against `energy_balanced_v15`
across all 14 `Screen-14` scenarios (8 Eval-18 across all 6 climates + 4 OD10 + 2 Train-30).
100% Colab simulation / 0% local simulation. Always stops all Colab VMs in `finally:`.

Usage:
  /home/l/miniconda3/envs/smart-buildings/bin/python -u experiments/run_v16_screen_colab.py \
      --batch b1 --variants v15,P1a,P1b,P2
"""
from __future__ import annotations

import argparse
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
from experiments.v16_benchmark_spec import SCREEN14_KEYS, STEPS_10D


def _sync_remote_out(session: str, remote_stage: str, ep_dir: Path, tmp_dir: Path) -> int:
    """Incrementally pull completed JSONs from remote out/ into local ep_dir."""
    from experiments.v8_colab_utils import cli

    zip_cmd = (
        f"import zipfile; from pathlib import Path; "
        f"out = Path('{remote_stage}/out'); "
        f"files = sorted(out.glob('*.json')) if out.exists() else []; "
        f"z = Path('{remote_stage}/out_inc.zip'); "
        f"zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
        f"[zf.write(p, p.name) for p in files]; "
        f"zf.close(); print('INC_OK', len(files))"
    )
    res = cli("exec", "-s", session, "--timeout", "45", code=zip_cmd, timeout=75)
    if "INC_OK 0" in res or "INC_OK" not in res:
        return 0
    local_zip = tmp_dir / f"inc_{session}.zip"
    cli("download", "-s", session, f"{remote_stage}/out_inc.zip", local_zip, timeout=120)
    added = 0
    with zipfile.ZipFile(local_zip) as zf:
        for name in zf.namelist():
            dest = ep_dir / name
            if not dest.exists():
                zf.extract(name, ep_dir)
                added += 1
    return added


def _safe_wait_bg_job(
    session: str,
    tag: str,
    remote_stage: str,
    timeout_s: int = 3600,
    ep_dir: Path | None = None,
    tmp_dir: Path | None = None,
) -> str:
    """SSL-blip-immune polling wrapper for detached Colab background jobs."""
    from experiments.v8_colab_utils import cli, retry

    deadline = time.monotonic() + timeout_s
    last_sync = time.monotonic()
    consec_err = 0
    while time.monotonic() < deadline:
        try:
            names = set(cli("ls", "-s", session, remote_stage, timeout=45).splitlines())
            consec_err = 0
        except Exception as exc:  # noqa: BLE001
            consec_err += 1
            print(f"[{session}] transient ls warn #{consec_err} ({tag}): {exc}", flush=True)
            if consec_err % 3 == 0:
                try:
                    cli("sessions", timeout=45)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(15.0)
            continue
        if ep_dir is not None and tmp_dir is not None and (time.monotonic() - last_sync) >= 180.0:
            last_sync = time.monotonic()
            try:
                n_new = _sync_remote_out(session, remote_stage, ep_dir, tmp_dir)
                if n_new > 0:
                    print(f"[{session}] incremental sync saved +{n_new} JSONs to cache", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{session}] incremental sync warn: {exc}", flush=True)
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

# Registry of candidate variants: tag -> (module_path, class_name)
VARIANT_REGISTRY: dict[str, tuple[str, str]] = {
    "v15": ("policies.energy_balanced_v15", "ThermoBalanceV15Policy"),
    "v15_nm": ("experiments.v16_m0_univ_holiday", "V16V15NoMemPolicy"),
    "P1a": ("experiments.v16_p1_pulse", "V16P1PulsePolicy"),
    "P1b": ("experiments.v16_p1_pulse", "V16P1DeepPulsePolicy"),
    "P2": ("experiments.v16_p2_mpc", "V16P2MpcPlantPolicy"),
    "P3": ("experiments.v16_p3_holiday", "V16P3HolidaySoakPolicy"),
    "P4": ("experiments.v16_p4_large_occ", "V16P4LargeOccPolicy"),
    "P5": ("experiments.v16_p5_pde_mpc", "V16P5PdeMpcPolicy"),
    "M0": ("experiments.v16_m0_univ_holiday", "V16M0UnivHolidayPolicy"),
    "M0_nm": ("experiments.v16_m0_univ_holiday", "V16M0NoMemPolicy"),
    "M1": ("experiments.v16_m1_exact_plant", "V16M1ExactPlantPolicy"),
    "M1_nm": ("experiments.v16_m1_exact_plant", "V16M1NoMemPolicy"),
    "M2": ("experiments.v16_m2_pde_shooting_mpc", "V16M2PdeShootingMpcPolicy"),
    "M2_nm": ("experiments.v16_m2_pde_shooting_mpc", "V16M2NoMemPolicy"),
    "M3": ("experiments.v16_m3_clean_surgical", "V16M3CleanSurgicalPolicy"),
    "M3_nm": ("experiments.v16_m3_clean_surgical", "V16M3NoMemPolicy"),
    "M4": ("experiments.v16_m4_kkt_zone_alloc", "V16M4KktZoneAllocPolicy"),
    "M4_nm": ("experiments.v16_m4_kkt_zone_alloc", "V16M4NoMemPolicy"),
    "M123": ("experiments.v16_m123_synth", "V16M123SynthPolicy"),
    "M123_nm": ("experiments.v16_m123_synth", "V16M123NoMemPolicy"),
    "M1234": ("experiments.v16_m123_synth", "V16M1234SynthPolicy"),
    "M1234_nm": ("experiments.v16_m123_synth", "V16M1234NoMemPolicy"),
    "V16Cand": ("experiments.v16_synth", "ThermoBalanceV16CandidatePolicy"),
    "V16Cand_nm": ("experiments.v16_synth", "ThermoBalanceV16CandidateNoMemPolicy"),
    "O1_nm": ("experiments.v16_oracle_probes", "V16O1AftCausalOccNoMemPolicy"),
    "O2_nm": ("experiments.v16_oracle_probes", "V16O2AllDayCausalOccNoMemPolicy"),
    "C1_nm": ("experiments.v16_oracle_probes", "V16C1FullDayBPNoMemPolicy"),
    "C2_nm": ("experiments.v16_oracle_probes", "V16C2CoolPulseTouNoMemPolicy"),
    "C3_nm": ("experiments.v16_oracle_probes", "V16C3HeatPulseBoilerNoMemPolicy"),
    "O1p_nm": ("experiments.v16_phase3b_breakthrough", "V16O1PureAftOccNoMemPolicy"),
    "O2hp_nm": ("experiments.v16_phase3b_breakthrough", "V16O2PureHeatAllDayOccNoMemPolicy"),
    "D1_nm": ("experiments.v16_phase3b_breakthrough", "V16D1V8GemsNoMemPolicy"),
    "D2_nm": ("experiments.v16_phase3b_breakthrough", "V16D2AftCoolBellmanNoMemPolicy"),
    "D3_nm": ("experiments.v16_phase3b_breakthrough", "V16D3MasterCausalNoMemPolicy"),
    "B0_nm": ("experiments.v16_phase4_breakthrough", "V16B0BankedNoMemPolicy"),
    "F1_nm": ("experiments.v16_phase4_breakthrough", "V16F1BellmanVentCoastNoMemPolicy"),
    "F2_nm": ("experiments.v16_phase4_breakthrough", "V16F2DualPrestartNoMemPolicy"),
    "F3_nm": ("experiments.v16_phase4_breakthrough", "V16F3ActuatorBleedOptNoMemPolicy"),
    "F4_nm": ("experiments.v16_phase4_breakthrough", "V16F4CoolTouFlushNoMemPolicy"),
    "F1234_nm": ("experiments.v16_phase4_breakthrough", "V16F1234SynthNoMemPolicy"),
    "W1_nm": ("experiments.v16_phase4_breakthrough", "V16W1MarginProbeNoMemPolicy"),
    "G1_nm": ("experiments.v16_phase4b_methods", "V16G1OptimalEconFlushNoMemPolicy"),
    "G2_nm": ("experiments.v16_phase4b_methods", "V16G2RetentionCoolTouNoMemPolicy"),
    "G3_nm": ("experiments.v16_phase4b_methods", "V16G3WinterPrestartDeplNoMemPolicy"),
    "G4_nm": ("experiments.v16_phase4b_methods", "V16G4CleanCoolSatHydNoMemPolicy"),
    "G1234_nm": ("experiments.v16_phase4b_methods", "V16G1234SynthNoMemPolicy"),
    "H1_nm": ("experiments.v16_phase5_breakthrough", "V16H1OptimalEconCoolPreNoMemPolicy"),
    "H2_nm": ("experiments.v16_phase5_breakthrough", "V16H2CleanWinterPrestartNoMemPolicy"),
    "H3_nm": ("experiments.v16_phase5_breakthrough", "V16H3FixedFlowNeuralStrobeNoMemPolicy"),
    "H4_nm": ("experiments.v16_phase5_breakthrough", "V16H4AfternoonBandNeuralMpcNoMemPolicy"),
    "H1234_nm": ("experiments.v16_phase5_breakthrough", "V16H1234SynthNoMemPolicy"),
    "J0_nm": ("experiments.v16_phase5b_breakthrough", "V16J0CleanEconBaseNoMemPolicy"),
    "J1_nm": ("experiments.v16_phase5b_breakthrough", "V16J1DualPinchStrobeNoMemPolicy"),
    "J2_nm": ("experiments.v16_phase5b_breakthrough", "V16J2CapFloorLatchedPrestartNoMemPolicy"),
    "J3_nm": ("experiments.v16_phase5b_breakthrough", "V16J3FlowCapKktPolishNoMemPolicy"),
    "J123_nm": ("experiments.v16_phase5b_breakthrough", "V16J123SynthNoMemPolicy"),
    "K0_nm": ("experiments.v16_phase6a_paradigms", "V16K0CleanEconPolishNoMemPolicy"),
    "K1_nm": ("experiments.v16_phase6a_paradigms", "V16K1AnalyticalDutyCycleNoMemPolicy"),
    "K2_nm": ("experiments.v16_phase6a_paradigms", "V16K2SurgicalWinterPrestartPrioNoMemPolicy"),
    "K3_nm": ("experiments.v16_phase6a_paradigms", "V16K3UnifiedTouPlantMpcNoMemPolicy"),
    "K4_nm": ("experiments.v16_phase6a_paradigms", "V16K4FirstLawVentP200NoMemPolicy"),
    "K1234_nm": ("experiments.v16_phase6a_paradigms", "V16K1234SynthNoMemPolicy"),
    "L0_nm": ("experiments.v16_phase6b_headroom", "V16L0CleanG1BaseNoMemPolicy"),
    "L1_nm": ("experiments.v16_phase6b_headroom", "V16L1DeadbandHysteresisDutyNoMemPolicy"),
    "L2_nm": ("experiments.v16_phase6b_headroom", "V16L2NoEarlyBounceMornPrioNoMemPolicy"),
    "L3_nm": ("experiments.v16_phase6b_headroom", "V16L3FirstLawVentKappaCalNoMemPolicy"),
    "L4_nm": ("experiments.v16_phase6b_headroom", "V16L4AllClimateBoilerDrainTouNoMemPolicy"),
    "L1234_nm": ("experiments.v16_phase6b_headroom", "V16L1234SynthNoMemPolicy"),
    "N0_nm": ("experiments.v16_phase6c_breakthrough", "V16C0PureG1L2BaseNoMemPolicy"),
    "N1a_nm": ("experiments.v16_phase6c_breakthrough", "V16C1aFirstLawPrestartROINoMemPolicy"),
    "N1b_nm": ("experiments.v16_phase6c_breakthrough", "V16C1bFirstLawPrestartROIStrongNoMemPolicy"),
    "N1c_nm": ("experiments.v16_phase6c_breakthrough", "V16C1cFirstLawPrestartROIDeepNoMemPolicy"),
    "N2_nm": ("experiments.v16_phase6c_breakthrough", "V16C2SunkFanMornCoolContNoMemPolicy"),
    "N3_nm": ("experiments.v16_phase6c_breakthrough", "V16C3UniversalBayesAhuNoMemPolicy"),
    "N123_nm": ("experiments.v16_phase6c_breakthrough", "V16C123SynthNoMemPolicy"),
    "R1_nm": ("experiments.v16_phase8_paradigm", "V16R1CoolPreTouCleanNoMemPolicy"),
    "R2_nm": ("experiments.v16_phase8_paradigm", "V16R2NeighborAssistNoMemPolicy"),
    "R3_nm": ("experiments.v16_phase8_paradigm", "V16R3TankAwareWinterCapNoMemPolicy"),
    "R12_nm": ("experiments.v16_phase8_paradigm", "V16R12SynthNoMemPolicy"),
    "R13_nm": ("experiments.v16_phase8_paradigm", "V16R13SynthNoMemPolicy"),
    "R123_nm": ("experiments.v16_phase8_paradigm", "V16R123SynthNoMemPolicy"),
}

REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib, json, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))
STAGE = WORK / "v16_screen"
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


def get_causal_prev_zone_occ_readonly(sim, policy) -> np.ndarray:
    out = np.zeros(policy.n_zones, dtype=np.float64)
    occ_obj = getattr(sim, "_occupancy", None)
    zmap = getattr(occ_obj, "_zone_occupants", None) if occ_obj is not None else None
    if not zmap:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        zlist = zmap.get(rname, ())
        out[i] = float(sum(1 for o in zlist if getattr(getattr(o, "_occupancy_state", None), "name", "") == "WORK"))
    return out


def eval_one(tag: str, mod_path: str, cls_name: str, scenario: str, steps: int) -> str:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    from experiments import diag_v3_worker as diag
    from experiments import v16_benchmark_spec as bspec
    diag.remote_setup()
    from smart_buildings import evaluate as ev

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

    mod = importlib.import_module(mod_path)
    pol_cls = getattr(mod, cls_name)
    policy = ev.initialize_policy(pol_cls, meta, spec)
    is_v9 = hasattr(policy, "v9_diagnostics")

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []
    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0
    buckets = {k: [0.0, 0.0] for k in ("pre_00_05", "pre_05_06", "morn_06_09", "mid_09_13", "aft_13_18", "eod_18_19", "night_other")}
    ahu_on_occ_sum = 0.0
    ahu_occ_steps = 0
    prefit_err_sum = 0.0
    prefit_err_n = 0

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = float(sim._weather_controller.get_current_temp(ts))
        if getattr(policy, "NEEDS_ORACLE_OCC", False):
            policy._oracle_causal_occ_prev = get_causal_prev_zone_occ_readonly(sim, policy) if (360 <= minute < 1140) else None

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        true_occ = get_true_zone_occ(sim, policy) if (is_v9 and 780 <= minute < 1135) else None
        if is_v9 and true_occ is not None:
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
        val_act = ev.validate_action(raw, spec)
        obs, reward, done, truncated, _ = env.step(val_act)
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)
        plant.record(fn, info, before, outside, en + cb)
        total_loss += tot; comfort_loss += c; energy_loss += en; carbon_loss += cb

        if 0 <= minute < 300:
            bk = "pre_00_05"
        elif 300 <= minute < 360:
            bk = "pre_05_06"
        elif 360 <= minute < 540:
            bk = "morn_06_09"
        elif 540 <= minute < 780:
            bk = "mid_09_13"
        elif 780 <= minute < 1080:
            bk = "aft_13_18"
        elif 1080 <= minute < 1140:
            bk = "eod_18_19"
        else:
            bk = "night_other"
        buckets[bk][0] += tot
        buckets[bk][1] += c
        if 360 <= minute < 1130 and local.weekday() < 5:
            da = np.asarray(val_act["discrete_action"], dtype=float)
            if da.size >= policy.num_ahus:
                ahu_on_occ_sum += float(np.mean(da[: policy.num_ahus]))
                ahu_occ_steps += 1
        pe = getattr(policy, "prefit_err", None)
        if pe is not None and 360 <= minute < 1140:
            prefit_err_sum += float(np.mean(pe))
            prefit_err_n += 1

    subsystems, control = plant.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    v9d = policy.v9_diagnostics() if is_v9 else {}
    if is_v9:
        v9d.update(
            z_prec=z_tp / max(1, z_pred),
            z_rec=z_tp / max(1, z_true_emp),
            z_fp=int(z_pred - z_tp),
            a_prec=a_tp / max(1, a_pred),
            a_pred=a_pred,
        )

    payload = dict(
        variant=tag,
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
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_p95_ms=float(np.percentile(arr_ms, 95)),
        policy_max_ms=float(np.max(arr_ms)),
        v9_diag=v9d,
        p4_xray=dict(
            buckets_e5={k: [round(v[0] / steps * 1e5, 3), round(v[1] / steps * 1e5, 3)] for k, v in buckets.items()},
            ahu_on_occ_frac=round(ahu_on_occ_sum / max(1, ahu_occ_steps), 4),
            mean_prefit_err_k=round(prefit_err_sum / max(1, prefit_err_n), 5),
        ),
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
    tasks = plan["tasks"]
    steps = int(plan["steps"])
    for sc in sorted({sc for _, _, _, sc in tasks}):
        bspec.pair_directory_any(sc)
    max_w = int(plan.get("max_workers", 7))
    workers = min(len(tasks), max(1, min(max_w, os.cpu_count() or 7)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, t, m, c, sc, steps): (t, sc) for t, m, c, sc in tasks}
        errs = []
        for fut in as_completed(futs):
            t_tag, sc_k = futs[fut]
            try:
                fname = fut.result()
            except Exception as exc:  # noqa: BLE001
                import traceback
                print(f"ERR  {t_tag:8s} {sc_k:28s}: {exc}\n{traceback.format_exc()}", flush=True)
                errs.append((t_tag, sc_k, str(exc)))
                continue
            d = json.loads((OUT_DIR / fname).read_text())
            print(
                f"DONE {d['variant']:8s} {d['scenario']:28s} tot={d['score']['total_score']:.6f} "
                f"cm={d['score']['comfort_score']:.5f} ms={d['policy_mean_ms']:.1f}(p95={d['policy_p95_ms']:.1f})",
                flush=True,
            )
    if errs:
        raise RuntimeError(f"{len(errs)} tasks failed: {errs[:3]}")
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in ("policies/__init__.py", "policies/energy_balanced_v15.py"):
            fp = ROOT / p
            if fp.exists():
                zf.write(fp, p)
        for p in sorted((ROOT / "experiments").glob("v16_*.py")):
            zf.write(p, f"experiments/{p.name}")
        for name in ("__init__.py", "diag_v3_worker.py"):
            fp = ROOT / "experiments" / name
            if fp.exists():
                zf.write(fp, f"experiments/{name}")
        for rel, arc in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "eval18_spec.json"),
            ("results/v16_diagnostic/eval18_spec.json", "results/v16_diagnostic/eval18_spec.json"),
        ):
            ep = ROOT / rel
            if ep.exists():
                zf.write(ep, arc)
        zf.writestr("v16_screen/worker.py", worker_src)


def _report(out_dir: Path, ep_dir: Path, variants: list[str], scenarios: list[str], steps: int, ref_variant: str = "v15") -> None:
    ref = {}
    for sc in scenarios:
        p = ep_dir / episode_fname(ref_variant, sc)
        if p.exists():
            ref[sc] = json.loads(p.read_text())

    summary = {"steps": steps, "ref_variant": ref_variant, "scenarios": scenarios, "variants": {}}
    print(f"\n=== Screen-{len(scenarios)} ({steps} steps) Ablation Report vs {ref_variant} ===", flush=True)
    for tag in variants:
        rows = {}
        for sc in scenarios:
            p = ep_dir / episode_fname(tag, sc)
            if p.exists():
                rows[sc] = json.loads(p.read_text())
        if len(rows) < len(scenarios):
            continue
        mean_tot = fmean(d["score"]["total_score"] for d in rows.values())
        mean_cm = fmean(d["score"]["comfort_score"] for d in rows.values())
        mean_gas = fmean(d["subsystems"]["burner_reward_loss"] for d in rows.values())
        mean_ch = fmean(d["subsystems"]["chiller_reward_loss"] for d in rows.values())
        mean_fan = fmean(d["subsystems"]["blower_reward_loss"] for d in rows.values())
        mean_pm = fmean(d["subsystems"]["pump_reward_loss"] for d in rows.values())
        max_p95 = max(d["policy_p95_ms"] for d in rows.values())
        mean_ms = fmean(d["policy_mean_ms"] for d in rows.values())
        tot_fp = sum(int(d["v9_diag"].get("z_fp", 0)) for d in rows.values())

        d_tot_e5 = d_cm_e5 = d_gas_e5 = d_ch_e5 = d_fan_e5 = rel_pct = 0.0
        wins = losses = 0
        per_sc = {}
        if len(ref) == len(scenarios):
            r_tot = fmean(d["score"]["total_score"] for d in ref.values())
            r_cm = fmean(d["score"]["comfort_score"] for d in ref.values())
            r_gas = fmean(d["subsystems"]["burner_reward_loss"] for d in ref.values())
            r_ch = fmean(d["subsystems"]["chiller_reward_loss"] for d in ref.values())
            r_fan = fmean(d["subsystems"]["blower_reward_loss"] for d in ref.values())
            d_tot_e5 = (mean_tot - r_tot) * 1e5
            d_cm_e5 = (mean_cm - r_cm) * 1e5
            d_gas_e5 = (mean_gas - r_gas) * 1e5
            d_ch_e5 = (mean_ch - r_ch) * 1e5
            d_fan_e5 = (mean_fan - r_fan) * 1e5
            rel_pct = (mean_tot - r_tot) / max(r_tot, 1e-12) * 100.0
            for sc in scenarios:
                dt = (rows[sc]["score"]["total_score"] - ref[sc]["score"]["total_score"]) * 1e5
                dc = (rows[sc]["score"]["comfort_score"] - ref[sc]["score"]["comfort_score"]) * 1e5
                if dt < -0.05:
                    wins += 1
                elif dt > 0.05:
                    losses += 1
                per_sc[sc] = dict(
                    tot=rows[sc]["score"]["total_score"],
                    d_e5=round(dt, 2),
                    d_pct=round((rows[sc]["score"]["total_score"] - ref[sc]["score"]["total_score"]) / max(ref[sc]["score"]["total_score"], 1e-12) * 100.0, 3),
                    d_cm_e5=round(dc, 2),
                    p95_ms=round(rows[sc]["policy_p95_ms"], 1),
                    diag={k: v for k, v in rows[sc]["v9_diag"].items() if k.startswith(("p1_", "p2_", "p3_", "p4_", "p5_", "m0_", "m1_", "m2_", "m3_", "m4_", "o1_", "o2_", "c1_", "c2_", "c3_", "d1_", "d2_", "d3_", "b0_", "f1_", "f2_", "f3_", "f4_", "f5_", "g1_", "g2_", "g3_", "g4_", "h1_", "h2_", "h3_", "h4_", "j0_", "j1_", "j2_", "j3_", "k0_", "k1_", "k2_", "k3_", "k4_", "l0_", "l1_", "l2_", "l3_", "l4_", "r1_", "r2_", "r3_", "w1_", "z_rec", "z_fp", "a_pred"))},
                    p4_xray=rows[sc].get("p4_xray"),
                )

        summary["variants"][tag] = dict(
            mean_tot=mean_tot,
            d_tot_e5=round(d_tot_e5, 2),
            rel_pct=round(rel_pct, 3),
            d_gas_e5=round(d_gas_e5, 2),
            d_ch_e5=round(d_ch_e5, 2),
            d_fan_e5=round(d_fan_e5, 2),
            d_cm_e5=round(d_cm_e5, 2),
            wins=wins,
            losses=losses,
            tot_fp=tot_fp,
            mean_ms=round(mean_ms, 2),
            max_p95_ms=round(max_p95, 2),
            per_scenario=per_sc,
        )
        print(
            f"  {tag:8s} | mean={mean_tot:.6f} ({d_tot_e5:+6.2f}e-5, {rel_pct:+5.2f}%) "
            f"| dGas={d_gas_e5:+6.2f} dCh={d_ch_e5:+6.2f} dFan={d_fan_e5:+5.2f} dCm={d_cm_e5:+5.2f} "
            f"| W/L={wins}/{losses} fp={tot_fp} | ms={mean_ms:.1f}(p95max={max_p95:.1f})",
            flush=True,
        )
        if tag != ref_variant and per_sc:
            for sc, r in per_sc.items():
                print(f"      {sc:28s}: {r['d_e5']:+7.2f}e-5 ({r['d_pct']:+6.2f}%) dCm={r['d_cm_e5']:+6.2f} diag={r['diag']}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved -> {out_dir / 'summary.json'}", flush=True)


def main() -> None:
    from experiments.v8_colab_utils import account, cli, retry, stop_session

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="screen1")
    ap.add_argument("--variants", required=True, help="Comma-separated variant keys from VARIANT_REGISTRY")
    ap.add_argument("--ref-variant", default="v15", help="Reference variant tag for paired deltas")
    ap.add_argument("--steps", type=int, default=STEPS_10D)
    ap.add_argument("--vms", type=int, default=3)
    ap.add_argument("--max-workers", type=int, default=5)
    ap.add_argument("--scenarios", default="", help="Optional comma-separated scenario override")
    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANT_REGISTRY:
            raise ValueError(f"Unknown variant {v!r}; choices={sorted(VARIANT_REGISTRY)}")

    compile(REMOTE_WORKER, "v16_screen_worker.py", "exec")
    out_dir = ROOT / f"results/v16_screen_{args.batch}"
    ep_dir = ROOT / f"results/v16_screen_cache_{args.steps}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()] if args.scenarios.strip() else list(SCREEN14_KEYS)
    def _sc_weight(sc_key: str) -> int:
        if sc_key.startswith("eval_b4/"):
            return 0
        if sc_key.startswith(("eval_b2/", "eval_b5/")):
            return 1
        return 2

    pending = sorted(
        [
            (tag, *VARIANT_REGISTRY[tag], sc)
            for tag in variants
            for sc in scenarios
            if not (ep_dir / episode_fname(tag, sc)).exists()
        ],
        key=lambda item: (_sc_weight(item[3]), item[3], item[0]),
    )
    print(f"[plan] batch={args.batch} steps={args.steps} variants={variants} pending={len(pending)}/{len(variants)*len(scenarios)}", flush=True)

    if not pending:
        _report(out_dir, ep_dir, variants, scenarios, args.steps, ref_variant=args.ref_variant)
        return

    print("[before]", retry(account, attempts=8, delay=4.0), flush=True)
    run_tag = uuid.uuid4().hex[:5]
    remote_stage = "/content/work/v16_screen"
    attempted, active = [], []
    t0 = time.monotonic()

    try:
        n_vms = min(max(1, args.vms), max(1, (len(pending) + 6) // 7))
        for i in range(n_vms):
            sname = f"sbv16s_{run_tag}_{i+1}"
            attempted.append(sname)
            try:
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6 if i < 2 else 3, delay=6.0), flush=True)
                active.append(sname)
            except Exception as exc:  # noqa: BLE001
                if i >= 2 and active:
                    print(f"[warn] VM {i+1} creation capped ({exc}); continuing with {len(active)} VMs", flush=True)
                    break
                raise
        time.sleep(8.0)

        with tempfile.TemporaryDirectory() as tmp:
            sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
            zpath = Path(tmp) / "v16_screen_bundle.zip"
            _bundle_zip(zpath, REMOTE_WORKER)
            print(f"[bundle] sk={sk_tar.stat().st_size/1024:.1f}KB code={zpath.stat().st_size/1024:.1f}KB", flush=True)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(robust_stage_vm, sn, sk_tar, zpath, "/content/v16_screen_bundle.zip") for sn in active]
                for f in as_completed(futs):
                    f.result()

            shards: list[list[tuple[str, str, str, str]]] = [[] for _ in active]
            for idx, item in enumerate(pending):
                shards[idx % len(active)].append(item)

            for sn, shard in zip(active, shards):
                if shard:
                    print(f"[{sn}] launching {len(shard)} tasks (steps={args.steps}, max_workers={args.max_workers})", flush=True)
                    launch_bg_job(sn, {"tasks": shard, "steps": args.steps, "max_workers": args.max_workers}, "run", remote_stage)

            def _wait_and_fetch(sn: str, shard: list) -> None:
                if not shard:
                    return
                log_txt = _safe_wait_bg_job(sn, "run", remote_stage, timeout_s=7200, ep_dir=ep_dir, tmp_dir=Path(tmp))
                print(f"[{sn}] completed {len(shard)} tasks. Tail:\n{log_txt[-1000:]}", flush=True)
                zip_cmd = (
                    "import zipfile; from pathlib import Path; "
                    "out = Path('/content/work/v16_screen/out'); "
                    "z = Path('/content/work/v16_screen/out.zip'); "
                    "zf = zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED); "
                    "[zf.write(p, p.name) for p in sorted(out.glob('*.json'))]; "
                    "zf.close(); print('ZIP_OK', len(list(out.glob('*.json'))))"
                )
                retry(lambda: cli("exec", "-s", sn, "--timeout", "60", code=zip_cmd, timeout=90), attempts=8, delay=3.0)
                local_zip = Path(tmp) / f"out_{sn}.zip"
                retry(lambda: cli("download", "-s", sn, "/content/work/v16_screen/out.zip", local_zip, timeout=180), attempts=8, delay=3.0)
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(ep_dir)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_wait_and_fetch, sn, sh) for sn, sh in zip(active, shards)]
                for f in as_completed(futs):
                    f.result()

        print(f"\n[done] Batch {args.batch} finished in {(time.monotonic()-t0)/60.0:.1f} min", flush=True)
        _report(out_dir, ep_dir, variants, scenarios, args.steps, ref_variant=args.ref_variant)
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
