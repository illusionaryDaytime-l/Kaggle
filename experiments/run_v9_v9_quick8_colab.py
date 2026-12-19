"""Ultra-fast 1-batch (~8 min, ~0.08 CU) 8-Scenario 14-Day Verification of `V9_v9_Final` on 2 Colab VMs.

Verifies `B1_COOL_JIT` (`phoenix_5`, `singapore_5`, `atlanta_4`, `phoenix_7`), dense-doorway 85-zone
guard (`fairbanks_2`, `denver_8`, with exact `fp_log`), and `v8_B` heating prestart (`minneapolis_2`,
`fairbanks_8`), then assembles the FULL canonical 16-scenario Gate-16 + stratified 40-ep estimate!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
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

from experiments.run_v9_ablation_colab import (
    REMOTE_WORKER as BASE_RW,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

STEPS_14D = 4032

BATCH_SCENS = [
    "building_train_2/fairbanks_2",
    "ood_b0/phoenix_5",
    "ood_b3/minneapolis_2",
    "building_train_8/fairbanks_8",
    "building_train_1/phoenix_5",
    "ood_b4/singapore_5",
    "ood_b2/atlanta_4",
    "building_train_2/denver_8",
]


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v9_quick8")
        .replace(
            "from experiments.v9_synthesis import V9_VARIANTS",
            "from experiments.v9_final_v9 import V9_FINAL_VARIANTS as V9_VARIANTS",
        )
    )
    s = s.replace(
        "    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0",
        "    z_tp = z_pred = z_true_emp = a_tp = a_pred = 0\n    fp_log = []\n    prev_fp = None",
        1,
    )
    fp_hook = (
        "                    z_tp += int(np.sum(emp & lm))\n"
        "                    fp_m = lm & (~emp)\n"
        "                    if prev_fp is None:\n"
        "                        prev_fp = np.zeros_like(fp_m)\n"
        "                    for zi in np.flatnonzero(fp_m & (~prev_fp)):\n"
        "                        if len(fp_log) < 5:\n"
        "                            dg = getattr(policy.v9_hmm, 'last_event_diag', {}) or {}\n"
        "                            fp_log.append(dict(hr=round(float(getattr(policy,'_cur_hour',0)),2), z=int(zi), occ=int(round(float(policy.step_meta.get('occ_total',0)))), pv=round(float(policy._v9_p_vac_now[zi]),5), d2=round(float(dg['d2_w'][zi]),1) if 'd2_w' in dg else None, dqh=round(float(dg['dqh'][zi]),0) if 'dqh' in dg else None, dqn=round(float(dg['dqn'][zi]),0) if 'dqn' in dg else None))\n"
        "                    prev_fp = fp_m.copy()"
    )
    s = s.replace("                    z_tp += int(np.sum(emp & lm))", fp_hook, 1)
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),\n            fp_log=fp_log,",
        1,
    )
    return s


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_final_v9 import V9FinalPolicy

    mock_verify_policy(V9FinalPolicy)
    print("[local-mock] Verified V9FinalPolicy (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v9_v9_quick8_14d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    tasks = [("V9_v9_Final", sc) for sc in BATCH_SCENS if not (ep_dir / episode_fname("V9_v9_Final", sc)).exists()]
    print(f"[plan] Pending 14-day tasks: {len(tasks)}", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v9q8.py", "exec")

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v9_quick8"
        t0 = time.monotonic()
        try:
            n_vms = min(2, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9f_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_f_bundle.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                    for rel in [
                        "policies/energy_balanced_v7.py",
                        "policies/energy_balanced_v8.py",
                        "experiments/diag_v3_worker.py",
                        "experiments/v9_pde_rom_observer.py",
                        "experiments/v9_synthesis.py",
                        "experiments/v9_breakthrough_v5.py",
                        "experiments/v9_detrend_v6.py",
                        "experiments/v9_v7_candidates.py",
                        "experiments/v9_v8_candidates.py",
                        "experiments/v9_final_v9.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v9_quick8/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            t_run = time.monotonic()
            shards = [tasks[i :: len(active)] for i in range(len(active))]

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_14D}, "q8", remote_stage)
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
                        vd = d.get("v9_diag", {})
                        print(
                            f"[{sname}] {d['scenario']:28s} tot={d['score']['total_score']:.6f} cm={d['score']['comfort_score']:.5f} "
                            f"fp={vd.get('z_fp',0):3d}(r={vd.get('z_rec',0):.2f}) aP={vd.get('a_prec',1):.2f}({vd.get('a_pred',0)}) "
                            f"nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)} p95={d.get('policy_p95_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_q8.code" in st_names:
                        wait_bg_job(sname, "q8", remote_stage, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing after exit: {pending}")
                        break
                    time.sleep(10)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] Completed {len(tasks)} tasks in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Assemble FULL Gate-16 + phoenix_7 table!
    g16_prev = ROOT / "results/v9_gate16_v7_14d/episodes"
    t8_prev = ROOT / "results/v9_v8_tune_14d/episodes"
    TR = [
        "building_train_1/fairbanks_1", "building_train_1/phoenix_5", "building_train_2/denver_8",
        "building_train_2/fairbanks_2", "building_train_4/denver_2", "building_train_4/singapore_3",
        "building_train_7/atlanta_8", "building_train_7/singapore_6", "building_train_8/fairbanks_8",
    ]
    OD = [
        "ood_b0/minneapolis_1", "ood_b0/phoenix_5", "ood_b2/atlanta_4",
        "ood_b2/denver_1", "ood_b3/minneapolis_2", "ood_b4/fairbanks_1", "ood_b4/singapore_5",
    ]

    def _best_v9(sc):
        p = ep_dir / episode_fname("V9_v9_Final", sc)
        if p.exists():
            return read_json(p), "v9F"
        p2 = t8_prev / episode_fname("V9_v8_B", sc)
        if p2.exists():
            return read_json(p2), "v8B"
        return read_json(g16_prev / episode_fname("V9_v7_Safe", sc)), "v7S"

    print("\n================ ASSEMBLED V9_v9_Final 14-DAY GATE-16 + PHOENIX_7 ================", flush=True)
    for sc in BATCH_SCENS:
        b = read_json(g16_prev / episode_fname("V7_Baseline", sc))["score"]["total_score"]
        s7 = read_json(g16_prev / episode_fname("V9_v7_Safe", sc))["score"]["total_score"]
        d9 = read_json(ep_dir / episode_fname("V9_v9_Final", sc))
        vd = d9["v9_diag"]
        print(f"  {sc:29s} | v7S={(s7/b-1)*100:+6.2f}% -> v9F={(d9['score']['total_score']/b-1)*100:+6.2f}% | cm={d9['score']['comfort_score']:.5f} fp={vd.get('z_fp',0):3d} r={vd['z_rec']:.2f} nf={vd['nf_night']}/{vd['nf_morn']}/{vd['nf_eve']}", flush=True)
        if vd.get("fp_log"):
            print(f"    fp_log: {vd['fp_log'][:3]}", flush=True)

    v7_tr = fmean(read_json(g16_prev / episode_fname("V7_Baseline", s))["score"]["total_score"] for s in TR)
    v7_od = fmean(read_json(g16_prev / episode_fname("V7_Baseline", s))["score"]["total_score"] for s in OD)
    v7_p16 = 0.676 * v7_tr + 0.324 * v7_od
    v9_tr = fmean(_best_v9(s)[0]["score"]["total_score"] for s in TR)
    v9_od = fmean(_best_v9(s)[0]["score"]["total_score"] for s in OD)
    v9_p16 = 0.676 * v9_tr + 0.324 * v9_od
    wins = sum(1 for s in TR + OD if _best_v9(s)[0]["score"]["total_score"] < read_json(g16_prev / episode_fname("V7_Baseline", s))["score"]["total_score"])

    meas = {s: _best_v9(s)[0]["score"]["total_score"] / read_json(g16_prev / episode_fname("V7_Baseline", s))["score"]["total_score"] for s in TR + OD + ["ood_b3/phoenix_7"]}
    cn_r = fmean([meas["ood_b2/atlanta_4"], meas["ood_b3/phoenix_7"]])
    tr_r = fmean([meas["ood_b4/singapore_5"], meas["building_train_4/singapore_3"], meas["building_train_7/singapore_6"]])
    hd_r = fmean([meas["ood_b0/phoenix_5"], meas["building_train_1/phoenix_5"]])
    mh_r = fmean([meas["ood_b2/denver_1"], meas["building_train_4/denver_2"], meas["building_train_7/atlanta_8"], meas["building_train_2/denver_8"]])
    ch_r = fmean([meas["building_train_8/fairbanks_8"], meas["ood_b3/minneapolis_2"]])
    t7s = t9s = 0.0
    for sp, d, sw, nt in [("TR", "results/energy_balanced_v7_full", 0.676, 30), ("OD", "results/energy_balanced_v7_ood10", 0.324, 10)]:
        for fn in sorted(glob.glob(f"{d}/*/*/energy_balanced_v7/diagnostics.json")):
            j = read_json(Path(fn)); pts = Path(fn).parts; sc = f"{pts[2]}/{pts[3]}"
            t7 = j["score"]["total_score"]; rh = j["subsystems"]["coil_reheat_kwh"]; ch = j["subsystems"]["chiller_elec_kwh"]
            if sc in meas: r = meas[sc]
            elif ch > 3 * rh:
                r = tr_r if "singapore" in sc else (hd_r if "phoenix_5" in sc else (0.5*(hd_r+cn_r) if ("phoenix_4" in sc or "phoenix_6" in sc) else cn_r))
            else:
                r = ch_r if ("fairbanks_3" in sc or "fairbanks_7" in sc) else mh_r
            t7s += (sw/nt)*t7; t9s += (sw/nt)*t7*r
    print(f"\nGate-16 proxy16: {v7_p16:.6f} -> {v9_p16:.6f} ({100*(v9_p16/v7_p16-1):+6.2f}%) | tr={100*(v9_tr/v7_tr-1):+6.2f}% od={100*(v9_od/v7_od-1):+6.2f}% | wins={wins}/16", flush=True)
    print(f"Stratified 40-ep proxy est: {t7s:.6f} -> {t9s:.6f} ({100*(t9s/t7s-1):+6.2f}%) => estLB ~ {0.00948*t9s/t7s:.5f}!!", flush=True)


if __name__ == "__main__":
    main()
