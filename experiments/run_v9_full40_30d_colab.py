"""Full 40-Episode 30-Day (8,640-step) Verification of `V9FinalPolicy` (`Train-30 + Frozen OOD-10`) on 3 Colab VMs.

Reuses ALL 40 cached 30-day V7 baseline diagnostics from:
  - `results/energy_balanced_v7_full/<bldg>/<weather>/energy_balanced_v7/diagnostics.json` (Train-30 = 0.0066091)
  - `results/energy_balanced_v7_ood10/<bldg>/<weather>/energy_balanced_v7/diagnostics.json` (OOD-10 = 0.0153829)
  - Official weighted proxy = `0.676 * mean(Train-30) + 0.324 * mean(OOD-10)` (V7 = 0.0094518, Kaggle LB = 0.00948).

Streams & atomically persists each completed episode JSON to `results/energy_balanced_v9_full40/episodes/`
(fully resume-safe, prints live `% delta vs V7 30-day` per episode, stops all 3 VMs in `finally:`).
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

STEPS_30D = 8640
VARIANT = "V9_v9_Final"


def _load_v7_40ep() -> tuple[list[str], list[str], dict[str, dict]]:
    tr_list, od_list, v7_map = [], [], {}
    for split, d, lst in [
        ("TR", ROOT / "results/energy_balanced_v7_full", tr_list),
        ("OD", ROOT / "results/energy_balanced_v7_ood10", od_list),
    ]:
        for fn in sorted(glob.glob(str(d / "*/*/energy_balanced_v7/diagnostics.json"))):
            p = Path(fn)
            sc = f"{p.parts[-4]}/{p.parts[-3]}"
            lst.append(sc)
            v7_map[sc] = json.loads(p.read_text())
    assert len(tr_list) == 30 and len(od_list) == 10, f"Expected 30+10, got {len(tr_list)}+{len(od_list)}"
    return tr_list, od_list, v7_map


def _build_worker() -> str:
    s = (
        BASE_RW
        .replace("v9_ablation_v2", "v9_full40_30d")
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
        "                            fp_log.append(dict(hr=round(float(getattr(policy,'_cur_hour',0)),2), z=int(zi), occ=int(round(float(policy.step_meta.get('occ_total',0)))), pv=round(float(policy._v9_p_vac_now[zi]),5), d2=round(float(dg['d2_w'][zi]),1) if 'd2_w' in dg else None))\n"
        "                    prev_fp = fp_m.copy()"
    )
    s = s.replace("                    z_tp += int(np.sum(emp & lm))", fp_hook, 1)
    s = s.replace(
        "            z_pred=z_pred,",
        "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),\n            fp_log=fp_log,",
        1,
    )
    return s


def _est_cost_weight(sc: str) -> int:
    """Rough runtime order so the 3 VM shards finish simultaneously (85-zone & giant buildings first!)."""
    b = sc.split("/")[0]
    if b in ("building_train_2",):
        return 100
    if b in ("ood_b0", "ood_b4", "ood_b1", "building_train_5"):
        return 80
    if b in ("building_train_1", "ood_b3", "ood_b2"):
        return 60
    return 40


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_final_v9 import V9FinalPolicy

    tr_list, od_list, v7_map = _load_v7_40ep()
    v7_tr_m = fmean(v7_map[s]["score"]["total_score"] for s in tr_list)
    v7_od_m = fmean(v7_map[s]["score"]["total_score"] for s in od_list)
    v7_proxy = 0.676 * v7_tr_m + 0.324 * v7_od_m
    print(f"[v7-cache] Verified 30+10=40 30-day V7 episodes: TR={v7_tr_m:.7f} OD={v7_od_m:.7f} proxy={v7_proxy:.7f}", flush=True)

    mock_verify_policy(V9FinalPolicy)
    print("[local-mock] Verified V9FinalPolicy (0 simulator).", flush=True)

    stage_dir = ROOT / "results/energy_balanced_v9_full40"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    all_sc = sorted(
        tr_list + od_list,
        key=lambda s: (-_est_cost_weight(s), -v7_map[s]["score"]["total_score"]),
    )
    tasks = [(VARIANT, sc) for sc in all_sc if not (ep_dir / episode_fname(VARIANT, sc)).exists()]
    print(f"[plan] Pending 30-day (8,640-step) episodes: {len(tasks)}/40", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_full40.py", "exec")

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_full40_30d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv9f40_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v9_full40_bundle.zip"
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
                    zf.writestr("v9_full40_30d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Snake-draft shards by estimated runtime so all 3 VMs balance evenly
            shards = [[] for _ in range(len(active))]
            for idx, item in enumerate(tasks):
                grp = idx // len(active)
                slot = (idx % len(active)) if (grp % 2 == 0) else (len(active) - 1 - (idx % len(active)))
                shards[slot].append(item)

            t_run = time.monotonic()

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "f40", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 10800
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        sc = d["scenario"]
                        b = v7_map[sc]["score"]["total_score"]
                        t9 = d["score"]["total_score"]
                        vd = d.get("v9_diag", {})
                        sp = "OD" if sc in od_list else "TR"
                        print(
                            f"[{sname}] {sp} {sc:29s} v7={b:.5f} v9={t9:.5f} ({(t9/b-1)*100:+6.2f}%) "
                            f"cm={d['score']['comfort_score']:.5f} fp={vd.get('z_fp',0):3d}(r={vd.get('z_rec',0):.2f}) "
                            f"aP={vd.get('a_prec',1):.2f}({vd.get('a_pred',0):3d}) "
                            f"nf={vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)} "
                            f"rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_f40.code" in st_names:
                        wait_bg_job(sname, "f40", remote_stage, timeout_s=60)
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
                    time.sleep(15)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] Completed {len(tasks)} 30-day episodes in {time.monotonic()-t_run:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    # Full 40-episode official summary
    v9_map = {s: read_json(ep_dir / episode_fname(VARIANT, s)) for s in tr_list + od_list}
    v9_tr_m = fmean(v9_map[s]["score"]["total_score"] for s in tr_list)
    v9_od_m = fmean(v9_map[s]["score"]["total_score"] for s in od_list)
    v9_proxy = 0.676 * v9_tr_m + 0.324 * v9_od_m

    v7_ec = 0.676 * fmean(v7_map[s]["score"]["energy_score"] + v7_map[s]["score"]["carbon_score"] for s in tr_list) + 0.324 * fmean(v7_map[s]["score"]["energy_score"] + v7_map[s]["score"]["carbon_score"] for s in od_list)
    v9_ec = 0.676 * fmean(v9_map[s]["score"]["energy_score"] + v9_map[s]["score"]["carbon_score"] for s in tr_list) + 0.324 * fmean(v9_map[s]["score"]["energy_score"] + v9_map[s]["score"]["carbon_score"] for s in od_list)
    v7_cm = 0.676 * fmean(v7_map[s]["score"]["comfort_score"] for s in tr_list) + 0.324 * fmean(v7_map[s]["score"]["comfort_score"] for s in od_list)
    v9_cm = 0.676 * fmean(v9_map[s]["score"]["comfort_score"] for s in tr_list) + 0.324 * fmean(v9_map[s]["score"]["comfort_score"] for s in od_list)

    tr_wins = sum(1 for s in tr_list if v9_map[s]["score"]["total_score"] < v7_map[s]["score"]["total_score"])
    od_wins = sum(1 for s in od_list if v9_map[s]["score"]["total_score"] < v7_map[s]["score"]["total_score"])
    z_pred = sum(v9_map[s]["v9_diag"].get("z_pred", 0) for s in tr_list + od_list)
    z_fp = sum(v9_map[s]["v9_diag"].get("z_fp", 0) for s in tr_list + od_list)
    a_pred = sum(v9_map[s]["v9_diag"].get("a_pred", 0) for s in tr_list + od_list)
    a_tp = sum(round(v9_map[s]["v9_diag"].get("a_prec", 1.0) * v9_map[s]["v9_diag"].get("a_pred", 0)) for s in tr_list + od_list)

    print("\n================ OFFICIAL FULL 40-EPISODE 30-DAY (8,640-STEP) RESULT ================", flush=True)
    print(f"V7_Baseline : proxy={v7_proxy:.7f} | TR30={v7_tr_m:.7f} | OD10={v7_od_m:.7f} | ec={v7_ec:.7f} | cm={v7_cm:.6f} | LB=0.00948", flush=True)
    print(
        f"V9_v9_Final : proxy={v9_proxy:.7f} ({(v9_proxy/v7_proxy-1)*100:+6.2f}%) | "
        f"TR30={v9_tr_m:.7f} ({(v9_tr_m/v7_tr_m-1)*100:+6.2f}%, {tr_wins}/30) | "
        f"OD10={v9_od_m:.7f} ({(v9_od_m/v7_od_m-1)*100:+6.2f}%, {od_wins}/10) | "
        f"ec=({(v9_ec/v7_ec-1)*100:+6.2f}%) | cm={v9_cm:.6f} | wins={tr_wins+od_wins}/40",
        flush=True,
    )
    print(f"Projected Kaggle LB (ratio): {0.00948 * v9_proxy / v7_proxy:.5f} | (offset): {v9_proxy + (0.00948 - v7_proxy):.5f}", flush=True)
    print(f"Global 40-ep precision: zone={(z_pred-z_fp)/max(1,z_pred)*100:.4f}% (fp={z_fp}/{z_pred}) | AHU={a_tp}/{a_pred} ({a_tp/max(1,a_pred)*100:.2f}%)", flush=True)

    print("\n--- All 40 episodes sorted by proxy contribution (V7 -> V9) ---", flush=True)
    print(f"{'sp':2s} {'scenario':29s} {'w%':>5s} {'V7':>8s} {'V9':>8s} {'dTot%':>7s} {'dEC%':>7s} {'dCm_m':>7s} {'fp':>4s} {'r':>5s} {'aP':>9s} {'nf':>13s}", flush=True)
    rows = []
    for sp, lst, sw, nt in [("TR", tr_list, 0.676, 30), ("OD", od_list, 0.324, 10)]:
        for s in lst:
            b = v7_map[s]["score"]["total_score"]; n = v9_map[s]["score"]["total_score"]
            rows.append((b * sw / nt, sp, s, b, n))
    for wc, sp, s, b, n in sorted(rows, key=lambda x: -x[0]):
        j7, j9 = v7_map[s], v9_map[s]
        e7 = j7["score"]["energy_score"] + j7["score"]["carbon_score"]
        e9 = j9["score"]["energy_score"] + j9["score"]["carbon_score"]
        dc = (j9["score"]["comfort_score"] - j7["score"]["comfort_score"]) * 1000.0
        vd = j9["v9_diag"]
        print(
            f"{sp:2s} {s:29s} {wc/v7_proxy*100:5.2f} {b:8.5f} {n:8.5f} {(n/b-1)*100:+6.2f}% {(e9/e7-1)*100:+6.2f}% {dc:+6.3f}m "
            f"{vd.get('z_fp',0):4d} {vd.get('z_rec',0):5.2f} {vd.get('a_prec',1):4.2f}({vd.get('a_pred',0):3d}) "
            f"{vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)}",
            flush=True,
        )

    out = dict(
        v7_proxy=v7_proxy, v7_tr30=v7_tr_m, v7_od10=v7_od_m, v7_ec=v7_ec, v7_cm=v7_cm,
        v9_proxy=v9_proxy, v9_tr30=v9_tr_m, v9_od10=v9_od_m, v9_ec=v9_ec, v9_cm=v9_cm,
        pct=(v9_proxy/v7_proxy-1)*100, tr_pct=(v9_tr_m/v7_tr_m-1)*100, od_pct=(v9_od_m/v7_od_m-1)*100,
        ec_pct=(v9_ec/v7_ec-1)*100, tr_wins=tr_wins, od_wins=od_wins,
        proj_lb_ratio=0.00948*v9_proxy/v7_proxy, proj_lb_offset=v9_proxy+(0.00948-v7_proxy),
        z_pred=z_pred, z_fp=z_fp, a_tp=a_tp, a_pred=a_pred,
    )
    (stage_dir / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
