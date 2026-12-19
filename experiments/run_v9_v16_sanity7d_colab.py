"""Fast 7-Day (`2,016`-step) 3-VM Colab Screen (`v9_v16_sanity7d`, ~11 min, ~0.14 CU)!

Tests 3 brand-new orthogonal plant-physics macro-levers cleanly paired against `V9_v16_Base` (`v14_Stack`
with Day-1/2 `has_day` guard fixed!) AND cached 7-day `V9_v9_Final` across top 6 heaviest episodes
(`55.5%` of total 40-ep proxy!):
  - `V9_v16_Base` (6 eps): `ood_b4/fb1`, `ood_b0/mp1`, `ood_b3/mp2`, `train_1/fb1`, `ood_b0/phx5`, `ood_b4/sg5`
  - `V9_v16_Dp350` (4 heat eps): causal per-zone `dp==20 bar` valve-starvation boost + `350 K` boiler + targeted floor
  - `V9_v16_POut` (4 high-`p_out` eps): calibrated `kappa=1.85` outlier-pressure shedding + freezing `rec=0.70`
  - `V9_v16_DesertTOU` (2 cool eps): diurnal-swing-gated low-P (`<=260 Pa`) slab pre-cooling (`295.2 K`)
  - `V9_v16_DesertDeep` (2 cool eps): deeper desert slab pre-cooling (`294.3 K`, `<=300 Pa`)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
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
    REMOTE_WORKER as BASE_RW,
    bootstrap_and_stage_vm,
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)

STEPS_7D = 2016
HEAT_4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b3/minneapolis_2",
    "building_train_1/fairbanks_1",
]
COOL_2 = [
    "ood_b0/phoenix_5",
    "ood_b4/singapore_5",
]
ALL_6 = HEAT_4 + COOL_2
POUT_4 = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b3/minneapolis_2",
    "ood_b0/phoenix_5",
]
ALL_PAIRS = (
    [("V9_v16_Base", s) for s in ALL_6]
    + [("V9_v16_Dp350", s) for s in HEAT_4]
    + [("V9_v16_POut", s) for s in POUT_4]
    + [("V9_v16_DesertTOU", s) for s in COOL_2]
    + [("V9_v16_DesertDeep", s) for s in COOL_2]
)
assert len(ALL_PAIRS) == 18


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v16_sanity7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v16_plant import V16_VARIANTS as V9_VARIANTS",
        )
        .replace(
            'is_v9 = variant.startswith("V9_")',
            'is_v9 = hasattr(policy, "v9_diagnostics")',
        )
        .replace(
            "            z_pred=z_pred,",
            "            z_pred=z_pred,\n            z_fp=int(z_pred - z_tp),",
            1,
        )
    )


def main():
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v16s7.py", "exec")

    prev_dir = ROOT / "results/v9_v14_sanity7d/episodes"
    stage_dir = ROOT / "results/v9_v16_sanity7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    print(f"[plan] V16 7-day plant-physics tasks pending: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    b9_map = {}
    for sc in ALL_6:
        p = prev_dir / episode_fname("V9_v9_Final", sc)
        if p.exists():
            b9_map[sc] = read_json(p)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v16_sanity7d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 5) // 6))
            for i in range(n_vms):
                sname = f"sbv16s_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v16_s7.zip"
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
                        "experiments/v9_v12_push.py",
                        "experiments/v9_v13_admtwin.py",
                        "experiments/v9_v14_exactbayes.py",
                        "experiments/v9_v16_plant.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v16_sanity7d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            tasks.sort(key=lambda x: (0 if "ood_b4" in x[1] else (1 if "train_1" in x[1] else 2), x[1], x[0]))
            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                shards[i % len(active)].append(it)

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "s16", remote_stage)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 2400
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
                        b = b9_map.get(d["scenario"])
                        dv9 = f"{(d['score']['total_score']/b['score']['total_score']-1)*100:+6.2f}%" if b else "   n/a "
                        print(
                            f"[{sname}] {d['variant']:18s} {d['scenario']:28s} tot={d['score']['total_score']:.6f} ({dv9}) "
                            f"cm={d['score']['comfort_score']*1e5:5.1f} rec={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):3d} "
                            f"aP={vd.get('a_pred',0):3d} ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_s16.code" in st_names:
                        wait_bg_job(sname, "s16", remote_stage, timeout_s=60)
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
            print(f"[done] All V16 7-day tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    w_map = {s: (0.324 / 10 if s.startswith("ood_") else 0.676 / 30) for s in ALL_6}
    res = {}
    for v, sc in ALL_PAIRS:
        p = ep_dir / episode_fname(v, sc)
        if p.exists():
            res[(v, sc)] = read_json(p)

    print("\n=== V16 7-DAY PLANT-PHYSICS ABLATION (paired vs V9_v16_Base AND cached V9_v9_Final!) ===", flush=True)
    for sc in ALL_6:
        bb = res.get(("V9_v16_Base", sc))
        b9 = b9_map.get(sc)
        if not bb:
            continue
        print(f"\n--- {sc} (w={w_map[sc]:.5f}) ---")
        for v in ("V9_v16_Base", "V9_v16_Dp350", "V9_v16_POut", "V9_v16_DesertTOU", "V9_v16_DesertDeep"):
            d = res.get((v, sc))
            if not d:
                continue
            sb, sn = bb["subsystems"], d["subsystems"]
            tot = d["score"]["total_score"]; bt = bb["score"]["total_score"]
            d_base = (tot / bt - 1) * 100
            dp_base = w_map[sc] * (tot - bt) * 1e5
            dv9_s = f"{(tot/b9['score']['total_score']-1)*100:+6.2f}%" if b9 else "   n/a "
            vd = d.get("v9_diag", {})
            print(
                f"  {v:18s} | dBase={d_base:+6.2f}% ({dp_base:+5.2f}e-5) | dV9={dv9_s} | "
                f"dBu={(sn['burner_reward_loss']-sb['burner_reward_loss'])*1e5:+6.1f} "
                f"dCh={(sn['chiller_reward_loss']-sb['chiller_reward_loss'])*1e5:+6.1f} "
                f"dBl={(sn['blower_reward_loss']-sb['blower_reward_loss'])*1e5:+5.1f} "
                f"dPu={(sn['pump_reward_loss']-sb['pump_reward_loss'])*1e5:+4.1f} "
                f"dCm={(d['score']['comfort_score']-bb['score']['comfort_score'])*1e5:+6.1f} | "
                f"rec={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):3d} aP={vd.get('a_pred',0):3d} ms={d.get('policy_mean_ms',0):.1f}",
                flush=True,
            )

    print("\n=== PAIRED WEIGHTED SUM vs V9_v16_Base (1e-5) ===", flush=True)
    for v, scs in [("V9_v16_Dp350", HEAT_4), ("V9_v16_POut", POUT_4), ("V9_v16_DesertTOU", COOL_2), ("V9_v16_DesertDeep", COOL_2)]:
        if all((v, s) in res and ("V9_v16_Base", s) in res for s in scs):
            dp = sum(w_map[s] * (res[(v, s)]["score"]["total_score"] - res[("V9_v16_Base", s)]["score"]["total_score"]) * 1e5 for s in scs)
            dcm = sum(w_map[s] * (res[(v, s)]["score"]["comfort_score"] - res[("V9_v16_Base", s)]["score"]["comfort_score"]) * 1e5 for s in scs)
            print(f"  {v:18s} ({len(scs)} eps) | sum_dBase = {dp:+6.2f}e-5  (energy={dp-dcm:+6.2f}, cm={dcm:+6.2f})", flush=True)

    (stage_dir / "summary.json").write_text(json.dumps(
        {f"{v}__{s}": {"total": d["score"]["total_score"], "comfort": d["score"]["comfort_score"], "subsystems": d["subsystems"], "v9_diag": d.get("v9_diag", {})} for (v, s), d in res.items()},
        indent=2,
    ))


if __name__ == "__main__":
    main()
