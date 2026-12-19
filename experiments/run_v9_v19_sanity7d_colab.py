"""Fast 7-Day (`2,016`-step) 24-Task Colab Breakthrough Screen (`v9_v19_sanity7d`, 3 VMs, ~13 min, ~0.18 CU)!

Tests 3 genuinely new, orthogonal first-principles physics breakthroughs against `V9_v19_Base`:
  1. `V9_v19_Base`      : Clean synthesis of best verified `v17/v18` settings (`7.5h, hp_day=0.255/0.275, Cool200/13h`).
  2. `V9_v19_CoolPulse` : Partially-Empty Cooling AHU Closed-Loop Hysteresis Pulse-Coast (stops central `285 K`
                          cooling coil from blasting `MIN_DAMPER=0.10` chilled air into confirmed-vacant rooms!).
  3. `V9_v19_AllPulse`  : `CoolPulse` + Morning Low-Load Cooling Pulse + Afternoon Partially-Empty Heating Pulse!
  4. `V9_v19_PreOpt`    : Non-Starved Heating JIT Prestart Compression (`train_8/fb8 dp90=5.8 bar!`)
                          + Starved-Cooling Extended Weekend `16c` Off-Peak Pre-Cooling (`ood_b0/phoenix_5`!).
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
SCENARIOS = [
    ("ood_b0/phoenix_5", 0.324 / 10),
    ("ood_b4/singapore_5", 0.324 / 10),
    ("ood_b2/atlanta_4", 0.324 / 10),
    ("building_train_1/phoenix_5", 0.676 / 30),
    ("building_train_8/fairbanks_8", 0.676 / 30),
    ("ood_b0/minneapolis_1", 0.324 / 10),
]
VARIANTS = ["V9_v19_Base", "V9_v19_CoolPulse", "V9_v19_AllPulse", "V9_v19_PreOpt"]
ALL_PAIRS = [(v, s) for v in VARIANTS for s, _ in SCENARIOS]
W_MAP = dict(SCENARIOS)
assert len(ALL_PAIRS) == 24


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v19_sanity7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v19_breakthrough import V19_VARIANTS as V9_VARIANTS",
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
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v9_v19_breakthrough import V19_VARIANTS

    for v, cls in V19_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V19_VARIANTS)} V19 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    assert 'hasattr(policy, "v9_diagnostics")' in worker_src
    compile(worker_src, "worker_v19s.py", "exec")

    stage_dir = ROOT / "results/v9_v19_sanity7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    # Balance largest scenarios (ood_b4, train_8, train_1) evenly across the 3 VMs
    tasks.sort(key=lambda x: (x[1], x[0]))
    print(f"[plan] Pending fast 7-day tasks: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v19_sanity7d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 3) // 4))
            for i in range(n_vms):
                sname = f"sbv19s_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v19_s_bundle.zip"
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
                        "experiments/v9_v15_emdeconv.py",
                        "experiments/v9_v16_plant.py",
                        "experiments/v9_v17_probe.py",
                        "experiments/v9_v19_breakthrough.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v19_sanity7d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                shards[i % len(active)].append(it)

            def _run_shard(sname: str, shard):
                if not shard:
                    return
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "s19", remote_stage)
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
                        ct = d.get("control", {})
                        print(
                            f"[{sname}] {d['variant']:16s} {d['scenario']:28s} tot={d['score']['total_score']:.6f} "
                            f"cm={d['score']['comfort_score']:.6f} on={ct.get('ahu_on_frac_occupied',1):.3f} "
                            f"r={vd.get('z_rec',0):.2f} fp={vd.get('z_fp',0):2d} "
                            f"cp={vd.get('cp_off',0):4d}/{vd.get('cp_chg',0):4d} hp={vd.get('hp_off',0):3d} mp={vd.get('mp_off',0):3d} "
                            f"jit={vd.get('jit_skip',0):3d} sun={vd.get('sun_cool',0):3d} ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_s19.code" in st_names:
                        wait_bg_job(sname, "s19", remote_stage, timeout_s=60)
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
            print(f"[done] All 24 fast 7-day V19 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    base_map = {sc: read_json(ep_dir / episode_fname("V9_v19_Base", sc)) for sc, _ in SCENARIOS}
    summary = {}
    print("\n=== FAST 7-DAY V19 ORTHOGONAL BREAKTHROUGH SCREEN (vs V9_v19_Base) ===", flush=True)
    for v in VARIANTS:
        rows = {}
        sum_dp = sum_bu = sum_ch = sum_bl = sum_cm = 0.0
        wins = tot_fp = 0
        for sc, w in SCENARIOS:
            d = read_json(ep_dir / episode_fname(v, sc))
            b = base_map[sc]
            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
            dp = w * (tn - tb) * 1e5
            dbu = w * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
            dch = w * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
            dbl = w * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
            dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            sum_dp += dp; sum_bu += dbu; sum_ch += dch; sum_bl += dbl; sum_cm += dcm
            if tn < tb - 1e-12: wins += 1
            vd = d.get("v9_diag", {}); ct = d.get("control", {})
            tot_fp += int(vd.get("z_fp", 0))
            rows[sc] = dict(
                tot=tn, dBase_pct=(tn/tb-1)*100, dP_e5=dp, dBu=dbu, dCh=dch, dBl=dbl, dCm=dcm,
                on_occ=ct.get("ahu_on_frac_occupied", 1.0), z_rec=vd.get("z_rec", 0), z_fp=vd.get("z_fp", 0),
                cp_off=vd.get("cp_off", 0), cp_chg=vd.get("cp_chg", 0), hp_off=vd.get("hp_off", 0),
                mp_off=vd.get("mp_off", 0), jit_skip=vd.get("jit_skip", 0), sun_cool=vd.get("sun_cool", 0),
                dpS=vd.get("deep_pre_steps", 0), ms=d.get("policy_mean_ms", 0),
            )
        summary[v] = dict(wins=wins, sum_dP_e5=sum_dp, dBu=sum_bu, dCh=sum_ch, dBl=sum_bl, dCm=sum_cm, tot_fp=tot_fp, rows=rows)
        print(
            f"\n[{v}] ({wins}/6 beat Base, fp={tot_fp}) | dP={sum_dp:+6.2f}e-5 "
            f"(bu={sum_bu:+5.2f} ch={sum_ch:+5.2f} bl={sum_bl:+5.2f} cm={sum_cm:+5.2f})",
            flush=True,
        )
        for sc, r in rows.items():
            print(
                f"  {sc:28s} dB={r['dBase_pct']:+6.2f}% dP={r['dP_e5']:+5.2f} "
                f"(bu={r['dBu']:+5.2f} ch={r['dCh']:+5.2f} bl={r['dBl']:+5.2f} cm={r['dCm']:+5.2f}) "
                f"on={r['on_occ']:.3f} r={r['z_rec']:.2f} fp={r['z_fp']:2d} "
                f"cp={r['cp_off']}/{r['cp_chg']} hp={r['hp_off']} mp={r['mp_off']} jit={r['jit_skip']} sun={r['sun_cool']} ms={r['ms']:.1f}",
                flush=True,
            )
    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
