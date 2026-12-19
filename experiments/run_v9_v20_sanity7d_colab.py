"""Ultra-Fast 18-Task 7-Day (`2,016`-step) Colab Screen for `V9_v20` Direct Hysteresis Pulse-Coast (~9 min, ~0.11 CU)!

Reuses the 6 ALREADY-CACHED 7-day `V9_v19_Base` JSONs in `results/v9_v19_sanity7d/episodes/`.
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
VARIANTS = ["V9_v20_CoolMed", "V9_v20_CoolDeep", "V9_v20_HeatCool"]
ALL_PAIRS = [(v, s) for v in VARIANTS for s, _ in SCENARIOS]
assert len(ALL_PAIRS) == 18


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v9_v20_sanity7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v9_v20_pulse import V20_VARIANTS as V9_VARIANTS",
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
    from experiments.v9_v20_pulse import V20_VARIANTS

    for v, cls in V20_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V20_VARIANTS)} V20 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v20s.py", "exec")

    base_dir = ROOT / "results/v9_v19_sanity7d/episodes"
    base_map = {sc: read_json(base_dir / episode_fname("V9_v19_Base", sc)) for sc, _ in SCENARIOS}
    w_map = dict(SCENARIOS)

    stage_dir = ROOT / "results/v9_v20_sanity7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v, s in ALL_PAIRS if not (ep_dir / episode_fname(v, s)).exists()]
    tasks.sort(key=lambda x: (x[1], x[0]))
    print(f"[plan] Pending 7-day V20 tasks: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    if tasks:
        print("[before]", account(), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v9_v20_sanity7d"
        t0 = time.monotonic()
        try:
            for i in range(min(3, max(1, (len(tasks) + 3) // 4))):
                sname = f"sbv20s_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v20_s_bundle.zip"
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
                        "experiments/v9_v20_pulse.py",
                        "results/v3_diagnostic/ood10_spec.json",
                    ]:
                        zf.write(ROOT / rel, rel)
                    zf.writestr("v9_v20_sanity7d/worker.py", worker_src)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    for fut in as_completed([pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            shards = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                shards[i % len(active)].append(it)

            def _run_shard(sname: str, shard):
                launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "s20", remote_stage)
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
                        sc = d["scenario"]; b = base_map[sc]; w = w_map[sc]
                        tn, tb = d["score"]["total_score"], b["score"]["total_score"]
                        vd = d.get("v9_diag", {}); ct = d.get("control", {})
                        dp = w * (tn - tb) * 1e5
                        dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
                        print(
                            f"[{sname}] {d['variant']:15s} {sc:28s} dB={(tn/tb-1)*100:+6.2f}% dP={dp:+5.2f} dCm={dcm:+5.2f} "
                            f"on={ct.get('ahu_on_frac_occupied',1):.3f} r={vd.get('z_rec',0):.2f} fp={vd.get('z_fp',0):2d} "
                            f"cp={vd.get('cp_off',0):4d}/{vd.get('cp_chg',0):4d} mp={vd.get('mp_off',0):4d} "
                            f"hp={vd.get('hp_off',0):4d}/{vd.get('hp_chg',0):4d} vc={vd.get('v_c',0):2d} vh={vd.get('v_h',0):2d} "
                            f"ms={d.get('policy_mean_ms',0):.1f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_s20.code" in st_names:
                        wait_bg_job(sname, "s20", remote_stage, timeout_s=60)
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
            print(f"[done] All 18 fast 7-day V20 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            print("[after]", account(), flush=True)

    summary = {}
    print("\n=== FAST 7-DAY V20 DIRECT HYSTERESIS PULSE-COAST SCREEN (vs cached V9_v19_Base) ===", flush=True)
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
                dBase_pct=(tn/tb-1)*100, dP_e5=dp, dBu=dbu, dCh=dch, dBl=dbl, dCm=dcm,
                on_occ=ct.get("ahu_on_frac_occupied", 1.0), z_rec=vd.get("z_rec", 0), z_fp=vd.get("z_fp", 0),
                cp_off=vd.get("cp_off", 0), cp_chg=vd.get("cp_chg", 0), mp_off=vd.get("mp_off", 0),
                hp_off=vd.get("hp_off", 0), hp_chg=vd.get("hp_chg", 0),
                v_c=vd.get("v_c", 0), v_h=vd.get("v_h", 0), jit=vd.get("jit_skip", 0), ms=d.get("policy_mean_ms", 0),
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
                f"cp={r['cp_off']}/{r['cp_chg']} mp={r['mp_off']} hp={r['hp_off']}/{r['hp_chg']} "
                f"vc={r['v_c']} vh={r['v_h']} jit={r['jit']} ms={r['ms']:.1f}",
                flush=True,
            )
    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
