"""Fast 7-Day (`2,016`-step) Colab Screen for ThermoBalance V10 Probe 1 (5 orthogonal physics levers + X-ray).

Selective 45-task matrix across 10 core scenarios (`60.6%` of total 40-ep proxy, incl. `85z train_2/fb2`
and `34.4%`-toll `ood_b1/fb3`!) on 3 `--high-mem` CPU VMs (~9-11 min wall-clock, ~0.16 CU).
100% Colab simulation / 0% local simulation. Resumable; retries transient TLS/SSLEOFError blips.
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
W_OD = 0.324 / 10.0
W_TR = 0.676 / 30.0

HEAT_SCENARIOS = [
    ("ood_b4/fairbanks_1", W_OD),
    ("ood_b0/minneapolis_1", W_OD),
    ("building_train_1/fairbanks_1", W_TR),
    ("building_train_8/fairbanks_8", W_TR),
    ("ood_b2/denver_1", W_OD),
    ("ood_b1/fairbanks_3", W_OD),
    ("building_train_2/fairbanks_2", W_TR),
]
COOL_SCENARIOS = [
    ("ood_b0/phoenix_5", W_OD),
    ("ood_b4/singapore_5", W_OD),
    ("ood_b3/phoenix_7", W_OD),
]
ALL_SCENARIOS = HEAT_SCENARIOS + COOL_SCENARIOS
W_MAP = dict(ALL_SCENARIOS)

VARIANT_SCENARIOS: dict[str, list[str]] = {
    "V10_Base": [s for s, _ in ALL_SCENARIOS],
    "V10_HeatDuty_Low": [s for s, _ in HEAT_SCENARIOS],
    "V10_HeatDuty_Deep": [s for s, _ in HEAT_SCENARIOS],
    "V10_PontryaginPre": [s for s, _ in HEAT_SCENARIOS],
    "V10_CoolTurbo": [s for s, _ in COOL_SCENARIOS] + ["ood_b2/denver_1"],
    "V10_TankTOU_PreVac": [s for s, _ in ALL_SCENARIOS],
}
ALL_PAIRS = [(v, sc) for v, scs in VARIANT_SCENARIOS.items() for sc in scs]
assert len(ALL_PAIRS) == 45, len(ALL_PAIRS)


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v10_probe1_7d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from experiments.v10_probe1 import V10_PROBE1_VARIANTS as V9_VARIANTS",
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


def _extra_tag(variant: str, vd: dict) -> str:
    if variant == "V10_Base":
        return (
            f"vh={vd.get('x_vh_idle_kwh', 0):.0f}kWh lp={vd.get('x_heat_lp', '')} "
            f"pre={vd.get('x_pre_on', 0)} s06={vd.get('x_0555_mean', 0):+.2f} "
            f"tw19={vd.get('x_1855_tw', 0):.0f} nfB={vd.get('x_nf_blk', 0)}"
        )
    if variant.startswith("V10_HeatDuty"):
        return (
            f"hd={vd.get('hd_chg', 0)}/{vd.get('hd_off', 0)}(fr={vd.get('hd_free', 0)},ab={vd.get('hd_ab', 0)}) "
            f"pad={vd.get('hd_pad', 0):.3f}"
        )
    if variant == "V10_PontryaginPre":
        return f"sk={vd.get('pt_skip', 0)} bg={vd.get('pt_bang', 0)} m={vd.get('pt_mult', [])}"
    if variant == "V10_CoolTurbo":
        return (
            f"nf={vd.get('nf_night', 0)}/{vd.get('nf_morn', 0)}/{vd.get('nf_eve', 0)} "
            f"sub={vd.get('ct_sub', 0)} trp={vd.get('ct_trop', 0)} nn={vd.get('ct_noon', 0)} sun={vd.get('ct_sun', 0)}"
        )
    if variant == "V10_TankTOU_PreVac":
        return f"tkC={vd.get('tk_chg', 0)} tkD={vd.get('tk_pre', 0)} pvZ={vd.get('tk_pvz', 0)}"
    return ""


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ROOT / "policies").glob("*.py")):
            zf.write(p, f"policies/{p.name}")
        for p in sorted((ROOT / "experiments").glob("*.py")):
            if p.name.startswith("run_"):
                continue
            zf.write(p, f"experiments/{p.name}")
        for rel in ("results/v3_diagnostic/ood10_spec.json",):
            zf.write(ROOT / rel, rel)
        # Also place root copy for diag_v3_worker.py fallback
        zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "ood10_spec.json")
        v6w = ROOT / "policies" / "v6_weights.json"
        if v6w.exists():
            zf.write(v6w, "policies/v6_weights.json")
        zf.writestr("v10_probe1_7d/worker.py", worker_src)


def _cost_rank(pair: tuple[str, str]) -> tuple[int, str, str]:
    v, sc = pair
    # Schedule heaviest buildings (`85z`, `ood_b4`, `V10_Base`) first for tight load balancing & quick deltas
    w_sc = 0 if "fairbanks_2" in sc else (1 if "ood_b4" in sc else 2)
    w_v = 0 if v == "V10_Base" else 1
    return (w_sc, str(w_v), f"{sc}:{v}")


def main() -> None:
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v10_probe1 import V10_PROBE1_VARIANTS

    for v, cls in V10_PROBE1_VARIANTS.items():
        mock_verify_policy(cls)
    print(f"[local-mock] Verified all {len(V10_PROBE1_VARIANTS)} V10 Probe 1 variants (0 simulator).", flush=True)

    worker_src = _build_worker()
    compile(worker_src, "worker_v10_p1.py", "exec")

    stage_dir = ROOT / "results/v10_probe1_7d"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, sc) for v, sc in ALL_PAIRS if not (ep_dir / episode_fname(v, sc)).exists()]
    tasks.sort(key=_cost_rank)
    print(f"[plan] Pending 7-day V10 Probe 1 tasks: {len(tasks)}/{len(ALL_PAIRS)}", flush=True)

    if tasks:
        print("[before]", retry(account, attempts=5, delay=4.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v10_probe1_7d"
        t0 = time.monotonic()
        try:
            n_vms = min(3, max(1, (len(tasks) + 4) // 5))
            for i in range(n_vms):
                sname = f"sbv10p1_{run_tag}_{i+1}"
                attempted.append(sname)
                out = retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=4, delay=5.0)
                print(out, flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v10_p1_bundle.zip"
                _bundle_zip(zpath, worker_src)
                print(f"[bundle] {zpath.stat().st_size / 1024:.1f} KB", flush=True)
                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    futs = [
                        pool.submit(lambda sn=s: retry(lambda: bootstrap_and_stage_vm(sn, zpath), attempts=3, delay=6.0))
                        for s in active
                    ]
                    for fut in as_completed(futs):
                        fut.result()
            print(f"[stage-init] {len(active)} VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Snake-draft sharding for even runtime across VMs
            shards: list[list[tuple[str, str]]] = [[] for _ in range(len(active))]
            for i, it in enumerate(tasks):
                g = i // len(active)
                sl = (i % len(active)) if (g % 2 == 0) else (len(active) - 1 - (i % len(active)))
                shards[sl].append(it)
            for sn, sh in zip(active, shards):
                print(f"  [{sn}] {len(sh)} tasks", flush=True)

            def _run_shard(sname: str, shard: list[tuple[str, str]]) -> None:
                retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_7D}, "p1", remote_stage), attempts=4, delay=5.0)
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    out_names = set(
                        retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=5, delay=4.0).splitlines()
                    )
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(
                            lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                            attempts=5,
                            delay=4.0,
                        )
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        v_name = d["variant"]
                        sc = d["scenario"]
                        vd = d.get("v9_diag", {})
                        tot = d["score"]["total_score"]
                        cm = d["score"]["comfort_score"]
                        bp_loc = ep_dir / episode_fname("V10_Base", sc)
                        delta_s = ""
                        if v_name != "V10_Base" and bp_loc.exists():
                            b = read_json(bp_loc)
                            tb = b["score"]["total_score"]
                            dp = W_MAP[sc] * (tot - tb) * 1e5
                            dcm = W_MAP[sc] * (cm - b["score"]["comfort_score"]) * 1e5
                            delta_s = f" dB={(tot/tb-1)*100:+6.2f}% dP={dp:+5.2f} dCm={dcm:+5.2f}"
                        print(
                            f"[{sname}] {v_name:18s} {sc:28s} tot={tot:.5f}{delta_s} "
                            f"r={vd.get('z_rec', 0):.3f} fp={vd.get('z_fp', 0):2d} "
                            f"ms={d.get('policy_mean_ms', 0):.1f} {_extra_tag(v_name, vd)} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(
                        retry(lambda: cli("ls", "-s", sname, remote_stage), attempts=5, delay=4.0).splitlines()
                    )
                    if "exit_p1.code" in st_names:
                        retry(lambda: wait_bg_job(sname, "p1", remote_stage, timeout_s=60), attempts=3, delay=4.0)
                        out_names = set(
                            retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=5, delay=4.0).splitlines()
                        )
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(
                                lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                attempts=5,
                                delay=4.0,
                            )
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: missing after exit: {pending}")
                        break
                    time.sleep(10)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                for fut in as_completed([pool.submit(_run_shard, s, sh) for s, sh in zip(active, shards)]):
                    fut.result()
            print(f"[done] All {len(tasks)} fast 7-day V10 Probe 1 tasks finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    retry(lambda sn=sname: stop_session(sn), attempts=4, delay=4.0)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            try:
                print("[after]", retry(account, attempts=5, delay=4.0), flush=True)
            except Exception as exc:
                print(f"[warn] after account: {exc}", flush=True)

    # Aggregate & print full report + X-ray
    base_map = {sc: read_json(ep_dir / episode_fname("V10_Base", sc)) for sc, _ in ALL_SCENARIOS}

    print("\n=== V10_Base 7-DAY PHYSICS X-RAY ===", flush=True)
    xray = {}
    for sc, w in ALL_SCENARIOS:
        b = base_map[sc]
        vd = b.get("v9_diag", {})
        sc_tot = b["score"]["total_score"]
        sub = b["subsystems"]
        xray[sc] = dict(
            tot=sc_tot,
            w_e5=w * sc_tot * 1e5,
            bu_e5=w * sub["burner_reward_loss"] * 1e5,
            ch_e5=w * sub["chiller_reward_loss"] * 1e5,
            bl_e5=w * sub["blower_reward_loss"] * 1e5,
            cm_e5=w * b["score"]["comfort_score"] * 1e5,
            z_rec=vd.get("z_rec", 0),
            z_fp=vd.get("z_fp", 0),
            vh_idle_kwh=vd.get("x_vh_idle_kwh", 0),
            heat_lp=vd.get("x_heat_lp", ""),
            cool_lpv=vd.get("x_cool_lpv", 0),
            pre_on=vd.get("x_pre_on", 0),
            s06_mean=vd.get("x_0555_mean", 0),
            s06_min=vd.get("x_0555_min", 0),
            tw19=vd.get("x_1855_tw", 0),
            mg_mk=vd.get("x_mg_mk", []),
            nf=f"{vd.get('nf_night',0)}/{vd.get('nf_morn',0)}/{vd.get('nf_eve',0)}",
            nf_blk=vd.get("x_nf_blk", 0),
            qerr_h=vd.get("x_qerr_h", {}),
            ms=b.get("policy_mean_ms", 0),
        )
        xr = xray[sc]
        print(
            f"  {sc:28s} wP={xr['w_e5']:6.2f} (bu={xr['bu_e5']:5.2f} ch={xr['ch_e5']:5.2f} bl={xr['bl_e5']:4.2f} cm={xr['cm_e5']:4.2f}) "
            f"vh={xr['vh_idle_kwh']:5.0f}kWh lp={xr['heat_lp']:9s} pre={xr['pre_on']:3d} "
            f"s06={xr['s06_mean']:+.2f}/{xr['s06_min']:+.2f} tw19={xr['tw19']:.0f} mg={xr['mg_mk']} "
            f"nf={xr['nf']}(blk={xr['nf_blk']}) r={xr['z_rec']:.3f} fp={xr['z_fp']:2d} qerr={xr['qerr_h']}",
            flush=True,
        )

    print("\n=== FAST 7-DAY V10 PROBE 1 ORTHOGONAL LEVER SCREEN (vs V10_Base) ===", flush=True)
    summary: dict[str, dict] = {"xray": xray, "variants": {}}
    for v in [k for k in VARIANT_SCENARIOS if k != "V10_Base"]:
        scs = VARIANT_SCENARIOS[v]
        rows = {}
        sum_dp = sum_bu = sum_ch = sum_bl = sum_pm = sum_cm = 0.0
        wins = tot_fp = base_fp = 0
        for sc in scs:
            d = read_json(ep_dir / episode_fname(v, sc))
            b = base_map[sc]
            w = W_MAP[sc]
            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
            dp = w * (tn - tb) * 1e5
            dbu = w * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
            dch = w * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
            dbl = w * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
            dpm = w * (d["subsystems"]["pump_reward_loss"] - b["subsystems"]["pump_reward_loss"]) * 1e5
            dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
            sum_dp += dp; sum_bu += dbu; sum_ch += dch; sum_bl += dbl; sum_pm += dpm; sum_cm += dcm
            if tn < tb - 1e-12:
                wins += 1
            vd = d.get("v9_diag", {}); vdb = b.get("v9_diag", {})
            tot_fp += int(vd.get("z_fp", 0)); base_fp += int(vdb.get("z_fp", 0))
            rows[sc] = dict(
                dBase_pct=(tn / tb - 1.0) * 100.0,
                dP_e5=dp, dBu=dbu, dCh=dch, dBl=dbl, dPm=dpm, dCm=dcm,
                r0=vdb.get("z_rec", 0), z_rec=vd.get("z_rec", 0),
                fp0=vdb.get("z_fp", 0), z_fp=vd.get("z_fp", 0),
                a_pred=vd.get("a_pred", 0), a_prec=vd.get("a_prec", 1),
                ms0=b.get("policy_mean_ms", 0), ms=d.get("policy_mean_ms", 0),
                tag=_extra_tag(v, vd),
            )
        summary["variants"][v] = dict(
            n=len(scs), wins=wins, sum_dP_e5=sum_dp,
            dBu=sum_bu, dCh=sum_ch, dBl=sum_bl, dPm=sum_pm, dCm=sum_cm,
            tot_fp=tot_fp, base_fp=base_fp, rows=rows,
        )
        print(
            f"\n[{v}] ({wins}/{len(scs)} wins, fp:{base_fp}->{tot_fp}) | dP={sum_dp:+6.2f}e-5 "
            f"(bu={sum_bu:+5.2f} ch={sum_ch:+5.2f} bl={sum_bl:+5.2f} pm={sum_pm:+5.2f} cm={sum_cm:+5.2f})",
            flush=True,
        )
        for sc, r in rows.items():
            print(
                f"  {sc:28s} dB={r['dBase_pct']:+6.2f}% dP={r['dP_e5']:+5.2f} "
                f"(bu={r['dBu']:+5.2f} ch={r['dCh']:+5.2f} bl={r['dBl']:+5.2f} cm={r['dCm']:+5.2f}) "
                f"r:{r['r0']:.3f}->{r['z_rec']:.3f} fp={r['z_fp']:2d} ms={r['ms0']:.1f}->{r['ms']:.1f} {r['tag']}",
                flush=True,
            )

    (stage_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {stage_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
