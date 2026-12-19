"""Unified Full-30-Day (`8,640`-step) Verification (ALL 10/10 OOD = 100% OD10 + Top 5 Train = 75.6% Official Proxy!)
+ Complete Standalone Anti-Timeout Verification Suite for `policies/energy_balanced_v13.py` on 3 Colab VMs.

Evaluates standalone `ThermoBalanceV13Policy` head-to-head against exact cached 30-day `V9_v23_Champ`,
`energy_balanced_v11`, AND `energy_balanced_v12`, AND executes `experiments/test_energy_balanced_v13.py`
on a clean idle VM CPU first. 100% Colab simulation / 0% local simulation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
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
    episode_fname,
    launch_bg_job,
    wait_bg_job,
)
from experiments.v12_colab_helper import build_starter_kit_tar, robust_stage_vm

STEPS_30D = 8640
W_OD = 0.324 / 10.0
W_TR = 0.676 / 30.0

# ALL 10/10 OOD (100% of OD10) + Top 5 Train (49.0% of TR30) = 75.6% of official 40-ep proxy!
VERIFY_SCENARIOS = [
    ("ood_b4/fairbanks_1", W_OD),
    ("ood_b0/minneapolis_1", W_OD),
    ("ood_b0/phoenix_5", W_OD),
    ("ood_b3/minneapolis_2", W_OD),
    ("ood_b4/singapore_5", W_OD),
    ("ood_b2/denver_1", W_OD),
    ("ood_b2/atlanta_4", W_OD),
    ("ood_b1/singapore_2", W_OD),
    ("ood_b3/phoenix_7", W_OD),
    ("ood_b1/fairbanks_3", W_OD),
    ("building_train_1/fairbanks_1", W_TR),
    ("building_train_8/fairbanks_8", W_TR),
    ("building_train_1/phoenix_5", W_TR),
    ("building_train_2/fairbanks_2", W_TR),
    ("building_train_8/phoenix_4", W_TR),
]
W_MAP = dict(VERIFY_SCENARIOS)
VARIANT = "energy_balanced_v13"


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v13_verify30d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from policies.energy_balanced_v13 import Policy as _V13Pol\n    V9_VARIANTS = {'energy_balanced_v13': _V13Pol}",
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


def _bundle_zip(zpath: Path, worker_src: str) -> None:
    keep_policies = {
        "__init__.py",
        "energy_balanced_v2.py",
        "energy_balanced_v3.py",
        "energy_balanced_v4.py",
        "energy_balanced_v5.py",
        "energy_balanced_v6.py",
        "energy_balanced_v7.py",
        "energy_balanced_v8.py",
        "energy_balanced_v9.py",
        "energy_balanced_v12.py",
        "energy_balanced_v13.py",
    }
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder_name in ("policies", "experiments", "colab_tools"):
            fd = ROOT / folder_name
            if fd.exists():
                for p in sorted(fd.glob("*.py")):
                    if (
                        folder_name == "experiments"
                        and p.name.startswith("run_")
                        and p.name not in ("run_v4_ablations_colab.py", "run_v5_pipeline_colab.py")
                    ):
                        continue
                    if folder_name == "policies" and p.name not in keep_policies:
                        continue
                    zf.write(p, f"{folder_name}/{p.name}")
        for extra_rel, arc_name in (
            ("results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json"),
            ("results/v3_diagnostic/ood10_spec.json", "ood10_spec.json"),
            ("policies/v6_weights.json", "policies/v6_weights.json"),
        ):
            ep = ROOT / extra_rel
            if ep.exists():
                zf.write(ep, arc_name)
        zf.writestr("v13_verify30d/worker.py", worker_src)


def _cost_rank(sc: str) -> tuple[int, str]:
    if "fairbanks_2" in sc:
        return (0, sc)
    if "ood_b1" in sc:
        return (1, sc)
    if "ood_b4" in sc or "ood_b2" in sc:
        return (2, sc)
    return (3, sc)


def main() -> None:
    from experiments.v8_colab_utils import account, cli, read_json, retry, stop_session

    worker_src = _build_worker()
    compile(worker_src, "worker_v13_v30d.py", "exec")

    v9_ep_dir = ROOT / "results/energy_balanced_v9_v23_full40/episodes"
    v11_ep_dir = ROOT / "results/energy_balanced_v11_verification/episodes_30d"
    v12_ep_dir = ROOT / "results/energy_balanced_v12_verification/episodes_30d"
    v9_map, v11_map, v12_map = {}, {}, {}
    for sc, _ in VERIFY_SCENARIOS:
        p9 = v9_ep_dir / episode_fname("V9_v23_Champ", sc)
        p11 = v11_ep_dir / episode_fname("energy_balanced_v11", sc)
        p12 = v12_ep_dir / episode_fname("energy_balanced_v12", sc)
        assert p9.exists(), f"Missing cached V9_v23 30d episode: {p9}"
        assert p11.exists(), f"Missing cached V11 30d episode: {p11}"
        assert p12.exists(), f"Missing cached V12 30d episode: {p12}"
        v9_map[sc] = read_json(p9)
        v11_map[sc] = read_json(p11)
        v12_map[sc] = read_json(p12)

    out_dir = ROOT / "results/energy_balanced_v13_verification"
    ep_dir = out_dir / "episodes_30d"
    ep_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "colab_tests.json"

    pending_scs = [sc for sc, _ in VERIFY_SCENARIOS if not (ep_dir / episode_fname(VARIANT, sc)).exists()]
    pending_scs.sort(key=_cost_rank)
    need_standalone = not receipt_path.exists()
    print(
        f"[plan] Pending 30d V13 episodes: {len(pending_scs)}/{len(VERIFY_SCENARIOS)} | standalone_gates={need_standalone}",
        flush=True,
    )

    if pending_scs or need_standalone:
        print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v13_verify30d"
        t0 = time.monotonic()
        try:
            n_vms = 1 if (len(pending_scs) <= 4) else min(3, max(1, len(pending_scs)))
            for i in range(n_vms):
                sname = f"sbv13f_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=6, delay=6.0), flush=True)
                active.append(sname)
            time.sleep(8.0)

            with tempfile.TemporaryDirectory() as tmp:
                sk_tar = build_starter_kit_tar(Path(tmp) / "starter-kit.tar.gz")
                zpath = Path(tmp) / "v13_final_bundle.zip"
                _bundle_zip(zpath, worker_src)
                print(f"[bundle] sk={sk_tar.stat().st_size / 1024:.1f} KB, code={zpath.stat().st_size / 1024:.1f} KB", flush=True)
                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    def _stage(idx: int, sn: str):
                        time.sleep(idx * 2.5)
                        try:
                            robust_stage_vm(sn, sk_tar, zpath, attempts=6, delay=3.5)
                            return sn, None
                        except Exception as exc:
                            return sn, exc

                    healthy = []
                    for fut in as_completed([pool.submit(_stage, i, s) for i, s in enumerate(active)]):
                        sn, err = fut.result()
                        if err is None:
                            healthy.append(sn)
                        else:
                            print(f"[stage-warn] Dropping flaky VM {sn}: {err}", flush=True)
                            try:
                                retry(lambda s=sn: stop_session(s), attempts=5, delay=4.0)
                            except Exception:
                                pass
                    if not healthy:
                        raise RuntimeError("All VMs failed bootstrap!")
                    active = sorted(healthy)
            print(f"[stage-init] {len(active)} healthy VMs staged in {time.monotonic()-t0:.1f}s", flush=True)

            # Balanced 3-VM sharding (VM 2 runs standalone anti-timeout gates FIRST on 100% idle CPU!)
            shards: list[list[tuple[str, str]]] = [[] for _ in range(len(active))]
            if len(active) == 3:
                vm_pref = {
                    # VM 0: ~35 min
                    "building_train_2/fairbanks_2": 0,
                    "ood_b2/denver_1": 0,
                    "ood_b0/minneapolis_1": 0,
                    "building_train_1/fairbanks_1": 0,
                    "ood_b4/singapore_5": 0,
                    # VM 1: ~36 min
                    "ood_b1/singapore_2": 1,
                    "ood_b1/fairbanks_3": 1,
                    "ood_b2/atlanta_4": 1,
                    "ood_b0/phoenix_5": 1,
                    "building_train_8/fairbanks_8": 1,
                    # VM 2: standalone gates first on idle CPU (~13 min) + ~25 min = ~38 min
                    "ood_b4/fairbanks_1": 2,
                    "ood_b3/minneapolis_2": 2,
                    "building_train_1/phoenix_5": 2,
                    "ood_b3/phoenix_7": 2,
                    "building_train_8/phoenix_4": 2,
                }
                for sc in pending_scs:
                    shards[vm_pref.get(sc, 0)].append((VARIANT, sc))
            else:
                for idx_s, sc in enumerate(pending_scs):
                    shards[idx_s % len(active)].append((VARIANT, sc))

            def _run_vm(vm_idx: int, sname: str, shard: list[tuple[str, str]], run_gates: bool) -> None:
                if run_gates:
                    print(f"[{sname}] Launching standalone V13 anti-timeout verification suite (idle CPU first)...", flush=True)
                    launch_code = f"""
import os, subprocess, sys
from pathlib import Path
st = Path('{remote_stage}/gates')
st.mkdir(parents=True, exist_ok=True)
cmd = f"{{sys.executable}} -Bu /content/work/experiments/test_energy_balanced_v13.py {remote_stage}/gates/colab_tests.json; echo $? > {remote_stage}/gates/exit.tmp && mv {remote_stage}/gates/exit.tmp {remote_stage}/gates/exit.code"
with (st / 'log.txt').open('w') as log:
    p = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'), start_new_session=True)
print('GATES_LAUNCHED', p.pid)
"""
                    ack = retry(lambda: cli("exec", "-s", sname, "--timeout", "45", code=launch_code, timeout=70), attempts=8, delay=5.0)
                    print(f"[{sname}] {ack.strip()}", flush=True)
                    g_deadline = time.monotonic() + 2100
                    while time.monotonic() < g_deadline:
                        try:
                            g_names = set(
                                retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/gates"), attempts=8, delay=5.0).splitlines()
                            )
                        except Exception:
                            time.sleep(10)
                            continue
                        if "exit.code" in g_names:
                            rc = retry(
                                lambda: cli(
                                    "exec", "-s", sname, "--timeout", "25",
                                    code=f"from pathlib import Path; print(Path('{remote_stage}/gates/exit.code').read_text().strip())",
                                    timeout=50,
                                ),
                                attempts=8, delay=5.0,
                            ).strip()
                            log_txt = retry(
                                lambda: cli(
                                    "exec", "-s", sname, "--timeout", "30",
                                    code=f"from pathlib import Path; print(Path('{remote_stage}/gates/log.txt').read_text()[-6000:])",
                                    timeout=55,
                                ),
                                attempts=8, delay=5.0,
                            )
                            print(f"\n--- STANDALONE V13 GATES LOG ({sname}) ---\n{log_txt}", flush=True)
                            if "colab_tests.json" in g_names:
                                retry(
                                    lambda: cli("download", "-s", sname, f"{remote_stage}/gates/colab_tests.json", receipt_path),
                                    attempts=8, delay=5.0,
                                )
                            if rc != "0":
                                raise RuntimeError(f"Standalone V13 gates failed rc={rc}")
                            break
                        time.sleep(10)
                    else:
                        raise TimeoutError("Standalone V13 gates timed out")

                if shard:
                    retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "v30", remote_stage), attempts=8, delay=5.0)
                    pending = {episode_fname(v, sc) for v, sc in shard}
                    deadline = time.monotonic() + 5400
                    consec_err = 0
                    while time.monotonic() < deadline:
                        try:
                            out_names = set(
                                retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=5.0).splitlines()
                            )
                            consec_err = 0
                        except Exception as exc:
                            consec_err += 1
                            print(f"[{sname}] transient poll err ({consec_err}/8): {exc}", flush=True)
                            if consec_err >= 8:
                                raise
                            time.sleep(12)
                            continue
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(
                                lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                attempts=8,
                                delay=5.0,
                            )
                            d = read_json(tmp_p)
                            tmp_p.replace(loc)
                            pending.remove(fname)
                            sc = d["scenario"]; b9 = v9_map[sc]; b11 = v11_map[sc]; b12 = v12_map[sc]; w = W_MAP[sc]
                            tn, t9, t11, t12 = (
                                d["score"]["total_score"], b9["score"]["total_score"],
                                b11["score"]["total_score"], b12["score"]["total_score"],
                            )
                            vd = d.get("v9_diag", {})
                            dp12 = w * (tn - t12) * 1e5
                            dp9 = w * (tn - t9) * 1e5
                            print(
                                f"[{sname}] 30d {sc:28s} dV12={(tn/t12-1)*100:+6.2f}%({dp12:+5.2f}) "
                                f"dV9={(tn/t9-1)*100:+6.2f}%({dp9:+5.2f}) r={vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):2d} "
                                f"pH={vd.get('p_h_off',0):4d} lp={vd.get('lp_off',0):3d} "
                                f"ms={d.get('policy_mean_ms',0):.1f}/{d.get('policy_p95_ms',0):.1f} rem={len(pending)}",
                                flush=True,
                            )
                        try:
                            st_names = set(
                                retry(lambda: cli("ls", "-s", sname, remote_stage), attempts=8, delay=5.0).splitlines()
                            )
                        except Exception:
                            time.sleep(12)
                            continue
                        if "exit_v30.code" in st_names:
                            retry(lambda: wait_bg_job(sname, "v30", remote_stage, timeout_s=60), attempts=6, delay=5.0)
                            out_names = set(
                                retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=5.0).splitlines()
                            )
                            for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                                loc = ep_dir / fname
                                tmp_p = ep_dir / (fname + ".part")
                                retry(
                                    lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                    attempts=8,
                                    delay=5.0,
                                )
                                tmp_p.replace(loc)
                                pending.remove(fname)
                            if pending:
                                raise RuntimeError(f"{sname}: missing after exit: {pending}")
                            break
                        time.sleep(12)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [
                    pool.submit(_run_vm, i, s, shards[i], need_standalone and (i == len(active) - 1))
                    for i, s in enumerate(active)
                ]
                for fut in as_completed(futs):
                    fut.result()
            print(f"[done] All 15 30-day episodes + standalone gates finished in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    retry(lambda sn=sname: stop_session(sn), attempts=8, delay=5.0)
                except Exception as exc:
                    print(f"[warn] stop {sname}: {exc}", flush=True)
            try:
                print("[after]", retry(account, attempts=8, delay=5.0), flush=True)
            except Exception as exc:
                print(f"[warn] after account: {exc}", flush=True)

    # Full 30-day summary vs V12, V11, AND V9_v23_Champ!
    print("\n=== FULL 30-DAY (8,640-STEP) STANDALONE V13 vs V12, V11 & V9 (10/10 OOD + Top 5 Train = 75.6% Proxy) ===", flush=True)
    rows = {}
    sum_dp9 = sum_dp11 = sum_dp12 = sum_bu12 = sum_ch12 = sum_bl12 = sum_pm12 = sum_cm12 = 0.0
    od_dp9 = tr_dp9 = od_dp11 = tr_dp11 = od_dp12 = tr_dp12 = 0.0
    od_v9 = od_v11 = od_v12 = od_v13 = 0.0
    n_od = sum(1 for sc, _ in VERIFY_SCENARIOS if sc.startswith("ood_"))
    wins9 = od_wins9 = tr_wins9 = wins11 = od_wins11 = tr_wins11 = wins12 = od_wins12 = tr_wins12 = 0
    tot_fp = v12_fp = v11_fp = v9_fp = 0
    for sc, w in VERIFY_SCENARIOS:
        d = read_json(ep_dir / episode_fname(VARIANT, sc))
        b9, b11, b12 = v9_map[sc], v11_map[sc], v12_map[sc]
        tn, t9, t11, t12 = (
            d["score"]["total_score"], b9["score"]["total_score"],
            b11["score"]["total_score"], b12["score"]["total_score"],
        )
        dp9 = w * (tn - t9) * 1e5
        dp11 = w * (tn - t11) * 1e5
        dp12 = w * (tn - t12) * 1e5
        bu12 = w * (d["subsystems"]["burner_reward_loss"] - b12["subsystems"]["burner_reward_loss"]) * 1e5
        ch12 = w * (d["subsystems"]["chiller_reward_loss"] - b12["subsystems"]["chiller_reward_loss"]) * 1e5
        bl12 = w * (d["subsystems"]["blower_reward_loss"] - b12["subsystems"]["blower_reward_loss"]) * 1e5
        pm12 = w * (d["subsystems"]["pump_reward_loss"] - b12["subsystems"]["pump_reward_loss"]) * 1e5
        cm12 = w * (d["score"]["comfort_score"] - b12["score"]["comfort_score"]) * 1e5
        vd = d.get("v9_diag", {}); vd12 = b12.get("v9_diag", {}); vd11 = b11.get("v9_diag", {}); vd9 = b9.get("v9_diag", {})
        fp = int(vd.get("z_fp", 0)); fp12 = int(vd12.get("z_fp", 0)); fp11 = int(vd11.get("z_fp", 0)); fp9 = int(vd9.get("z_fp", 0))
        sum_dp9 += dp9; sum_dp11 += dp11; sum_dp12 += dp12
        sum_bu12 += bu12; sum_ch12 += ch12; sum_bl12 += bl12; sum_pm12 += pm12; sum_cm12 += cm12
        tot_fp += fp; v12_fp += fp12; v11_fp += fp11; v9_fp += fp9
        is_od = sc.startswith("ood_")
        if is_od:
            od_dp9 += dp9; od_dp11 += dp11; od_dp12 += dp12
            od_v9 += t9 / n_od; od_v11 += t11 / n_od; od_v12 += t12 / n_od; od_v13 += tn / n_od
            if dp9 < 0: od_wins9 += 1
            if dp11 < 0: od_wins11 += 1
            if dp12 < 0: od_wins12 += 1
        else:
            tr_dp9 += dp9; tr_dp11 += dp11; tr_dp12 += dp12
            if dp9 < 0: tr_wins9 += 1
            if dp11 < 0: tr_wins11 += 1
            if dp12 < 0: tr_wins12 += 1
        if dp9 < 0: wins9 += 1
        if dp11 < 0: wins11 += 1
        if dp12 < 0: wins12 += 1
        rows[sc] = dict(
            v9=t9, v11=t11, v12=t12, v13=tn,
            pct_vs_v12=(tn / t12 - 1.0) * 100.0, dP12_e5=dp12,
            pct_vs_v11=(tn / t11 - 1.0) * 100.0, dP11_e5=dp11,
            pct_vs_v9=(tn / t9 - 1.0) * 100.0, dP9_e5=dp9,
            dBu12=bu12, dCh12=ch12, dBl12=bl12, dPm12=pm12, dCm12=cm12,
            z_rec_v12=vd12.get("z_rec", 0.0), z_rec_v13=vd.get("z_rec", 0.0),
            fp_v12=fp12, fp_v13=fp, mean_ms=d.get("policy_mean_ms", 0.0), p95_ms=d.get("policy_p95_ms", 0.0),
            p_h_off=int(vd.get("p_h_off", 0)), p_h_chg=int(vd.get("p_h_chg", 0)),
            tm_sto=int(vd.get("tm_sto", 0)), lp_off=int(vd.get("lp_off", 0)),
        )
        print(
            f"  {sc:28s} dV12={(tn/t12-1)*100:+6.2f}%({dp12:+5.2f}) dV9={(tn/t9-1)*100:+6.2f}%({dp9:+5.2f}) "
            f"| bu={bu12:+5.2f} ch={ch12:+5.2f} bl={bl12:+5.2f} cm={cm12:+5.2f} | "
            f"r:{vd12.get('z_rec',0):.3f}->{vd.get('z_rec',0):.3f} fp:{fp12}->{fp} pH={vd.get('p_h_off',0)} lp={vd.get('lp_off',0)}",
            flush=True,
        )

    v9_proxy = 0.0090043
    proj_lb_proxy = v9_proxy + sum_dp9 * 1e-5
    pol_sha = hashlib.sha256((ROOT / "policies/energy_balanced_v13.py").read_bytes()).hexdigest()
    summary = dict(
        variant=VARIANT,
        policy_sha256=pol_sha,
        n_30d=len(VERIFY_SCENARIOS),
        n_od=n_od,
        n_tr=len(VERIFY_SCENARIOS) - n_od,
        proxy_weight_pct=75.6,
        wins_vs_v12=wins12, od_wins_vs_v12=od_wins12, tr_wins_vs_v12=tr_wins12,
        wins_vs_v11=wins11, od_wins_vs_v11=od_wins11, tr_wins_vs_v11=tr_wins11,
        wins_vs_v9=wins9, od_wins_vs_v9=od_wins9, tr_wins_vs_v9=tr_wins9,
        od10_v9=od_v9, od10_v11=od_v11, od10_v12=od_v12, od10_v13=od_v13,
        od10_dV12_pct=(od_v13 / od_v12 - 1.0) * 100.0,
        od10_dV11_pct=(od_v13 / od_v11 - 1.0) * 100.0,
        od10_dV9_pct=(od_v13 / od_v9 - 1.0) * 100.0,
        sum_dP12_e5=sum_dp12, od_dP12_e5=od_dp12, tr_dP12_e5=tr_dp12,
        sum_dP11_e5=sum_dp11, od_dP11_e5=od_dp11, tr_dP11_e5=tr_dp11,
        sum_dP9_e5=sum_dp9, od_dP9_e5=od_dp9, tr_dP9_e5=tr_dp9,
        dBu12=sum_bu12, dCh12=sum_ch12, dBl12=sum_bl12, dPm12=sum_pm12, dCm12=sum_cm12,
        fp_v9=v9_fp, fp_v11=v11_fp, fp_v12=v12_fp, fp_v13=tot_fp,
        conservative_40ep_proxy=proj_lb_proxy,
        rows=rows,
    )
    (out_dir / "summary_30d.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n==> 30-DAY SUMMARY (15 ep = 75.6% proxy):\n"
        f"    vs V12: {wins12}/15 wins (OD10 {od_wins12}/10, TR {tr_wins12}/5) | dP = {sum_dp12:+.2f}e-5 (OD={od_dp12:+.2f}, TR={tr_dp12:+.2f}) | Bu={sum_bu12:+.2f} Ch={sum_ch12:+.2f} Bl={sum_bl12:+.2f} Cm={sum_cm12:+.2f}\n"
        f"    vs V11: {wins11}/15 wins (OD10 {od_wins11}/10, TR {tr_wins11}/5) | dP = {sum_dp11:+.2f}e-5 (OD={od_dp11:+.2f}, TR={tr_dp11:+.2f})\n"
        f"    vs V9 : {wins9}/15 wins (OD10 {od_wins9}/10, TR {tr_wins9}/5) | dP = {sum_dp9:+.2f}e-5 (OD={od_dp9:+.2f}, TR={tr_dp9:+.2f})\n"
        f"    OD10  : V9={od_v9:.7f} -> V11={od_v11:.7f} -> V12={od_v12:.7f} -> V13={od_v13:.7f} ({(od_v13/od_v12-1)*100:+.3f}% vs V12, {(od_v13/od_v9-1)*100:+.3f}% vs V9)\n"
        f"    Conservative 40-ep proxy <= {proj_lb_proxy:.7f} (extrap 100% ~ {v9_proxy + (sum_dp9/0.756)*1e-5:.7f}) | fp: V9={v9_fp} V11={v11_fp} V12={v12_fp} V13={tot_fp}",
        flush=True,
    )

    if receipt_path.exists():
        rec = read_json(receipt_path)
        l40 = rec["latency"]["variants"][VARIANT]
        l85 = rec["latency_85"]["variants"][VARIANT]
        v12_40 = rec["latency"]["variants"]["V12_Ref"]
        v9_40 = rec["latency"]["variants"]["V9_Ref"]
        v3_85 = rec["latency_85"]["variants"]["V3_Ref"]
        v12_85 = rec["latency_85"]["variants"]["V12_Ref"]
        v9_85 = rec["latency_85"]["variants"]["V9_Ref"]
        print(
            f"\n[ANTI-TIMEOUT RECEIPT]\n"
            f"  SHA-256         : {rec['policy_sha256']}\n"
            f"  BLAS forced_to_1: {rec['blas_guard']['forced_to_1']}\n"
            f"  Tamper tests    : {rec['weights']['tamper_tests_passed']}/2\n"
            f"  Parity Train    : max_diff={rec['equivalence']['max_abs_difference']} bit_mis={rec['equivalence']['bit_mismatches']}\n"
            f"  Parity OOD      : max_diff={rec['smoke_ood_cool']['max_abs_difference']} bit_mis={rec['smoke_ood_cool']['bit_mismatches']}\n"
            f"  40z denver_2    : V13 med={l40['median_ms']:.3f}ms P95={l40['p95_ms']:.3f}ms (V12 P95={v12_40['p95_ms']:.3f}ms, V9 P95={v9_40['p95_ms']:.3f}ms)\n"
            f"  85z denver_8    : V13 mean={l85['policy_mean_ms']:.3f}ms (V12={v12_85['policy_mean_ms']:.3f}ms, V9={v9_85['policy_mean_ms']:.3f}ms, V3={v3_85['policy_mean_ms']:.3f}ms)",
            flush=True,
        )


if __name__ == "__main__":
    main()
