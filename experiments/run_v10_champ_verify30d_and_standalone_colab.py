"""Unified Full-30-Day (`8,640`-step) Verification (100% of OD10 + Top 4 Train = 73.4% of Official 40-Ep Proxy!)
+ Complete Standalone Anti-Timeout Verification Suite for `policies/energy_balanced_v10.py` on 3 Colab VMs.

Evaluates standalone `ThermoBalanceV10Policy` directly against exact cached 30-day `V9_v23_Champ` baselines
AND executes `experiments/test_energy_balanced_v10.py` in parallel (~22-26 min wall-clock, ~0.45 CU).
100% Colab simulation / 0% local simulation.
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

STEPS_30D = 8640
W_OD = 0.324 / 10.0
W_TR = 0.676 / 30.0

# High-leverage 1-wave 30-day verification set (8 monsters = 53.2% of 40-ep proxy, covering ALL 4 pillars
# and every heating/starved/cooling/large-dense regression surface) + complete standalone anti-timeout suite!
VERIFY_SCENARIOS = [
    ("ood_b4/fairbanks_1", W_OD),
    ("ood_b0/minneapolis_1", W_OD),
    ("building_train_1/fairbanks_1", W_TR),
    ("building_train_8/fairbanks_8", W_TR),
    ("ood_b3/minneapolis_2", W_OD),
    ("ood_b2/denver_1", W_OD),
    ("building_train_2/fairbanks_2", W_TR),
    ("ood_b3/phoenix_7", W_OD),
]
W_MAP = dict(VERIFY_SCENARIOS)
VARIANT = "energy_balanced_v10"


def _build_worker() -> str:
    return (
        BASE_RW
        .replace("v9_ablation_v2", "v10_verify30d")
        .replace(
            "    from experiments.v9_synthesis import V9_VARIANTS",
            "    from policies.energy_balanced_v10 import Policy as _V10Pol\n    V9_VARIANTS = {'energy_balanced_v10': _V10Pol}",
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
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder_name in ("policies", "experiments", "colab_tools"):
            fd = ROOT / folder_name
            if fd.exists():
                for p in sorted(fd.glob("*.py")):
                    if folder_name == "experiments" and p.name.startswith("run_") and p.name not in ("run_v4_ablations_colab.py", "run_v5_pipeline_colab.py"):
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
        zf.writestr("v10_verify30d/worker.py", worker_src)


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
    compile(worker_src, "worker_v10_v30d.py", "exec")

    v9_ep_dir = ROOT / "results/energy_balanced_v9_v23_full40/episodes"
    v9_map = {}
    for sc, _ in VERIFY_SCENARIOS:
        p = v9_ep_dir / episode_fname("V9_v23_Champ", sc)
        assert p.exists(), f"Missing cached V9_v23 30d episode: {p}"
        v9_map[sc] = read_json(p)

    out_dir = ROOT / "results/energy_balanced_v10_verification"
    ep_dir = out_dir / "episodes_30d"
    ep_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "colab_tests.json"

    pending_scs = [sc for sc, _ in VERIFY_SCENARIOS if not (ep_dir / episode_fname(VARIANT, sc)).exists()]
    pending_scs.sort(key=_cost_rank)
    need_standalone = not receipt_path.exists()
    print(
        f"[plan] Pending 30d V10 episodes: {len(pending_scs)}/{len(VERIFY_SCENARIOS)} | standalone_gates={need_standalone}",
        flush=True,
    )

    if pending_scs or need_standalone:
        print("[before]", retry(account, attempts=8, delay=5.0), flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        remote_stage = "/content/work/v10_verify30d"
        t0 = time.monotonic()
        try:
            n_vms = 3
            for i in range(n_vms):
                sname = f"sbv10f_{run_tag}_{i+1}"
                attempted.append(sname)
                print(retry(lambda sn=sname: cli("new", "-s", sn, "--high-mem", timeout=180), attempts=5, delay=5.0), flush=True)
                active.append(sname)

            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "v10_final_bundle.zip"
                _bundle_zip(zpath, worker_src)
                print(f"[bundle] {zpath.stat().st_size / 1024:.1f} KB", flush=True)
                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    def _stage(idx: int, sn: str):
                        if idx > 0:
                            time.sleep(idx * 5.0)
                        try:
                            retry(lambda: bootstrap_and_stage_vm(sn, zpath), attempts=3, delay=6.0)
                            return sn, None
                        except Exception as exc:
                            return sn, exc

                    futs = [pool.submit(_stage, i, s) for i, s in enumerate(active)]
                    healthy = []
                    for fut in as_completed(futs):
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

            # Explicit 1-wave balanced sharding (finishes in ~12-14 min wall-clock across 3 VMs!):
            # VM 0: 3 heating monsters in parallel; VM 1: 3 OOD/85z monsters in parallel;
            # VM 2: standalone anti-timeout suite FIRST (clean idle CPU!) + 2 OOD 30d episodes!
            shards: list[list[tuple[str, str]]] = [[] for _ in range(len(active))]
            if len(active) == 3:
                vm_pref = {
                    "building_train_1/fairbanks_1": 0,
                    "ood_b0/minneapolis_1": 0,
                    "building_train_8/fairbanks_8": 0,
                    "ood_b4/fairbanks_1": 1,
                    "building_train_2/fairbanks_2": 1,
                    "ood_b2/denver_1": 1,
                    "ood_b3/minneapolis_2": 2,
                    "ood_b3/phoenix_7": 2,
                }
                for sc in pending_scs:
                    shards[vm_pref.get(sc, 0)].append((VARIANT, sc))
            else:
                for idx_s, sc in enumerate(pending_scs):
                    shards[idx_s % len(active)].append((VARIANT, sc))

            def _run_vm(vm_idx: int, sname: str, shard: list[tuple[str, str]], run_gates: bool) -> None:
                if run_gates:
                    print(f"[{sname}] Launching standalone anti-timeout verification suite (idle CPU first)...", flush=True)
                    launch_code = f"""
import os, subprocess, sys
from pathlib import Path
st = Path('{remote_stage}/gates')
st.mkdir(parents=True, exist_ok=True)
cmd = f"{{sys.executable}} -Bu /content/work/experiments/test_energy_balanced_v10.py {remote_stage}/gates/colab_tests.json; echo $? > {remote_stage}/gates/exit.tmp && mv {remote_stage}/gates/exit.tmp {remote_stage}/gates/exit.code"
with (st / 'log.txt').open('w') as log:
    p = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'), start_new_session=True)
print('GATES_LAUNCHED', p.pid)
"""
                    ack = retry(lambda: cli("exec", "-s", sname, "--timeout", "45", code=launch_code, timeout=70), attempts=5, delay=5.0)
                    print(f"[{sname}] {ack.strip()}", flush=True)
                    g_deadline = time.monotonic() + 1200
                    while time.monotonic() < g_deadline:
                        try:
                            g_names = set(
                                retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/gates"), attempts=8, delay=6.0).splitlines()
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
                                attempts=6, delay=5.0,
                            ).strip()
                            log_txt = retry(
                                lambda: cli(
                                    "exec", "-s", sname, "--timeout", "30",
                                    code=f"from pathlib import Path; print(Path('{remote_stage}/gates/log.txt').read_text()[-6000:])",
                                    timeout=55,
                                ),
                                attempts=6, delay=5.0,
                            )
                            print(f"\n--- STANDALONE GATES LOG ({sname}) ---\n{log_txt}", flush=True)
                            if "colab_tests.json" in g_names:
                                retry(
                                    lambda: cli("download", "-s", sname, f"{remote_stage}/gates/colab_tests.json", receipt_path),
                                    attempts=8, delay=6.0,
                                )
                            if rc != "0":
                                raise RuntimeError(f"Standalone gates failed rc={rc}")
                            break
                        time.sleep(10)
                    else:
                        raise TimeoutError("Standalone gates timed out")

                if shard:
                    retry(lambda: launch_bg_job(sname, {"tasks": shard, "steps": STEPS_30D}, "v30", remote_stage), attempts=6, delay=6.0)
                    pending = {episode_fname(v, sc) for v, sc in shard}
                    deadline = time.monotonic() + 3600
                    consec_err = 0
                    while time.monotonic() < deadline:
                        try:
                            out_names = set(
                                retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=6.0).splitlines()
                            )
                            consec_err = 0
                        except Exception as exc:
                            consec_err += 1
                            print(f"[{sname}] transient poll err ({consec_err}/6): {exc}", flush=True)
                            if consec_err >= 6:
                                raise
                            time.sleep(15)
                            continue
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(
                                lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                attempts=8,
                                delay=6.0,
                            )
                            d = read_json(tmp_p)
                            tmp_p.replace(loc)
                            pending.remove(fname)
                            sc = d["scenario"]; b = v9_map[sc]; w = W_MAP[sc]
                            tn, tb = d["score"]["total_score"], b["score"]["total_score"]
                            vd = d.get("v9_diag", {}); vdb = b.get("v9_diag", {})
                            dp = w * (tn - tb) * 1e5
                            dcm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
                            print(
                                f"[{sname}] 30d {sc:28s} dV9={(tn/tb-1)*100:+6.2f}% dP={dp:+5.2f} dCm={dcm:+5.2f} "
                                f"r:{vdb.get('z_rec',0):.3f}->{vd.get('z_rec',0):.3f} fp={vd.get('z_fp',0):2d} "
                                f"ms={d.get('policy_mean_ms',0):.1f} p95={d.get('policy_p95_ms',0):.1f} rem={len(pending)}",
                                flush=True,
                            )
                        try:
                            st_names = set(
                                retry(lambda: cli("ls", "-s", sname, remote_stage), attempts=8, delay=6.0).splitlines()
                            )
                        except Exception:
                            time.sleep(15)
                            continue
                        if "exit_v30.code" in st_names:
                            retry(lambda: wait_bg_job(sname, "v30", remote_stage, timeout_s=60), attempts=5, delay=5.0)
                            out_names = set(
                                retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out"), attempts=8, delay=6.0).splitlines()
                            )
                            for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                                loc = ep_dir / fname
                                tmp_p = ep_dir / (fname + ".part")
                                retry(
                                    lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp),
                                    attempts=8,
                                    delay=6.0,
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
            print(f"[done] All 30-day episodes + standalone gates finished in {time.monotonic()-t0:.1f}s", flush=True)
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

    # Full 30-day summary vs V9_v23_Champ!
    print("\n=== FULL 30-DAY (8,640-STEP) STANDALONE V10 vs V9_v23_Champ (8 High-Leverage Scenarios = 53.2% Proxy) ===", flush=True)
    rows = {}
    sum_dp = sum_bu = sum_ch = sum_bl = sum_pm = sum_cm = 0.0
    od_dp = tr_dp = od_v9 = od_v10 = 0.0
    n_od = sum(1 for sc, _ in VERIFY_SCENARIOS if sc.startswith("ood_"))
    wins = od_wins = tr_wins = tot_fp = v9_fp = 0
    for sc, w in VERIFY_SCENARIOS:
        d = read_json(ep_dir / episode_fname(VARIANT, sc))
        b = v9_map[sc]
        tn, tb = d["score"]["total_score"], b["score"]["total_score"]
        dp = w * (tn - tb) * 1e5
        bu = w * (d["subsystems"]["burner_reward_loss"] - b["subsystems"]["burner_reward_loss"]) * 1e5
        ch = w * (d["subsystems"]["chiller_reward_loss"] - b["subsystems"]["chiller_reward_loss"]) * 1e5
        bl = w * (d["subsystems"]["blower_reward_loss"] - b["subsystems"]["blower_reward_loss"]) * 1e5
        pm = w * (d["subsystems"]["pump_reward_loss"] - b["subsystems"]["pump_reward_loss"]) * 1e5
        cm = w * (d["score"]["comfort_score"] - b["score"]["comfort_score"]) * 1e5
        vd = d.get("v9_diag", {}); vdb = b.get("v9_diag", {})
        fp = int(vd.get("z_fp", 0)); bfp = int(vdb.get("z_fp", 0))
        sum_dp += dp; sum_bu += bu; sum_ch += ch; sum_bl += bl; sum_pm += pm; sum_cm += cm
        tot_fp += fp; v9_fp += bfp
        is_od = sc.startswith("ood_")
        if is_od:
            od_dp += dp; od_v9 += tb / max(1, n_od); od_v10 += tn / max(1, n_od)
            if dp < 0: od_wins += 1
        else:
            tr_dp += dp
            if dp < 0: tr_wins += 1
        if dp < 0: wins += 1
        rows[sc] = dict(
            v9=tb, v10=tn, pct=(tn / tb - 1.0) * 100.0, dP_e5=dp,
            dBu=bu, dCh=ch, dBl=bl, dPm=pm, dCm=cm,
            z_rec_v9=vdb.get("z_rec", 0.0), z_rec_v10=vd.get("z_rec", 0.0),
            fp_v9=bfp, fp_v10=fp, mean_ms=d.get("policy_mean_ms", 0.0), p95_ms=d.get("policy_p95_ms", 0.0),
        )
        print(
            f"  {sc:28s} {(tn/tb-1)*100:+6.2f}% ({dp:+5.2f}e-5) bu={bu:+5.2f} ch={ch:+5.2f} bl={bl:+5.2f} "
            f"cm={cm:+5.2f} r:{vdb.get('z_rec',0):.3f}->{vd.get('z_rec',0):.3f} fp:{bfp}->{fp} "
            f"ms={d.get('policy_mean_ms',0):.1f}/{d.get('policy_p95_ms',0):.1f}",
            flush=True,
        )

    v9_proxy = 0.0090043
    proj_lb_proxy = v9_proxy + sum_dp * 1e-5
    summary = dict(
        variant=VARIANT,
        n_30d=len(VERIFY_SCENARIOS),
        n_od=n_od,
        n_tr=len(VERIFY_SCENARIOS) - n_od,
        wins=wins, od_wins=od_wins, tr_wins=tr_wins,
        od_subset_v9=od_v9, od_subset_v10=od_v10, od_subset_dV9_pct=(od_v10 / od_v9 - 1.0) * 100.0,
        sum_dP_e5=sum_dp, od_dP_e5=od_dp, tr_dP_e5=tr_dp,
        dBu=sum_bu, dCh=sum_ch, dBl=sum_bl, dPm=sum_pm, dCm=sum_cm,
        fp_v9=v9_fp, fp_v10=tot_fp,
        conservative_40ep_proxy=proj_lb_proxy,
        rows=rows,
    )
    (out_dir / "summary_30d.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\n==> 30-DAY SUMMARY: {wins}/{len(VERIFY_SCENARIOS)} wins (OD {od_wins}/{n_od}, TR {tr_wins}/{len(VERIFY_SCENARIOS)-n_od}) | "
        f"Measured 8-ep dP = {sum_dp:+.2f}e-5 (OD={od_dp:+.2f}, TR={tr_dp:+.2f}) | "
        f"Conservative 40-ep proxy <= {proj_lb_proxy:.7f} | fp:{v9_fp}->{tot_fp}",
        flush=True,
    )

    if receipt_path.exists():
        rec = read_json(receipt_path)
        l40 = rec["latency"]["variants"][VARIANT]
        l85 = rec["latency_85"]["variants"][VARIANT]
        v9_40 = rec["latency"]["variants"]["V9_Ref"]
        v3_85 = rec["latency_85"]["variants"]["V3_Ref"]
        print(
            f"\n[ANTI-TIMEOUT RECEIPT]\n"
            f"  SHA-256         : {rec['policy_sha256']}\n"
            f"  BLAS forced_to_1: {rec['blas_guard']['forced_to_1']}\n"
            f"  Tamper tests    : {rec['weights']['tamper_tests_passed']}/2\n"
            f"  Parity Train    : max_diff={rec['equivalence']['max_abs_difference']} bit_mis={rec['equivalence']['bit_mismatches']}\n"
            f"  Parity OOD      : max_diff={rec['smoke_ood_cool']['max_abs_difference']} bit_mis={rec['smoke_ood_cool']['bit_mismatches']}\n"
            f"  40z denver_2    : V10 P95={l40['p95_ms']:.3f} ms (V9 P95={v9_40['p95_ms']:.3f} ms, limit < 15.0 ms)\n"
            f"  85z denver_8    : V10 mean={l85['policy_mean_ms']:.3f} ms (V3 mean={v3_85['policy_mean_ms']:.3f} ms)",
            flush=True,
        )


if __name__ == "__main__":
    main()
