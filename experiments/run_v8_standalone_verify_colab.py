"""Colab launcher for `experiments/test_energy_balanced_v8.py` (anti-timeout, BLAS-1-thread, parity & smoke gates)."""
from __future__ import annotations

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


def main() -> None:
    from experiments.v8_colab_utils import account, bootstrap_session, cli, read_json, retry, stop_session

    out_dir = ROOT / "results/energy_balanced_v8_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "colab_tests.json"

    before = account()
    print("[before]", before, flush=True)
    sname = f"sbv8verify_{uuid.uuid4().hex[:5]}"
    remote_stage = "/content/work/v8_verify"
    t0 = time.monotonic()

    try:
        print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
        retry(lambda: bootstrap_session(sname, timeout=180))

        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "v8_verify_bundle.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                for folder_name in ("policies", "experiments", "colab_tools"):
                    for p in sorted((ROOT / folder_name).glob("*.py")):
                        zf.write(p, f"{folder_name}/{p.name}")
                for extra_rel in (
                    "results/v3_diagnostic/ood10_spec.json",
                    "results/v6_gpu_train/v6_weights.json",
                    "results/v5_gpu_train/v5_weights_v2.json",
                ):
                    ep = ROOT / extra_rel
                    if ep.exists():
                        zf.write(ep, extra_rel)
            retry(lambda: cli("upload", "-s", sname, zpath, "/content/v8_verify_bundle.zip"))

        setup_and_launch = f"""
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_verify_bundle.zip') as z:
    z.extractall(p)
stage = Path('{remote_stage}')
stage.mkdir(parents=True, exist_ok=True)
cmd = f"{{sys.executable}} -Bu /content/work/experiments/test_energy_balanced_v8.py {remote_stage}/colab_tests.json; echo $? > {remote_stage}/exit.tmp && mv {remote_stage}/exit.tmp {remote_stage}/exit.code"
with (stage / 'log.txt').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
        ack = retry(lambda: cli("exec", "-s", sname, "--timeout", "45", code=setup_and_launch, timeout=70))
        if "LAUNCHED" not in ack:
            raise RuntimeError(f"Failed to launch verification: {ack}")
        print(f"[{sname}] {ack.strip()}", flush=True)

        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
            if "exit.code" in names:
                rc = retry(
                    lambda: cli(
                        "exec", "-s", sname, "--timeout", "25",
                        code=f"from pathlib import Path; print(Path('{remote_stage}/exit.code').read_text().strip())",
                        timeout=50,
                    )
                ).strip()
                log_txt = retry(
                    lambda: cli(
                        "exec", "-s", sname, "--timeout", "30",
                        code=f"from pathlib import Path; print(Path('{remote_stage}/log.txt').read_text()[-4000:])",
                        timeout=55,
                    )
                )
                if rc != "0":
                    raise RuntimeError(f"Verification failed rc={rc}:\n{log_txt}")
                retry(lambda: cli("download", "-s", sname, f"{remote_stage}/colab_tests.json", receipt_path))
                break
            time.sleep(8)
        else:
            raise TimeoutError("Colab verification timed out")

    finally:
        try:
            stop_session(sname)
        except Exception:
            pass
        after = account()
        print("[after]", after, flush=True)

    rec = read_json(receipt_path)
    l40 = rec["latency"]["variants"]["energy_balanced_v8"]
    l85 = rec["latency_85"]["variants"]["energy_balanced_v8"]
    v7_40 = rec["latency"]["variants"]["V7_Ref"]
    v7_85 = rec["latency_85"]["variants"]["V7_Ref"]
    v3_85 = rec["latency_85"]["variants"]["V3_Ref"]
    print(f"\n[VERIFIED] Completed in {time.monotonic()-t0:.1f}s:")
    print(f"  BLAS forced_to_1 : {rec['blas_guard']['forced_to_1']}")
    print(f"  Parity max_diff  : {rec['equivalence']['max_abs_difference']} (disc={rec['equivalence']['discrete_mismatches']})")
    print(f"  40-zone denver_2 : V8 median={l40['median_ms']:.3f} ms, P95={l40['p95_ms']:.3f} ms (V7 P95={v7_40['p95_ms']:.3f} ms, limit < 15.0 ms)")
    print(f"  85-zone denver_8 : V8 mean={l85['policy_mean_ms']:.3f} ms, P95={l85['policy_p95_ms']:.3f} ms (V7 mean={v7_85['policy_mean_ms']:.3f} ms, V3 mean={v3_85['policy_mean_ms']:.3f} ms)")


if __name__ == "__main__":
    main()
