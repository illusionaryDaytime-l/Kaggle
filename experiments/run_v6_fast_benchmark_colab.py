"""Run V6 optimization benchmarks on one high-memory Colab CPU, then stop it."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import diag_v3_worker as diag, v6_full_worker as worker
from experiments.run_v4_full_eval_colab import account, cli, retry, stop
from experiments.run_v5_full_eval_colab import bootstrap

OUT = ROOT / "results/v6_fast_benchmark"
REMOTE = "/content/work/v6_fast_benchmark"
COLAB = "/opt/homebrew/Caskroom/miniconda/base/envs/smart-buildings/bin/colab"


def _read_remote(session, path):
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(path).name
        cli("download", "-s", session, path, local)
        return local.read_text()


def _run_mode(session, mode):
    marker = mode + ".exit"
    launch = f"""
import os, subprocess, sys
from pathlib import Path
root = Path('/content/work')
folder = root/'v6_fast_benchmark'
folder.mkdir(parents=True, exist_ok=True)
exit_file = folder/{marker!r}
if not exit_file.exists():
    command = [sys.executable, '-Bu', str(root/'experiments/v6_fast_benchmark.py'),
               {mode!r}, str(root/'results/v6_fast_benchmark/phase1_{mode}.json')]
    wrapped = ' '.join(__import__('shlex').quote(x) for x in command)
    shell = wrapped + '; code=$?; echo $code > '+str(exit_file)+'.tmp; mv '+str(exit_file)+'.tmp '+str(exit_file)
    with (folder/{(mode+'.log')!r}).open('w') as log:
        proc = subprocess.Popen(['bash','-c',shell], cwd=root, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'), start_new_session=True)
    (folder/{(mode+'.pid')!r}).write_text(str(proc.pid))
print('LAUNCHED')
"""
    if "LAUNCHED" not in retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=launch)):
        raise RuntimeError("Remote benchmark did not launch")
    deadline = time.monotonic() + 3 * 3600
    while time.monotonic() < deadline:
        names = set(retry(lambda: cli("ls", "-s", session, REMOTE)).splitlines())
        if marker in names:
            code = int(_read_remote(session, REMOTE + "/" + marker))
            if code:
                tail = cli("exec", "-s", session, "--timeout", "40",
                           code=f"from pathlib import Path; print(Path('{REMOTE}/{mode}.log').read_text()[-10000:])")
                raise RuntimeError(f"{mode} benchmark failed ({code})\n{tail}")
            local = OUT / f"phase1_{mode}.json"
            cli("download", "-s", session,
                f"/content/work/results/v6_fast_benchmark/phase1_{mode}.json", local)
            return json.loads(local.read_text())
        time.sleep(15)
    raise TimeoutError(f"{mode} benchmark timed out")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    before = account()
    if "No active sessions found on server." not in before["sessions"]:
        raise RuntimeError("Colab has existing sessions; refusing to exceed the 3-VM cap")
    sha = worker.sources()
    attempted = []
    name = "sb013_fast_" + uuid.uuid4().hex[:6]
    started = time.monotonic()
    try:
        attempted.append(name)
        print(cli("new", "-s", name, "--high-mem", timeout=180), flush=True)
        bootstrap(name)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "v6fast.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                for path in sha:
                    bundle.write(ROOT / path, path)
                bundle.writestr("results/v6_fast_benchmark/.keep", "")
            retry(lambda: cli("upload", "-s", name, archive, "/content/work/v6fast.zip"))
        setup = """
from pathlib import Path
import zipfile
root = Path('/content/work')
with zipfile.ZipFile(root/'v6fast.zip') as bundle:
    bundle.extractall(root)
spec = root/'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(root/'results/v3_diagnostic/ood10_spec.json')
print('READY')
"""
        if "READY" not in retry(lambda: cli("exec", "-s", name, "--timeout", "40", code=setup)):
            raise RuntimeError("Could not extract benchmark sources on Colab")
        rows = [_run_mode(name, mode) for mode in ("single", "preimport")]
        receipt = dict(session=name, before=before, elapsed_seconds=time.monotonic()-started,
                      phases=["single", "preimport"], policy_sha256=sha["policies/energy_balanced_v6.py"],
                      sources_sha256=sha)
        diag.write_json(OUT / "phase1_accounting.json", receipt)
        return rows
    finally:
        for session in attempted:
            try:
                stop(session)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                print("Shutdown retry", session, exc, flush=True)
                try:
                    cli("stop", "-s", session, timeout=60)
                except Exception as retry_error:
                    print("Shutdown failed", session, retry_error, flush=True)
        after = account()
        for session in attempted:
            if f"[{session}]" in after["sessions"]:
                stop(session)
                after = account()
        diag.write_json(OUT / "phase1_shutdown.json",
                        dict(sessions=attempted, before=before, after=after,
                             elapsed_seconds=time.monotonic()-started))
        print(after, flush=True)
        if ("No active sessions found on server." not in after["sessions"]
                or "Active assignments: 0" not in after["usage"]):
            raise RuntimeError("Colab benchmark session did not shut down cleanly")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--bootstrap":
        bootstrap(sys.argv[2])
    else:
        run()
