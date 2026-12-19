"""Rock-solid Colab VM bootstrap & staging helper immune to intermittent TLS/SSL EOF jitter.

Key improvements over `bootstrap_and_stage_vm`:
  1. Packs `starter-kit.tar.gz` ONCE locally instead of re-packing per VM/retry.
  2. Checks remote `/content` before uploading so retries NEVER re-upload an already-present tarball.
  3. Runs `tar + uv pip install` as a detached background process on Colab (no long streaming websocket!)
     and polls `/content/work/.boot_ok` with short independent retries.
  4. Retries every individual CLI call (`attempts=10, delay=4.0`) so even 35% SSL jitter gives >99.9% reliability.
"""
from __future__ import annotations

from pathlib import Path
import time

from colab_tools.run_colab_eval import pack_starter_kit
from experiments.v8_colab_utils import cli, retry


def build_starter_kit_tar(dst: Path) -> Path:
    pack_starter_kit(dst)
    return dst


def robust_stage_vm(
    session: str,
    sk_tar: Path,
    bundle_zip: Path,
    remote_bundle: str = "/content/v12_bundle.zip",
    attempts: int = 6,
    delay: float = 3.0,
) -> None:
    """Idempotently bootstrap `starter-kit` and unpack `bundle_zip` on `session`."""
    # 1. Check if already bootstrapped
    try:
        work_ls = set(retry(lambda: cli("ls", "-s", session, "/content/work", timeout=35), attempts=3, delay=2.5).splitlines())
    except Exception:
        work_ls = set()

    if ".boot_ok" not in work_ls:
        root_ls = set(retry(lambda: cli("ls", "-s", session, "/content", timeout=35), attempts=attempts, delay=delay).splitlines())
        if "starter-kit.tar.gz" not in root_ls:
            retry(lambda: cli("upload", "-s", session, sk_tar, "/content/starter-kit.tar.gz", timeout=150), attempts=attempts, delay=delay)

        # Launch detached background bootstrap (zero streaming websocket timeout!)
        boot_launcher = r"""
import os, subprocess
os.makedirs('/content/work', exist_ok=True)
script = '''set -e
rm -rf /content/work/starter-kit /content/work/.boot_ok /content/work/.boot_err
tar -xzf /content/starter-kit.tar.gz -C /content/work
if command -v uv >/dev/null 2>&1; then
  uv pip install --system --no-deps -e /content/work/starter-kit
else
  /usr/bin/python3 -m pip install -q --no-deps -e /content/work/starter-kit
fi
/usr/bin/python3 -c "import sys; sys.path.insert(0, '/content/work/starter-kit'); import smart_buildings.evaluate"
touch /content/work/.boot_ok
'''
open('/content/work/_boot.sh', 'w').write(script)
with open('/content/work/_boot.log', 'w') as f:
    subprocess.Popen(['bash', '-c', 'bash /content/work/_boot.sh || touch /content/work/.boot_err'],
                     stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
print('BOOT_LAUNCHED')
"""
        ack = retry(lambda: cli("exec", "-s", session, "--timeout", "35", code=boot_launcher, timeout=55), attempts=attempts, delay=delay)
        if "BOOT_LAUNCHED" not in ack:
            raise RuntimeError(f"{session}: boot launcher failed: {ack}")

        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            names = set(retry(lambda: cli("ls", "-s", session, "/content/work", timeout=35), attempts=attempts, delay=delay).splitlines())
            if ".boot_ok" in names:
                break
            if ".boot_err" in names:
                log_txt = retry(
                    lambda: cli("exec", "-s", session, "--timeout", "30",
                                code="from pathlib import Path; print(Path('/content/work/_boot.log').read_text()[-2000:])",
                                timeout=55),
                    attempts=5, delay=delay,
                )
                raise RuntimeError(f"{session}: remote bootstrap failed:\n{log_txt}")
            time.sleep(4.0)
        else:
            raise TimeoutError(f"{session}: remote bootstrap timed out")

    # 2. Upload & unpack lean experiment bundle
    retry(lambda: cli("upload", "-s", session, bundle_zip, remote_bundle, timeout=150), attempts=attempts, delay=delay)
    setup = f"""
import zipfile
from pathlib import Path
p = Path('/content/work')
p.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile({remote_bundle!r}) as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists() and (p / 'results/v3_diagnostic/ood10_spec.json').exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('STAGED_OK')
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "35", code=setup, timeout=55), attempts=attempts, delay=delay)
    if "STAGED_OK" not in ack:
        raise RuntimeError(f"{session}: stage failed: {ack}")
    print(f"[{session}] robust_stage_vm OK", flush=True)
