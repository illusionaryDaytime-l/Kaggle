"""Linux-compatible Colab execution utilities for V8 experiments (zero local simulation)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_tools import run_colab_eval as rce

COLAB_BIN = rce.find_colab_bin()


def cli(*args, code: str | None = None, timeout: int = 180) -> str:
    cmd = [COLAB_BIN, *map(str, args)]
    p = subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return (p.stdout + p.stderr).strip()


def retry(fn, attempts: int = 3, delay: float = 4.0):
    last_err = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if i + 1 < attempts:
                time.sleep(delay * (i + 1))
    raise last_err


def account() -> dict[str, str]:
    sessions = cli("sessions", timeout=60)
    usage = cli("usage", timeout=60)
    return {"sessions": sessions, "usage": usage}


def stop_session(session: str) -> None:
    sessions = cli("sessions", timeout=60)
    if f"[{session}]" in sessions:
        cli("stop", "-s", session, timeout=120)


def bootstrap_session(session: str, timeout: int = 240) -> None:
    """Bound bootstrap_remote in a child process group so dropped websockets cannot hang."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from colab_tools import run_colab_eval as rce; "
        f"b = {COLAB_BIN!r}; s = {session!r}; "
        "rce.is_bootstrapped(b, s) or rce.bootstrap_remote(b, s)"
    )
    with subprocess.Popen([sys.executable, "-Bu", "-c", code], start_new_session=True) as proc:
        try:
            rc = proc.wait(timeout=timeout)
            if rc != 0:
                raise RuntimeError(f"{session}: bootstrap failed with exit code {rc}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)


def read_json(path: Path):
    return json.loads(path.read_text())


def mock_verify_policy(cls) -> None:
    """Exercise a policy class across 24 synthetic steps (heating, cooling, Friday drain, EOD) with ZERO simulator."""
    import math as _m
    import numpy as _np

    meta = {
        "n_continuous_action": 9,
        "n_discrete_action": 2,
        "observation_field_names": [
            "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
            "comfort_mode_now", "comfort_mode_soon", "num_occupants",
            "ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
            "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
            "VAV_1_supply_air_flowrate_setpoint", "VAV_2_supply_air_flowrate_setpoint",
        ],
        "temp_indices": [0],
        "pressure_indices": [1, 4],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 7},
            "VAV_2": {"supply_air_damper_percentage_command": 6, "reheat_valve_percentage_command": 8},
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
    }
    pol = cls(meta)
    scenarios = [
        (12.0, 4, 1.0, 1.0, 4.0, 270.0, 342.0, 294.05, 296.85),  # Friday noon heating + warm core
        (16.5, 4, 1.0, 1.0, 4.0, 274.0, 340.0, 294.20, 295.80),  # Friday afternoon tank drain
        (18.8333, 4, 1.0, 0.0, 2.0, 275.0, 325.0, 294.35, 295.60),  # 18:50 EOD shutoff
        (14.0, 1, 1.0, 1.0, 4.0, 307.0, 310.0, 296.90, 296.50),  # Tuesday cooling
    ]
    for step in range(24):
        hr, dow, now, soon, occ, tout, tw, t1, t2 = scenarios[min(3, step // 6)]
        ang_h = hr * _m.pi / 12.0
        ang_d = dow * 2.0 * _m.pi / 7.0
        obs = _np.array(
            [_m.sin(ang_h), _m.cos(ang_h), _m.sin(ang_d), _m.cos(ang_d), now, soon, occ, tout, tw, t1, t2, 2.0, 2.0],
            dtype=_np.float32,
        )
        act = pol.get_action(obs)
        assert len(act["discrete_action"]) == 2 and len(act["continuous_action"]) == 9
