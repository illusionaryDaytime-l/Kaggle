"""Run with python -m unittest experiments.test_energy_balanced_v14."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from policies import energy_balanced_v14 as v14


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.p = object.__new__(v14.Policy)
        self.p.start_hour, self.p.end_hour = 6, 19
        self.p.n_zones = 2
        self.p.weather_history = []
        self.p.comfort_band = (294., 297.)
        self.p.parameters = dict(standby_minimum=274., standby_maximum=330.)

    def standby(self, left, hour=None, occupied=False, temp=290.):
        p = self.p
        p.step_count = p.EPISODE_STEPS - left
        p.step_meta = {"hour": (6 - left / 12) % 24 if hour is None else hour}
        p._standby_all_off = False
        with patch.object(v14.V13ChampPolicy, "_band", return_value=(None, None, occupied)):
            p._band(None, np.array([temp, 295.]))
        return p._standby_all_off

    def test_gates(self):
        self.assertTrue(self.standby(132))
        self.assertTrue(self.standby(5))
        for left in (0, 1, 4, 133, 156, 288 + 12, 8640):
            self.assertFalse(self.standby(left))
        self.assertFalse(self.standby(6, occupied=True))
        self.assertFalse(self.standby(6, hour=5))
        self.assertFalse(self.standby(6, temp=281))
        self.assertFalse(self.standby(12, temp=310))
        self.assertFalse(self.standby(6, temp=np.nan))

    def test_calendar(self):
        from experiments.v14_calendar import samples
        p = self.p
        p.step_meta = {"hour": 19., "occ_total": 0}
        p.field_index = {"dow_sin_000": 0, "dow_cos_000": 1}
        p.step_count = 156
        decisions = []
        for dow, temperatures, expected in samples():
            p._holiday_until = -1
            angle = (dow - 1) * 2 * np.pi / 7
            values = np.zeros(145)
            values[0:144:12] = np.asarray(temperatures) / 100
            p.weather_history = values
            result = p._calendar_closed([np.sin(angle), np.cos(angle)])
            self.assertEqual(result, expected)
            decisions.append(result)
        self.assertGreater(sum(decisions), 0)
        self.assertGreater(len(decisions), 1000)
        # At 19:00 the sensor is one interval behind, even on a normal
        # Thursday preceding an observed Friday holiday.
        p.step_meta["occ_total"] = 3
        values[0:144:12] = np.array(v14._V14_HOLIDAY_HISTORY[4][0]) / 100
        angle = 3 * 2 * np.pi / 7
        self.assertTrue(p._calendar_closed([np.sin(angle), np.cos(angle)]))
        self.assertEqual(p._holiday_until, 294)
        p.step_count = 288
        p.step_meta = {"hour": 6., "occ_total": 1}
        self.assertFalse(p._calendar_closed(None))
        self.assertEqual(p._holiday_until, -1)

    def test_tank(self):
        with patch.object(v14.V13ChampPolicy, "_water_target", return_value=350.):
            self.p.step_count = 8638
            self.assertEqual(self.p._water_target(), 350.)
            self.p.step_count += 1
            self.assertEqual(self.p._water_target(), 310.)

    def test_notebook(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / "thermobalance_v14.ipynb").read_text())["cells"]
        for cell in cells[1:]:
            ast.parse("".join(cell["source"]))
        source = "".join(cells[2]["source"])
        self.assertEqual(source.encode(), Path(v14.__file__).read_bytes())
        self.assertIn("SubmissionPolicy(ThermoBalanceV14Policy,", "".join(cells[3]["source"]))
        base = (root / "policies/energy_balanced_v13.py").read_text()
        self.assertEqual(source.split("# Public 2023 weather archive,")[0],
                         base.split("class ThermoBalanceV13Policy")[0])
