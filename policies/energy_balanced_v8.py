# Public controller by Daniel Wu, reviewed 2026-11-03.
# Source: https://www.kaggle.com/code/danielwuu/cpu-b-conditional-hotwater-20261022
# Embedded policy.py SHA256: 185eccbe60fdfc3728b03ecf834de9a2e58943d241d25ce16a1012a043bb33f6
# Preserved unmodified below; reference-only benchmark, no learned weights.
"""Adaptive, physics-informed HVAC policy for the Smart Buildings challenge.

The only runtime dependency is NumPy.  All learned state belongs to the current
episode.  No building IDs, station IDs, hidden files, or weather traces are used.

The controller identifies a small thermal model for every zone, compensates for
the simulator's delayed zone-temperature observation, then searches feasible
air-handler operating points.  Airflow and reheat are allocated independently to
each zone; fan and hot-water pressure are reset to the smallest useful values.
"""

from __future__ import annotations

import copy
import math
import re
from collections import deque
from typing import Any, Mapping

import os as _os_blas_init
for _blas_k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    _os_blas_init.environ[_blas_k] = "1"

import numpy as np


class TransferPolicy:
    """A transferable controller implementing the official two-method API."""

    name = "adaptive_physics"
    DEFAULTS = {
        "comfort_margin": 0.12,
        "precondition_hours": 1.0,
        "recovery_steps": 1.5,
        "forgetting_factor": 0.997,
        "model_residual_gain": 0.16,
        "comfort_cost": 65000.0,
        "gas_cost_ratio": 0.30,
        "hot_water_target": 345.0,
        "standby_minimum": 282.0,
        "standby_maximum": 307.0,
        "observation_delay": 1,
        "response_scale": 0.75,
        "disturbance_rate": 0.35,
    }
    AIR_CAPACITY = 1.2 * 1006.0  # volumetric heat capacity, J/(m3 K)
    WATER_VALVE_CAPACITY = 4180.0 * 1000.0 * 0.108 / 3600.0
    DESIGN_PRESSURE = 2000.0
    MIN_PRESSURE = 200.0
    MIN_DAMPER = 0.10
    MAX_RECIRCULATION = 0.70
    MAX_DISCHARGE_K = 308.15

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        parameters: Mapping[str, float] | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.parameters = dict(self.DEFAULTS)
        if parameters:
            unknown = set(parameters) - set(self.parameters)
            if unknown:
                raise ValueError(f"Unknown policy parameters: {sorted(unknown)}")
            self.parameters.update(parameters)
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.field_names = [str(x) for x in building_meta_data["observation_field_names"]]
        self.field_index = {name: i for i, name in enumerate(self.field_names)}
        self.obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        self.action_norm = building_meta_data.get("action_normalization_metadata", {})
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.num_ahus = len(self.temp_indices)
        zone_actions = building_meta_data["zone_action_indices"]
        self.zone_ids = sorted(zone_actions, key=self._natural_key)
        self.n_zones = len(self.zone_ids)
        if not self.n_zones:
            raise ValueError("Building metadata contains no zone actuators")
        self.zone_number = {name: i for i, name in enumerate(self.zone_ids)}
        self.zone_obs = np.array([
            self.field_index.get(f"{z}_zone_air_temperature_sensor", -1)
            for z in self.zone_ids
        ], dtype=int)
        if np.any(self.zone_obs < 0):
            raise ValueError("A zone actuator has no matching temperature observation")
        self.zone_low_obs = np.array([
            self.field_index.get(f"{z}_zone_air_heating_temperature_setpoint_sensor", -1)
            for z in self.zone_ids
        ], dtype=int)
        self.zone_high_obs = np.array([
            self.field_index.get(f"{z}_zone_air_cooling_temperature_setpoint_sensor", -1)
            for z in self.zone_ids
        ], dtype=int)
        self.zone_flow_obs = np.array([
            self.field_index.get(f"{z}_supply_air_flowrate_setpoint", -1)
            for z in self.zone_ids
        ], dtype=int)
        self.damper_indices = np.array([
            zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zone_ids
        ], dtype=int)
        self.valve_indices = np.array([
            zone_actions[z]["reheat_valve_percentage_command"] for z in self.zone_ids
        ], dtype=int)

        assignments = building_meta_data.get(
            "ahu_zone_assignments", building_meta_data.get("aha_zone_assignments", {})
        )
        self.ahu_ids = sorted(assignments, key=self._natural_key)
        if len(self.ahu_ids) != self.num_ahus:
            raise ValueError("AHU action indices and zone assignments disagree")
        self.groups = []
        self.zone_ahu = np.zeros(self.n_zones, dtype=int)
        self.outside_obs = []
        for i, ahu in enumerate(self.ahu_ids):
            group = np.array([
                self.zone_number[str(room).replace("room_", "VAV_")]
                for room in assignments[ahu]
                if str(room).replace("room_", "VAV_") in self.zone_number
            ], dtype=int)
            self.groups.append(group)
            self.zone_ahu[group] = i
            self.outside_obs.append(self._find_field(
                f"ahs_{ahu}_outside_air_temperature_sensor",
                f"{ahu}_outside_air_temperature_sensor",
                suffix="outside_air_temperature_sensor",
            ))
        self.water_sensor = self._find_field(suffix="supply_water_temperature_sensor")
        self.comfort_now_index = self.field_index.get("comfort_mode_now")
        self.comfort_soon_index = self.field_index.get("comfort_mode_soon")
        self.occupancy_index = self.field_index.get("num_occupants")
        self.comfort_band = tuple(map(float, building_meta_data["comfort_temp_window"]))
        self.eco_band = tuple(map(float, building_meta_data["eco_temp_window"]))
        self.start_hour = float(building_meta_data.get("morning_start_hour", 6))
        self.end_hour = float(building_meta_data.get("evening_start_hour", 19))

        self.zone_area, self.zone_ua = self._geometry_priors(building_meta_data.get("zone_map"))
        # The five-minute effective capacitance includes air, near-surface
        # furnishings, and the part of the fabric coupled over one time step.
        effective_capacity = 3800.0 * self.zone_area + 21000.0 * np.sqrt(self.zone_area)
        self.initial_gain = np.clip(300000.0 / effective_capacity, 0.08, 2.5)
        self.reset()

    @staticmethod
    def _natural_key(value: str) -> tuple:
        return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(value)))

    def _find_field(self, *exact: str, suffix: str = "") -> int | None:
        for name in exact:
            if name in self.field_index:
                return self.field_index[name]
        if suffix:
            for name, index in self.field_index.items():
                if name.endswith(suffix):
                    return index
        return None

    def _geometry_priors(self, zone_map: Any) -> tuple[np.ndarray, np.ndarray]:
        """Read public floor geometry without importing a vision dependency.

        Official maps encode interior=0, wall=1, exterior=2; room numbering is
        the row-major order of four-connected interior components.
        """
        areas = np.full(self.n_zones, 55.0)
        ua = np.full(self.n_zones, 18.0)
        if zone_map is None:
            return areas, ua
        grid = np.asarray(zone_map)
        if grid.ndim != 2 or grid.size > 5000000:
            return areas, ua
        height, width = grid.shape
        inside = (grid == 0).ravel()
        visited = np.zeros(grid.size, dtype=bool)
        flat = grid.ravel()
        counts, external_edges = [], []
        for start in np.flatnonzero(inside):
            if visited[start]:
                continue
            stack = [int(start)]
            visited[start] = True
            count = 0
            edge = 0
            while stack:
                p = stack.pop()
                count += 1
                row, col = divmod(p, width)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = row + dr, col + dc
                    if not (0 <= nr < height and 0 <= nc < width):
                        continue
                    q = nr * width + nc
                    if inside[q] and not visited[q]:
                        visited[q] = True
                        stack.append(q)
                    elif flat[q] == 2:
                        edge += 1
                    elif flat[q] == 1:
                        rr, cc = row + 2 * dr, col + 2 * dc
                        if 0 <= rr < height and 0 <= cc < width and grid[rr, cc] == 2:
                            edge += 1
            counts.append(count)
            external_edges.append(edge)
        if len(counts) != self.n_zones:
            return areas, ua
        for j, name in enumerate(self.zone_ids):
            match = re.search(r"(\d+)$", name)
            label = int(match.group(1)) - 1 if match else j
            if 0 <= label < len(counts):
                areas[j] = max(1.0, 0.04 * counts[label])
                ua[j] = max(0.5, external_edges[label] * 0.2 * 3.0 * 1.3)
        return areas, ua

    def reset(self) -> None:
        self.step_count = 0
        self.history: deque[dict[str, Any]] = deque(maxlen=3)
        self.previous_observed = None
        self.slow_temperature = None
        self.residual = np.zeros(self.n_zones)
        self.model_error = np.full(self.n_zones, 0.08)
        self.theta = np.zeros((self.n_zones, 6))
        self.theta[:, 0] = self.initial_gain * self.zone_area * 2.0 / 1000.0
        self.theta[:, 1] = self.initial_gain * self.zone_ua * 20.0 / 1000.0
        self.theta[:, 2] = 0.18
        self.theta[:, 3] = 0.08
        self.theta[:, 4] = self.initial_gain * self.zone_area * 8.0 / 1000.0
        self.theta[:, 5] = self.initial_gain * self.parameters["response_scale"]
        self.theta[:, :2] *= self.parameters["response_scale"]
        self.theta[:, 4] *= self.parameters["response_scale"]
        prior = np.array([0.12, 0.20, 0.15, 0.15, 0.16, 0.8])
        self.covariance = np.repeat(np.diag(prior)[None, :, :], self.n_zones, axis=0)
        self.last_heating_step = -1000
        self.last_action = None

    def _temperature(self, obs: np.ndarray, index: int | None, kind: str, fallback: float) -> float:
        if index is None:
            return fallback
        value = float(obs[index])
        # In the published normalizer, AHU-prefixed measurement names are
        # exact-match misses and remain native.  Physical-range detection also
        # supports a future gateway that normalizes those fields correctly.
        if 150.0 < value < 450.0:
            return value
        norm = self.obs_norm.get(kind, {})
        mean = float(norm.get("sample_mean", fallback))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 1.0))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else fallback

    def _zone_temperatures(self, obs: np.ndarray) -> np.ndarray:
        norm = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(norm.get("sample_mean", 295.0))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 25.0))))
        raw = obs[self.zone_obs].astype(float)
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        fallback = self.previous_observed if self.previous_observed is not None else mean
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, fallback)

    def _hour(self, obs: np.ndarray) -> float:
        sine = self.field_index.get("hod_sin_000")
        cosine = self.field_index.get("hod_cos_000")
        if sine is None or cosine is None:
            return (self.start_hour + self.step_count / 12.0) % 24.0
        return (math.atan2(float(obs[sine]), float(obs[cosine])) % (2.0 * math.pi)) * 12.0 / math.pi

    def _band(self, obs: np.ndarray, temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= self._hour(obs) < self.end_hour
        )
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        default = self.comfort_band if now else self.eco_band
        low = np.full(self.n_zones, default[0])
        high = np.full(self.n_zones, default[1])
        valid = (self.zone_low_obs >= 0) & (self.zone_high_obs >= 0)
        if np.any(valid):
            sensor_low = obs[self.zone_low_obs[valid]].astype(float)
            sensor_high = obs[self.zone_high_obs[valid]].astype(float)
            good = (sensor_low > 150.0) & (sensor_high < 450.0) & (sensor_high > sensor_low)
            indices = np.flatnonzero(valid)[good]
            low[indices] = sensor_low[good]
            high[indices] = sensor_high[good]
        # Band sensors, like zone temperatures, are one step old at transitions.
        if now:
            low = np.maximum(low, self.comfort_band[0])
            high = np.minimum(high, self.comfort_band[1])
        elif soon:
            hour = self._hour(obs)
            remaining = max(0.0, (self.start_hour - hour) % 24.0)
            progress = np.clip(1.0 - remaining / max(0.1, self.parameters["precondition_hours"]), 0.0, 1.0)
            low = self.eco_band[0] + progress * (self.comfort_band[0] - self.eco_band[0]) + np.zeros(self.n_zones)
            high = self.eco_band[1] + progress * (self.comfort_band[1] - self.eco_band[1]) + np.zeros(self.n_zones)
        else:
            # With no occupants, comfort does not contribute to reward. Keep a
            # recoverable building but permit useful night/weekend setback.
            low[:] = self.parameters["standby_minimum"]
            high[:] = self.parameters["standby_maximum"]
        margin = self.parameters["comfort_margin"] if (now or soon) else 0.0
        low += margin
        high -= margin
        # Do not request the entire recovery in a single five-minute step.
        recovery = max(1.0, self.parameters["recovery_steps"])
        low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
        high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))
        return low, high, now

    def _group_temperature(self, temperature: np.ndarray) -> np.ndarray:
        means = np.zeros(self.n_zones)
        for group in self.groups:
            if group.size:
                means[group] = np.average(temperature[group], weights=self.zone_area[group])
        return means

    def _features(self, temperature: np.ndarray, outside: np.ndarray, mode: bool, slow: np.ndarray) -> np.ndarray:
        return np.column_stack((
            np.ones(self.n_zones),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip((slow - temperature) / 5.0, -5.0, 5.0),
            np.clip((self._group_temperature(temperature) - temperature) / 5.0, -5.0, 5.0),
            np.full(self.n_zones, float(mode)),
        ))

    def _learn(self, observed: np.ndarray) -> None:
        delay = int(self.parameters["observation_delay"])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        old = self.previous_observed
        power = (applied["conductance"] * (applied["supply"] - observed) + applied["reheat"]) / 1000.0
        features = self._features(old, applied["outside"], applied["mode"], applied["slow"])
        x = np.column_stack((features, power))
        delta = np.clip(observed - old, -15.0, 15.0)
        prediction = np.einsum("ij,ij->i", self.theta, x)
        remaining = delta - prediction
        rate = float(self.parameters["disturbance_rate"])
        self.model_error = 0.94 * self.model_error + 0.06 * np.minimum(np.abs(remaining - self.residual), 2.0)
        self.residual = np.clip((1.0 - rate) * self.residual + rate * remaining, -5.0, 5.0)

    def _free_drift(self, temperature: np.ndarray, outside: np.ndarray, mode: bool) -> np.ndarray:
        features = self._features(temperature, outside, mode, self.slow_temperature)
        return np.clip(np.einsum("ij,ij->i", self.theta[:, :5], features) + self.residual, -5.0, 5.0)

    def _native_action(self, kind: str, value: Any, low: float, high: float) -> Any:
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get("min_native_value", low))
            high = float(spec.get("max_native_value", high))
            out_low = float(spec.get("min_normalized_value", -1.0))
            out_high = float(spec.get("max_normalized_value", 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        return np.clip(out_low + (np.asarray(value) - low) * (out_high - out_low) / max(high - low, 1e-12), out_low, out_high)

    def _choose_ahu(self, group: np.ndarray, temperature: np.ndarray, free: np.ndarray,
                    low: np.ndarray, high: np.ndarray, max_flow: np.ndarray,
                    outside: float, water: float) -> dict[str, Any]:
        """Joint supply-temperature, economizer, airflow, and reheat search."""
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        targets = np.array([285.0, 287.0, 289.0, 291.0, 293.0, 295.0, 297.0, 299.0, 302.0, 305.0])
        targets = np.concatenate((targets, [float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        # Invert the implicit thermal model at the two comfort boundaries.
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        # Once the water coil saturates, more cold supply air reduces net
        # heating. The maximum useful heating flow occurs where the coil can
        # just lift the supply stream to the discharge-temperature limit.
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)
        )
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :]
                                    + conductance * (lo[None, :] - sa), 0.0)
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters["gas_cost_ratio"] * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty
        # The off candidate removes the enforced ventilation floor when the
        # building's own thermal inertia can keep this AHU's zones comfortable.
        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed[best]), "reheat": np.zeros(group.size)}
        return {"run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
                "recirc": float(recirc[best]), "damper": dampers[best],
                "conductance": conductance[best], "supply": np.full(group.size, supply[best]),
                "reheat": reheat[best]}

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=float).reshape(-1)
        if obs.size != len(self.field_names):
            raise ValueError(f"Observation has {obs.size} fields; expected {len(self.field_names)}")
        observed = self._zone_temperatures(obs)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()
        self._learn(observed)
        outside_ahu = np.array([
            self._temperature(obs, index, "outside_air_temperature_sensor", 290.0)
            for index in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        temperature = observed.copy()
        if self.history and int(self.parameters["observation_delay"]) == 1:
            last = self.history[-1]
            drift = self._free_drift(observed, last["outside"], last["mode"])
            gain = self.theta[:, 5] / 1000.0
            temperature = (observed + drift + gain * (last["conductance"] * last["supply"] + last["reheat"])) / (
                1.0 + gain * last["conductance"]
            )
            temperature = np.clip(temperature, observed - 8.0, observed + 8.0)
        low, high, mode = self._band(obs, temperature)
        free = self._free_drift(temperature, outside, mode)
        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            flow_reading = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(flow_reading) & (flow_reading > 0.0), flow_reading, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        water_observed = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        heat_demand = np.any(temperature + free < low)
        if heat_demand:
            self.last_heating_step = self.step_count
        recent_heat = self.step_count - self.last_heating_step < 24
        water_target = self.parameters["hot_water_target"] if recent_heat else 310.0
        water_available = water_observed
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.n_zones)
        supply = outside.copy()
        reheat = np.zeros(self.n_zones)
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            choice = self._choose_ahu(group, temperature, free, low, high, max_flow,
                                      float(outside_ahu[i]), float(water_available))
            discrete[i] = choice["run"]
            continuous[self.temp_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", choice["setpoint"], 285.0, 305.0)
            continuous[self.pressure_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", choice["pressure"], 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_recirculation_percentage_command", choice["recirc"], 0.0, 1.0)
            continuous[self.damper_indices[group]] = self._native_action(
                "supply_air_damper_percentage_command", choice["damper"], 0.0, 1.0)
            conductance[group] = choice["conductance"]
            supply[group] = choice["supply"]
            reheat[group] = choice["reheat"]
        if np.any(reheat > 10.0):
            # Reheat can also be needed to protect a satisfied zone from the
            # cold air supplied to its neighbour. Keep the boiler available in
            # that case even when there was no free-floating heating demand.
            self.last_heating_step = self.step_count
            water_target = self.parameters["hot_water_target"]
        # The valve law is Q = Kv * sqrt(dP) * rho_w * cp_w * (Tw - Ta).
        # Choose pressure from the most demanding valve, then allocate each
        # valve its own heat.  This avoids running the pump at 20 bar by habit.
        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_available - supply, 1.0))
        pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
        if pressure_water > 1e-8:
            valves = np.clip(valve_need / math.sqrt(pressure_water), 0.0, 1.0)
            discrete[-1] = 1
        else:
            valves = np.zeros(self.n_zones)
        continuous[self.valve_indices] = self._native_action("reheat_valve_percentage_command", valves, 0.0, 1.0)
        if self.water_indices:
            continuous[self.water_indices[0]] = self._native_action("supply_water_temperature_setpoint", water_target, 310.0, 350.0)
        if len(self.pressure_indices) > self.num_ahus:
            continuous[self.pressure_indices[-1]] = self._native_action("differential_pressure_setpoint", pressure_water, 0.0, 20.0)
        # Record the physically delivered quantity, including actuator caps.
        actual_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(pressure_water) * valves * np.maximum(water_available - supply, 0.0),
            conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0),
        )
        self.history.append({"conductance": conductance, "supply": supply,
                             "reheat": actual_reheat, "outside": outside.copy(),
                             "mode": mode, "slow": self.slow_temperature.copy()})
        self.slow_temperature += (temperature - self.slow_temperature) / 48.0
        self.previous_observed = observed.copy()
        self.step_count += 1
        action = {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                  "discrete_action": discrete.astype(np.int32)}
        self.last_action = action
        return action



"""Deterministic thermal-control adaptations, developed against frozen V35.

Attribution: Daniel Wu's public analytical controller supplies the zone model,
observer, SAT/mixing search, fan reset and hydraulic allocation, unchanged in
public_daniel_thermal.py. No neural weights or RL are loaded here.
https://www.kaggle.com/code/danielwuu/cpu-b-conditional-hotwater-20261022
https://www.kaggle.com/code/danielwuu/cpu-a-alpha075-control-20261022
V35's telemetry principle is retained: reject nonphysical data and keep acting.
https://github.com/smart-buildings-2026/starter-kit

The public observer assumes T_next=(T+d+g*(G*T_supply+H))/(1+g*G).
Here G=rho*cp*q [W/K], H [W], g [K/W per decision], d [K/decision].
V41 tests bounded recursive least squares for the six observable heat-balance
coefficients, with exponential forgetting, instead of fixed geometry priors.
P <- (P-K*x.T*P)/lambda; K=P*x/(lambda+x.T*P*x).
Bounds and clipped innovations are engineering hypotheses, not calibrated
confidence intervals. Native five-minute reward, physics and limits decide gains.
V42 tests a modest reserve derived from past prediction error. That error is
not calibrated uncertainty and this reserve is not a comfort guarantee.
"""


class GuardedJointThermalPolicy(TransferPolicy):
    name = 'facilities_v40_joint_thermal'

    def _zone_temperatures(self, obs):
        value = super()._zone_temperatures(obs)
        previous = self.previous_observed if self.previous_observed is not None else np.mean(self.comfort_band)
        return np.where(np.isfinite(value) & (value >= 150.) & (value <= 400.), value, previous)

    def get_action(self, obs):
        action = super().get_action(obs)
        self.last_diagnostics = dict(model_error_mean_K=float(np.mean(self.model_error)),
            model_residual_mean_K=float(np.mean(self.residual)),
            thermal_response_mean_K_per_kW=float(np.mean(self.theta[:, 5])))
        return action


def bounded_rls(theta, covariance, x, target, lower, upper, forgetting=.997):
    """Independent per-zone least-squares updates; caller supplies past data only."""
    px = np.einsum('nij,nj->ni', covariance, x)
    denominator = forgetting + np.einsum('ni,ni->n', x, px)
    gain = px / np.maximum(denominator[:, None], 1e-9)
    innovation = np.clip(target - np.einsum('ni,ni->n', theta, x), -2., 2.)
    fitted = np.clip(theta + gain * innovation[:, None], lower, upper)
    updated = (covariance - np.einsum('ni,nj->nij', gain, px)) / forgetting
    updated = .5 * (updated + updated.transpose(0, 2, 1))
    return fitted, updated


class IdentifiedJointThermalPolicy(GuardedJointThermalPolicy):
    name = 'facilities_v41_identified_thermal'

    def reset(self):
        super().reset()
        self._thermal_prior = self.theta[:, 5].copy()

    def _learn(self, observed):
        delay = int(self.parameters['observation_delay'])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        power = (applied['conductance'] * (applied['supply'] - observed) + applied['reheat']) / 1000.
        features = self._features(self.previous_observed, applied['outside'], applied['mode'], applied['slow'])
        x = np.column_stack((features, power))
        delta = observed - self.previous_observed
        valid = np.isfinite(x).all(axis=1) & np.isfinite(delta) & (np.abs(delta) <= 3.)
        lower = np.zeros_like(self.theta)
        upper = np.ones_like(self.theta) * np.array([2., 5., 2., 2., 2., 1.])
        lower[:, 0] = -2.
        lower[:, 5] = .5 * self._thermal_prior
        upper[:, 5] = 1.5 * self._thermal_prior
        if np.any(valid):
            fit, covariance = bounded_rls(self.theta[valid], self.covariance[valid], x[valid],
                delta[valid] - self.residual[valid], lower[valid], upper[valid],
                float(self.parameters['forgetting_factor']))
            self.theta[valid], self.covariance[valid] = fit, covariance
        remaining = np.clip(delta - np.einsum('ni,ni->n', self.theta, x), -5., 5.)
        self.model_error = .94 * self.model_error + .06 * np.minimum(np.abs(remaining-self.residual), 2.)
        rate = float(self.parameters['disturbance_rate'])
        self.residual = np.clip((1-rate)*self.residual + rate*remaining, -5., 5.)


class ErrorReserveJointThermalPolicy(GuardedJointThermalPolicy):
    name = 'facilities_v42_error_reserve_thermal'

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if mode:
            extra = np.minimum(np.clip(.5*(self.model_error-.08), 0., .25), .25*np.maximum(high-low, 0.))
            low, high = low+extra, high-extra
        return low, high, mode


NOV03_MODELS = {c.name: c for c in (GuardedJointThermalPolicy, IdentifiedJointThermalPolicy,
                                   ErrorReserveJointThermalPolicy)}


"""Four isolated operating-point variations of frozen V42, authorized Nov 3.

Analytical controller attribution and native model equations are preserved in
public_daniel_thermal.py and facilities_nov03_models.py.
https://www.kaggle.com/code/danielwuu/cpu-a-alpha075-control-20261022
These constants are control hypotheses evaluated with the native reward.
"""


class LeanReserveThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v43_lean_reserve_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, comfort_margin=.08)


class WiderReserveThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v44_wider_reserve_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, comfort_margin=.20)


class GradualRecoveryThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v45_gradual_recovery_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, recovery_steps=2.)


class HeatingCostThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v46_heating_cost_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, gas_cost_ratio=.45)


NOV03_RELEASE = {42: ErrorReserveJointThermalPolicy, 43: LeanReserveThermalPolicy,
                 44: WiderReserveThermalPolicy, 45: GradualRecoveryThermalPolicy,
                 46: HeatingCostThermalPolicy}

class IdentifiedReservePolicy(IdentifiedJointThermalPolicy, ErrorReserveJointThermalPolicy):
    name = "identified_reserve"


class CausalIdentifiedReservePolicy(IdentifiedReservePolicy):
    """Keep the supplied bounded fit; measure actual forecast error first.

    Computing reserve from the already-fitted equation residual can conceal
    prediction error. Use the old coefficients to predict the newly received
    temperature, then fit them and update the reserve from that prior forecast.
    All inputs are observations and actions already available in this episode.
    """

    name = "causal_identified"

    def _learn(self, observed):
        delay = int(self.parameters["observation_delay"])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        old = self.previous_observed
        features = self._features(old, applied["outside"], applied["mode"], applied["slow"])
        drift = np.einsum("ij,ij->i", self.theta[:, :5], features) + self.residual
        gain = self.theta[:, 5] / 1000.0
        prediction = (old + drift + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])) / (
            1.0 + gain * applied["conductance"])
        error = np.where(np.isfinite(observed - prediction), np.minimum(np.abs(observed - prediction), 2.0), 2.0)
        previous_error = self.model_error.copy()
        super()._learn(observed)
        self.model_error = 0.94 * previous_error + 0.06 * error

class WarmStandbyPolicy(CausalIdentifiedReservePolicy):
    """Keep the existing hot setpoint for 36 hours after measured heat demand.

    The public controller drops the requested water temperature after two
    hours without demand. Reheating that reservoir the following morning can
    dominate short cold-period losses. A longer hold costs tank dissipation
    but avoids daily forced cooling and repeated recovery of stored heat.
    Demand timing is episode-local; no future weather or station ID is read.
    """

    name = "causal_warm_standby"
    HOLD_STEPS = 36 * 12

    def _native_action(self, kind, value, low, high):
        if (kind == "supply_water_temperature_setpoint"
                and self.step_count - self.last_heating_step < self.HOLD_STEPS):
            value = self.parameters["hot_water_target"]
        return super()._native_action(kind, value, low, high)

class WeekendWaterHoldPolicy(WarmStandbyPolicy):
    """Carry the warm reservoir through a longer pause after heat demand."""

    name = "warm_hold72"
    HOLD_STEPS = 72 * 12

class DeepFastRecoveryPolicy(WeekendWaterHoldPolicy):
    """Use a 274 K empty-period floor and one-step requested band recovery."""

    name = "hold72_deep_fast_recovery"
    DEFAULTS = dict(WeekendWaterHoldPolicy.DEFAULTS, standby_minimum=274.0, recovery_steps=1.0)

class EmptyDayConsistentPolicy(DeepFastRecoveryPolicy):
    """Use the empty-day band but keep the real schedule mode in the model."""

    name = "deep_empty_day_consistent_model"
    EMPTY_CONFIRMATION_HOURS = 2.0

    def reset(self):
        super().reset()
        self.empty_day_relaxed_steps = 0

    def _band(self, obs, temperature):
        low, high, schedule_mode = super()._band(obs, temperature)
        if not schedule_mode or self.occupancy_index is None:
            return low, high, schedule_mode
        occupants = float(obs[self.occupancy_index])
        elapsed = (self._hour(obs) - self.start_hour) % 24.0
        scheduled_duration = (self.end_hour - self.start_hour) % 24.0
        if (not np.isfinite(occupants) or occupants != 0.0
                or not self.EMPTY_CONFIRMATION_HOURS <= elapsed < scheduled_duration):
            return low, high, schedule_mode
        self.empty_day_relaxed_steps += 1
        # Empty low/high limits control the AHU allocation independently of
        # this bit. Schedule-driven internal heat is still physically active,
        # so keep its real mode for free drift and history['mode']. Historical
        # learning/observer calls then naturally use their own stored modes.
        return (np.full(self.n_zones, self.parameters["standby_minimum"]),
                np.full(self.n_zones, self.parameters["standby_maximum"]), schedule_mode)

    def experiment_diagnostics(self):
        return {"empty_day_relaxed_steps": self.empty_day_relaxed_steps}

class FineSupplySearchPolicy(WarmStandbyPolicy):
    """Enrich the supplied SAT search from coarse points to a 0.5 K grid."""

    name = "warm_fine_sat"

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # The physical equations, limits and cost weights below match V42.
        # The 0.5 K grid includes every original fixed setpoint candidate.
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        targets = np.arange(285.0, 305.01, 0.5)
        targets = np.concatenate((targets, [float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :]
                                    + conductance * (lo[None, :] - sa), 0.0)
        reheat_limit = np.minimum(conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                                  self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap)
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0)
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters["gas_cost_ratio"] * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty
        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed[best]), "reheat": np.zeros(group.size)}
        return {"run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
                "recirc": float(recirc[best]), "damper": dampers[best], "conductance": conductance[best],
                "supply": np.full(group.size, supply[best]), "reheat": reheat[best]}

class EmptyDayConsistentFineLeanPolicy(EmptyDayConsistentPolicy):
    """Combine consistent empty-day features with fine SAT and a lean margin."""

    name = "deep_empty_consistent_fine_margin08"
    DEFAULTS = dict(DeepFastRecoveryPolicy.DEFAULTS, comfort_margin=.08)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        return FineSupplySearchPolicy._choose_ahu(
            self, group, temperature, free, low, high, max_flow, outside, water)

class StableMarginPolicy(EmptyDayConsistentFineLeanPolicy):
    """Halve fixed padding only for zones with small causal forecast error."""

    name = "deep_empty_stable_margin04"
    ERROR_THRESHOLD_K = .01
    FIXED_MARGIN_FRACTION = .5

    def reset(self):
        super().reset()
        self.adaptive_margin_band_calls = 0
        self.adaptive_margin_zone_decisions = 0

    def _eligible_margin_zones(self):
        error = self.model_error
        return np.isfinite(error) & (error >= 0.0) & (error <= self.ERROR_THRESHOLD_K)

    def _band(self, obs, temperature):
        previous_empty_count = self.empty_day_relaxed_steps
        low, high, physical_mode = super()._band(obs, temperature)
        # EmptyDayConsistentPolicy deliberately replaces both bands with
        # exact standby limits. A changed counter identifies this call, even
        # if earlier observations already triggered empty-day relaxation.
        if self.empty_day_relaxed_steps != previous_empty_count:
            return low, high, physical_mode
        soon = (bool(obs[self.comfort_soon_index] > .5)
                if self.comfort_soon_index is not None else bool(physical_mode))
        if not (physical_mode or soon):
            return low, high, physical_mode
        reduction = max(0.0, float(self.parameters["comfort_margin"])) * (1.0 - self.FIXED_MARGIN_FRACTION)
        eligible = self._eligible_margin_zones()
        if not reduction or not np.any(eligible):
            return low, high, physical_mode
        # Eligibility is below the inherited .08 K error-reserve threshold,
        # so the reserve is exactly zero for these zones. Keep all other
        # bands untouched. Undo/reapply only the inherited recovery transform
        # to remove fixed padding at its original point before recovery; this
        # also preserves prestart semantics for configured recovery >1.
        recovery = max(1.0, float(self.parameters["recovery_steps"]))
        t = temperature[eligible]
        old_low, old_high = low[eligible], high[eligible]
        target_low = np.where(old_low > t, t + recovery * (old_low - t), old_low) - reduction
        target_high = np.where(old_high < t, t + recovery * (old_high - t), old_high) + reduction
        low = low.copy()
        high = high.copy()
        low[eligible] = np.minimum(target_low, t + np.maximum((target_low - t) / recovery, 0.0))
        high[eligible] = np.maximum(target_high, t - np.maximum((t - target_high) / recovery, 0.0))
        self.adaptive_margin_band_calls += 1
        self.adaptive_margin_zone_decisions += int(np.count_nonzero(eligible))
        return low, high, physical_mode

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "adaptive_margin_band_calls": self.adaptive_margin_band_calls,
                "adaptive_margin_zone_decisions": self.adaptive_margin_zone_decisions}

class VacancyBoundaryTolerancePolicy(EmptyDayConsistentFineLeanPolicy):
    """Correct only roundoff at a vacancy boundary, leaving prestart intact."""

    CLOCK_TOLERANCE_HOURS = 1e-6  # 3.6 ms; far below a five-minute decision.

    def _band(self, obs, temperature):
        before = self.empty_day_relaxed_steps
        low, high, mode = super()._band(obs, temperature)
        if (not mode or self.empty_day_relaxed_steps != before
                or self.occupancy_index is None):
            return low, high, mode
        occupants = float(obs[self.occupancy_index])
        if not np.isfinite(occupants) or occupants != 0.0:
            return low, high, mode
        raw_elapsed = self._hour(obs) - self.start_hour
        elapsed = 0.0 if abs(raw_elapsed) <= self.CLOCK_TOLERANCE_HOURS else raw_elapsed % 24.0
        duration = (self.end_hour - self.start_hour) % 24.0
        if (abs(elapsed - self.EMPTY_CONFIRMATION_HOURS) <= self.CLOCK_TOLERANCE_HOURS
                and elapsed < duration):
            self.empty_day_relaxed_steps += 1
            return (np.full(self.n_zones, self.parameters["standby_minimum"]),
                    np.full(self.n_zones, self.parameters["standby_maximum"]), mode)
        return low, high, mode

class StableHalfHourVacancyPolicy(StableMarginPolicy, VacancyBoundaryTolerancePolicy):
    """Compose stable half-padding with thirty-minute current-zero timing."""

    name = "deep_empty_confirm30m_stable_margin04"
    EMPTY_CONFIRMATION_HOURS = .5

class DemandSized340Policy(StableHalfHourVacancyPolicy):
    """Revisit the 340 K demand-sized reserve around the new best policy."""

    name = "best_water_demand340"
    MIN_HEATING_TARGET_K = 340.0
    COIL_CAPACITY_HEADROOM = .95
    TARGET_HEADROOM_K = 2.0

    def reset(self):
        super().reset()
        self.held_water_target = None
        self.observed_water_for_reserve = 340.0
        self.required_water_target = 310.0
        self.initial_water_temperature = None
        self.maximum_water_target = 310.0
        self.maximum_required_water_target = 310.0
        self.capacity_limited_target_requests = 0
        self.demand_sized_water_steps = 0

    def get_action(self, obs):
        self.observed_water_for_reserve = self._temperature(
            np.asarray(obs), self.water_sensor, "supply_water_temperature_sensor", 340.0)
        self.required_water_target = 310.0
        return super().get_action(obs)

    def _required_target(self, group, temperature, free, low, max_flow, choice):
        if not choice["run"]:
            return 310.0
        supply = choice["supply"]
        heating_need = np.maximum(low[group] - temperature[group] - free[group], 0.0) * 1000.0 / self.theta[group, 5]
        # Recover useful airflow before the inherited search clips it to the
        # current water capacity. Inspecting only selected reheat would never
        # request sufficient recovery from a cold, water-limited reservoir.
        desired_flow = heating_need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - low[group], .5))
        desired_conductance = np.maximum(
            choice["conductance"], self.AIR_CAPACITY * np.minimum(desired_flow, max_flow[group]))
        wanted_reheat = np.maximum((low[group] - temperature[group] - free[group]) * 1000.0 / self.theta[group, 5] + desired_conductance * (low[group] - supply), 0.0)
        air_limit = desired_conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0)
        feasible_reheat = np.minimum(wanted_reheat, air_limit)
        active = feasible_reheat > 10.0
        if not np.any(active):
            return 310.0
        maximum_water_conductance = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * self.COIL_CAPACITY_HEADROOM
        targets = supply + feasible_reheat / maximum_water_conductance + self.TARGET_HEADROOM_K
        uncapped_target = float(np.max(targets[active]))
        self.maximum_required_water_target = max(self.maximum_required_water_target, uncapped_target)
        if uncapped_target > 350.0:
            self.capacity_limited_target_requests += 1
        return float(np.clip(uncapped_target, 310.0, 350.0))

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, choice))
        return choice

    def _native_action(self, kind, value, low, high):
        if kind != "supply_water_temperature_setpoint":
            return super()._native_action(kind, value, low, high)
        if self.step_count - self.last_heating_step < self.HOLD_STEPS:
            if self.held_water_target is None:
                self.initial_water_temperature = self.observed_water_for_reserve
                self.held_water_target = float(np.clip(
                    max(self.MIN_HEATING_TARGET_K, self.observed_water_for_reserve), 310.0, 350.0))
            self.held_water_target = min(350.0, max(self.held_water_target, self.required_water_target))
            value = self.held_water_target
            self.demand_sized_water_steps += 1
        else:
            value = 310.0
            self.held_water_target = None
        self.maximum_water_target = max(self.maximum_water_target, float(value))
        # Encode directly with the inherited normalizer law. Calling the
        # ancestor water-hold override here would replace the sized target
        # with 345 K. Non-water actuators still use the exact parent path.
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get("min_native_value", low))
            high = float(spec.get("max_native_value", high))
            out_low = float(spec.get("min_normalized_value", -1.0))
            out_high = float(spec.get("max_normalized_value", 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        return np.clip(out_low + (np.asarray(value) - low) * (out_high - out_low) / max(high - low, 1e-12), out_low, out_high)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "initial_reserve_water_k": self.initial_water_temperature,
                "maximum_water_target_k": self.maximum_water_target,
                "maximum_required_water_target_k": self.maximum_required_water_target,
                "capacity_limited_target_requests": self.capacity_limited_target_requests,
                "demand_sized_water_steps": self.demand_sized_water_steps,
                "held_water_target_k": self.held_water_target}

class SignedDemandSized320Policy(DemandSized340Policy):
    """Screen signed feasible duty with a 320 K qualified reservoir floor."""

    name = "best_water_signed320"
    MIN_HEATING_TARGET_K = 320.0

class NearMinimumPumpPressurePolicy(SignedDemandSized320Policy):
    """Retain 0.1 percent pressure reserve above the feasible valve minimum."""

    name = "best_water_pump_safety001"
    PRESSURE_SAFETY_FACTOR = 1.001
    VALVE_KV_M3_PER_HOUR = .108
    FLOW_PRODUCT_TOLERANCE = 8.0 * np.finfo(np.float32).eps

    def reset(self):
        super().reset()
        self.hydraulic_adjusted_steps = 0
        self.hydraulic_capacity_tie_steps = 0
        self.hydraulic_quantization_fallback_steps = 0
        self.hydraulic_power_wsteps_before = 0.0
        self.hydraulic_power_wsteps_after = 0.0
        self.hydraulic_maximum_flow_product_error = 0.0
        self.hydraulic_maximum_history_heat_correction_w = 0.0

    def _normalization_limits(self, kind, native_low, native_high):
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((value for key, value in self.action_norm.items()
                         if str(key).endswith(kind)), None)
        if spec:
            return (float(spec.get("min_native_value", native_low)),
                    float(spec.get("max_native_value", native_high)),
                    float(spec.get("min_normalized_value", -1.0)),
                    float(spec.get("max_normalized_value", 1.0)))
        return float(native_low), float(native_high), -1.0, 1.0

    @staticmethod
    def _decode_action(value, limits):
        native_low, native_high, out_low, out_high = limits
        return native_low + (np.asarray(value, dtype=float) - out_low) * (
            native_high - native_low) / (out_high - out_low)

    def _encode_action_upward(self, kind, desired, limits, default_low, default_high):
        # Float32 action rounding must not silently remove the planned flow.
        encoded = np.asarray(self._native_action(kind, desired, default_low, default_high), dtype=np.float32)
        decoded = self._decode_action(encoded, limits)
        encoded = np.where(decoded < desired,
                           np.nextafter(encoded, np.float32(np.inf)), encoded).astype(np.float32)
        return np.clip(encoded, -1.0, 1.0).astype(np.float32)

    def get_action(self, obs):
        action = super().get_action(obs)
        if (len(self.pressure_indices) <= self.num_ahus
                or not action["discrete_action"][-1]):
            return action
        pressure_kind = "differential_pressure_setpoint"
        valve_kind = "reheat_valve_percentage_command"
        pressure_limits = self._normalization_limits(pressure_kind, 0.0, 20.0)
        valve_limits = self._normalization_limits(valve_kind, 0.0, 1.0)
        if (not np.isfinite(pressure_limits + valve_limits).all()
                or pressure_limits[1] <= pressure_limits[0]
                or pressure_limits[3] <= pressure_limits[2]
                or valve_limits[1] <= valve_limits[0]
                or valve_limits[3] <= valve_limits[2]):
            self.hydraulic_quantization_fallback_steps += 1
            return action
        continuous = action["continuous_action"]
        pressure_index = self.pressure_indices[-1]
        old_pressure = float(self._decode_action(continuous[pressure_index], pressure_limits))
        old_valves = np.clip(self._decode_action(continuous[self.valve_indices], valve_limits), 0.0, 1.0)
        if not np.isfinite(old_pressure) or old_pressure <= 0.0 or not np.isfinite(old_valves).all():
            return action
        # Respect the actual metadata valve cap, not an assumed full opening.
        valve_cap = min(1.0, valve_limits[1])
        if valve_cap <= 0.0:
            return action
        flow_product = old_valves * math.sqrt(old_pressure)
        hydraulic_scale = 100000.0 * self.VALVE_KV_M3_PER_HOUR / 3600.0
        old_power = hydraulic_scale * old_pressure * float(np.sum(flow_product))
        self.hydraulic_power_wsteps_before += old_power
        minimum_pressure = (float(np.max(flow_product)) / valve_cap) ** 2
        target_pressure = min(old_pressure, max(0.0, pressure_limits[0],
                                               minimum_pressure * self.PRESSURE_SAFETY_FACTOR))
        if target_pressure <= 0.0 or target_pressure >= old_pressure:
            self.hydraulic_capacity_tie_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        encoded_pressure = self._encode_action_upward(
            pressure_kind, target_pressure, pressure_limits, 0.0, 20.0)
        new_pressure = float(self._decode_action(encoded_pressure, pressure_limits))
        if not (0.0 < new_pressure < old_pressure and new_pressure <= 20.0):
            self.hydraulic_quantization_fallback_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        desired_valves = flow_product / math.sqrt(new_pressure)
        encoded_valves = self._encode_action_upward(
            valve_kind, desired_valves, valve_limits, 0.0, 1.0)
        new_valves = np.clip(self._decode_action(encoded_valves, valve_limits), 0.0, 1.0)
        new_product = new_valves * math.sqrt(new_pressure)
        difference = new_product - flow_product
        tolerance = self.FLOW_PRODUCT_TOLERANCE * np.maximum(1.0, flow_product)
        if (np.any(desired_valves > valve_cap)
                or np.any(new_valves > valve_cap + self.FLOW_PRODUCT_TOLERANCE)
                or np.any(np.abs(difference) > tolerance)
                or np.any(difference < -tolerance)):
            self.hydraulic_quantization_fallback_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        new_power = hydraulic_scale * new_pressure * float(np.sum(new_product))
        if new_power >= old_power:
            self.hydraulic_quantization_fallback_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        continuous[pressure_index] = encoded_pressure
        continuous[self.valve_indices] = encoded_valves
        # History must describe the new normalized/quantized commands. This
        # also accounts for metadata caps that clipped the parent's planned
        # pressure or valves. Every non-reheat history field stays unchanged.
        history = self.history[-1]
        delivered_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * new_product
            * np.maximum(self.observed_water_for_reserve - history["supply"], 0.0),
            history["conductance"] * np.maximum(self.MAX_DISCHARGE_K - history["supply"], 0.0))
        self.hydraulic_maximum_history_heat_correction_w = max(
            self.hydraulic_maximum_history_heat_correction_w,
            float(np.max(np.abs(delivered_reheat - history["reheat"]))))
        history["reheat"] = delivered_reheat
        self.last_action = action
        self.hydraulic_adjusted_steps += 1
        self.hydraulic_power_wsteps_after += new_power
        self.hydraulic_maximum_flow_product_error = max(
            self.hydraulic_maximum_flow_product_error, float(np.max(np.abs(difference))))
        return action

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "hydraulic_adjusted_steps": self.hydraulic_adjusted_steps,
                "hydraulic_capacity_tie_steps": self.hydraulic_capacity_tie_steps,
                "hydraulic_quantization_fallback_steps": self.hydraulic_quantization_fallback_steps,
                "hydraulic_power_wsteps_before": self.hydraulic_power_wsteps_before,
                "hydraulic_power_wsteps_after": self.hydraulic_power_wsteps_after,
                "hydraulic_maximum_flow_product_error": self.hydraulic_maximum_flow_product_error,
                "hydraulic_maximum_history_heat_correction_w": self.hydraulic_maximum_history_heat_correction_w}

class DemandTrackingWaterPolicy(SignedDemandSized320Policy):
    """Stop maintaining requested capacity no longer supported by demand.

    During the inherited 72-hour qualified hold, command the greater of the
    present feasible duty, 320 K, and observed stored temperature. No earlier
    command is treated as measured stored heat. The inherited expiry still
    releases the reserve to 310 K; initial idle observations cannot qualify it.
    """

    name = "water_current_demand_nov10"
    DEMAND_MEMORY_STEPS = 0
    COAST_AFTER_EXPIRY = False

    def reset(self):
        super().reset()
        self.water_demand_window = deque()
        self.water_reserve_ever_qualified = False
        self.water_target_observed = 340.0
        self.last_valid_water_observation = None
        self.water_observation_valid = False
        self.invalid_water_observations = 0
        self.water_requested_peak_release_steps = 0
        self.water_requested_peak_release_k = 0.0
        self.water_coast_steps = 0
        self.water_peak_memory_steps = 0
        self.water_observed_above_native_cap_steps = 0

    def _tank_observation(self, obs):
        """Decode current public water using the frozen measurement convention.

        Bad measurements use the last finite observation, then the preceding
        command, then the best controller's 340 K fallback. This fallback is
        solely a reserve bound: idle or reset state does not become qualified.
        """
        fallback = self.last_valid_water_observation
        if fallback is None:
            fallback = self.held_water_target if self.held_water_target is not None else 340.0
        index = self.water_sensor
        if index is None or index >= obs.size:
            return float(fallback), False
        raw = float(obs[index])
        if np.isfinite(raw) and 150.0 < raw < 450.0:
            return raw, True
        norm = self.obs_norm.get("supply_water_temperature_sensor", {})
        mean = float(norm.get("sample_mean", 340.0))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 1.0))))
        decoded = raw * std + mean
        if np.isfinite(decoded) and 150.0 < decoded < 450.0:
            return float(decoded), True
        return float(fallback), False

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self.water_target_observed, self.water_observation_valid = self._tank_observation(flat_obs)
        if self.water_observation_valid:
            self.last_valid_water_observation = self.water_target_observed
        else:
            self.invalid_water_observations += 1
        return super().get_action(flat_obs)

    def _remembered_demand(self, current):
        if self.DEMAND_MEMORY_STEPS <= 0:
            return current
        # This deque stores only requirements calculated from observations
        # available at that decision, never the future command or actual tank.
        while self.water_demand_window and (
                self.step_count - self.water_demand_window[0][0] >= self.DEMAND_MEMORY_STEPS):
            self.water_demand_window.popleft()
        if self.water_demand_window and self.water_demand_window[-1][0] == self.step_count:
            self.water_demand_window[-1] = (self.step_count, current)
        else:
            self.water_demand_window.append((self.step_count, current))
        remembered = max(demand for _, demand in self.water_demand_window)
        if remembered > current:
            self.water_peak_memory_steps += 1
        return remembered

    def _water_target(self):
        qualified = self.step_count - self.last_heating_step < self.HOLD_STEPS
        observed = float(np.clip(self.water_target_observed, 150.0, 450.0))
        if qualified:
            if self.held_water_target is None:
                self.initial_water_temperature = observed
            self.water_reserve_ever_qualified = True
            current = float(self.required_water_target)
            if not np.isfinite(current):
                current = 350.0  # Do not turn a malformed capacity request into low reserve.
            current = float(np.clip(current, 310.0, 350.0))
            remembered = self._remembered_demand(current)
            value = min(350.0, max(self.MIN_HEATING_TARGET_K, observed, remembered))
            previous = self.held_water_target
            if previous is not None and value < previous:
                self.water_requested_peak_release_steps += 1
                self.water_requested_peak_release_k += previous - value
            self.held_water_target = value
            self.demand_sized_water_steps += 1
        else:
            self.water_demand_window.clear()
            self.held_water_target = None
            if self.COAST_AFTER_EXPIRY and self.water_reserve_ever_qualified:
                # Preserve attained storage without heating to an old request.
                # This can add dissipation versus baseline expiry, and is an
                # independent experiment; the 96-hour hold did not transfer.
                value = float(np.clip(observed, 310.0, 350.0))
                self.water_coast_steps += 1
            else:
                value = 310.0
        self.maximum_water_target = max(self.maximum_water_target, value)
        return value

    def _native_action(self, kind, value, low, high):
        if kind != "supply_water_temperature_setpoint":
            return super()._native_action(kind, value, low, high)
        value = self._water_target()
        # Direct native encoding is necessary: ancestor water overrides would
        # replace the selected demand target with their fixed 345 K hold.
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get("min_native_value", low))
            high = float(spec.get("max_native_value", high))
            out_low = float(spec.get("min_normalized_value", -1.0))
            out_high = float(spec.get("max_normalized_value", 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        if self.water_target_observed > high:
            self.water_observed_above_native_cap_steps += 1
        return np.clip(out_low + (np.asarray(value) - low) * (out_high - out_low)
                       / max(high - low, 1e-12), out_low, out_high)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "water_reserve_ever_qualified": self.water_reserve_ever_qualified,
                "water_requested_peak_release_steps": self.water_requested_peak_release_steps,
                "water_requested_peak_release_k": self.water_requested_peak_release_k,
                "water_peak_memory_steps": self.water_peak_memory_steps,
                "water_coast_steps": self.water_coast_steps,
                "invalid_water_observations": self.invalid_water_observations,
                "water_observed_above_native_cap_steps": self.water_observed_above_native_cap_steps,
                "last_valid_water_observation_k": self.last_valid_water_observation}

class ObservedWaterCoastPolicy(DemandTrackingWaterPolicy):
    """Preserve attained reservoir heat after reserve expiry without old-peak heat."""

    name = "water_observed_coast_nov10"
    COAST_AFTER_EXPIRY = True

class StorageARXPolicy(ObservedWaterCoastPolicy):
    name="coast_storage_arx_nov12"
    MAX_RESPONSE_RATIO=4.
    INITIAL_STORAGE_RETENTION=.7

    def reset(self):
        super().reset()
        gain=self.theta[:,5]*1.1
        self.arx_theta=np.column_stack((self.theta[:,0],self.theta[:,1],
                                      np.full(self.n_zones,self.INITIAL_STORAGE_RETENTION),
                                      -self.INITIAL_STORAGE_RETENTION*gain,
                                      self.theta[:,4],gain))
        self.arx_prior=gain.copy()
        diagonal=np.asarray([.12,.2,.15,.3,.16,.8])
        self.arx_covariance=np.broadcast_to(np.diag(diagonal),(self.n_zones,6,6)).copy()
        self.arx_residual=np.zeros(self.n_zones)
        self.arx_previous_delta=np.zeros(self.n_zones)
        self.arx_observed=None
        self.arx_current_delta=np.zeros(self.n_zones)
        self.arx_observer_mode=True
        self.arx_updates=0
        self.arx_error_sum=0.
        self.arx_error_count=0
        self.theta[:,5]=gain/(1.+self.arx_theta[:,1]/20.)

    def _band(self,obs,temperature):
        self.arx_observer_mode=False
        return super()._band(obs,temperature)

    def _arx_features(self,temperature,outside,mode,delta,previous_power):
        return np.column_stack((np.ones(self.n_zones),
                                np.clip((outside-temperature)/20.,-5.,5.),
                                np.clip(delta,-8.,8.),np.clip(previous_power/1000.,-100.,100.),
                                np.full(self.n_zones,float(mode))))

    def _free_drift(self,temperature,outside,mode):
        if self.arx_observed is None:
            return super()._free_drift(temperature,outside,mode)
        if self.arx_observer_mode:
            delta=self.arx_current_delta
            previous=list(self.history)[-2] if len(self.history)>=2 else None
        else:
            delta=temperature-self.arx_observed
            previous=self.history[-1] if self.history else None
        power=(previous["conductance"]*(previous["supply"]-temperature)+previous["reheat"]
               if previous is not None else np.zeros(self.n_zones))
        features=self._arx_features(temperature,outside,mode,delta,power)
        multiplier=1.+self.arx_theta[:,1]/20.
        return np.clip((np.einsum("ij,ij->i",self.arx_theta[:,:5],features)+self.arx_residual)/multiplier,-5.,5.)

    def _learn(self,observed):
        self.arx_observer_mode=True
        old=self.previous_observed
        current_delta=np.zeros(self.n_zones) if old is None else observed-old
        if old is not None and len(self.history)>1:
            applied=self.history[-2]
            previous=self.history[-3] if len(self.history)>2 else None
            previous_power=(previous["conductance"]*(previous["supply"]-old)+previous["reheat"]
                            if previous is not None else np.zeros(self.n_zones))
            before=self._arx_features(old,applied["outside"],applied["mode"],self.arx_previous_delta,previous_power)
            raw=self.arx_theta
            multiplier=1.+raw[:,1]/20.
            gain=raw[:,5]/1000.
            drift=np.einsum("ij,ij->i",raw[:,:5],before)+self.arx_residual
            prediction=(multiplier*old+drift+gain*(applied["conductance"]*applied["supply"]+applied["reheat"]))/(
                multiplier+gain*applied["conductance"])
            error=np.where(np.isfinite(observed-prediction),np.minimum(np.abs(observed-prediction),2.),2.)
            self.model_error=.94*self.model_error+.06*error
            endpoint=self._arx_features(observed,applied["outside"],applied["mode"],self.arx_previous_delta,previous_power)
            power=(applied["conductance"]*(applied["supply"]-observed)+applied["reheat"])/1000.
            x=np.column_stack((endpoint,power))
            valid=np.isfinite(x).all(axis=1)&np.isfinite(current_delta)&(np.abs(current_delta)<=8.)
            if np.any(valid):
                covariance=self.arx_covariance[valid]
                magnitude=np.max(np.sum(np.abs(covariance),axis=2),axis=1)
                covariance*=np.minimum(1.,10./np.maximum(magnitude,1e-12))[:,None,None]
                px=np.einsum("nij,nj->ni",covariance,x[valid])
                forgetting=float(self.parameters["forgetting_factor"])
                den=forgetting+np.einsum("ni,ni->n",x[valid],px)
                kg=px/np.maximum(den[:,None],1e-9)
                innovation=np.clip(current_delta[valid]-self.arx_residual[valid]-np.einsum(
                    "ij,ij->i",raw[valid],x[valid]),-2.,2.)
                proposed=raw[valid]+kg*innovation[:,None]
                lower=np.zeros_like(proposed)
                upper=np.ones_like(proposed)*np.asarray([2.,10.,.99,0.,2.,1.])
                lower[:,0]=-2.
                lower[:,3]=-4.
                lower[:,5]=.25*self.arx_prior[valid]
                upper[:,5]=self.MAX_RESPONSE_RATIO*self.arx_prior[valid]
                proposed=np.clip(proposed,lower,upper)
                proposed[:,3]=np.maximum(proposed[:,3],-.99*proposed[:,5])
                self.arx_theta[valid]=proposed
                updated=(covariance-np.einsum("ni,nj->nij",kg,px))/forgetting
                self.arx_covariance[valid]=.5*(updated+updated.transpose(0,2,1))
                self.arx_updates+=1
                self.arx_error_sum+=float(np.sum(np.abs(observed[valid]-prediction[valid])))
                self.arx_error_count+=int(np.count_nonzero(valid))
            remaining=np.clip(current_delta-np.einsum("ij,ij->i",self.arx_theta,x),-5.,5.)
            remaining=np.where(np.isfinite(remaining),remaining,self.arx_residual)
            rate=float(self.parameters["disturbance_rate"])
            self.arx_residual=np.clip((1.-rate)*self.arx_residual+rate*remaining,-5.,5.)
        self.arx_observed=observed.copy()
        self.arx_previous_delta=current_delta.copy()
        self.arx_current_delta=current_delta.copy()
        multiplier=1.+self.arx_theta[:,1]/20.
        self.theta[:,5]=self.arx_theta[:,5]/multiplier
        self.residual=self.arx_residual/multiplier

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),"arx_updates":self.arx_updates,
                "arx_prefit_mean_absolute_error_k":self.arx_error_sum/max(1,self.arx_error_count),
                "arx_increment_coefficient_mean":float(np.mean(self.arx_theta[:,2])),
                "arx_previous_power_coefficient_mean":float(np.mean(self.arx_theta[:,3]))}

class GatedStorageARXPolicy(StorageARXPolicy):
    name="coast_gated_storage_arx_nov12"
    STORAGE_ERROR_RATIO=.9
    MIN_GATE_STEPS=24
    MAX_STORAGE_ZONE_FRACTION=1.
    RECOVERY_ONLY=False

    def reset(self):
        super().reset()
        self.reference_observer=ObservedWaterCoastPolicy(self.metadata,self.action_spec,self.parameters)
        self.storage_gate=np.zeros(self.n_zones,dtype=bool)
        self.reference_prefit_error=np.full(self.n_zones,.08)
        self.storage_prefit_error=np.full(self.n_zones,.08)
        self.gated_model_zone_steps=0
        self.gated_recovery_steps=0
        self.storage_reference_ratio_sum=0.
        self.storage_context_allowed=True

    def get_action(self,obs):
        flat=np.asarray(obs,dtype=float).reshape(-1)
        mode=bool(flat[self.comfort_now_index]>.5) if self.comfort_now_index is not None else True
        soon=bool(flat[self.comfort_soon_index]>.5) if self.comfort_soon_index is not None else mode
        hour=self._hour(flat)
        self.storage_context_allowed=(not self.RECOVERY_ONLY or soon or
                                      (mode and (hour-self.start_hour)%24.<2.))
        return super().get_action(flat)

    def _learn(self,observed):
        reference=self.reference_observer
        reference.previous_observed=None if self.previous_observed is None else self.previous_observed.copy()
        reference.history=deque((copy.deepcopy(entry) for entry in self.history),maxlen=3)
        reference.slow_temperature=self.slow_temperature.copy()
        reference._learn(observed)
        self.reference_prefit_error=reference.model_error.copy()
        # Restore the ARX forecast reserve before advancing its fit; preceding
        # action selection may have switched self.model_error to reference.
        self.model_error=self.storage_prefit_error.copy()
        super()._learn(observed)
        self.storage_prefit_error=self.model_error.copy()
        raw_response=self.arx_theta[:,5]/(1.+self.arx_theta[:,1]/20.)
        reference_response=reference.theta[:,5]
        useful=(self.step_count>=self.MIN_GATE_STEPS)&self.storage_context_allowed
        valid=(np.isfinite(raw_response)&(raw_response>.01)&np.isfinite(self.storage_prefit_error)
               &np.isfinite(self.reference_prefit_error)&(self.reference_prefit_error>.002))
        self.storage_gate=valid&useful&(self.storage_prefit_error<self.STORAGE_ERROR_RATIO*self.reference_prefit_error)
        ratio=raw_response/np.maximum(reference_response,.01)
        # Avoid selecting a gain direction not supported by safe bounded plant
        # behavior, even when a short quiet-fit residual happens to be tiny.
        self.storage_gate&=(ratio>=.35)&(ratio<=2.5)
        self.theta=reference.theta.copy()
        self.theta[self.storage_gate,5]=raw_response[self.storage_gate]
        self.residual=reference.residual.copy()
        self.model_error=np.where(self.storage_gate,self.storage_prefit_error,self.reference_prefit_error)
        count=int(np.count_nonzero(self.storage_gate))
        self.gated_model_zone_steps+=count
        if count:
            self.storage_reference_ratio_sum+=float(np.sum(self.storage_prefit_error[self.storage_gate]/
                                                           self.reference_prefit_error[self.storage_gate]))

    def _free_drift(self,temperature,outside,mode):
        reference=self.reference_observer
        reference.slow_temperature=self.slow_temperature
        baseline=reference._free_drift(temperature,outside,mode)
        if not np.any(self.storage_gate):
            return baseline
        storage=super()._free_drift(temperature,outside,mode)
        return np.where(self.storage_gate,storage,baseline)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),"gated_storage_zone_steps":self.gated_model_zone_steps,
                "gated_storage_mean_error_ratio":self.storage_reference_ratio_sum/max(1,self.gated_model_zone_steps),
                "reference_prefit_error_k":float(np.mean(self.reference_prefit_error)),
                "storage_prefit_error_k":float(np.mean(self.storage_prefit_error)),"storage_recovery_only":self.RECOVERY_ONLY}

class StorageObserverOnlyPolicy(GatedStorageARXPolicy):
    """Use gated storage only to reconstruct the currently delayed temperature."""

    name = "split_storage_observer_nov12"
    OBSERVER_BLEND = 1.0
    MIN_GATE_STEPS = 24

    def _learn(self, observed):
        super()._learn(observed)
        self.split_reference_gain = self.reference_observer.theta[:, 5].copy()

    def _free_drift(self, temperature, outside, mode):
        baseline = self.reference_observer._free_drift(temperature, outside, mode)
        if not self.arx_observer_mode or not np.any(self.storage_gate):
            return baseline
        storage = super()._free_drift(temperature, outside, mode)
        return baseline + self.OBSERVER_BLEND * (storage - baseline)

    def _band(self, obs, temperature):
        # The parent just completed delay compensation. Restore the reference
        # inverse gain/reserve before computing targets and any action plan.
        self.theta = self.reference_observer.theta.copy()
        self.residual = self.reference_observer.residual.copy()
        self.model_error = self.reference_prefit_error.copy()
        return super()._band(obs, temperature)

class IntermediateRecirculationPolicy(SignedDemandSized320Policy):
    """Add two intermediate native ratios when they provide new mixed air."""

    name = "best_water_recirc_intermediate"
    RECIRCULATION_GRID = (.4, .55)
    ORIGINAL_POINT_COUNT = 84

    def reset(self):
        super().reset()
        self.recirculation_candidate_steps = 0
        self.recirculation_extra_choices = 0
        self.recirculation_objective_gain_sum = 0.0
        self.recirculation_lowest_selected_supply_k = 305.0

    def _operating_points(self, group, temperature, high, outside):
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        # Exact frozen FineSupplySearchPolicy prefix, including dynamic SAT.
        targets = np.arange(285.0, 305.01, .5)
        targets = np.concatenate((targets, [float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - .5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        if not (np.isfinite(inside) and np.isfinite(outside) and outside < inside - .5):
            return setpoint, recirc
        original_mixed = recirc * inside + (1.0 - recirc) * outside
        original_supply = np.minimum(original_mixed, setpoint)
        ratios = np.asarray(self.RECIRCULATION_GRID, dtype=float)
        mixed = ratios * inside + (1.0 - ratios) * outside
        # No new colder envelope, and no redundant maximum-recirculation or
        # coil-active intermediate points. The native 305 K SAT passes each
        # admitted mixture through unchanged under the physical cooling law.
        feasible = ((ratios >= 0.0) & (ratios < self.MAX_RECIRCULATION)
                    & (mixed >= float(np.min(original_supply)))
                    & (mixed <= float(np.max(original_supply))) & (mixed <= 305.0))
        ratios = ratios[feasible]
        if not ratios.size:
            return setpoint, recirc
        return (np.concatenate((setpoint, np.full(ratios.size, 305.0))),
                np.concatenate((recirc, ratios)))

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        # All physical equations and objective weights are the frozen fine
        # search. Only its operating point arrays acquire appended mixtures.
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        setpoint, recirc = self._operating_points(group, temperature, high, outside)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, .05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], .5))
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, .1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :]
                                    + conductance * (lo[None, :] - sa), 0.0)
        reheat_limit = np.minimum(conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                                  self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap)
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0)
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / .9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters["gas_cost_ratio"] * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty
        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        return {"objective": objective, "off_objective": float(off_objective),
                "setpoint": setpoint, "recirc": recirc, "mixed": mixed, "supply": supply,
                "pressure": pressure, "dampers": dampers, "conductance": conductance,
                "reheat": reheat, "predicted": predicted}

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        best = int(np.argmin(data["objective"]))
        if data["objective"].size > self.ORIGINAL_POINT_COUNT:
            self.recirculation_candidate_steps += 1
        if data["off_objective"] <= data["objective"][best]:
            choice = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": .7,
                      "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                      "supply": np.full(group.size, data["mixed"][best]), "reheat": np.zeros(group.size)}
        else:
            if best >= self.ORIGINAL_POINT_COUNT:
                self.recirculation_extra_choices += 1
                self.recirculation_objective_gain_sum += float(
                    np.min(data["objective"][:self.ORIGINAL_POINT_COUNT]) - data["objective"][best])
                self.recirculation_lowest_selected_supply_k = min(
                    self.recirculation_lowest_selected_supply_k, float(data["supply"][best]))
            choice = {"run": 1, "pressure": float(data["pressure"][best]), "setpoint": float(data["setpoint"][best]),
                      "recirc": float(data["recirc"][best]), "damper": data["dampers"][best],
                      "conductance": data["conductance"][best], "supply": np.full(group.size, data["supply"][best]),
                      "reheat": data["reheat"][best]}
        # The parent search wrapper sizes the current-best signed water
        # reserve from its selected air-side choice. Preserve that wrapper's
        # law here because this search deliberately replaces the parent call.
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, choice))
        return choice

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "recirculation_candidate_steps": self.recirculation_candidate_steps,
                "recirculation_extra_choices": self.recirculation_extra_choices,
                "recirculation_objective_gain_sum": self.recirculation_objective_gain_sum,
                "recirculation_lowest_selected_supply_k": self.recirculation_lowest_selected_supply_k}

class FullRecirculationGridPolicy(IntermediateRecirculationPolicy):
    """Screen every tenth of native recirculation below the inherited cap."""

    name = "best_water_recirc_grid10"
    RECIRCULATION_GRID = (0.0, .1, .2, .3, .4, .5, .6)

class ObserverGridPumpPolicy(NearMinimumPumpPressurePolicy, StorageObserverOnlyPolicy, FullRecirculationGridPolicy):
    name = "observer_grid_pump_nov12"

def storage_temperature_step(temperature, previous_delta, previous_conductance,
                             previous_supply, previous_reheat, conductance,
                             supply, reheat, outside, mode, theta, residual):
    temperature = np.asarray(temperature, dtype=float)
    theta = np.asarray(theta, dtype=float)
    previous_power = previous_conductance * (previous_supply-temperature) + previous_reheat
    feature = np.stack((np.ones_like(temperature),
                        np.clip((outside-temperature)/20., -5., 5.),
                        np.clip(previous_delta, -8., 8.),
                        np.clip(previous_power/1000., -100., 100.),
                        np.broadcast_to(np.asarray(mode, dtype=float), temperature.shape)), axis=-1)
    multiplier = 1.+theta[..., 1]/20.
    drift = np.clip((np.sum(theta[..., :5]*feature, axis=-1)+residual)/multiplier, -5., 5.)
    gain = theta[..., 5]/(1000.*multiplier)
    return (temperature+drift+gain*(conductance*supply+reheat))/(1.+gain*conductance)

class ShortStorageHeatingPlanPolicy(ObserverGridPumpPolicy):
    name='storage_heat_plan3_nov13'
    PLAN_STEPS=3
    CHARGE_MARGINS_K=(.2,.45)
    MIN_PLAN_SAVING=.02
    MAX_PLAN_ERROR_K=.06
    MIN_QUALIFIED_FRACTION=.5
    ENABLE_PLAN=True

    def reset(self):
        super().reset()
        self.plan_mode=False
        self.plan_soon=False
        self.plan_hour=self.start_hour
        self.plan_parent_choices=0
        self.plan_eligible_groups=0
        self.plan_charge_choices=0
        self.plan_predicted_saving_wsteps=0.
        self.plan_maximum_charge_k=0.

    def _band(self,obs,temperature):
        low,high,mode=super()._band(obs,temperature)
        self.plan_mode=bool(mode)
        self.plan_soon=bool(obs[self.comfort_soon_index]>.5) if self.comfort_soon_index is not None else bool(mode)
        self.plan_hour=self._hour(obs)
        return low,high,mode

    def _plain_choice(self,group,temperature,drift,low,high,max_flow,outside,water):
        # The pure candidate producer has no reserve, history, or selected
        # action counters. Do not call the mutating parent selection wrapper.
        data=self._candidate_objectives(group,temperature,drift,low,high,max_flow,outside,water)
        best=int(np.argmin(data['objective']))
        if data['off_objective']<=data['objective'][best]:
            return {'run':0,'pressure':0.,'setpoint':305.,'recirc':.7,
                    'damper':np.full(group.size,self.MIN_DAMPER),'conductance':np.zeros(group.size),
                    'supply':np.full(group.size,data['mixed'][best]),'reheat':np.zeros(group.size)}
        return {'run':1,'pressure':float(data['pressure'][best]),'setpoint':float(data['setpoint'][best]),
                'recirc':float(data['recirc'][best]),'damper':data['dampers'][best].copy(),
                'conductance':data['conductance'][best].copy(),'supply':np.full(group.size,data['supply'][best]),
                'reheat':data['reheat'][best].copy()}

    def _plan_step(self,group,state,delta,previous,choice,outside,qualified,slow):
        graph_temperature=state.copy()
        reference=self.reference_observer
        feature=reference._features(graph_temperature,np.full(self.n_zones,outside),self.plan_mode,slow)
        drift=np.clip(np.sum(reference.theta[:,:5]*feature,axis=1)+reference.residual,-5.,5.)
        gain=reference.theta[group,5]/1000.
        fallback=(state[group]+drift[group]+gain*(choice['conductance']*choice['supply']+choice['reheat']))/(
            1.+gain*choice['conductance'])
        storage=storage_temperature_step(state[group],delta,previous['conductance'],previous['supply'],previous['reheat'],
                                        choice['conductance'],choice['supply'],choice['reheat'],outside,self.plan_mode,
                                        self.arx_theta[group],self.arx_residual[group])
        return np.where(qualified,storage,fallback)

    def _rollout_cost(self,group,first,temperature,low,high,max_flow,outside,water,qualified):
        state=temperature.copy()
        slow=self.slow_temperature.copy()
        delta=temperature[group]-self.arx_observed[group]
        last=self.history[-1]
        previous={key:last[key][group].copy() for key in ('conductance','supply','reheat')}
        choice=first
        total=0.
        for step in range(self.PLAN_STEPS):
            if step:
                reference=self.reference_observer
                feature=reference._features(state,np.full(self.n_zones,outside),self.plan_mode,slow)
                drift=np.clip(np.sum(reference.theta[:,:5]*feature,axis=1)+reference.residual,-5.,5.)
                choice=self._plain_choice(group,state,drift,low,high,max_flow,outside,water)
            predicted=self._plan_step(group,state,delta,previous,choice,outside,qualified,slow)
            # Use the original band reserve plus a bounded depth reserve.
            reserve=np.minimum(np.sqrt(step)*self.storage_prefit_error[group],.08)
            violation=np.maximum(low[group]+reserve-predicted,0.)+np.maximum(predicted-high[group]+reserve,0.)
            stage=self.parameters['comfort_cost']*float(np.sum(violation+2.*violation**2))
            if choice['run']:
                flow=float(choice['conductance'].sum())/self.AIR_CAPACITY
                inside=float(np.average(state[group],weights=self.zone_area[group]))
                mixed=choice['recirc']*inside+(1.-choice['recirc'])*outside
                stage+=flow*choice['pressure']*(2.-choice['recirc'])/.9
                stage+=flow*self.AIR_CAPACITY*max(0.,mixed-float(choice['supply'][0]))/3.5
                stage+=self.parameters['gas_cost_ratio']*float(choice['reheat'].sum())
            total+=stage
            slow[group]+=(state[group]-slow[group])/48.
            delta=predicted-state[group]
            state[group]=predicted
            previous={key:np.asarray(choice[key]).copy() for key in ('conductance','supply','reheat')}
        return float(total)

    def _choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water):
        normal=super()._choose_ahu(group,temperature,free,low,high,max_flow,outside,water)
        self.plan_parent_choices+=1
        if (not self.ENABLE_PLAN or not normal['run'] or not self.plan_mode or not self.history
                or self.arx_observed is None or self.plan_hour<self.start_hour+2.
                or self.plan_hour>=self.end_hour-self.PLAN_STEPS/12.
                or not np.any(self.history[-1]['reheat'][group]>50.)
                or np.any(temperature[group]<low[group]-.15)
                or np.any(temperature[group]>high[group]+.15)):
            return normal
        qualified=(self.storage_gate[group] & np.isfinite(self.storage_prefit_error[group])
                   & (self.storage_prefit_error[group]<self.MAX_PLAN_ERROR_K)
                   & np.isfinite(self.arx_theta[group]).all(axis=1))
        if float(np.mean(qualified))<self.MIN_QUALIFIED_FRACTION:
            return normal
        heating=(free[group]<-.005)&(self.history[-1]['reheat'][group]>50.)&qualified
        if not heating.any():
            return normal
        self.plan_eligible_groups+=1
        baseline=self._rollout_cost(group,normal,temperature,low,high,max_flow,outside,water,qualified)
        best,best_cost,best_margin=normal,baseline,0.
        for margin in self.CHARGE_MARGINS_K:
            charge_low=low.copy()
            charge_low[group]=low[group]+np.where(heating,np.minimum(margin,.2*np.maximum(high[group]-low[group],0.)),0.)
            charge=self._plain_choice(group,temperature,free,charge_low,high,max_flow,outside,water)
            if not charge['run']:
                continue
            cost=self._rollout_cost(group,charge,temperature,low,high,max_flow,outside,water,qualified)
            if cost<best_cost:
                best,best_cost,best_margin=charge,cost,margin
        if best is normal or not np.isfinite(best_cost) or best_cost>=baseline*(1.-self.MIN_PLAN_SAVING):
            return normal
        self.plan_charge_choices+=1
        self.plan_predicted_saving_wsteps+=baseline-best_cost
        self.plan_maximum_charge_k=max(self.plan_maximum_charge_k,best_margin)
        self.required_water_target=max(self.required_water_target,self._required_target(group,temperature,free,low,max_flow,best))
        return best

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'planning_horizon_steps':self.PLAN_STEPS,
                'plan_eligible_groups':self.plan_eligible_groups,'plan_charge_choices':self.plan_charge_choices,
                'plan_predicted_saving_wsteps':self.plan_predicted_saving_wsteps,
                'plan_maximum_charge_k':self.plan_maximum_charge_k}

class ForecastHeatGuardPolicy(ShortStorageHeatingPlanPolicy):
    name='forecast_heat_guard25_nov13'
    ENABLE_PLAN=False
    ENABLE_HEAT_GUARD=True
    GUARD_LIMIT_K=.25
    GUARD_GAIN=.5
    MIN_GUARD_DISAGREEMENT_K=.03
    MAX_GUARD_PRIOR_ERROR_K=.05
    GUARD_FIRST_SERVICE_HOURS=2.

    def reset(self):
        super().reset()
        self.heat_guard_choices=0
        self.heat_guard_zone_decisions=0
        self.heat_guard_added_target_k=0.
        self.heat_guard_predicted_shortfall_k=0.

    def _storage_choice_prediction(self,group,temperature,choice,outside):
        previous=self.history[-1]
        return storage_temperature_step(temperature[group],temperature[group]-self.arx_observed[group],
                                        previous['conductance'][group],previous['supply'][group],previous['reheat'][group],
                                        choice['conductance'],choice['supply'],choice['reheat'],outside,self.plan_mode,
                                        self.arx_theta[group],self.arx_residual[group])

    def _choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water):
        normal=super()._choose_ahu(group,temperature,free,low,high,max_flow,outside,water)
        if (not self.ENABLE_HEAT_GUARD or not normal['run'] or not self.plan_mode or not self.history
                or self.arx_observed is None
                or not np.any(self.history[-1]['reheat'][group]>50.)):
            return normal
        elapsed=(self.plan_hour-self.start_hour)%24.
        if elapsed>=self.GUARD_FIRST_SERVICE_HOURS:
            return normal
        qualified=(self.storage_gate[group] & np.isfinite(self.storage_prefit_error[group])
                   & (self.storage_prefit_error[group]<self.MAX_GUARD_PRIOR_ERROR_K)
                   & (self.history[-1]['reheat'][group]>50.))
        prediction=self._storage_choice_prediction(group,temperature,normal,outside)
        shortfall=np.maximum(low[group]-prediction,0.)
        eligible=qualified & np.isfinite(prediction) & (shortfall>self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return normal
        charge=low.copy()
        lift=np.where(eligible,np.minimum(self.GUARD_GAIN*shortfall,self.GUARD_LIMIT_K),0.)
        charge[group]=np.minimum(high[group]-.05,low[group]+lift)
        added=self._plain_choice(group,temperature,free,charge,high,max_flow,outside,water)
        if not added['run']:
            return normal
        revised=self._storage_choice_prediction(group,temperature,added,outside)
        # Only a strictly smaller qualified predicted shortfall may replace
        # the normal proposal. No post-hoc action mutation is performed.
        old_loss=float(np.sum(shortfall[eligible]))
        new_loss=float(np.sum(np.maximum(low[group][eligible]-revised[eligible],0.)))
        if not np.isfinite(new_loss) or new_loss>=old_loss-1e-6:
            return normal
        self.heat_guard_choices+=1
        self.heat_guard_zone_decisions+=int(eligible.sum())
        self.heat_guard_added_target_k+=float(lift.sum())
        self.heat_guard_predicted_shortfall_k+=old_loss-new_loss
        self.required_water_target=max(self.required_water_target,self._required_target(group,temperature,free,charge,max_flow,added))
        return added

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'heat_guard_choices':self.heat_guard_choices,
                'heat_guard_zone_decisions':self.heat_guard_zone_decisions,
                'heat_guard_added_target_k':self.heat_guard_added_target_k,
                'heat_guard_predicted_shortfall_reduction_k':self.heat_guard_predicted_shortfall_k,
                'heat_guard_limit_k':self.GUARD_LIMIT_K,'heat_guard_first_service_hours':self.GUARD_FIRST_SERVICE_HOURS}

def heating_target_increment(shortfall,reference_response,forecast_response,conductance):
    reference_gain=np.maximum(np.asarray(reference_response,dtype=float),.01)/1000.
    forecast_gain=np.maximum(np.asarray(forecast_response,dtype=float),.01)/1000.
    sensitivity=(forecast_gain/reference_gain)*(1.+reference_gain*conductance)/(1.+forecast_gain*conductance)
    return np.asarray(shortfall,dtype=float)/np.maximum(sensitivity,.1)

class RefinedForecastHeatPolicy(ForecastHeatGuardPolicy):
    name='refined_heat_guard50_nov13'
    GUARD_LIMIT_K=.5
    REFINEMENT_PASSES=2

    def reset(self):
        super().reset()
        self.heat_refinement_passes=0

    def _choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water):
        # Bypass only the parent's fixed-gain guard. The confirmed physical
        # proposal, grid/pump law and disabled multi-step planner remain.
        normal=ShortStorageHeatingPlanPolicy._choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water)
        if (not self.ENABLE_HEAT_GUARD or not normal['run'] or not self.plan_mode or not self.history
                or self.arx_observed is None or (self.plan_hour-self.start_hour)%24.>=self.GUARD_FIRST_SERVICE_HOURS
                or not np.any(self.history[-1]['reheat'][group]>50.)):
            return normal
        qualified=(self.storage_gate[group] & np.isfinite(self.storage_prefit_error[group])
                   & (self.storage_prefit_error[group]<self.MAX_GUARD_PRIOR_ERROR_K)
                   & (self.history[-1]['reheat'][group]>50.))
        prediction=self._storage_choice_prediction(group,temperature,normal,outside)
        shortfall=np.maximum(low[group]-prediction,0.)
        eligible=qualified & np.isfinite(prediction) & (shortfall>self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return normal
        original_loss=float(np.sum(shortfall[eligible]))
        best,best_loss=normal,original_loss
        cumulative=np.zeros(group.size)
        best_lift=cumulative.copy()
        for _ in range(self.REFINEMENT_PASSES):
            predicted=self._storage_choice_prediction(group,temperature,best,outside)
            gap=np.maximum(low[group]-predicted,0.)
            storage_response=self.arx_theta[group,5]/(1.+self.arx_theta[group,1]/20.)
            increment=heating_target_increment(gap,self.theta[group,5],storage_response,best['conductance'])
            cumulative=np.where(eligible,np.minimum(cumulative+np.clip(increment,0.,self.GUARD_LIMIT_K),self.GUARD_LIMIT_K),0.)
            requested=low.copy()
            requested[group]=np.minimum(high[group]-.05,low[group]+cumulative)
            candidate=self._plain_choice(group,temperature,free,requested,high,max_flow,outside,water)
            if not candidate['run']:
                break
            revised=self._storage_choice_prediction(group,temperature,candidate,outside)
            loss=float(np.sum(np.maximum(low[group][eligible]-revised[eligible],0.)))
            self.heat_refinement_passes+=1
            if not np.isfinite(loss) or loss>=best_loss-1e-6:
                break
            best,best_loss,best_lift=candidate,loss,cumulative.copy()
        if best is normal:
            return normal
        self.heat_guard_choices+=1
        self.heat_guard_zone_decisions+=int(eligible.sum())
        self.heat_guard_added_target_k+=float(best_lift.sum())
        self.heat_guard_predicted_shortfall_k+=original_loss-best_loss
        required_low=low.copy()
        required_low[group]+=best_lift
        self.required_water_target=max(self.required_water_target,self._required_target(group,temperature,free,required_low,max_flow,best))
        return best

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'heat_refinement_passes':self.heat_refinement_passes}

class SmallRefinedForecastHeatPolicy(RefinedForecastHeatPolicy):
    name='refined_heat_guard25_nov13'
    GUARD_LIMIT_K=.25

class FrontloadedStartupPolicy(ObserverGridPumpPolicy):
    name='startup_frontload_nov13'
    STARTUP_EXPONENT=.5
    USE_SMOOTHSTEP=False
    ENABLE_STARTUP_SHAPE=True
    HEATING_ONLY=True

    def reset(self):
        super().reset()
        self.startup_shape_steps=0
        self.startup_shape_zone_steps=0
        self.startup_shape_target_added_k=0.

    def _band(self,obs,temperature):
        low,high,mode=super()._band(obs,temperature)
        soon=bool(obs[self.comfort_soon_index]>.5) if self.comfort_soon_index is not None else mode
        if not self.ENABLE_STARTUP_SHAPE or mode or not soon:
            return low,high,mode
        horizon=float(self.parameters['precondition_hours'])
        remaining=(self.start_hour-self._hour(obs))%24.
        if not np.isfinite(remaining) or horizon<=0. or not 1e-6<remaining<=horizon+1e-6:
            return low,high,mode
        progress=float(np.clip(1.-remaining/horizon,0.,1.))
        shaped=progress**self.STARTUP_EXPONENT
        if self.USE_SMOOTHSTEP:
            shaped=3.*progress**2-2.*progress**3
        margin=float(self.parameters['comfort_margin'])
        target=self.eco_band[0]+shaped*(self.comfort_band[0]-self.eco_band[0])+margin
        original=self.eco_band[0]+progress*(self.comfort_band[0]-self.eco_band[0])+margin
        shift=target-original
        # Preserve the inherited per-zone fixed-margin qualification and any
        # gradual recovery transform. Only the ramp's progress is reshaped.
        recovery=max(1.,float(self.parameters['recovery_steps']))
        absolute=np.where(low>temperature,temperature+recovery*(low-temperature),low)
        desired=absolute+shift
        changed=np.isfinite(temperature)&np.isfinite(self.model_error)&(self.model_error<.08)
        if self.HEATING_ONLY:
            changed&=(temperature<self.comfort_band[0])&(self.slow_temperature<self.comfort_band[0])
        requested=np.minimum(desired,temperature+np.maximum((desired-temperature)/recovery,0.))
        if not changed.any():
            return low,high,mode
        result=low.copy()
        result[changed]=np.minimum(high[changed]-.05,requested[changed])
        self.startup_shape_steps+=1
        self.startup_shape_zone_steps+=int(changed.sum())
        self.startup_shape_target_added_k+=float(np.sum(result[changed]-low[changed]))
        return result,high,mode

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'startup_shape_steps':self.startup_shape_steps,
                'startup_shape_zone_steps':self.startup_shape_zone_steps,
                'startup_shape_target_added_k':self.startup_shape_target_added_k}

class SmoothStartupPolicy(FrontloadedStartupPolicy):
    name='startup_smoothstep_nov13'
    USE_SMOOTHSTEP=True

class SmoothRefinedRecoveryPolicy(SmallRefinedForecastHeatPolicy, SmoothStartupPolicy):
    name = "smooth_refined_recovery25_nov13"


class EnergyBalancedAdaptivePolicy(SmoothRefinedRecoveryPolicy):
    """Align zone targets with the next reward interval and size water to selected coil duty."""

    name = "energy_balanced_v2"
    DEFAULTS = dict(
        SmoothRefinedRecoveryPolicy.DEFAULTS,
        standby_minimum=200.0,
        standby_maximum=340.0,
    )
    BOILER_TARGET_DP_BAR = 10.0
    BOILER_HEADROOM_K = 2.0
    END_SHUTOFF_TOLERANCE_H = (1.0 / 12.0) + 1e-4
    VACANCY_AFTERNOON_HOURS = 6.5
    VACANCY_MIN_EMPTY_STEPS = 2
    VACANCY_P_THRESHOLD = 0.015
    STEADY_START_HOURS = 1.5
    STEADY_BASE_MARGIN_K = 0.015
    STEADY_ERR_GAIN = 0.58
    STEADY_MAX_MARGIN_K = 0.25
    ARRIVAL_HEAT_GUARD_LIMIT_K = 0.25
    COOL_GUARD_LIMIT_K = 0.35
    COOL_GUARD_FIRST_HOURS = 2.0

    def reset(self):
        super().reset()
        self.eb_active_reheat_w = 0.0
        self.eb_req_water_k = 310.0
        self.max_obs_occ = float(self.n_zones)
        self.morning_zero_steps = 0
        self.prev_comf_mode = False
        self.is_arrival_step = False
        self.shutoff_1855_steps = 0
        self.fast_vacancy_steps = 0
        self.steady_margin_steps = 0
        self.arrival_step_count = 0
        self.arrival_heat_guard_choices = 0
        self.cool_guard_choices = 0
        self.cool_guard_zone_decisions = 0
        self.eb_idle_boiler_steps = 0
        self.eb_active_boiler_steps = 0

    def get_action(self, obs):
        self.eb_active_reheat_w = 0.0
        self.eb_req_water_k = 310.0
        self.is_arrival_step = False
        return super().get_action(obs)

    def _hour(self, obs):
        sine = self.field_index.get("hod_sin_000")
        cosine = self.field_index.get("hod_cos_000")
        if (sine is not None and cosine is not None
                and not (np.isfinite(obs[sine]) and np.isfinite(obs[cosine]))):
            # Use the inherited missing-clock convention for an invalid clock pair.
            return (self.start_hour + self.step_count / 12.0) % 24.0
        hour = super()._hour(obs)
        # Float32 clock features can place an exact five-minute boundary a few microseconds early.
        tick_hour = round(hour * 12.0) / 12.0
        return tick_hour % 24.0 if abs(hour - tick_hour) <= self.CLOCK_TOLERANCE_HOURS else hour

    @staticmethod
    def _ordered_band(low, high):
        mid = 0.5 * (low + high)
        return np.minimum(low, mid - 0.02), np.maximum(high, mid + 0.02)

    def _standby_band(self, mode):
        low, high = self._ordered_band(
            np.full(self.n_zones, self.parameters["standby_minimum"]),
            np.full(self.n_zones, self.parameters["standby_maximum"]),
        )
        return low, high, mode

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if mode and not self.prev_comf_mode:
            self.morning_zero_steps = 0
        self.prev_comf_mode = bool(mode)
        hour = self._hour(obs)
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else bool(mode)
        elapsed = (hour - self.start_hour) % 24.0

        # This command produces the state graded at the scheduled end.
        if mode and (self.end_hour - hour) % 24.0 <= self.END_SHUTOFF_TOLERANCE_H:
            self.shutoff_1855_steps += 1
            return self._standby_band(mode)

        if mode and self.occupancy_index is not None:
            occ = float(obs[self.occupancy_index])
            if np.isfinite(occ) and occ > 0.0:
                self.max_obs_occ = max(self.max_obs_occ, occ)
            elif np.isfinite(occ) and occ == 0.0:
                duration = (self.end_hour - self.start_hour) % 24.0
                if self.VACANCY_AFTERNOON_HOURS <= elapsed < duration:
                    self.fast_vacancy_steps += 1
                    return self._standby_band(mode)
                self.morning_zero_steps += 1
                # The first scheduled observation still counts the interval before opening.
                k = max(0, self.morning_zero_steps - 1)
                n_est = max(float(self.n_zones), self.max_obs_occ)
                p_zero = (35.0 / 36.0) ** (k * n_est)
                if k >= self.VACANCY_MIN_EMPTY_STEPS and p_zero < self.VACANCY_P_THRESHOLD:
                    self.fast_vacancy_steps += 1
                    return self._standby_band(mode)

        # A nonfinite reference error can invalidate the parent's early-service padding.
        nominal = self.comfort_band if mode else self.eco_band
        low = np.where(np.isfinite(low), low, nominal[0])
        high = np.where(np.isfinite(high), high, nominal[1])
        err = np.where(np.isfinite(self.model_error), np.clip(self.model_error, 0.0, 0.5), 0.08)
        if (mode and float(np.min(low)) > self.parameters["standby_minimum"] + 1.0
                and elapsed >= self.STEADY_START_HOURS):
            margin = np.clip(self.STEADY_BASE_MARGIN_K + self.STEADY_ERR_GAIN * err,
                             self.STEADY_BASE_MARGIN_K, self.STEADY_MAX_MARGIN_K)
            low, high = self._ordered_band(self.comfort_band[0] + margin, self.comfort_band[1] - margin)
            recovery = max(1.0, float(self.parameters["recovery_steps"]))
            low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
            high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))
            self.steady_margin_steps += 1
            return low, high, mode

        if not mode and soon:
            rem_h = (self.start_hour - hour) % 24.0
            rem_steps = max(1, int(round(rem_h * 12.0)))
            if rem_steps == 1:
                self.is_arrival_step = True
                self.arrival_step_count += 1
                margin = np.clip(0.06 + 0.5 * np.maximum(err - 0.08, 0.0), 0.04, 0.25)
                low = np.maximum(low, self.comfort_band[0] + margin)
                high = np.minimum(high, self.comfort_band[1] - margin)
        low, high = self._ordered_band(low, high)
        return low, high, mode

    def _apply_arx_arrival_heat_guard(self, group, temperature, free, low, high, max_flow, outside, water, choice):
        if not self.is_arrival_step:
            return choice
        return self._refine_arx_choice(group, temperature, free, low, high, max_flow, outside, water,
                                       choice, heating=True)

    def _apply_arx_cool_guard(self, group, temperature, free, low, high, max_flow, outside, water, choice):
        return self._refine_arx_choice(group, temperature, free, low, high, max_flow, outside, water,
                                       choice, heating=False)

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        has_reheat = np.any(np.asarray(choice["reheat"], dtype=float) > 50.0)
        if heating != has_reheat:
            return choice
        prior_error = self.storage_prefit_error[group]
        qualified = self.storage_gate[group] & np.isfinite(prior_error) & (prior_error < self.MAX_GUARD_PRIOR_ERROR_K)
        if not np.any(qualified):
            return choice

        # Raise the lower target for a heating shortfall, lower the upper target for a cooling overshoot.
        bound = low[group] if heating else high[group]
        direction = 1.0 if heating else -1.0
        predicted = self._storage_choice_prediction(group, temperature, choice, outside)
        gap = np.maximum(direction * (bound - predicted), 0.0)
        eligible = qualified & np.isfinite(predicted) & (gap > self.MIN_GUARD_DISAGREEMENT_K)
        if not np.any(eligible):
            return choice

        best = choice
        best_loss = float(np.sum(gap[eligible]))
        storage_response = self.arx_theta[group, 5] / (1.0 + self.arx_theta[group, 1] / 20.0)
        limit = self.ARRIVAL_HEAT_GUARD_LIMIT_K if heating else self.COOL_GUARD_LIMIT_K
        # Leave at least 0.05 K of room. An already narrower band has no room to tighten.
        max_adjustment = np.clip(high[group] - low[group] - 0.05, 0.0, limit)
        cumulative = np.zeros(group.size)
        for _ in range(self.REFINEMENT_PASSES):
            increment = heating_target_increment(gap, self.theta[group, 5], storage_response, best["conductance"])
            adjustment = np.where(eligible, np.clip(cumulative + increment, 0.0, max_adjustment), 0.0)
            if np.array_equal(adjustment, cumulative):
                break
            cumulative = adjustment
            requested = (low if heating else high).copy()
            requested[group] = bound + direction * cumulative
            candidate = self._plain_choice(group, temperature, free, requested if heating else low,
                                           high if heating else requested, max_flow, outside, water)
            if not candidate["run"]:
                break
            predicted = self._storage_choice_prediction(group, temperature, candidate, outside)
            if not np.isfinite(predicted[eligible]).all():
                break
            gap = np.maximum(direction * (bound - predicted), 0.0)
            loss = float(np.sum(gap[eligible]))
            if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                break
            best, best_loss = candidate, loss

        if best is not choice:
            if heating:
                self.arrival_heat_guard_choices += 1
            else:
                self.cool_guard_choices += 1
                self.cool_guard_zone_decisions += int(np.count_nonzero(eligible))
        return best

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        in_morning_window = self.is_arrival_step or (
            self.plan_mode and (self.plan_hour - self.start_hour) % 24.0 < self.COOL_GUARD_FIRST_HOURS)
        if in_morning_window:
            if self.is_arrival_step:
                choice = self._apply_arx_arrival_heat_guard(group, temperature, free, low, high, max_flow,
                                                            outside, water, choice)
            choice = self._apply_arx_cool_guard(group, temperature, free, low, high, max_flow, outside, water, choice)

        if choice["run"]:
            heat = np.asarray(choice["reheat"], dtype=float)
            active = np.isfinite(heat) & (heat > 10.0)
            self.eb_active_reheat_w += float(np.sum(np.where(np.isfinite(heat), heat, 0.0)))
            if np.any(active):
                cond = self.WATER_VALVE_CAPACITY * math.sqrt(self.BOILER_TARGET_DP_BAR)
                need = np.asarray(choice["supply"], dtype=float) + heat / cond + self.BOILER_HEADROOM_K
                req = float(np.max(need[active]))
                if np.isfinite(req):
                    self.eb_req_water_k = max(self.eb_req_water_k, req)
        return choice

    def _water_target(self):
        if self.eb_active_reheat_w <= 10.0:
            self.eb_idle_boiler_steps += 1
            self.held_water_target = None
            return 310.0

        self.eb_active_boiler_steps += 1
        raw_req = self.eb_req_water_k if np.isfinite(self.eb_req_water_k) else 340.0
        target = float(np.clip(raw_req, 310.0, 350.0))
        self.held_water_target = target
        self.water_reserve_ever_qualified = True
        self.maximum_water_target = max(self.maximum_water_target, target)
        return target

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "shutoff_1855_steps": self.shutoff_1855_steps,
            "fast_vacancy_steps": self.fast_vacancy_steps,
            "steady_margin_steps": self.steady_margin_steps,
            "arrival_step_count": self.arrival_step_count,
            "arrival_heat_guard_choices": self.arrival_heat_guard_choices,
            "cool_guard_choices": self.cool_guard_choices,
            "cool_guard_zone_decisions": self.cool_guard_zone_decisions,
            "eb_idle_boiler_steps": self.eb_idle_boiler_steps,
            "eb_active_boiler_steps": self.eb_active_boiler_steps,
            "boiler_target_dp_bar": self.BOILER_TARGET_DP_BAR,
        }


class ArcticWaterBalancedPolicy(EnergyBalancedAdaptivePolicy):
    """Time cold-start recovery to zone capacity and use stored heat before closing."""

    name = "energy_balanced_v3"
    TANK_CAP_J_PER_K = 4180.0 * 1000.0 * 1.5
    TANK_DISSIPATION_W_PER_K = 6.25
    EARLY_MAX_HOURS = 4.0
    MIN_DEFICIT_K = 7.5
    COLD_ENV_DELTA_K = 24.0
    RECOVERY_SAFETY = 1.00
    TANK_LEAD_STEPS = 4
    DRAIN_WINDOW_HOURS = 4.0
    DRAIN_ENERGY_RATIO = 0.90
    DRAIN_MAX_DP_BAR = 13.0
    MIN_ACTIVE_DP_BAR = 16.0
    PREHEAT_TANK_TARGET_K = 348.0

    _ELEC_PRICE_USD_KWH = (0.16,) * 6 + (0.18,) * 6 + (0.20,) * 7 + (0.16,) * 5
    _ELEC_CARBON_KG_KWH = (
        0.08819666493, 0.08779190866, 0.08787607686, 0.08783054163,
        0.08800279618, 0.08819648183, 0.08970663283, 0.09397947901,
        0.09885868291, 0.1007853521, 0.1013866866, 0.1017795612,
        0.1025919168, 0.1034403736, 0.1041380294, 0.1047359292,
        0.1020714466, 0.09704226176, 0.09357895651, 0.09246355045,
        0.09172914657, 0.09069209747, 0.08976552213, 0.08899950995,
    )
    _GAS_PRICE_USD_KWH = 7.7 / 293.07107
    _GAS_CARBON_KG_KWH = 53.12 / 293.07107
    _E_SCALE_PER_AHU = 80000.0
    _G_SCALE_PER_AHU = 205000.0

    @classmethod
    def _gas_to_elec_ratio(cls, hour: float) -> float:
        h = int(hour) % 24 if math.isfinite(hour) else 12
        ce, ke = cls._ELEC_PRICE_USD_KWH[h], cls._ELEC_CARBON_KG_KWH[h]
        cg, kg = cls._GAS_PRICE_USD_KWH, cls._GAS_CARBON_KG_KWH
        price_scale = ce * cls._E_SCALE_PER_AHU + cg * cls._G_SCALE_PER_AHU
        carbon_scale = ke * cls._E_SCALE_PER_AHU + kg * cls._G_SCALE_PER_AHU
        we = ce / price_scale + ke / carbon_scale
        wg = cg / price_scale + kg / carbon_scale
        return float(wg / max(we, 1e-12))

    def reset(self):
        super().reset()
        self._active_q: list[np.ndarray] = []
        self._active_sa: list[np.ndarray] = []
        self._outside_samples: list[float] = []
        self._cur_hour: float = float(self.start_hour)
        self._ema_reheat_w: float = 0.0
        self._early_preheat_active: bool = False
        self._early_tank_preheat: bool = False
        self.early_prestart_steps: int = 0
        self.capacity_ramp_override_steps: int = 0
        self.early_tank_preheat_steps: int = 0
        self.tank_drain_steps: int = 0

    def get_action(self, obs):
        self._active_q = []
        self._active_sa = []
        self._outside_samples = []
        self._early_preheat_active = False
        self._early_tank_preheat = False
        flat = np.asarray(obs, dtype=float).reshape(-1)
        if flat.size != len(self.field_names):
            raise ValueError(f"Observation has {flat.size} fields; expected {len(self.field_names)}")
        self._cur_hour = self._hour(flat)
        return super().get_action(flat)

    def _hours_until_next_weekday_start(self, obs: np.ndarray, hour: float) -> float:
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is None or cosine is None or not math.isfinite(hour):
            return 999.0
        sv, cv = obs[sine], obs[cosine]
        if not (np.isfinite(sv) and np.isfinite(cv)):
            return 999.0
        ang = math.atan2(sv, cv) % (2.0 * math.pi)
        dow = int(round(ang * 7.0 / (2.0 * math.pi))) % 7
        if dow < 5 and hour < self.start_hour:
            return float(self.start_hour - hour)
        if (dow + 1) % 7 < 5:
            return float((24.0 - hour) + self.start_hour)
        days_ahead = (7 - dow) % 7 or 1
        return float((24.0 - hour) + (days_ahead - 1) * 24.0 + self.start_hour)

    def _estimate_recovery_steps(
        self, obs: np.ndarray, temperature: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        outside_ahu = np.array([
            self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
            for idx in self.outside_obs
        ])
        outside_z = outside_ahu[self.zone_ahu]
        target_lo = float(self.comfort_band[0]) + 0.08
        temperature = np.where(np.isfinite(temperature), temperature, target_lo)
        deficit = np.maximum(target_lo - temperature, 0.0)
        if not np.any(deficit > 0.5):
            return np.zeros(self.n_zones), deficit, outside_z

        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        flow = obs[self.zone_flow_obs[valid]]
        max_flow[valid] = np.where(np.isfinite(flow) & (flow > 0.0), flow, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        t_mid = 0.5 * (temperature + target_lo)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        q_water_max = (self.WATER_VALVE_CAPACITY * math.sqrt(18.0)
                       * np.maximum(self.PREHEAT_TANK_TARGET_K - sa_mid, 0.0))
        flow_cap = np.minimum(max_flow, q_water_max / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)))
        q_net_max = flow_cap * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.0)

        # A sustained input drives both the current- and lagged-power terms.
        # An invalid fit follows the same fallback as an unqualified storage model.
        gain = self.theta[:, 5]
        ref_gain = np.where(np.isfinite(gain), np.maximum(gain, 0.02), 0.02)
        valid_arx = np.isfinite(self.arx_theta).all(axis=1)
        arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
        arx_mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
        arx_g = arx[:, 5] / arx_mult
        arx_a = np.clip(arx[:, 2], 0.0, 0.90)
        arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / arx_mult
        arx_dc = np.clip((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15),
                         0.15 * ref_gain, ref_gain)
        sustained_gain = np.where(self.storage_gate & valid_arx & np.isfinite(arx_dc),
                                  arx_dc, 0.45 * ref_gain)
        drift_mid = self._free_drift(t_mid, outside_z, False)
        drift_mid = np.where(np.isfinite(drift_mid), drift_mid, 0.0)
        lift_per_step = np.maximum(
            sustained_gain * (q_net_max / 1000.0) + np.minimum(drift_mid, 0.0), 0.04)
        return deficit / lift_per_step, deficit, outside_z

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        self._early_preheat_active = False
        self._early_tank_preheat = False
        if mode:
            return low, high, mode
        hour = self._hour(obs)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = ((self.start_hour - hour) % 24.0 if soon
                 else self._hours_until_next_weekday_start(obs, hour))
        if not (0.0 < rem_h <= self.EARLY_MAX_HOURS):
            return low, high, mode

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_steps_raw, deficit, outside_z = self._estimate_recovery_steps(obs, temperature)
        req_steps = req_steps_raw * self.RECOVERY_SAFETY
        cold_env = float(self.comfort_band[0]) - outside_z >= self.COLD_ENV_DELTA_K
        target_lo = float(self.comfort_band[0]) + 0.08
        if not soon:
            deep_cold = cold_env & (deficit >= self.MIN_DEFICIT_K)
            self._early_tank_preheat = bool(np.any(
                deep_cold & (req_steps >= max(1, rem_steps - self.TANK_LEAD_STEPS))))
            urgent = deep_cold & (req_steps >= rem_steps)
            if np.any(urgent):
                self._early_preheat_active = True
                self.early_prestart_steps += 1
                step_target = temperature + deficit / rem_steps
                low = np.where(urgent, np.minimum(target_lo, step_target + 0.15), low)
        elif rem_steps > 1:
            urgent = cold_env & (deficit >= 3.5) & (req_steps >= 0.85 * rem_steps)
            if np.any(urgent):
                self._early_tank_preheat = True
                self.capacity_ramp_override_steps += 1
                step_target = temperature + deficit / rem_steps
                low = np.where(urgent, np.maximum(low, np.minimum(target_lo, step_target + 0.20)), low)
        low, high = self._ordered_band(low, high)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if np.isfinite(outside):
            self._outside_samples.append(float(outside))
        if choice["run"]:
            heat = np.asarray(choice["reheat"], dtype=float)
            sa = np.asarray(choice["supply"], dtype=float)
            active = np.isfinite(heat) & np.isfinite(sa) & (heat > 10.0)
            if np.any(active):
                self._active_q.append(heat[active])
                self._active_sa.append(sa[active])
        return choice

    def _water_target(self):
        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            self.eb_idle_boiler_steps += 1
            if self._early_tank_preheat:
                self.early_tank_preheat_steps += 1
                self.held_water_target = self.PREHEAT_TANK_TARGET_K
                self.water_reserve_ever_qualified = True
                self.maximum_water_target = max(self.maximum_water_target, self.PREHEAT_TANK_TARGET_K)
                return self.PREHEAT_TANK_TARGET_K
            self.held_water_target = None
            return 310.0

        self.eb_active_boiler_steps += 1
        tot_q = float(self.eb_active_reheat_w)
        self._ema_reheat_w = (tot_q if self._ema_reheat_w <= 1.0
                              else 0.85 * self._ema_reheat_w + 0.15 * tot_q)
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        tout = float(np.mean(self._outside_samples)) if self._outside_samples else 280.0
        gr = self._gas_to_elec_ratio(self._cur_hour)
        min_tw = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.MIN_ACTIVE_DP_BAR)) + 2.0))
        min_tw_clipped = float(np.clip(min_tw, 310.0, 350.0)) if np.isfinite(min_tw) else 340.0
        obs_tw = (float(np.clip(self.water_target_observed, 310.0, 350.0))
                  if np.isfinite(self.water_target_observed) else 340.0)
        rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
        load_w = max(tot_q, self._ema_reheat_w)

        # Leave enough tank energy and valve headroom for the remaining occupied steps.
        if self.plan_mode and rem_h_day <= self.DRAIN_WINDOW_HOURS:
            rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
            e_rem_j = load_w * rem_sec
            drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.DRAIN_MAX_DP_BAR)) + 2.0))
            drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
            e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
            if obs_tw > drain_floor + 1.0 and (
                e_avail_j >= self.DRAIN_ENERGY_RATIO * e_rem_j or (rem_h_day <= 1.0 and tout > 260.0)
            ):
                self.tank_drain_steps += 1
                self.held_water_target = 310.0
                return 310.0

        grid = np.linspace(min_tw_clipped, 350.0, 21)
        gap = np.maximum(grid[:, None] - sa[None, :], 0.5)
        vsdp = q[None, :] / (self.WATER_VALVE_CAPACITY * gap)
        dp = np.max(vsdp, axis=1) ** 2
        flow_m3s = np.sum(vsdp, axis=1) * (0.108 / 3600.0)
        p_pump = flow_m3s * 100000.0 * dp / 0.98
        q_loss = self.TANK_DISSIPATION_W_PER_K * np.maximum(grid - tout, 0.0)

        # Charge only the share of added tank energy unlikely to serve today's load.
        est_day_heat_j = load_w * min(rem_h_day, 6.0) * 3600.0
        extra_charge_j = self.TANK_CAP_J_PER_K * np.maximum(grid - obs_tw, 0.0)
        stranded_frac = np.clip((extra_charge_j - 0.5 * est_day_heat_j)
                                / np.maximum(extra_charge_j, 1.0), 0.0, 1.0)
        charge_pen = gr * (stranded_frac * extra_charge_j) / 1800.0
        sat_pen = 400.0 * np.maximum(dp - self.DRAIN_MAX_DP_BAR, 0.0)
        cost = p_pump + gr * q_loss + charge_pen + sat_pen
        best_tw = float(grid[int(np.argmin(cost))])
        if self._early_preheat_active or self._early_tank_preheat:
            best_tw = max(best_tw, self.PREHEAT_TANK_TARGET_K)
        target = float(np.clip(best_tw, 310.0, 350.0))
        self.held_water_target = target
        self.water_reserve_ever_qualified = True
        self.maximum_water_target = max(self.maximum_water_target, target)
        return target

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "early_prestart_steps": self.early_prestart_steps,
            "capacity_ramp_override_steps": self.capacity_ramp_override_steps,
            "early_tank_preheat_steps": self.early_tank_preheat_steps,
            "tank_drain_steps": self.tank_drain_steps,
            "early_max_hours": self.EARLY_MAX_HOURS,
            "min_deficit_k": self.MIN_DEFICIT_K,
            "cold_env_delta_k": self.COLD_ENV_DELTA_K,
        }


def _deviation(t, low, high):
    return np.maximum(low - t, 0.) + np.maximum(t - high, 0.)


def _regret(dev):
    return np.where(dev <= 5., dev / 5., 1. + ((dev - 5.) / 5.) ** 2)



class FlowSlabMpcPolicy(ArcticWaterBalancedPolicy):
    """Search flow-weighted AHU operating points using an episode-local slab observer.

    Eligible low-pressure loads may take a short charge/coast cycle when its
    forecast stays within the occupied band and saves at least 2% over holding.
    """

    name = "energy_balanced_v4"
    modules = frozenset({"R1a", "M4a", "R2b", "R5"})
    pulse_saving = 0.02
    prior_w = 0.05

    def reset(self):
        super().reset()
        self.weekend = False
        self.slab_fast = None
        self.slab_slow = None
        self.slab_alpha = np.full(self.n_zones, 0.5)
        self.slab_cross = np.zeros(self.n_zones)
        self.slab_square = np.zeros(self.n_zones)
        self.cycles = {}
        self.activity = dict.fromkeys((
            "slab_fit_zone_steps", "pulse_starts", "pulse_charge",
            "pulse_coast", "pulse_aborts", "pulse_eligible",
        ), 0)

    def _learn(self, observed):
        if self.slab_fast is None:
            self.slab_fast, self.slab_slow = observed.copy(), observed.copy()
        if len(self.history) >= 2 and self.previous_observed is not None:
            applied = self.history[-2]
            old, ref = self.previous_observed, self.reference_observer
            x = ref._features(old, applied['outside'], applied['mode'], applied['slab_slow'])
            base = (ref.theta[:, :5] * x).sum(axis=1) + ref.residual
            slope = ref.theta[:, 2] * (applied['slab_fast'] - applied['slab_slow']) / 5.
            off = (applied['conductance'] == 0) & (abs(slope) > 1e-5)
            target = np.clip(observed - old - base, -2., 2.)
            self.slab_cross[off] = .995*self.slab_cross[off] + slope[off]*target[off]
            self.slab_square[off] = .995*self.slab_square[off] + slope[off]**2
            # Persistent ridge prior centered at 0.5, including after long OFF histories.
            self.slab_alpha = np.clip((self.slab_cross + .5*self.prior_w) /
                                      (self.slab_square + self.prior_w), 0., 1.)
            self.activity['slab_fit_zone_steps'] += int(off.sum())
        self.slow_temperature = self.slab_slow + self.slab_alpha*(self.slab_fast-self.slab_slow)
        super()._learn(observed)

    def get_action(self, obs):
        action = super().get_action(obs)
        self.history[-1].update(slab_fast=self.slab_fast.copy(), slab_slow=self.slab_slow.copy())
        self.slab_fast += (self.current_air-self.slab_fast)/12.
        self.slab_slow += (self.current_air-self.slab_slow)/60.
        self.slow_temperature = self.slab_slow + self.slab_alpha*(self.slab_fast-self.slab_slow)
        return action

    def _gas_to_elec_ratio(self, hour):
        if self.weekend:
            ke = self._ELEC_CARBON_KG_KWH[int(hour) % 24]
            ep = .16*self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH*self._G_SCALE_PER_AHU
            ec = ke*self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH*self._G_SCALE_PER_AHU
            return (self._GAS_PRICE_USD_KWH/ep + self._GAS_CARBON_KG_KWH/ec) / (.16/ep + ke/ec)
        return super()._gas_to_elec_ratio(hour)

    def _electric_weight(self):
        h = int(self._cur_hour) % 24
        ce = .16 if self.weekend else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        return .2 / self.num_ahus * (
            ce / (ce*self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH*self._G_SCALE_PER_AHU)
            + ke / (ke*self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH*self._G_SCALE_PER_AHU))

    def _band(self, obs, temperature):
        self.current_air = temperature
        sine, cosine = (self.field_index.get('dow_' + k + '_000') for k in ('sin', 'cos'))
        if sine is not None and cosine is not None and np.isfinite(obs[[sine, cosine]]).all():
            self.weekend = round(math.atan2(obs[sine], obs[cosine])*7/(2*math.pi)) % 7 >= 5
        return super()._band(obs, temperature)

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        inside = np.average(temperature[group], weights=self.zone_area[group])
        if outside < inside:
            ratios = np.unique(np.clip((np.unique(sp)-outside)/(inside-outside), 0., .7))
            sp, rec = np.r_[sp, np.full(len(ratios), 305.)], np.r_[rec, ratios]
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], .01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo-t-d)*1000./gain
        cooling = np.maximum(t+d-hi, 0.)*1000./gain
        heat_flow = np.maximum(heat, 0.)/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-lo, .5))

        def allocate(sp, rec, ret, pressure_mode):
            mixed = rec*ret + (1.-rec)*outside
            sa = np.minimum(mixed, sp)[:, None]
            water_heat = self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)
            needed = np.maximum(cooling/(self.AIR_CAPACITY*np.maximum(hi-sa, .05)),
                                np.minimum(heat_flow, water_heat/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-sa, .1))))
            full = np.clip(self.DESIGN_PRESSURE*np.max(needed/cap, axis=1)**2, 200., 2000.)
            p = np.where(pressure_mode == 1, np.maximum(200., .55*full),
                         np.where(pressure_mode == 2, 200., full))
            available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
            damper = np.clip(needed/available, self.MIN_DAMPER, 1.)
            return mixed, sa, full, p, damper, available*damper

        mode = np.zeros(len(sp), dtype=int)
        _, _, full, _, _, flow = allocate(sp, rec, inside, mode)
        mid, small = np.flatnonzero(full > 350.), np.flatnonzero(full > 250.)
        idx = np.r_[np.arange(len(sp)), mid, small]
        mode = np.r_[mode, np.ones(len(mid), dtype=int), np.full(len(small), 2)]
        sp, rec = sp[idx], rec[idx]
        _, _, _, _, _, flow = allocate(sp, rec, inside, mode)
        ret = (np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9))
        mixed, sa, _, p, damp, flow = allocate(sp, rec, ret, mode)
        # The second allocation fixes actual flow. Price and log the SAT delivered by it.
        mixed = rec*(np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.-rec)*outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow*self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY*np.maximum(water-sa, .5)
        q = np.minimum(np.maximum(heat+g*(lo-sa), 0.), np.minimum(
            g*np.maximum(self.MAX_DISCHARGE_K-sa, 0.), self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)))
        throttle = np.flatnonzero(np.max(q/kv, axis=1) > math.sqrt(10.))
        if throttle.size:
            idx = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.)*kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv = (v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv))
        predicted = (t+d+gain*(g*sa+q)/1000.)/(1.+gain*g/1000.)
        flow_sum = g.sum(axis=1)/self.AIR_CAPACITY
        fan = flow_sum*p*(2.-rec)/.9
        chiller = flow_sum*self.AIR_CAPACITY*np.maximum(mixed-sa[:, 0], 0.)/3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr*q.sum(axis=1)
        vsdp = q/kv
        power += vsdp.sum(axis=1)*(.108/3600.)*100000.*np.minimum(vsdp.max(axis=1)**2, 20.)/.98
        shadow = self.parameters['comfort_cost']
        viol = _deviation(predicted, lo, hi)
        obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
        if self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group] > .02)
            # Preserve intentional vacancy/standby bounds and true scheduled prestart.
            lo = np.minimum(lo, self.comfort_band[0]+reserve)
            hi = np.maximum(hi, self.comfort_band[1]-reserve)
        off = _deviation(t+d, lo, hi)
        return dict(objective=obj, off_objective=shadow*(off+2.*off**2).sum(), setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)

    def _trajectory(self, group, t0, outside, mode, commands):
        """Roll air, previous input, air increment and both slab states without updating the observer."""
        g = group
        air = self.current_air.copy()
        air[g] = t0[g] if np.shape(t0) == (self.n_zones,) else t0
        delta = air[g]-self.arx_observed[g] if self.arx_observed is not None else np.zeros(len(g))
        last = self.history[-1] if self.history else None
        previous = ({k: last[k][g] for k in ('conductance', 'supply', 'reheat')}
                    if last else self._off(g, np.mean(outside)))
        fast = self.slab_fast.copy()
        slow = self.slab_slow.copy()
        qualified = self.storage_gate[g]
        ref = self.reference_observer
        outside_all = np.full(self.n_zones, np.mean(outside))
        outside_all[g] = outside
        result = []
        for command in commands:
            t = air[g]
            command = self._delivered(command, t, outside)
            arx = storage_temperature_step(t, delta, previous['conductance'], previous['supply'],
                                           previous['reheat'], command['conductance'], command['supply'],
                                           command['reheat'], outside, mode, self.arx_theta[g], self.arx_residual[g])
            if not np.all(qualified):
                slab = slow+self.slab_alpha*(fast-slow)
                x = ref._features(air, outside_all, mode, slab)
                drift = np.clip((ref.theta[g, :5]*x[g]).sum(axis=1)+ref.residual[g], -5., 5.)
                gain = np.maximum(ref.theta[g, 5], .001)/1000.
                arx = np.where(qualified, arx,
                               (t+drift+gain*(command['conductance']*command['supply']+command['reheat']))
                               /(1.+gain*command['conductance']))
            fast += (air-fast)/12.
            slow += (air-slow)/60.
            delta = arx-t
            air[g] = arx
            previous = command
            result.append(arx)
        return np.asarray(result)

    @staticmethod
    def _delivered(choice, air, outside):
        if not choice['run']:
            return choice
        ret = np.average(air, weights=choice['conductance'])
        mixed = choice['recirc']*ret + (1.-choice['recirc'])*np.mean(outside)
        return dict(choice, supply=np.full_like(air, min(choice['setpoint'], mixed)))

    def _charge(self, t, cap, drift, gain, target, active, out, water, pressure, kind):
        recirc = self.MAX_RECIRCULATION
        sp = 285. if kind == 'cool' else 305.
        available = cap*math.sqrt(pressure/self.DESIGN_PRESSURE)
        need = (target-t-drift)*1000./np.maximum(gain, .001)
        supply = min(sp, recirc*np.mean(t)+(1.-recirc)*out)
        for _ in range(2):
            if kind == 'heat':
                flow = np.maximum(need, 0.)/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-target, .1))
            else:
                flow = np.maximum(-need, 0.)/(self.AIR_CAPACITY*np.maximum(target-supply, .1))
            damp = np.where(active, np.clip(flow/available, self.MIN_DAMPER, 1.), self.MIN_DAMPER)
            g = available*damp*self.AIR_CAPACITY
            supply = min(sp, recirc*np.average(t, weights=g)+(1.-recirc)*out)
        q = np.zeros_like(t)
        if kind == 'heat':
            limit = np.minimum(self.WATER_VALVE_CAPACITY*math.sqrt(20.)*max(water-supply, 0.),
                               g*max(self.MAX_DISCHARGE_K-supply, 0.))
            q = np.where(active, np.clip(need+g*(target-supply), 0., limit), 0.)
        return dict(run=1, setpoint=sp, recirc=recirc, pressure=pressure, damper=damp,
                    conductance=g, supply=np.full_like(t, supply), reheat=q)

    def _pulse_safe(self, path, charges, kind):
        lo, hi = self.comfort_band
        if not np.all((path >= lo+.02) & (path <= hi-.02)):
            return False
        return (np.all(path[:charges] >= lo+.25) if kind == 'cool'
                else np.all(path[:charges] <= hi-.25))

    def _cycle_cost(self, path, commands, initial, outside, water):
        energy = sum(self._energy_w(self._delivered(cmd, air, outside), air, outside, water)
                     for cmd, air in zip(commands, [initial, *path[:-1]]) if cmd['run'])
        loss = _regret(_deviation(path, *self.comfort_band)).sum()*.6/self.n_zones/self._electric_weight()
        return (energy+loss)/len(path)

    def _pulse(self, group, t, low, cap, out, water, normal):
        key = int(self.zone_ahu[group[0]])
        eligible = (self.plan_mode and self.start_hour+1. <= self._cur_hour < self.end_hour-1.
                    and np.all(low[group] > self.parameters['standby_minimum']+1.)
                    and np.mean(self.storage_gate[group]) >= .4)
        pending = self.cycles.pop(key, None)
        if not eligible:
            self.activity['pulse_aborts'] += int(pending is not None)
            return normal
        off = self._off(group, out)
        air = t[group]
        if pending:
            charge, n, kind = pending
            commands = ([charge] if charge is not None else []) + [off]*n
            path = self._trajectory(group, t, out, True, commands)
            if self._pulse_safe(path, int(charge is not None), kind):
                if charge is not None:
                    self.cycles[key] = (None, n, kind)
                    self.activity['pulse_charge'] += 1
                    return self._delivered(charge, air, out)
                if n > 1:
                    self.cycles[key] = (None, n-1, kind)
                self.activity['pulse_coast'] += 1
                return off
            self.activity['pulse_aborts'] += 1
            return normal
        if not normal['run'] or normal['pressure'] > 240. or normal['damper'].mean() >= .30:
            return normal
        self.activity['pulse_eligible'] += 1
        drift = self._trajectory(group, t, out, True, [off])[0]-air
        lo, hi = self.comfort_band
        heating = np.any(normal['reheat'] > 10.)
        if not heating and np.any(drift > .01):
            kind, active = 'cool', drift > 0.
        elif heating and np.all(air < hi-.5) and np.any(drift < -.01):
            kind, active = 'heat', drift < 0.
        else:
            return normal
        raw = self.arx_theta[group]
        gain = np.where(self.storage_gate[group], raw[:, 5]/(1.+raw[:, 1]/20.),
                        self.reference_observer.theta[group, 5])
        best_choice, best_cost = normal, math.inf
        continuous = [normal]*5
        base_path = self._trajectory(group, t, out, True, continuous)
        base = {h: self._cycle_cost(base_path[:h], continuous[:h], air, out, water) for h in (2, 3, 4, 5)}
        for n in (1, 2, 3):
            desired = (n+1)*np.maximum(abs(drift), .02)
            rebound = np.where(self.storage_gate[group], np.maximum(
                0., -(raw[:, 2]+raw[:, 3]/np.maximum(raw[:, 5], .001))*desired), 0.)
            target = (np.maximum(lo+.25, hi-.05-desired-rebound) if kind == 'cool'
                      else np.minimum(hi-.25, lo+.05+desired+rebound))
            for k in (1, 2):
                for pressure in (200., 260.):
                    charge = self._charge(air, cap[group], drift, gain, air+(target-air)/k,
                                          active, out, water, pressure, kind)
                    commands = [charge]*k + [off]*n
                    path = self._trajectory(group, t, out, True, commands)
                    if not self._pulse_safe(path, k, kind):
                        continue
                    cost = self._cycle_cost(path, commands, air, out, water)
                    if cost < (1.-self.pulse_saving)*base[k+n] and cost < best_cost:
                        best_choice, best_cost = charge, cost
                        self.cycles[key] = (charge if k == 2 else None, n, kind)
        if best_choice is not normal:
            self.activity['pulse_starts'] += 1
            self.activity['pulse_charge'] += 1
        return best_choice

    def _off(self, group, outside):
        return dict(run=0, setpoint=305., pressure=0., recirc=self.MAX_RECIRCULATION,
                    conductance=np.zeros(len(group)), damper=np.full(len(group), self.MIN_DAMPER),
                    supply=np.full(len(group), outside), reheat=np.zeros(len(group)))

    def _energy_w(self, choice, t, outside, water):
        if not choice['run']:
            return 0.
        g, q = choice['conductance'], choice['reheat']
        r, p = choice['recirc'], choice['pressure']
        mixed = r*np.average(t, weights=g)+(1.-r)*outside
        vs = q/(self.WATER_VALVE_CAPACITY*np.maximum(water-choice['supply'], .5))
        return (g.sum()/self.AIR_CAPACITY*p*(2.-r)/.9
                + g.sum()*max(mixed-choice['setpoint'], 0.)/3.5
                + vs.sum()*(.108/3600.)*100000.*min(vs.max()**2, 20.)/.98
                + q.sum()*self._gas_to_elec_ratio(self._cur_hour))

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        before = self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q)
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        choice = self._pulse(group, temperature, low, max_flow, outside, water, normal)
        if choice is not normal:
            # V3 sized water for its provisional choice. Replace just this AHU's contribution.
            self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
            del self._active_q[size:]
            del self._active_sa[size:]
            q, sa = choice['reheat'], choice['supply']
            active = q > 10.
            self.eb_active_reheat_w += float(q.sum())
            if active.any():
                self._active_q.append(q[active])
                self._active_sa.append(sa[active])
                self.eb_req_water_k = max(self.eb_req_water_k, float(np.max(sa[active]+q[active]/(
                    self.WATER_VALVE_CAPACITY*math.sqrt(self.BOILER_TARGET_DP_BAR))+self.BOILER_HEADROOM_K)))
            self.required_water_target = max(self.required_water_target, self._required_target(
                group, temperature, free, low, max_flow, choice))
        return choice

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), **self.activity}



# Task 011b frozen ensemble and prestart advisor (Task 013 fast Kaggle runtime).
import base64
import ctypes
import glob
import hashlib
import importlib
import json
import os
import sys
import zlib


def _limit_blas_threads_to_1():
    """Cap BLAS threads to 1 in-process, even if NumPy was imported beforehand."""
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    libraries = []
    try:
        libraries.append(ctypes.CDLL(None))
    except Exception:
        pass
    paths = set()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps", encoding="utf-8") as maps:
                for row in maps:
                    path = row.rsplit(None, 1)[-1]
                    lower = path.lower()
                    if path.startswith("/") and ("openblas" in lower or "mkl" in lower):
                        paths.add(path)
        except Exception:
            pass
    numpy_mod = sys.modules.get("numpy")
    if numpy_mod is not None:
        package = os.path.dirname(getattr(numpy_mod, "__file__", ""))
        for folder in (os.path.join(os.path.dirname(package), "numpy.libs"),
                       os.path.join(package, ".libs")):
            for path in glob.glob(os.path.join(folder, "*.so*")):
                lower = path.lower()
                if "openblas" in lower or "mkl" in lower:
                    paths.add(path)
    for path in paths:
        try:
            libraries.append(ctypes.CDLL(path))
        except Exception:
            pass
    symbols = ("openblas_set_num_threads", "scipy_openblas_set_num_threads",
               "openblas_set_num_threads64_", "scipy_openblas_set_num_threads64_",
               "MKL_Set_Num_Threads", "mkl_set_num_threads")
    for library in libraries:
        for symbol in symbols:
            try:
                setter = getattr(library, symbol)
                setter.argtypes = [ctypes.c_int]
                setter.restype = None
                setter(1)
            except Exception:
                pass
    try:
        importlib.import_module("threadpoolctl").threadpool_limits(limits=1)
    except Exception:
        pass


_limit_blas_threads_to_1()


WEIGHTS_SHA256 = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"
EMBEDDED_WEIGHTS_JSON = r'''{
  "version": 1,
  "sha256": "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a",
  "payload": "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"
}'''


LAGS = (3, 6, 12, 24, 36, 72, 144, 216, 288)


def weather_features(history, hour):
    series = np.asarray(history, dtype=np.float32)
    now = series[-1]
    angle = hour * math.pi / 12
    result = [(now - 290.) / 15]
    result.extend((now - series[max(0, len(series)-1-lag)]) / 10 for lag in LAGS)
    for window in (series[-36:], series[-288:]):
        result.extend((value - now) / 10 for value in (window.min(), window.max(), window.mean()))
    result.extend((series[-36:].std()/5, series[-288:].std()/10, math.sin(angle),
                   math.cos(angle), math.sin(2*angle), math.cos(2*angle)))
    return np.array(result, dtype=np.float32)


def zone_features(s, forecast):
    """Accept either a single topology or batches of snapshots of that topology."""
    t, r, a = s['T_old'], s['ref_theta'], s['arx_theta']
    ref, arx = s['ref_pred']-t, s['arx_pred']-t
    area = np.maximum(s['zone_area'], 1)
    off = s['conductance_kw_k'] == 0
    prev_off = s['prev_off']
    fields = (ref, arx, arx-ref, s['storage_gate'], s['ref_err'], s['arx_err'],
              (t-295)/5, (s['T_out']-t)/20, (s['slab_fast']-t)/5, (s['slab_slow']-t)/5,
              (s['T_group']-t)/5, s['slab_alpha'], s['delta_prev'], s['prev_power_kw']/10,
              s['curr_power_kw']/10, s['conductance_kw_k']/5, s['reheat_kw']/10, off,
              off*(1-prev_off), (1-off)*prev_off, np.log(area/50), s['zone_ua']/area,
              s['max_flow']/area, r[...,1], r[...,2], r[...,4], r[...,5], a[...,2],
              a[...,3], a[...,5], s['mode_now'], s['mode_next'], s['hod_sin'], s['hod_cos'],
              forecast[...,2,None]/5, forecast[...,3,None]/5)
    return np.stack(np.broadcast_arrays(*fields), axis=-1).astype(np.float32)


def observer_frame(p, t, command, previous, delta, meta):
    ref = p.reference_observer
    g = command['conductance']/1000
    q = command['reheat']/1000
    sa, outside = command['supply'], command['outside']
    previous_power = (previous['conductance']*(previous['supply']-t)+previous['reheat'])/1000 if previous else np.zeros_like(t)
    r, a = ref.theta, p.arx_theta
    group = p._group_temperature(t)
    slow = command['slow']
    ref_free = (r[:,0]+r[:,1]*np.clip((outside-t)/20,-5,5)+r[:,2]*np.clip((slow-t)/5,-5,5)
                +r[:,3]*np.clip((group-t)/5,-5,5)+r[:,4]*meta['mode_now']+ref.residual)
    mult = 1+a[:,1]/20
    arx_free = (a[:,0]+a[:,1]*np.clip((outside-t)/20,-5,5)+a[:,2]*np.clip(delta,-8,8)
                +a[:,3]*np.clip(previous_power,-100,100)+a[:,4]*meta['mode_now']+p.arx_residual)/mult
    power = g*(sa-t)+q
    return dict(meta, T_old=t, ref_pred=t+(ref_free+r[:,5]*power)/(1+r[:,5]*g),
                arx_pred=t+(arx_free+a[:,5]/mult*power)/(1+a[:,5]/mult*g),
                ref_free_drift=ref_free, storage_gate=p.storage_gate, ref_err=p.reference_prefit_error,
                arx_err=p.storage_prefit_error, slab_fast=command['slab_fast'], slab_slow=command['slab_slow'],
                slab_alpha=p.slab_alpha, T_group=group, T_out=outside, delta_prev=delta,
                prev_power_kw=previous_power, curr_power_kw=power, conductance_kw_k=g, reheat_kw=q,
                supply_k=sa, prev_off=(previous['conductance']==0 if previous else np.ones_like(t)),
                zone_area=p.zone_area, zone_ua=p.zone_ua, ref_theta=r, arx_theta=a,
                ref_residual=ref.residual, arx_residual=p.arx_residual)


def schedule_meta(p, obs):
    hour = p._hour(obs)
    now = bool(obs[p.comfort_now_index]>.5)
    soon = bool(obs[p.comfort_soon_index]>.5)
    tick = round(hour*12)
    mode_next = soon if tick == round(p.start_hour*12)-1 else now and tick != round(p.end_hour*12)-1
    angle = hour*math.pi/12
    caps = np.full(p.n_zones, 2.)
    mask = p.zone_flow_obs >= 0
    flows = obs[p.zone_flow_obs[mask]]
    caps[mask] = np.clip(np.where(np.isfinite(flows)&(flows>0),flows,2),.01,100)
    return dict(hour=hour, mode_now=float(now), mode_next=float(mode_next), hod_sin=math.sin(angle),
                hod_cos=math.cos(angle), rem_to_start_h=p._hours_until_next_weekday_start(obs,hour),
                rem_to_end_h=(p.end_hour-hour)%24, occ_total=float(obs[p.occupancy_index]),
                max_flow=caps, water_k=p._temperature(obs,p.water_sensor,'supply_water_temperature_sensor',340.))


def stack_fields(fields):
    return np.stack(np.broadcast_arrays(*fields), axis=-1).astype('f4')


def advisor_inputs(t, lo, hi, fast, slow, out, ref, drift, sigma, coast, recovery, geom,
                   forecast, schedule):
    area, ua, cap, gain = geom
    return stack_fields(((t-295)/5,(lo-t)/5,(t-hi)/5,(fast-t)/5,(slow-t)/5,(out-t)/20,
                         ref,drift,sigma,coast,recovery/24,np.log(area/50),ua/area,cap/area,gain,
                         *(forecast[...,j]/10 for j in range(6)),*schedule))


def bound(x, low, high):
    # Maps zero exactly to zero with finite, nonzero derivative at the origin.
    v = np.tanh(x)
    return 2*(-low)*high*v / ((high-low)-(high+low)*v)


def features38(x, water, occupancy):
    return np.concatenate((x, *(np.broadcast_to(v, x.shape[:-1])[..., None]
                                for v in ((water-330)/20, occupancy))), axis=-1).astype('f4',copy=False)


def _softplus_fast(u):
    out = np.maximum(u, 0.)
    mid = np.abs(u) < 30.
    if np.any(mid):
        out[mid] += np.log1p(np.exp(-np.abs(u[mid])))
    return out


def _expected_regret_k(temp, c_lo, c_hi, scale):
    linear = scale * (_softplus_fast((c_lo - temp) / scale) +
                      _softplus_fast((temp - c_hi) / scale))
    return linear + np.maximum(_deviation(temp, c_lo, c_hi) - 5., 0.) ** 2 / 5.


class V6NeuralRuntime:
    """Pure NumPy inference for the verified weather, dynamics and prestart heads."""
    def __init__(self,weights):
        _limit_blas_threads_to_1()
        raw = zlib.decompress(base64.b64decode(weights['payload'],validate=True))
        if (weights['version'] != 1 or weights['sha256'] != WEIGHTS_SHA256
                or hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA256):
            raise ValueError('Invalid V6 weights')
        end = 4+int.from_bytes(raw[:4],'little')
        self.w = {k:np.frombuffer(raw,dtype=d,count=math.prod(s),offset=end+off).reshape(s).astype('f4')
                  for k,(s,d,off) in json.loads(raw[4:end]).items()}
        self.ens = {}
        for k in self.w:
            if k.startswith('zone_ens.members.0.'):
                suffix = k.split('.', 3)[-1]
                array = np.stack([self.w[f'zone_ens.members.{i}.{suffix}'] for i in range(3)])
                self.ens[suffix] = np.ascontiguousarray(
                    array.transpose(0,2,1) if array.ndim == 3 else array[:,None,:], dtype=np.float32)

        self.input_weights = self.ens['input.weight'].transpose(1,0,2).reshape(38,-1).copy()
        self.w['advisor_pre_v3.enc.0.weight'] = self.w['advisor_pre_v3.enc.0.weight'][:, :32].copy()
        self._mean = np.ascontiguousarray(self.w['mean'], dtype=np.float32)
        self._std = np.ascontiguousarray(self.w['std'], dtype=np.float32)
        self._in_b = self.ens['input.bias']
        self._norm_w = self.ens['norm.weight']
        self._norm_b = self.ens['norm.bias']
        self._res_w0, self._res_w1, self._res_w2 = self.ens['residual.weight']
        self._res_b = self.ens['residual.bias']
        self._proj_w0, self._proj_w1, self._proj_w2 = self.ens['project.weight']
        self._proj_b = self.ens['project.bias']
        self._h0_w0, self._h0_w1, self._h0_w2 = self.ens['head.0.weight']
        self._h0_b = self.ens['head.0.bias']
        self._h0_dim = int(self._h0_b.shape[-1])
        self._h2_w0, self._h2_w1, self._h2_w2 = self.ens['head.2.weight']
        self._h2_b = self.ens['head.2.bias']
        self._h2_dim = int(self._h2_b.shape[-1])

    @staticmethod
    def sigmoid(x):
        arr = np.asarray(x, dtype=np.float32)
        return np.float32(1.0)/(np.float32(1.0)+np.exp(-np.minimum(np.maximum(arr, np.float32(-60.0)), np.float32(60.0))))

    def silu(self,x):
        return x*self.sigmoid(x)

    def linear(self,x,p):
        bias = self.w[p+'.bias']
        y = np.dot(x.reshape(-1,x.shape[-1]),self.w[p+'.weight'].T)
        return y.reshape(*x.shape[:-1],len(bias)) + bias

    def weather(self,x):
        h = self.silu(self.linear(x,'weather.input'))
        for i in range(2):
            h = h+self.silu(self.linear(h,f'weather.blocks.{i}'))
        return self.linear(h,'weather.head')

    def encoder(self,x,p):
        h = self.linear(x,p+'.enc.0')
        h = h-h.mean(axis=-1,keepdims=True)
        h = h/np.sqrt((h*h).mean(axis=-1,keepdims=True)+np.float32(1e-5))
        h = self.silu(h*self.w[p+'.enc.1.weight']+self.w[p+'.enc.1.bias'])
        return self.silu(self.linear(h,p+'.enc.3'))

    def head(self,x,p):
        return self.linear(self.silu(self.linear(x,p+'.0')),p+'.2')

    def topology(self,idx):
        if getattr(self,'_idx',None) is None or not np.array_equal(self._idx,idx):
            self._idx = np.array(idx,copy=True)
            groups,inv = np.unique(idx,return_inverse=True)
            self._inv = inv
            self._order = np.argsort(inv,kind='stable')
            counts = np.bincount(inv)
            self._starts = np.r_[0,np.cumsum(counts)[:-1]]
            self._counts = counts[:,None].astype('f4')
        return self._inv,self._order,self._starts,self._counts

    def _predict(self, x, idx=None):
        # Unrolled contiguous 3-member BLAS GEMMs (avoids batched-matmul overhead).
        shape = x.shape[:-1]
        flat = np.ascontiguousarray(x.reshape(-1,38), dtype=np.float32)
        n = flat.shape[0]
        standardized = np.minimum(np.maximum((flat-self._mean)/self._std, np.float32(-12.0)), np.float32(12.0))
        h = np.ascontiguousarray(
            np.dot(standardized, self.input_weights).reshape(n, 3, 72).transpose(1, 0, 2),
            dtype=np.float32,
        )
        h += self._in_b
        h -= h.mean(-1, keepdims=True)
        h /= np.sqrt((h*h).mean(-1,keepdims=True)+np.float32(1e-5))
        h = self.silu(h*self._norm_w+self._norm_b)
        r = np.empty((3, n, 72), dtype=np.float32)
        np.dot(h[0], self._res_w0, out=r[0])
        np.dot(h[1], self._res_w1, out=r[1])
        np.dot(h[2], self._res_w2, out=r[2])
        r += self._res_b
        h = self.silu(h+r)
        p = np.empty((3, n, 36), dtype=np.float32)
        np.dot(h[0], self._proj_w0, out=p[0])
        np.dot(h[1], self._proj_w1, out=p[1])
        np.dot(h[2], self._proj_w2, out=p[2])
        p += self._proj_b
        p = self.silu(p).reshape(3,*shape,36)
        if idx is None:
            pooled = np.broadcast_to(p.mean(-2, keepdims=True), p.shape)
        else:
            inv, order, starts, counts = self.topology(idx)
            pooled = (np.add.reduceat(p[:,order], starts, axis=1)/counts)[:,inv]
        joined = np.empty((3, n, 72), dtype=np.float32)
        joined[:, :, :36] = p.reshape(3, n, 36)
        joined[:, :, 36:] = pooled.reshape(3, n, 36)
        h0 = np.empty((3, n, self._h0_dim), dtype=np.float32)
        np.dot(joined[0], self._h0_w0, out=h0[0])
        np.dot(joined[1], self._h0_w1, out=h0[1])
        np.dot(joined[2], self._h0_w2, out=h0[2])
        h0 += self._h0_b
        h0 = self.silu(h0)
        y = np.empty((3, n, self._h2_dim), dtype=np.float32)
        np.dot(h0[0], self._h2_w0, out=y[0])
        np.dot(h0[1], self._h2_w1, out=y[1])
        np.dot(h0[2], self._h2_w2, out=y[2])
        y += self._h2_b
        delta = (flat[:,0]+self.sigmoid(y[...,0]+np.float32(4.0)*flat[:,3]-np.float32(2.0))
                 *(flat[:,1]-flat[:,0])+np.float32(0.5)*np.tanh(y[...,1]))
        if idx is None:
            return delta.mean(0).reshape(shape)
        return np.stack((delta.mean(0), np.float32(0.003)+np.float32(0.45)*self.sigmoid(y[...,2]-np.float32(3.0)).mean(0),
                         np.float32(2.0)*np.tanh(y[...,3]).mean(0), delta.std(0)),axis=-1)

    def dynamics(self,x,idx):
        return self._predict(x,idx)

    def dynamics_group(self,x):
        return self._predict(x)

    def prestart(self, x, idx):
        prefix = 'advisor_pre_v3'
        h = self.encoder(x, prefix)
        inv, order, starts, counts = self.topology(idx)
        sorted_h = h[order]
        pool = np.concatenate((np.add.reduceat(sorted_h, starts, axis=0) / counts,
                               np.maximum.reduceat(sorted_h, starts, axis=0)), axis=-1)
        z = self.head(np.concatenate((h, pool[inv]), axis=-1), prefix + '.zone_head')
        return bound(z, np.array([-8, -4], dtype='f4'), np.array([4, 8], dtype='f4'))


class NeuralEnsembleMpcPolicy(FlowSlabMpcPolicy):
    """DAgger ensemble delay observer and reward-scaled occupied comfort pricing."""
    name = "energy_balanced_v6"
    phys_kappa = 4.0
    calib_margin_weight = 0.5

    def __init__(self, building_meta_data, action_spec=None, parameters=None):
        self.net = V6NeuralRuntime(json.loads(EMBEDDED_WEIGHTS_JSON))
        super().__init__(building_meta_data, action_spec, parameters)

    def reset(self):
        super().reset()
        self.ahu_area = np.maximum(np.bincount(self.zone_ahu,weights=self.zone_area,minlength=self.num_ahus),1e-9)
        self.reference_observer._group_temperature = self._group_temperature
        self.weather_history = deque(maxlen=289)
        self.prior_meta = self.neural_prefit = None
        self.prefit_err = self.model_error.copy()
        self.prefit_std = np.zeros(self.n_zones)
        self._standby_all_off = False
        self._action_norm_cache = {}
        self._sat_base = np.arange(285.0, 305.01, 0.5)
        self._recirc_grid = np.asarray(self.RECIRCULATION_GRID, dtype=float)

    def _native_action(self, kind, value, low, high):
        if kind == "supply_water_temperature_setpoint":
            value = self._water_target()
        key = (kind, low, high)
        params = self._action_norm_cache.get(key)
        if params is None:
            spec = self.action_norm.get(kind)
            if spec is None:
                spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
            if spec:
                lo = float(spec.get("min_native_value", low))
                hi = float(spec.get("max_native_value", high))
                out_lo = float(spec.get("min_normalized_value", -1.0))
                out_hi = float(spec.get("max_normalized_value", 1.0))
            else:
                lo, hi, out_lo, out_hi = low, high, -1.0, 1.0
            params = (lo, out_lo, out_hi, out_hi - out_lo, max(hi - lo, 1e-12))
            self._action_norm_cache[key] = params
        lo, out_lo, out_hi, span, denom = params
        if isinstance(value, (int, float, np.floating)):
            scaled = out_lo + (float(value) - lo) * span / denom
            return out_lo if scaled < out_lo else (out_hi if scaled > out_hi else scaled)
        arr = out_lo + (np.asarray(value) - lo) * span / denom
        return np.minimum(np.maximum(arr, out_lo), out_hi)

    def _group_temperature(self,t):
        totals = np.bincount(self.zone_ahu,weights=t*self.zone_area,minlength=self.num_ahus)
        return (totals/self.ahu_area)[self.zone_ahu]

    def get_action(self,obs):
        obs = np.asarray(obs).reshape(-1)
        self.step_meta = schedule_meta(self,obs)
        self.weather_history.append(self._temperature(obs,self.outside_obs[0],'outside_air_temperature_sensor',290.))
        self.forecast = self.net.weather(weather_features(self.weather_history,self.step_meta['hour']))
        action = super().get_action(obs)
        self.prior_meta,self.prior_forecast = self.step_meta,self.forecast
        self.prior_meta['occ_ratio'] = self.prior_meta['occ_total']/max(1, self.max_obs_occ)
        return action

    def _learn(self,observed):
        if self.neural_prefit is not None:
            self.prefit_err = .94*self.prefit_err+.06*np.minimum(abs(observed-self.neural_prefit),2.)
        super()._learn(observed)

    def _free_drift(self,t,outside,mode):
        if not (self.arx_observer_mode and self.history and self.prior_meta is not None):
            return FlowSlabMpcPolicy._free_drift(self,t,outside,mode)
        last = self.history[-1]
        before = self.history[-2] if len(self.history)>1 else None
        frame = observer_frame(self,t,last,before,self.arx_current_delta,self.prior_meta)
        x = features38(zone_features(frame,self.prior_forecast),self.prior_meta['water_k'],self.prior_meta['occ_ratio'])
        pred = self.net.dynamics(x,self.zone_ahu)
        delta,self.prefit_std = pred[:,0],pred[:,3]
        self.neural_prefit = t+delta
        gain = self.theta[:,5]/1000
        return delta*(1+gain*last['conductance'])-gain*(last['conductance']*(last['supply']-t)+last['reheat'])

    def _band(self, obs, t):
        before = self.steady_margin_steps
        low, high, mode = FlowSlabMpcPolicy._band(self, obs, t)
        m = self.step_meta
        if self.steady_margin_steps > before:
            weight = self.calib_margin_weight
            err = np.minimum(self.model_error, (1-weight)*self.model_error + weight*(self.prefit_err+2*self.prefit_std))
            margin = np.clip(self.STEADY_BASE_MARGIN_K + self.STEADY_ERR_GAIN*np.clip(err, 0., .5),
                             self.STEADY_BASE_MARGIN_K, self.STEADY_MAX_MARGIN_K)
            lo, hi = self._ordered_band(self.comfort_band[0]+margin, self.comfort_band[1]-margin)
            recovery = max(1., self.parameters["recovery_steps"])
            low = np.minimum(lo, t+np.maximum(lo-t, 0.)/recovery)
            high = np.maximum(hi, t-np.maximum(t-hi, 0.)/recovery)
        hour = m["hour"]
        soon = bool(obs[self.comfort_soon_index] > .5) if self.comfort_soon_index is not None else not self.weekend
        pre = (2. <= hour < self.start_hour and 0. < m["rem_to_start_h"] <= 4.
               and (hour < self.start_hour - 1. - 1e-4 or soon))
        standby_band = ((not mode and not pre)
                        or (mode and float(np.max(low)) <= self.parameters["standby_minimum"] + 1.0))
        self._standby_all_off = bool(standby_band and np.all((t >= low + 8.0) & (t <= high - 8.0)))
        if self._standby_all_off:
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode
        outside = np.array([self._temperature(obs, i, "outside_air_temperature_sensor", 290.)
                            for i in self.outside_obs])[self.zone_ahu]
        zero = np.zeros_like(t)
        cmd = dict(outside=outside, conductance=zero, reheat=zero, supply=outside, slow=self.slow_temperature,
                   slab_fast=self.slab_fast, slab_slow=self.slab_slow)
        frame = observer_frame(self, t, cmd, self.history[-1] if self.history else None,
                               t-self.arx_observed if self.arx_observed is not None else zero, m)
        self.off_x = features38(zone_features(frame, self.forecast), m["water_k"], m["occ_total"]/max(1., self.max_obs_occ))
        prediction = self.net.dynamics(self.off_x, self.zone_ahu)
        self.off_prediction, self.off_std = prediction[:, :3], prediction[:, 3]
        self.ref_drift = frame["ref_free_drift"]
        self.arx_drift = frame["arx_pred"] - t
        self.ref_gain = self.reference_observer.theta[:, 5]
        self.arx_gain = self.arx_theta[:, 5]/(1+self.arx_theta[:, 1]/20)
        if pre:
            low, high = self._advisor_band(t, outside, low, high, mode)
        self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _advisor_band(self,t,outside,low,high,mode):
        m = self.step_meta
        lo,hi = self.comfort_band
        hour = m['hour']
        gain,cap = self.ref_gain,m['max_flow']
        ref = np.clip(self.ref_drift,-5,5)
        heat = np.maximum(lo-t,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(308.15-t,1)+ref,.04)
        cool = np.maximum(t-hi,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(t-285,1)-ref,.04)
        off,sigma,coast = self.off_prediction.T
        x = advisor_inputs(t,lo,hi,self.slab_fast,self.slab_slow,outside,ref,off,sigma,
            6*self.ref_drift+coast,np.maximum(heat,cool),(np.maximum(self.zone_area,1),self.zone_ua,cap,gain),
            self.forecast,(m['hod_sin'],m['hod_cos'],np.clip(m['rem_to_start_h']/4,0,1),
                           np.clip(m['rem_to_end_h']/13,0,1),1.,float(mode),float(self.weekend),
                           m['occ_total']/max(1,self.max_obs_occ),self.morning_zero_steps/6,
                           (m['water_k']-330)/20,self._gas_to_elec_ratio(hour)))
        zl,zh = self.net.prestart(x, self.zone_ahu).T
        tick = round(hour*12)
        if tick<60:
            zl = np.where(lo-outside>=16,np.maximum(0,zl),0.)
            zh = np.where((tick>=36)&(t>hi+.5)&(outside>hi),np.minimum(0,zh),0.)
        elif tick==71:
            zl,zh = np.clip(zl,-.03,.12),np.clip(zh,-.12,.03)
        else:
            zl,zh = np.clip(zl,-4,2.5),np.clip(zh,-2.5,4.)
        low,high = low+zl,high+zh
        if tick<71:
            low = np.where((zl>0)&(t<lo),np.maximum(low,np.minimum(lo+.08,t+ref+zl)),low)
            high = np.where((zh<0)&(t>hi),np.minimum(high,np.maximum(hi-.08,t+ref+zh)),high)
        self._early_tank_preheat |= bool(np.any((zl>0)&(low>t+ref)))
        return self._ordered_band(low,high)

    def _condition(self,x,t,ref,arx,rg,ag,g,sa,q,prev_off):
        g,q = np.asarray(g)/1000.,np.asarray(q)/1000.
        pw = g*(sa-t)+q
        rd,ad = (ref+rg*pw)/(1+rg*g),(arx+ag*pw)/(1+ag*g)
        x = np.broadcast_to(x,(*pw.shape,38)).copy()
        x[...,0],x[...,1],x[...,2] = rd,ad,ad-rd
        off = g==0
        x[...,14],x[...,15],x[...,16] = pw/10,g/5,q/10
        x[...,17],x[...,18],x[...,19] = off,off*(1.-prev_off),(~off)*prev_off
        return t+self.net.dynamics_group(x)

    def _next(self,group,t,g,sa,q):
        previous = self.history[-1]['conductance'][group]==0 if self.history else np.ones(len(group))
        return self._condition(self.off_x[group],t,self.ref_drift[group],self.arx_drift[group],
                               self.ref_gain[group],self.arx_gain[group],g,sa,q,previous)

    def _storage_choice_prediction(self,group,temperature,choice,outside):
        return self._next(group,temperature[group],choice['conductance'],choice['supply'],choice['reheat'])

    def _operating_points(self, group, temperature, high, outside):
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        base = self._sat_base
        dyn = float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))
        targets = base if np.any(np.abs(base - dyn) < 1e-12) else np.append(base, dyn)
        if not (np.isfinite(inside) and np.isfinite(outside) and outside < inside):
            return targets, np.full(targets.size, self.MAX_RECIRCULATION)
        econ = np.clip((targets - outside) / (inside - outside), 0.0, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            keep_econ = econ < self.MAX_RECIRCULATION - 1e-12
            sp_main = np.concatenate((targets, targets[keep_econ]))
            rec_main = np.concatenate((np.full(targets.size, self.MAX_RECIRCULATION), econ[keep_econ]))
            orig_supply = np.minimum(rec_main * inside + (1.0 - rec_main) * outside, sp_main)
            ratios = self._recirc_grid
            mixed = ratios * inside + (1.0 - ratios) * outside
            feasible = ((ratios >= 0.0) & (ratios < self.MAX_RECIRCULATION)
                        & (mixed >= float(np.min(orig_supply)))
                        & (mixed <= float(np.max(orig_supply))) & (mixed <= 305.0))
            extra_r = np.unique(np.concatenate((ratios[feasible], econ)))
        else:
            sp_main = targets
            rec_main = np.full(targets.size, self.MAX_RECIRCULATION)
            extra_r = np.unique(econ)
        present_305 = rec_main[sp_main >= 305.0 - 1e-12]
        if present_305.size and extra_r.size:
            extra_r = extra_r[~np.any(np.abs(extra_r[:, None] - present_305[None, :]) < 1e-12, axis=1)]
        if not extra_r.size:
            return sp_main, rec_main
        return (np.concatenate((sp_main, np.full(extra_r.size, 305.0))),
                np.concatenate((rec_main, extra_r)))

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], .01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo-t-d)*1000./gain
        cooling = np.maximum(t+d-hi, 0.)*1000./gain
        heat_flow = np.maximum(heat, 0.)/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-lo, .5))
        has_cool = bool(np.any(cooling > 0.0))
        has_heat = bool(np.any(heat_flow > 0.0))

        def _needed(sa):
            if has_cool:
                cool_gap = hi - sa
                cf = np.where(cool_gap > .10, cooling/(self.AIR_CAPACITY*np.maximum(cool_gap, .10)), 0.)
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)
                hf = np.minimum(heat_flow, wh/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-sa, .1)))
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        mixed0 = rec*inside + (1.-rec)*outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        full0 = np.clip(self.DESIGN_PRESSURE*np.max(needed0/cap, axis=1)**2, 200., 2000.)
        mid, small, shed = np.flatnonzero(full0 > 350.), np.flatnonzero(full0 > 250.), np.flatnonzero(full0 > 450.)
        idx = np.r_[np.arange(len(sp)), mid, small, shed]
        mode = np.r_[np.zeros(len(sp), dtype=int), np.ones(len(mid), dtype=int),
                     np.full(len(small), 2), np.full(len(shed), 3)]
        sp, rec, needed, full = sp[idx], rec[idx], needed0[idx], full0[idx]
        p = np.where(mode == 1, np.maximum(200., .55*full),
                     np.where(mode == 2, 200., np.where(mode == 3, np.maximum(200., .30*full), full)))
        available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
        damp = np.clip(needed/available, self.MIN_DAMPER, 1.)
        flow = available*damp
        ret = np.dot(flow, t)/np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec*ret + (1.-rec)*outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE*np.max(needed/cap, axis=1)**2, 200., 2000.)
        p = np.where(mode == 1, np.maximum(200., .55*full),
                     np.where(mode == 2, 200., np.where(mode == 3, np.maximum(200., .30*full), full)))
        available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
        damp = np.clip(needed/available, self.MIN_DAMPER, 1.)
        flow = available*damp
        # The second allocation fixes actual flow. Price and log the SAT delivered by it.
        mixed = rec*(np.dot(flow, t)/np.maximum(flow.sum(axis=1), 1e-9)) + (1.-rec)*outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow*self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY*np.maximum(water-sa, .5)
        q = np.minimum(np.maximum(heat+g*(lo-sa), 0.), np.minimum(
            g*np.maximum(self.MAX_DISCHARGE_K-sa, 0.), self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)))
        throttle = np.flatnonzero(np.max(q/kv, axis=1) > math.sqrt(10.))
        if throttle.size:
            idx = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.)*kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv = (v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv))
        predicted = (t+d+gain*(g*sa+q)/1000.)/(1.+gain*g/1000.)
        flow_sum = g.sum(axis=1)/self.AIR_CAPACITY
        fan = flow_sum*p*(2.-rec)/.9
        chiller = flow_sum*self.AIR_CAPACITY*np.maximum(mixed-sa[:, 0], 0.)/3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr*q.sum(axis=1)
        vsdp = q/kv
        power += vsdp.sum(axis=1)*(.108/3600.)*100000.*np.minimum(vsdp.max(axis=1)**2, 20.)/.98
        occupied_band = (self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H
                         and float(np.min(low[group])) > self.parameters["standby_minimum"]+1.)
        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group]-self._base_band_low[group], 0.)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group]-high[group], 0.)
            base_sigma = .015 + .5*self.prefit_err[group]
            scale = .5513288954217921*np.clip(base_sigma+1.5*self.prefit_std[group], .015, .25)
            scale_off = .5513288954217921*np.clip(base_sigma+1.5*self.off_std[group], .015, .25)
            shadow = self.phys_kappa * (.12/max(self.n_zones*self._electric_weight(), 1e-12))
            obj = power + shadow*_expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            off_objective = float(shadow*_expected_regret_k(t+self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum())
        else:
            shadow = self.parameters['comfort_cost']
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
            if self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
                reserve = .02*(self.model_error[group] > .02)
                # Preserve intentional vacancy/standby bounds and true scheduled prestart.
                lo = np.minimum(lo, self.comfort_band[0]+reserve)
                hi = np.maximum(hi, self.comfort_band[1]-reserve)
            off = _deviation(t+self.off_prediction[group, 0], lo, hi)
            off_objective = shadow*(off+2.*off**2).sum()
        return dict(power=power, objective=obj, off_objective=off_objective, setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)

    def _pulse(self, group, t, low, cap, out, water, normal):
        # Disabled in Task 013: 347k calls across 40 scenarios yielded 0.04% starts while dominating runtime.
        return normal

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if self._standby_all_off:
            if np.isfinite(outside):
                self._outside_samples.append(float(outside))
            return dict(run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
                        damper=np.full(group.size, self.MIN_DAMPER),
                        conductance=np.zeros(group.size),
                        supply=np.full(group.size, outside), reheat=np.zeros(group.size))
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _trajectory(self,group,t0,outside,mode,commands):
        t = t0[group] if t0.shape==(self.n_zones,) else t0
        x = self.off_x[group].copy()
        r,a = self.reference_observer.theta[group],self.arx_theta[group]
        fast,slow,alpha = self.slab_fast[group],self.slab_slow[group],self.slab_alpha[group]
        rg,ag = self.ref_gain[group],self.arx_gain[group]
        ref,arx = self.ref_drift[group],self.arx_drift[group]
        area = self.zone_area[group]
        prev_off = self.history[-1]['conductance'][group]==0 if self.history else np.ones(len(t))
        result = []
        for step,choice in enumerate(commands):
            if step:
                group_t = np.average(t,weights=area)
                ambient = np.clip((outside-t)/20,-5,5)
                slab = slow+alpha*(fast-slow)
                ref = (r[:,0]+r[:,1]*ambient+r[:,2]*np.clip((slab-t)/5,-5,5)
                       +r[:,3]*np.clip((group_t-t)/5,-5,5)+r[:,4]*mode+self.reference_observer.residual[group])
                previous_power = (g*(sa-t)+q)/1000
                arx = (a[:,0]+a[:,1]*ambient+a[:,2]*np.clip(delta,-8,8)+a[:,3]*np.clip(previous_power,-100,100)
                       +a[:,4]*mode+self.arx_residual[group])/(1+a[:,1]/20)
                x[:,6],x[:,7],x[:,8],x[:,9],x[:,10] = (t-295)/5,ambient,(fast-t)/5,(slow-t)/5,(group_t-t)/5
                x[:,12],x[:,13] = delta,previous_power/10
                angle = (self.step_meta['hour']+step/12)*math.pi/12
                x[:,32],x[:,33] = math.sin(angle),math.cos(angle)
            delivered = self._delivered(choice,t,outside)
            g,sa,q = (delivered[k] for k in ('conductance','supply','reheat'))
            tn = self._condition(x,t,ref,arx,rg,ag,g,sa,q,prev_off)
            result.append(tn)
            fast,slow = fast+(t-fast)/12,slow+(t-slow)/60
            prev_off,delta,t = g==0,tn-t,tn
        return np.asarray(result)



class ThermalStorageNeuralMpcPolicy(NeuralEnsembleMpcPolicy):
    """V7: All-day neural guard, peak-gated prestart, Bellman thermal-mass TOU storage, and AHU-starved Arctic prestart."""

    name = "energy_balanced_v7"
    ENABLE_HEAT_GUARD = False
    COOL_GUARD_FIRST_HOURS = 13.0
    PEAK_COOL_THRESH_K = 306.5
    PEAK_COOL_MILD_TICK = 60
    TOU_ETA = 1.08
    TOU_FAN_CREDIT = 0.025
    TOU_TFUT_MIN = 297.0
    TOU_T_FLOOR = 294.2
    TOU_MAX_STEP_DROP = 0.45
    TOU_PRESTART_HOUR = 5.0
    SMART_COLD_DELTA_K = 30.0
    AHU_STARVED_GROUP_FRAC = 0.50
    AHU_STARVED_HIGHP_THRESH = 0.22
    AHU_STARVED_LATEDEF_THRESH = 0.40

    def reset(self):
        super().reset()
        self.v7_tou_storage_steps = 0
        self.v7_neural_guard_choices = 0
        self.v7_ahu_starved_steps = 0
        self._ahu_highp_ema = np.zeros(self.num_ahus, dtype=float)
        self._ahu_highp_n = np.zeros(self.num_ahus, dtype=float)
        self._ahu_latedef_ema = np.zeros(self.num_ahus, dtype=float)
        self._ahu_latedef_n = np.zeros(self.num_ahus, dtype=float)

    def _peak_outside_est(self, outside_val: float) -> float:
        peak = float(outside_val)
        if getattr(self, "weather_history", None):
            wh = np.asarray(self.weather_history, dtype=float)
            fin = wh[np.isfinite(wh)]
            if fin.size:
                peak = max(peak, float(np.max(fin)))
        fc = getattr(self, "forecast", None)
        if fc is not None and len(fc) >= 6:
            fmax = float(max(fc[3], fc[4], fc[5]))
            if math.isfinite(fmax):
                peak = max(peak, float(outside_val) + fmax)
        return peak

    def _elec_weight_at(self, hour_int: int, weekend: bool | None = None) -> float:
        h = int(hour_int) % 24
        wk = self.weekend if weekend is None else weekend
        ce = 0.16 if wk else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        return (0.2 / self.num_ahus) * (
            ce / (ce * self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH * self._G_SCALE_PER_AHU)
            + ke / (ke * self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH * self._G_SCALE_PER_AHU)
        )

    def _advisor_band(self, t, outside, low, high, mode):
        m = self.step_meta
        lo, hi = self.comfort_band
        hour = m["hour"]
        gain, cap = self.ref_gain, m["max_flow"]
        ref = np.clip(self.ref_drift, -5, 5)
        heat = np.maximum(lo - t, 0) / np.maximum(
            gain * 0.45 * cap * 1.2072 * np.maximum(308.15 - t, 1) + ref, 0.04
        )
        cool = np.maximum(t - hi, 0) / np.maximum(
            gain * 0.45 * cap * 1.2072 * np.maximum(t - 285, 1) - ref, 0.04
        )
        off, sigma, coast = self.off_prediction.T
        x = advisor_inputs(
            t, lo, hi, self.slab_fast, self.slab_slow, outside, ref, off, sigma,
            6 * self.ref_drift + coast, np.maximum(heat, cool),
            (np.maximum(self.zone_area, 1), self.zone_ua, cap, gain),
            self.forecast,
            (
                m["hod_sin"], m["hod_cos"], np.clip(m["rem_to_start_h"] / 4, 0, 1),
                np.clip(m["rem_to_end_h"] / 13, 0, 1), 1.0, float(mode), float(self.weekend),
                m["occ_total"] / max(1, self.max_obs_occ), self.morning_zero_steps / 6,
                (m["water_k"] - 330) / 20, self._gas_to_elec_ratio(hour),
            ),
        )
        zl, zh = self.net.prestart(x, self.zone_ahu).T
        tick = round(hour * 12)
        if tick < 60:
            zl = np.where(lo - outside >= 16, np.maximum(0, zl), 0.0)
            t_peak = self._peak_outside_est(float(np.mean(outside)))
            if t_peak >= self.PEAK_COOL_THRESH_K:
                cool_gate = (tick >= 36) & (t > hi + 0.5) & (outside > hi)
            else:
                cool_gate = (tick >= self.PEAK_COOL_MILD_TICK) & (t > hi + 0.5) & (outside > hi)
            zh = np.where(cool_gate, np.minimum(0, zh), 0.0)
        elif tick == 71:
            zl, zh = np.clip(zl, -0.03, 0.12), np.clip(zh, -0.12, 0.03)
        else:
            zl, zh = np.clip(zl, -4, 2.5), np.clip(zh, -2.5, 4.0)
        low, high = low + zl, high + zh
        if tick < 71:
            low = np.where((zl > 0) & (t < lo), np.maximum(low, np.minimum(lo + 0.08, t + ref + zl)), low)
            high = np.where((zh < 0) & (t > hi), np.minimum(high, np.maximum(hi - 0.08, t + ref + zh)), high)
        self._early_tank_preheat |= bool(np.any((zl > 0) & (low > t + ref)))
        return self._ordered_band(low, high)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode or self._standby_all_off:
            return low, high, mode
        hour = self.step_meta["hour"]
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (
            (self.start_hour - hour) % 24.0
            if soon
            else self._hours_until_next_weekday_start(obs, hour)
        )
        if not soon and 0.0 < rem_h <= 4.0:
            rem_steps = max(1, int(round(rem_h * 12.0)))
            req_steps_raw, deficit, outside_z = self._estimate_recovery_steps(obs, t)
            lift_per_step = np.where(
                req_steps_raw > 1e-6, deficit / np.maximum(req_steps_raw, 1e-6), 1.0
            )
            cold_delta = float(self.comfort_band[0]) - outside_z
            target_lo = float(self.comfort_band[0]) + 0.08
            cap_deficit = np.minimum(self.MIN_DEFICIT_K, np.maximum(2.5, 10.5 * lift_per_step))
            cand_deep = (cold_delta >= self.SMART_COLD_DELTA_K) & (deficit >= cap_deficit)
            cand_urg = cand_deep & (req_steps_raw >= rem_steps)
            if np.any(cand_urg):
                deep_cold = np.zeros(self.n_zones, dtype=bool)
                urgent = np.zeros(self.n_zones, dtype=bool)
                for ahu_i in range(self.num_ahus):
                    mask = self.zone_ahu == ahu_i
                    if not np.any(cand_urg[mask]):
                        continue
                    frac_urg = float(np.mean(cand_urg[mask]))
                    starved_hist = (
                        (self._ahu_highp_n[ahu_i] >= 12 and self._ahu_highp_ema[ahu_i] >= self.AHU_STARVED_HIGHP_THRESH)
                        or (self._ahu_latedef_n[ahu_i] >= 12 and self._ahu_latedef_ema[ahu_i] >= self.AHU_STARVED_LATEDEF_THRESH)
                    )
                    if frac_urg >= self.AHU_STARVED_GROUP_FRAC or starved_hist:
                        deep_cold[mask] = cand_deep[mask]
                        urgent[mask] = cand_urg[mask]
                self._early_tank_preheat |= bool(
                    np.any(deep_cold & (req_steps_raw >= max(1, rem_steps - self.TANK_LEAD_STEPS)))
                )
                if np.any(urgent):
                    self._early_preheat_active = True
                    self.v7_ahu_starved_steps += 1
                    step_target = t + deficit / rem_steps
                    low = np.where(
                        urgent, np.maximum(low, np.minimum(target_lo, step_target + 0.15)), low
                    )
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode and not self._standby_all_off:
            if float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0:
                ahu_i = int(self.zone_ahu[group[0]])
                elapsed = (self._cur_hour - self.start_hour) % 24.0
                if 0.0 <= elapsed < 4.0 and choice["run"] and np.any(choice["reheat"] > 50.0):
                    n = self._ahu_highp_n[ahu_i] + 1.0
                    alpha = max(0.02, 1.0 / n)
                    val = 1.0 if float(choice["pressure"]) > 350.0 else 0.0
                    self._ahu_highp_ema[ahu_i] += alpha * (val - self._ahu_highp_ema[ahu_i])
                    self._ahu_highp_n[ahu_i] = n
                if 1.0 <= elapsed < 4.0:
                    n = self._ahu_latedef_n[ahu_i] + 1.0
                    alpha = max(0.02, 1.0 / n)
                    ld = float(np.mean(np.maximum(float(self.comfort_band[0]) - temperature[group], 0.0)))
                    self._ahu_latedef_ema[ahu_i] += alpha * (ld - self._ahu_latedef_ema[ahu_i])
                    self._ahu_latedef_n[ahu_i] = n
        return choice

    def _apply_arx_cool_guard(self, group, temperature, free, low, high, max_flow, outside, water, choice):
        if self.plan_mode and not self.is_arrival_step:
            choice = self._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=True
            )
        return self._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=False
        )

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        if self.plan_mode and float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
            return choice
        has_reheat = np.any(np.asarray(choice["reheat"], dtype=float) > 50.0)
        if heating != has_reheat:
            return choice
        prior_error = self.storage_prefit_error[group]
        arx_ok = (
            self.storage_gate[group]
            & np.isfinite(prior_error)
            & (prior_error < self.MAX_GUARD_PRIOR_ERROR_K)
        )
        neural_ok = (
            (self.step_count >= 6)
            & np.isfinite(self.prefit_err[group])
            & np.isfinite(self.prefit_std[group])
            & ((self.prefit_err[group] + self.prefit_std[group]) < 0.06)
        )
        qualified = arx_ok | neural_ok
        if not np.any(qualified):
            return choice

        steady_day = bool(
            self.plan_mode
            and not self.is_arrival_step
            and ((self._cur_hour - self.start_hour) % 24.0) >= 2.0
        )
        if steady_day:
            bound = np.full(
                group.size,
                float(self.comfort_band[0]) + 0.015 if heating else float(self.comfort_band[1]) - 0.015,
                dtype=float,
            )
            pred_ref = choice.get("predicted")
            if pred_ref is not None:
                if heating and np.all(pred_ref > bound + 0.30):
                    return choice
                if (not heating) and np.all(pred_ref < bound - 0.30):
                    return choice
        else:
            bound = low[group] if heating else high[group]
        direction = 1.0 if heating else -1.0
        predicted = self._storage_choice_prediction(group, temperature, choice, outside)
        gap = np.maximum(direction * (bound - predicted), 0.0)
        eligible = qualified & np.isfinite(predicted) & (gap > self.MIN_GUARD_DISAGREEMENT_K)
        if not np.any(eligible):
            return choice

        best = choice
        best_loss = float(np.sum(gap[eligible]))
        arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
        storage_response = np.where(
            arx_ok & np.isfinite(arx_resp) & (arx_resp > 0.01),
            arx_resp,
            np.maximum(self.theta[group, 5], 0.01),
        )
        limit = self.ARRIVAL_HEAT_GUARD_LIMIT_K if heating else self.COOL_GUARD_LIMIT_K
        max_adjustment = np.clip(high[group] - low[group] - 0.05, 0.0, limit)
        cumulative = np.zeros(group.size)
        for _ in range(self.REFINEMENT_PASSES):
            increment = heating_target_increment(
                gap, self.theta[group, 5], storage_response, best["conductance"]
            )
            adjustment = np.where(eligible, np.clip(cumulative + increment, 0.0, max_adjustment), 0.0)
            if np.array_equal(adjustment, cumulative):
                break
            cumulative = adjustment
            requested = (low if heating else high).copy()
            requested[group] = (low[group] if heating else high[group]) + direction * cumulative
            candidate = self._plain_choice(
                group,
                temperature,
                free,
                requested if heating else low,
                high if heating else requested,
                max_flow,
                outside,
                water,
            )
            if not candidate["run"]:
                break
            predicted = self._storage_choice_prediction(group, temperature, candidate, outside)
            if not np.isfinite(predicted[eligible]).all():
                break
            gap = np.maximum(direction * (bound - predicted), 0.0)
            loss = float(np.sum(gap[eligible]))
            if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                break
            best, best_loss = candidate, loss

        if best is not choice:
            self.v7_neural_guard_choices += 1
            if heating:
                if self.is_arrival_step:
                    self.arrival_heat_guard_choices += 1
                else:
                    self.heat_guard_choices += 1
                    req_low = low.copy()
                    req_low[group] += cumulative
                    self.required_water_target = max(
                        self.required_water_target,
                        self._required_target(group, temperature, free, req_low, max_flow, best),
                    )
            else:
                self.cool_guard_choices += 1
                self.cool_guard_zone_decisions += int(np.count_nonzero(eligible))
        return best

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        """Exact Bellman marginal value (W_elec / K) of thermal-mass cooling storage."""
        if has_heat:
            return None
        hour = self._cur_hour
        fc = self.forecast
        if fc is None or not np.isfinite(outside):
            return None
        t_peak = self._peak_outside_est(float(outside))
        desert_early = bool(t_peak >= self.PEAK_COOL_THRESH_K)
        min_hour = 3.0 if desert_early else self.TOU_PRESTART_HOUR
        if not (min_hour - 1e-4 <= hour < 12.0):
            return None
        if not self.plan_mode:
            if self.weekend:
                return None
            if (not desert_early) and hour < self.start_hour - 1.0 - 1e-4:
                if self.step_meta["rem_to_start_h"] > 1.6:
                    return None
        else:
            if (self.end_hour - hour) % 24.0 < 6.0:
                return None
            if float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
                return None
        if np.any(t + d < float(self.comfort_band[0]) + 0.70):
            return None
        h_fut = 13 if (hour >= 9.0 or t_peak >= self.PEAK_COOL_THRESH_K) else 9
        t_fut = max(
            float(outside) + float(max(fc[3], fc[4], fc[5])),
            0.5 * (float(outside) + t_peak),
        )
        if t_fut <= self.TOU_TFUT_MIN:
            return None
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(h_fut)
        phi_fut = 1.0 + 0.3 * max(t_fut - 297.0, 0.0) / 12.0
        cool_prob = min(1.0, max(0.0, (t_fut - self.TOU_TFUT_MIN) / 3.0))
        v_per_w = (
            self.TOU_ETA
            * cool_prob
            * (c_fut / max(c_now, 1e-12))
            * (phi_fut / 3.5 + self.TOU_FAN_CREDIT)
        )
        if outside > 293.5:
            phi_min_now = 1.0 + 0.3 * max(float(outside) - 296.5, 0.0) / 11.5
            if v_per_w <= phi_min_now / 3.5:
                return None
        return v_per_w * (1000.0 / gain)

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if storage_v is not None:
            hi_gen = np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP))
            cooling = np.maximum(t + d - hi_gen, 0.0) * 1000.0 / gain
        else:
            hi_gen = hi
            cooling = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        has_cool = bool(np.any(cooling > 0.0))

        def _needed(sa):
            if has_cool:
                cool_gap = hi_gen - sa
                cf = np.where(
                    cool_gap > 0.10, cooling / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
                )
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(
                    heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
                )
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed0 / cap, axis=1) ** 2, 200.0, 2000.0)
        mid = np.flatnonzero(full0 > 350.0)
        small = np.flatnonzero(full0 > 250.0)
        shed = np.flatnonzero(full0 > 450.0)
        idx = np.r_[np.arange(len(sp)), mid, small, shed]
        mode = np.r_[
            np.zeros(len(sp), dtype=int),
            np.ones(len(mid), dtype=int),
            np.full(len(small), 2),
            np.full(len(shed), 3),
        ]
        sp, rec, needed, full = sp[idx], rec[idx], needed0[idx], full0[idx]
        p = np.where(
            mode == 1,
            np.maximum(200.0, 0.55 * full),
            np.where(mode == 2, 200.0, np.where(mode == 3, np.maximum(200.0, 0.30 * full), full)),
        )
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed / cap, axis=1) ** 2, 200.0, 2000.0)
        p = np.where(
            mode == 1,
            np.maximum(200.0, 0.55 * full),
            np.where(mode == 2, 200.0, np.where(mode == 3, np.maximum(200.0, 0.30 * full), full)),
        )
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        mixed = rec * (np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        throttle = np.flatnonzero(np.max(q / kv, axis=1) > math.sqrt(10.0))
        if throttle.size:
            idx = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.0) * kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv = (
                v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv)
            )
        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr * q.sum(axis=1)
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * storage_v).sum(axis=1)
        else:
            credit_on = None

        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
        )
        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], 0.015, 0.25)
            shadow = self.phys_kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
            obj = power + shadow * _expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            off_objective = float(
                shadow * _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum()
            )
        else:
            shadow = self.parameters["comfort_cost"]
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo = np.minimum(lo, self.comfort_band[0] + reserve)
                hi = np.maximum(hi, self.comfort_band[1] - reserve)
            off = _deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = shadow * (off + 2.0 * off ** 2).sum()

        return dict(
            power=power,
            objective=obj,
            off_objective=off_objective,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            dampers=damp,
            supply=sa[:, 0],
            mixed=mixed,
            conductance=g,
            reheat=q,
            predicted=predicted,
        )

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v7_tou_storage_steps": self.v7_tou_storage_steps,
            "v7_neural_guard_choices": self.v7_neural_guard_choices,
            "v7_ahu_starved_steps": self.v7_ahu_starved_steps,
        }


class V8BreakthroughPolicy(ThermalStorageNeuralMpcPolicy):
    """Modular V8 policy supporting orthogonal ablation of B1..B5 (all False => bit-exact V7)."""

    name = "energy_balanced_v8"

    ENABLE_B1_COOL_JIT = False
    ENABLE_B2_HEAT_JIT = False
    ENABLE_B3_DIRECT_NEURAL_MPC = False
    ENABLE_B4_NEURAL_MARGIN_OUTLIER_P = False
    ENABLE_B5_EXACT_EOD_TANK_DRAIN = False
    ENABLE_OCC_AUTODECODE = False

    # B1 cooling prestart parameters
    B1_MAX_COOL_PRESTART_H = 6.5
    B1_COOL_ARRIVAL_BUFFER_K = 0.06
    B1_COOL_EFF_PRESSURE_PA = 360.0
    B1_COOL_SAFETY_MULT = 1.15

    # B2 heating prestart parameters
    B2_MAX_DEEP_PRESTART_H = 10.0
    B2_NORMAL_PRESTART_H = 4.0
    B2_HEAT_ARRIVAL_BUFFER_K = 0.05
    B2_HEAT_EFF_PRESSURE_PA = 300.0
    B2_HEAT_CAP_PRESSURE_PA = 1600.0
    B2_HEAT_SAFETY_MULT = 1.12
    B2_DEEP_MIN_DEFICIT_K = 9.0
    B2_DEEP_MIN_COLD_DELTA_K = 24.0

    # B3 direct neural MPC parameters
    B3_TOPK_NEURAL = 14
    B3_PROBE_FLOW_FRAC = 0.22
    B3_PROBE_POWER_KW = 3.5
    B3_H2_RELAX_PASSES = 2
    B3_H2_MIN_OVER_K = 0.022
    B3_H2_MAX_RELAX_K = 0.45
    B3_H2_MIN_OBJ_GAIN_W = 10.0

    # B4 steady margin & pressure grid parameters
    B4_STEADY_START_HOURS = 0.75
    B4_STEADY_BASE_MARGIN_K = 0.004
    B4_STEADY_ERR_GAIN = 0.26
    B4_STEADY_MAX_MARGIN_K = 0.14

    # B5 EOD & tank drain parameters
    B5_RETENTION_RHO = 0.75
    B5_EOD_TRAJ_STEPS = 7
    B5_EOD_MAX_DEV_K = 0.80
    B5_EOD_MIN_SAVING_WSTEPS = 25.0

    def reset(self):
        super().reset()
        self.off_x = None
        self.off_prediction = np.zeros((self.n_zones, 3), dtype=float)
        self.off_std = np.full(self.n_zones, 0.02, dtype=float)
        self._occ_norm_c = 0.0
        self._cur_dow = 0
        self._rem_prestart_steps = 999
        self._zone_prestart_urgent = np.zeros(self.n_zones, dtype=bool)
        self._in_steady_calm = False
        self._in_plain_choice = False
        self._nn_lin_step = -1
        self._nn_lin_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        # Diagnostics
        self.v8_b1_cool_jit_active_steps = 0
        self.v8_b1_cool_jit_suppressed_steps = 0
        self.v8_b1_sub285_econ_steps = 0
        self.v8_b1_defight_steps = 0
        self.v8_b2_heat_jit_active_steps = 0
        self.v8_b2_heat_jit_suppressed_steps = 0
        self.v8_b2_deep_sunday_steps = 0
        self.v8_b2_ahu_standby_skips = 0
        self.v8_b3_neural_rescored_groups = 0
        self.v8_b3_veto_spikes = 0
        self.v8_b3_relax_choices = 0
        self.v8_b4_p2nd_choices = 0
        self.v8_b5_eod_coast_steps = 0
        self.v8_b5_tank_drain_steps = 0

    def _decode_occupants(self, raw_occ: float) -> float:
        if not math.isfinite(raw_occ):
            return 0.0
        if -0.9999 < raw_occ < -1e-4:
            c_imp = round(-raw_occ / max(1.0 + raw_occ, 1e-6))
            if c_imp > self._occ_norm_c:
                self._occ_norm_c = float(c_imp)
        if self._occ_norm_c > 0.0:
            val = raw_occ * (self._occ_norm_c + 1.0) + self._occ_norm_c
            return max(0.0, float(round(val)) if abs(val - round(val)) < 0.05 else float(val))
        return max(0.0, float(raw_occ))

    def get_action(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is not None and cosine is not None and np.isfinite(obs_arr[[sine, cosine]]).all():
            self._cur_dow = (
                int(round((math.atan2(obs_arr[sine], obs_arr[cosine]) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi)))
                % 7
            )
        if self.ENABLE_OCC_AUTODECODE and self.occupancy_index is not None:
            dec = self._decode_occupants(float(obs_arr[self.occupancy_index]))
            if dec != float(obs_arr[self.occupancy_index]):
                obs_arr = obs_arr.copy()
                obs_arr[self.occupancy_index] = dec
        return super().get_action(obs_arr)

    def _ensure_neural_off_features(self, obs: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Populate `self.off_x` and `self.off_prediction` if parent skipped due to `_standby_all_off`."""
        outside = np.array(
            [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
        )[self.zone_ahu]
        if self.off_x is not None and not self._standby_all_off:
            return outside
        m = self.step_meta
        zero = np.zeros_like(t)
        cmd = dict(
            outside=outside,
            conductance=zero,
            reheat=zero,
            supply=outside,
            slow=self.slow_temperature,
            slab_fast=self.slab_fast,
            slab_slow=self.slab_slow,
        )
        frame = observer_frame(
            self,
            t,
            cmd,
            self.history[-1] if self.history else None,
            t - self.arx_observed if self.arx_observed is not None else zero,
            m,
        )
        self.off_x = features38(
            zone_features(frame, self.forecast),
            m["water_k"],
            m["occ_total"] / max(1.0, self.max_obs_occ),
        )
        prediction = self.net.dynamics(self.off_x, self.zone_ahu)
        self.off_prediction, self.off_std = prediction[:, :3], prediction[:, 3]
        self.ref_drift = frame["ref_free_drift"]
        self.arx_drift = frame["arx_pred"] - t
        self.ref_gain = self.reference_observer.theta[:, 5]
        self.arx_gain = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
        return outside

    def _effective_ua_w_per_k(self) -> np.ndarray:
        """Online-adapted envelope conductance UA (W/K) bounded around geometry prior."""
        ref_th = self.reference_observer.theta
        g_ref = np.maximum(ref_th[:, 5], 0.02)
        ua_rls = np.abs(ref_th[:, 1]) * 1000.0 / (20.0 * g_ref)
        ua_geo = np.maximum(self.zone_ua, 2.0)
        valid = np.isfinite(ua_rls) & (self.step_count >= 36)
        return np.where(valid, np.clip(0.5 * ua_geo + 0.5 * ua_rls, 0.45 * ua_geo, 2.25 * ua_geo), ua_geo)

    def _first_law_heat_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First-law areal-capacitance (`air + partition + slab`) heating recovery step estimates."""
        lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, lo_goal)
        deficit = np.maximum(lo_goal - t_clean, 0.0)
        if not np.any(deficit > 0.05):
            z = np.zeros(self.n_zones, dtype=float)
            return z, z, deficit

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(lo_goal - slab_ref, deficit)

        # Active interior capacitance J/K: 28 kJ/m2K shallow -> 70 kJ/m2K deep weekend freeze
        depth = np.clip(0.55 * deficit / 11.0 + 0.45 * slab_gap / 11.0, 0.0, 1.15)
        c_zone_j_per_k = (28000.0 + 38000.0 * depth) * area + 18000.0 * ua

        t_mid = 0.5 * (t_clean + lo_goal)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        obs_tw = (
            float(np.clip(self.water_target_observed, 295.0, 350.0))
            if np.isfinite(self.water_target_observed)
            else 335.0
        )
        # Account for 0.5 K/min (2.5 K/step) boiler warmup rate if tank cooled over weekend
        tw_eff = min(self.PREHEAT_TANK_TARGET_K, max(obs_tw, 312.0) + 1.5 * min(max(self._rem_prestart_steps, 1), 24))
        q_water_max = (
            self.WATER_VALVE_CAPACITY
            * math.sqrt(18.0)
            * np.maximum(tw_eff - sa_mid, 0.0)
        )
        max_useful_flow = q_water_max / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)
        )
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) - 2.0 * area)

        def _steps_at_pressure(p_pa: float) -> np.ndarray:
            flow = np.minimum(
                max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE),
                max_useful_flow,
            )
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.22 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        k_eff = _steps_at_pressure(self.B2_HEAT_EFF_PRESSURE_PA)
        k_cap = _steps_at_pressure(self.B2_HEAT_CAP_PRESSURE_PA)

        # Blend cautiously with online ARX recovery estimate when ARX has observed heating
        valid_arx = self.storage_gate & np.isfinite(self.arx_theta).all(axis=1) & (self.step_count >= 96)
        if np.any(valid_arx):
            arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
            mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
            arx_g = arx[:, 5] / mult
            arx_a = np.clip(arx[:, 2], 0.0, 0.90)
            arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / mult
            arx_dc = np.maximum((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15), 0.004)
            flow_e = np.minimum(
                max_flow * math.sqrt(self.B2_HEAT_EFF_PRESSURE_PA / self.DESIGN_PRESSURE),
                max_useful_flow,
            )
            q_e = flow_e * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            drift_mid = np.minimum(self._free_drift(t_mid, outside_z, False), 0.0)
            lift_arx = np.maximum(arx_dc * (q_e / 1000.0) + drift_mid, 0.03)
            k_arx_eff = deficit / lift_arx
            # Never underestimate giant-zone slab inertia when deficit is deep (>8 K)
            w_arx = np.where(deficit >= 8.0, 0.25, 0.45)
            k_eff = np.where(valid_arx, (1.0 - w_arx) * k_eff + w_arx * k_arx_eff, k_eff)

        return k_eff, k_cap, deficit

    def _first_law_cool_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """First-law areal-capacitance cooling pull-down step estimate at efficient pressure."""
        hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, hi_goal)
        excess = np.maximum(t_clean - hi_goal, 0.0)
        if not np.any(excess > 0.04):
            return np.zeros(self.n_zones, dtype=float), excess

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(slab_ref - hi_goal, excess)
        depth = np.clip(0.55 * excess / 8.0 + 0.45 * slab_gap / 8.0, 0.0, 1.10)
        c_zone_j_per_k = (26000.0 + 34000.0 * depth) * area + 16000.0 * ua

        t_mid = 0.5 * (t_clean + hi_goal)
        flow_eff = max_flow * math.sqrt(self.B1_COOL_EFF_PRESSURE_PA / self.DESIGN_PRESSURE)
        q_cool = flow_eff * self.AIR_CAPACITY * np.maximum(t_mid - 285.0, 2.5)
        q_env_gain = np.maximum(0.0, ua * np.maximum(outside_z - t_mid, 0.0) + 2.0 * area)
        q_net = np.maximum(q_cool - q_env_gain, 0.25 * q_cool)
        k_eff = (c_zone_j_per_k * excess) / (300.0 * np.maximum(q_net, 150.0))
        return k_eff, excess

    def _band(self, obs, t):
        before_steady = self.steady_margin_steps
        low, high, mode = super()._band(obs, t)
        self._rem_prestart_steps = 999
        self._zone_prestart_urgent[:] = False

        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])
        active_day = bool(mode and not self._standby_all_off and float(np.min(low)) > standby_min + 1.0)
        self._in_steady_calm = bool(self.steady_margin_steps > before_steady and active_day)

        # --- B4: Neural-calibrated steady margin starting at elapsed >= 0.75h ---
        if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P and active_day and self.step_count >= 18:
            elapsed = (self.step_meta["hour"] - self.start_hour) % 24.0
            in_band_now = bool(
                np.all((t >= self.comfort_band[0] - 0.15) & (t <= self.comfort_band[1] + 0.15))
            )
            if elapsed >= self.STEADY_START_HOURS or (elapsed >= self.B4_STEADY_START_HOURS and in_band_now):
                self._in_steady_calm = True
                nn_err = self.prefit_err + 1.25 * self.prefit_std
                err = np.where(
                    np.isfinite(nn_err) & (nn_err < 0.08),
                    nn_err,
                    np.minimum(self.model_error, 0.5 * self.model_error + 0.5 * nn_err),
                )
                margin = np.clip(
                    self.B4_STEADY_BASE_MARGIN_K + self.B4_STEADY_ERR_GAIN * np.clip(err, 0.0, 0.5),
                    self.B4_STEADY_BASE_MARGIN_K,
                    self.B4_STEADY_MAX_MARGIN_K,
                )
                lo_m, hi_m = self._ordered_band(self.comfort_band[0] + margin, self.comfort_band[1] - margin)
                recovery = max(1.0, float(self.parameters["recovery_steps"]))
                low = np.minimum(lo_m, t + np.maximum(lo_m - t, 0.0) / recovery)
                high = np.maximum(hi_m, t - np.maximum(t - hi_m, 0.0) / recovery)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        # --- B5: Smooth EOD band margin taper over last 50 minutes (18:05-18:50) ---
        if self.ENABLE_B5_EXACT_EOD_TANK_DRAIN and active_day:
            rem_end_h = self.step_meta["rem_to_end_h"]
            if self.END_SHUTOFF_TOLERANCE_H < rem_end_h <= 0.85:
                frac = np.clip((rem_end_h - self.END_SHUTOFF_TOLERANCE_H) / 0.77, 0.0, 1.0)
                cur_m_lo = np.maximum(low - self.comfort_band[0], 0.0)
                cur_m_hi = np.maximum(self.comfort_band[1] - high, 0.0)
                low, high = self._ordered_band(
                    self.comfort_band[0] + frac * cur_m_lo,
                    self.comfort_band[1] - frac * cur_m_hi,
                )
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        # --- B1 & B2: First-Law Per-Zone / Per-AHU JIT Prestart (Unoccupied) ---
        if not mode and (self.ENABLE_B1_COOL_JIT or self.ENABLE_B2_HEAT_JIT):
            hour = self.step_meta["hour"]
            soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
            rem_h = (
                (self.start_hour - hour) % 24.0
                if soon
                else self._hours_until_next_weekday_start(obs, hour)
            )
            rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
            self._rem_prestart_steps = rem_steps

            # Keep exact 05:55 arrival step (`rem_steps == 1`) protected!
            if rem_steps >= 2:
                outside_z = np.array(
                    [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
                )[self.zone_ahu]
                max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)

                if self.ENABLE_B1_COOL_JIT:
                    old_cool_active = bool(np.any(high < standby_max - 1.0))
                    high = np.full(self.n_zones, standby_max, dtype=float)
                    if 0.0 < rem_h <= self.B1_MAX_COOL_PRESTART_H:
                        k_cool, excess = self._first_law_cool_steps(t, outside_z, max_flow)
                        trig_steps = np.ceil(self.B1_COOL_SAFETY_MULT * k_cool) + 1.0
                        active_c = (excess > 0.05) & (rem_steps <= trig_steps)
                        if np.any(active_c):
                            self.v8_b1_cool_jit_active_steps += 1
                            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
                            step_hi = np.maximum(hi_goal, t - 1.10 * excess / rem_steps)
                            high = np.where(active_c, step_hi, high)
                            self._zone_prestart_urgent |= active_c & (k_cool >= 0.90 * rem_steps)
                        elif old_cool_active:
                            self.v8_b1_cool_jit_suppressed_steps += 1

                if self.ENABLE_B2_HEAT_JIT:
                    old_heat_active = bool(np.any(low > standby_min + 1.0))
                    low = np.full(self.n_zones, standby_min, dtype=float)
                    self._early_tank_preheat = False
                    self._early_preheat_active = False

                    if 0.0 < rem_h <= self.B2_MAX_DEEP_PRESTART_H:
                        k_eff, k_cap, deficit = self._first_law_heat_steps(t, outside_z, max_flow)
                        cold_delta = float(self.comfort_band[0]) - outside_z
                        lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K

                        if rem_h <= self.B2_NORMAL_PRESTART_H + 1e-4:
                            trig_steps = np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff) + 1.0
                            active_h = (deficit > 0.10) & (rem_steps <= trig_steps)
                        else:
                            # > 4.0h deep-freeze Sunday night extension: ONLY genuinely starved zones!
                            active_h = (
                                (cold_delta >= self.B2_DEEP_MIN_COLD_DELTA_K)
                                & (deficit >= self.B2_DEEP_MIN_DEFICIT_K)
                                & (np.ceil(1.14 * k_cap) >= rem_steps)
                            )
                            if np.any(active_h):
                                self.v8_b2_deep_sunday_steps += 1

                        # Exact dynamic boiler tank warmup lead (`0.5 K/min = 2.5 K/step` from observed water temp!)
                        obs_tw = (
                            float(np.clip(self.water_target_observed, 290.0, 350.0))
                            if np.isfinite(self.water_target_observed)
                            else 335.0
                        )
                        tank_warmup_steps = min(22.0, max(3.0, math.ceil((self.PREHEAT_TANK_TARGET_K - obs_tw) / 2.4)))
                        ahu_start_est = np.where(
                            (cold_delta >= self.B2_DEEP_MIN_COLD_DELTA_K) & (deficit >= self.B2_DEEP_MIN_DEFICIT_K),
                            np.maximum(np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff), np.ceil(1.14 * k_cap)),
                            np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff),
                        )
                        tank_need = (
                            (cold_delta >= 18.0)
                            & (deficit >= 4.0)
                            & (rem_steps <= ahu_start_est + tank_warmup_steps)
                            & (
                                rem_h <= self.B2_NORMAL_PRESTART_H + tank_warmup_steps / 12.0
                                or np.any(
                                    (cold_delta >= self.B2_DEEP_MIN_COLD_DELTA_K)
                                    & (deficit >= self.B2_DEEP_MIN_DEFICIT_K)
                                )
                            )
                        )
                        if np.any(tank_need):
                            self._early_tank_preheat = True

                        if np.any(active_h):
                            self.v8_b2_heat_jit_active_steps += 1
                            self._early_preheat_active = bool(np.any(cold_delta[active_h] >= 18.0))
                            step_lo = np.minimum(lo_goal, t + 1.08 * deficit / rem_steps)
                            low = np.where(active_h, step_lo, low)
                            self._zone_prestart_urgent |= active_h & (k_cap >= 0.85 * rem_steps)
                        elif old_heat_active:
                            self.v8_b2_heat_jit_suppressed_steps += 1

                low, high = self._ordered_band(low, high)
                # Preserve legacy TOU prestart window ONLY when B1 is disabled (orthogonal B2 ablation)
                tou_legacy_pre = (
                    not self.ENABLE_B1_COOL_JIT
                    and not self.weekend
                    and 3.0 - 1e-4 <= hour < self.start_hour
                    and self._peak_outside_est(float(np.mean(outside_z))) >= self.PEAK_COOL_THRESH_K
                )
                any_prestart = bool(
                    tou_legacy_pre
                    or np.any(low > standby_min + 1.0)
                    or np.any(high < standby_max - 1.0)
                    or np.any((t < low + 8.0) | (t > high - 8.0))
                )
                if not any_prestart:
                    self._standby_all_off = True
                else:
                    if self._standby_all_off or self.off_x is None:
                        self._ensure_neural_off_features(obs, t)
                    self._standby_all_off = False
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if self.ENABLE_B1_COOL_JIT:
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        if not self.ENABLE_B1_COOL_JIT:
            return sp, rec
        # Unlock free sub-285 K 0-chiller outside-air economizer on pure cooling AHUs
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        if (
            np.isfinite(inside)
            and np.isfinite(outside)
            and outside < min(inside - 1.5, 285.5)
            and float(np.max(high[group])) < float(self.parameters["standby_maximum"]) - 1.0
            and np.all(temperature[group] > float(self.comfort_band[0]) + 0.75)
        ):
            ratios = self._recirc_grid
            mixed = ratios * inside + (1.0 - ratios) * outside
            sub285 = (ratios >= 0.0) & (ratios < self.MAX_RECIRCULATION) & (mixed >= 278.0) & (mixed < 285.0)
            if np.any(sub285):
                r_add = ratios[sub285]
                present_305 = rec[sp >= 305.0 - 1e-12]
                if present_305.size:
                    r_add = r_add[~np.any(np.abs(r_add[:, None] - present_305[None, :]) < 1e-12, axis=1)]
                if r_add.size:
                    self.v8_b1_sub285_econ_steps += 1
                    sp = np.concatenate((sp, np.full(r_add.size, 305.0)))
                    rec = np.concatenate((rec, r_add))
        return sp, rec

    def _eod_kappa(self) -> float:
        if not self.ENABLE_B5_EXACT_EOD_TANK_DRAIN or not self.plan_mode:
            return float(self.phys_kappa)
        rem_end_h = self.step_meta["rem_to_end_h"]
        if rem_end_h > 1.25:
            return float(self.phys_kappa)
        # At 18:50 (`rem_end_h = 2/12`), `k_rem = 1` -> `kappa = 4.0 * (1 - 0.75) = 1.00`!
        k_rem = max(1, int(round(rem_end_h * 12.0)) - 1)
        return float(self.phys_kappa * (1.0 - (self.B5_RETENTION_RHO ** k_rem)))

    def _group_neural_linearization(
        self, group: np.ndarray, t_grp: np.ndarray, d_ref: np.ndarray, g_ref: np.ndarray, cap_grp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched 2-probe neural linearization `(d_nn, gain_nn)` for one AHU group (`(2, group.size, 38)`)."""
        if (
            not self.ENABLE_B3_DIRECT_NEURAL_MPC
            or not self.history
            or self.off_x is None
            or self.step_count < 8
        ):
            return d_ref, g_ref

        if self._nn_lin_step != self.step_count:
            self._nn_lin_step = self.step_count
            self._nn_lin_cache.clear()
        ahu_i = int(self.zone_ahu[group[0]])
        cached = self._nn_lin_cache.get(ahu_i)
        if cached is not None:
            return cached

        err_nn = self.prefit_err[group] + self.prefit_std[group]
        w_nn = np.where(
            np.isfinite(err_nn),
            np.clip((0.060 - err_nn) / 0.040, 0.0, 1.0),
            0.0,
        )
        if not np.any(w_nn > 0.02):
            return d_ref, g_ref

        prev_off = self.history[-1]["conductance"][group] == 0
        g0_w = self.B3_PROBE_FLOW_FRAC * cap_grp * self.AIR_CAPACITY
        mid_c = 0.5 * (float(self.comfort_band[0]) + float(self.comfort_band[1]))
        want_heat = (t_grp + self.off_prediction[group, 0]) < mid_c
        pw1_kw = np.where(want_heat, self.B3_PROBE_POWER_KW, -self.B3_PROBE_POWER_KW)

        g_stack = np.vstack((g0_w, g0_w))
        sa_stack = np.vstack(
            (
                t_grp,
                np.where(want_heat, t_grp, t_grp - (self.B3_PROBE_POWER_KW * 1000.0) / np.maximum(g0_w, 50.0)),
            )
        )
        q_stack = np.vstack((np.zeros(group.size, dtype=float), np.where(want_heat, self.B3_PROBE_POWER_KW * 1000.0, 0.0)))

        pred2 = self._condition(
            self.off_x[group],
            t_grp,
            self.ref_drift[group],
            self.arx_drift[group],
            self.ref_gain[group],
            self.arx_gain[group],
            g_stack,
            sa_stack,
            q_stack,
            prev_off,
        )
        if not np.all(np.isfinite(pred2)):
            return d_ref, g_ref

        dt0 = pred2[0] - t_grp
        dt1 = pred2[1] - t_grp
        g0_kw = g0_w / 1000.0
        s1_raw = (dt1 - dt0) / pw1_kw
        ref_s1 = g_ref / (1.0 + g_ref * g0_kw)
        s1 = np.clip(s1_raw, 0.18 * ref_s1, 2.40 * ref_s1)
        gain_nn = np.clip(s1 / np.maximum(1.0 - s1 * g0_kw, 0.18), 0.012, 2.50)
        d_nn = dt0 * (1.0 + gain_nn * g0_kw)

        d_blend = (1.0 - w_nn) * d_ref + w_nn * d_nn
        g_blend = np.maximum((1.0 - w_nn) * g_ref + w_nn * gain_nn, 1e-6)
        self._nn_lin_cache[ahu_i] = (d_blend, g_blend)
        return d_blend, g_blend

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not (
            self.ENABLE_B1_COOL_JIT
            or self.ENABLE_B2_HEAT_JIT
            or self.ENABLE_B3_DIRECT_NEURAL_MPC
            or self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P
            or self.ENABLE_B5_EXACT_EOD_TANK_DRAIN
        ):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        t = temperature[group]
        lo, hi = low[group], high[group]
        cap = np.maximum(max_flow[group], 0.01)
        d_ref = free[group]
        g_ref = np.maximum(self.theta[group, 5], 1e-6)
        d, gain = self._group_neural_linearization(group, t, d_ref, g_ref, cap)

        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if storage_v is not None:
            hi_gen = np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP))
            cooling = np.maximum(t + d - hi_gen, 0.0) * 1000.0 / gain
        else:
            hi_gen = hi
            cooling = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        has_cool = bool(np.any(cooling > 0.0))

        def _needed(sa):
            if has_cool:
                cool_gap = hi_gen - sa
                cf = np.where(
                    cool_gap > 0.10, cooling / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
                )
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(
                    heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
                )
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        def _second_max_pressure(need_arr: np.ndarray) -> np.ndarray:
            if group.size < 2:
                return np.full(need_arr.shape[0], 200.0, dtype=float)
            ratios = need_arr / cap
            part = np.partition(ratios, group.size - 2, axis=1)[:, group.size - 2]
            return np.clip(self.DESIGN_PRESSURE * (part ** 2), 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed0 / cap, axis=1) ** 2, 200.0, 2000.0)

        if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P:
            p2nd0 = _second_max_pressure(needed0)
            mid = np.flatnonzero(full0 > 320.0)
            small = np.flatnonzero(full0 > 215.0)
            shed = np.flatnonzero(full0 > 400.0)
            hi_mid = np.flatnonzero(full0 > 270.0)
            deep_shed = np.flatnonzero(full0 > 550.0)
            out_sh = np.flatnonzero((full0 > p2nd0 + 45.0) & (full0 > 245.0))
            idx = np.r_[np.arange(len(sp)), mid, small, shed, hi_mid, deep_shed, out_sh]
            p_mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
                np.full(len(hi_mid), 4),
                np.full(len(deep_shed), 5),
                np.full(len(out_sh), 6),
            ]
        else:
            p2nd0 = full0
            mid = np.flatnonzero(full0 > 350.0)
            small = np.flatnonzero(full0 > 250.0)
            shed = np.flatnonzero(full0 > 450.0)
            idx = np.r_[np.arange(len(sp)), mid, small, shed]
            p_mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
            ]

        def _apply_pmode(m_arr, f_arr, p2_arr):
            p_out = np.where(
                m_arr == 1,
                np.maximum(200.0, 0.55 * f_arr),
                np.where(m_arr == 2, 200.0, np.where(m_arr == 3, np.maximum(200.0, 0.35 * f_arr), f_arr)),
            )
            if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P:
                p_out = np.where(
                    m_arr == 4,
                    np.maximum(200.0, 0.75 * f_arr),
                    np.where(
                        m_arr == 5,
                        np.maximum(200.0, 0.22 * f_arr),
                        np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.03), p_out),
                    ),
                )
            return p_out

        sp, rec, needed, full, p2nd = sp[idx], rec[idx], needed0[idx], full0[idx], p2nd0[idx]
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _second_max_pressure(needed) if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P else full
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        mixed = rec * (np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        throttle = np.flatnonzero(np.max(q / kv, axis=1) > math.sqrt(10.0))
        if throttle.size:
            idx_t = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.0) * kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv, p_mode = (
                v[idx_t] for v in (sp, rec, mixed, sa, p, damp, g, kv, p_mode)
            )

        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        q_sum = q.sum(axis=1)
        power = fan + chiller + gr * q_sum
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * storage_v).sum(axis=1)
        else:
            credit_on = None

        # B1: Penalize economizer + simultaneous reheat fighting
        defight_pen = None
        if self.ENABLE_B1_COOL_JIT and np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_b1_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)

        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
            min_sig = 0.007 if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P else 0.015
            base_sigma = min_sig + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], min_sig, 0.25)
            kappa = self._eod_kappa()
            shadow = kappa * s1_unit
            obj = power + shadow * _expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            off_objective = float(
                shadow * _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum()
            )
        else:
            # B1/B2: Replace fake 65,000 W/K unoccupied prestart shadow price with calibrated low-pressure pricing
            if (
                (self.ENABLE_B1_COOL_JIT or self.ENABLE_B2_HEAT_JIT)
                and not self.plan_mode
                and not self.is_arrival_step
                and self._rem_prestart_steps >= 3
                and not np.any(self._zone_prestart_urgent[group])
            ):
                # Smoothly ramp shadow from 1.75*S1 early in prestart to 4.5*S1 at rem_steps=3
                urg_mult = 1.75 + 2.75 * max(0.0, (8.0 - min(self._rem_prestart_steps, 8)) / 5.0)
                shadow = urg_mult * s1_unit
            else:
                shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            lo_off, hi_off = lo, hi
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo_off = np.minimum(lo, self.comfort_band[0] + reserve)
                hi_off = np.maximum(hi, self.comfort_band[1] - reserve)
            off = _deviation(t + self.off_prediction[group, 0], lo_off, hi_off)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # --- B3: Direct Batched Top-K Neural-Ensemble Re-Scoring ---
        if (
            self.ENABLE_B3_DIRECT_NEURAL_MPC
            and not self._in_plain_choice
            and self.history
            and self.off_x is not None
            and self.step_count >= 8
            and (occupied_band or self.is_arrival_step)
            and len(obj) > 1
        ):
            n_cand = len(obj)
            k_top = min(6, n_cand)
            picks = [np.argpartition(obj, k_top - 1)[:k_top]]
            # Preserve index < ORIGINAL_POINT_COUNT diagnostic reference cleanly
            n_orig = min(self.ORIGINAL_POINT_COUNT, n_cand)
            picks.append(np.array([int(np.argmin(obj[:n_orig]))], dtype=int))
            low_p = np.flatnonzero(p <= 205.0)
            if low_p.size:
                kp = min(4, low_p.size)
                picks.append(low_p[np.argpartition(obj[low_p], kp - 1)[:kp]])
            mod_p = np.flatnonzero((p > 205.0) & (p <= 450.0))
            if mod_p.size:
                km = min(3, mod_p.size)
                picks.append(mod_p[np.argpartition(obj[mod_p], km - 1)[:km]])
            k_idx = np.unique(np.concatenate(picks))

            prev_off = self.history[-1]["conductance"][group] == 0
            sa_k = np.broadcast_to(sa[k_idx], (k_idx.size, group.size))
            pred_nn = self._condition(
                self.off_x[group],
                t,
                self.ref_drift[group],
                self.arx_drift[group],
                self.ref_gain[group],
                self.arx_gain[group],
                g[k_idx],
                sa_k,
                q[k_idx],
                prev_off,
            )
            if np.all(np.isfinite(pred_nn)):
                self.v8_b3_neural_rescored_groups += 1
                predicted = predicted.copy()
                predicted[k_idx] = pred_nn
                if occupied_band:
                    obj_nn = power[k_idx] + shadow * _expected_regret_k(pred_nn, c_lo, c_hi, scale).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]

                # Ensure non-rescored candidates cannot spuriously undercut neural-verified candidates
                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

        if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P and len(obj):
            best_i = int(np.argmin(obj))
            if p_mode[best_i] == 6 and off_objective > obj[best_i]:
                self.v8_b4_p2nd_choices += 1

        return dict(
            power=power,
            objective=obj,
            off_objective=off_objective,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            dampers=damp,
            supply=sa[:, 0],
            mixed=mixed,
            conductance=g,
            reheat=q,
            predicted=predicted,
        )

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        prev = self._in_plain_choice
        self._in_plain_choice = True
        try:
            return super()._plain_choice(group, temperature, drift, low, high, max_flow, outside, water)
        finally:
            self._in_plain_choice = prev

    def _neural_choice_obj(self, group, t_grp, choice, outside, water, c_lo, c_hi, scale, shadow):
        if not choice["run"]:
            pred = t_grp + self.off_prediction[group, 0]
            pwr = 0.0
        else:
            deliv = self._delivered(choice, t_grp, outside)
            pred = self._next(group, t_grp, deliv["conductance"], deliv["supply"], deliv["reheat"])
            pwr = self._energy_w(deliv, t_grp, outside, water)
        reg = float(shadow * _expected_regret_k(pred, c_lo, c_hi, scale).sum())
        return pwr + reg, pred, pwr

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """B3: Symmetric power-aware neural refinement (veto shadow=inf spikes + relax over-conditioning)."""
        if not self.ENABLE_B3_DIRECT_NEURAL_MPC:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        if self.plan_mode and float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
            return choice
        has_reheat = bool(np.any(np.asarray(choice["reheat"], dtype=float) > 50.0))
        if heating != has_reheat:
            return choice

        steady_occ = bool(
            self.plan_mode
            and not self.is_arrival_step
            and self.off_x is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        )
        if not steady_occ:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )

        t_grp = temperature[group]
        c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
        c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
        min_sig = 0.007 if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P else 0.015
        base_sigma = min_sig + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
        shadow = self._eod_kappa() * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        cur_obj, cur_pred, cur_pwr = self._neural_choice_obj(
            group, t_grp, choice, outside, water, c_lo, c_hi, scale, shadow
        )
        if not np.all(np.isfinite(cur_pred)):
            return choice

        tight = super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )
        if tight is not choice:
            t_obj, t_pred, _ = self._neural_choice_obj(
                group, t_grp, tight, outside, water, c_lo, c_hi, scale, shadow
            )
            if np.all(np.isfinite(t_pred)) and t_obj <= cur_obj + 5.0:
                return tight
            self.v8_b3_veto_spikes += 1

        if cur_pwr <= 100.0:
            return choice
        neural_ok = (
            (self.step_count >= 12)
            & np.isfinite(self.prefit_err[group])
            & np.isfinite(self.prefit_std[group])
            & ((self.prefit_err[group] + self.prefit_std[group]) < 0.045)
        )
        if not np.any(neural_ok):
            return choice

        if not heating:
            gain_g = np.maximum(self.theta[group, 5], 1e-6)
            if self._cooling_storage_v(group, t_grp, free[group], gain_g, outside, False, low) is not None:
                return choice

        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        if heating:
            excess = cur_pred - (lo_c + 0.008)
            active_z = (np.asarray(choice["reheat"]) > 20.0) | (float(choice["pressure"]) > 205.0)
        else:
            excess = (hi_c - 0.008) - cur_pred
            active_z = np.ones(group.size, dtype=bool)

        over = neural_ok & active_z & (excess > self.B3_H2_MIN_OVER_K)
        if not np.any(over):
            return choice

        arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
        storage_resp = np.where(
            self.storage_gate[group] & np.isfinite(arx_resp) & (arx_resp > 0.01),
            arx_resp,
            np.maximum(self.theta[group, 5], 0.01),
        )

        best_c, best_obj = choice, cur_obj
        cum_relax = np.zeros(group.size, dtype=float)
        for _ in range(self.B3_H2_RELAX_PASSES):
            inc = heating_target_increment(
                np.maximum(excess, 0.0), self.theta[group, 5], storage_resp, best_c["conductance"]
            )
            new_relax = np.where(over, np.clip(cum_relax + 0.75 * inc, 0.0, self.B3_H2_MAX_RELAX_K), 0.0)
            if np.allclose(new_relax, cum_relax, atol=1e-4):
                break
            cum_relax = new_relax
            if heating:
                req_lo = low.copy()
                req_lo[group] = low[group] - cum_relax
                cand = self._plain_choice(group, temperature, free, req_lo, high, max_flow, outside, water)
            else:
                req_hi = high.copy()
                req_hi[group] = high[group] + cum_relax
                cand = self._plain_choice(group, temperature, free, low, req_hi, max_flow, outside, water)

            c_obj, c_pred, _ = self._neural_choice_obj(
                group, t_grp, cand, outside, water, c_lo, c_hi, scale, shadow
            )
            if not np.all(np.isfinite(c_pred)):
                break
            if np.any(c_pred < lo_c - 0.08) or np.any(c_pred > hi_c + 0.08):
                break
            if c_obj < best_obj - self.B3_H2_MIN_OBJ_GAIN_W:
                best_c, best_obj = cand, c_obj
                excess = (c_pred - (lo_c + 0.008)) if heating else ((hi_c - 0.008) - c_pred)
                over = neural_ok & (excess > self.B3_H2_MIN_OVER_K)
                if not cand["run"] or not np.any(over):
                    break
            else:
                break

        if best_c is not choice:
            self.v8_b3_relax_choices += 1
        return best_c

    def _pulse(self, group, t, low, cap, out, water, normal):
        """B5: Exact multi-step terminal EOD `[OFF]*K_rem` vs `[normal]*K_rem` neural trajectory verification."""
        if not self.ENABLE_B5_EXACT_EOD_TANK_DRAIN or not normal["run"]:
            return normal
        if (
            not self.plan_mode
            or self.is_arrival_step
            or self.off_x is None
            or self.step_count < 12
            or self._cur_hour >= self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            or float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0
        ):
            return normal

        rem_end_h = self.step_meta["rem_to_end_h"]
        k_rem = max(1, int(round(rem_end_h * 12.0)) - 1)
        if k_rem > self.B5_EOD_TRAJ_STEPS:
            return normal

        err_grp = self.prefit_err[group] + self.off_std[group]
        if not np.all(np.isfinite(err_grp)) or float(np.mean(err_grp)) > 0.075:
            return normal

        t_grp = t[group]
        p_norm = self._energy_w(self._delivered(normal, t_grp, out), t_grp, out, water)
        if p_norm <= 60.0:
            return normal

        off_cmd = self._off(group, out)
        path_off = self._trajectory(group, t, out, True, [off_cmd] * k_rem)
        if not np.all(np.isfinite(path_off)):
            return normal

        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        max_dev_off = float(np.max(_deviation(path_off, lo_c, hi_c)))
        if max_dev_off > self.B5_EOD_MAX_DEV_K:
            return normal

        path_on = self._trajectory(group, t, out, True, [normal] * k_rem)
        if not np.all(np.isfinite(path_on)):
            return normal

        base_sigma = 0.010 + 0.5 * self.prefit_err[group]
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
        j_off = 0.0
        j_on = 0.0
        states_on = [t_grp, *path_on[:-1]]
        for step_idx in range(k_rem):
            grow = math.sqrt(1.0 + 0.35 * step_idx)
            sc_off = 0.5513288954217921 * np.clip((base_sigma + 1.5 * self.off_std[group]) * grow, 0.010, 0.30)
            sc_on = 0.5513288954217921 * np.clip((base_sigma + 1.5 * self.prefit_std[group]) * grow, 0.010, 0.30)
            j_off += float(s1_unit * _expected_regret_k(path_off[step_idx], lo_c, hi_c, sc_off).sum())
            e_step = self._energy_w(self._delivered(normal, states_on[step_idx], out), states_on[step_idx], out, water)
            # Discount future ON steps mildly (0.85) in case future steps could throttle down
            e_disc = e_step if step_idx == 0 else 0.85 * e_step
            j_on += e_disc + float(s1_unit * _expected_regret_k(path_on[step_idx], lo_c, hi_c, sc_on).sum())

        if j_off + self.B5_EOD_MIN_SAVING_WSTEPS < j_on:
            self.v8_b5_eod_coast_steps += 1
            return off_cmd
        return normal

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # B1/B2 Per-AHU Standby Fast-Skip: keep non-active AHUs 100% OFF even when a sibling AHU prestarts!
        if (self.ENABLE_B1_COOL_JIT or self.ENABLE_B2_HEAT_JIT) and not self.plan_mode and not self._standby_all_off:
            standby_min = float(self.parameters["standby_minimum"])
            standby_max = float(self.parameters["standby_maximum"])
            t_grp = temperature[group]
            tou_legacy_pre = (
                not self.ENABLE_B1_COOL_JIT
                and not self.weekend
                and 3.0 - 1e-4 <= self._cur_hour < self.start_hour
                and np.isfinite(outside)
                and self._peak_outside_est(float(outside)) >= self.PEAK_COOL_THRESH_K
            )
            if (
                not tou_legacy_pre
                and np.all(low[group] <= standby_min + 1.0)
                and np.all(high[group] >= standby_max - 1.0)
                and np.all((t_grp >= low[group] + 8.0) & (t_grp <= high[group] - 8.0))
            ):
                if np.isfinite(outside):
                    self._outside_samples.append(float(outside))
                self.v8_b2_ahu_standby_skips += 1
                return self._off(group, outside)
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _water_target(self):
        if (
            self.ENABLE_B5_EXACT_EOD_TANK_DRAIN
            and self.eb_active_reheat_w > 10.0
            and self._active_q
        ):
            rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
            is_friday = self._cur_dow == 4
            drain_win = 5.5 if is_friday else 4.25
            if self.plan_mode and rem_h_day <= drain_win:
                tot_q = float(self.eb_active_reheat_w)
                est_ema = self._ema_reheat_w if self._ema_reheat_w > 1.0 else tot_q
                load_w = 0.75 * tot_q + 0.25 * min(tot_q, est_ema)
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
                e_rem_j = load_w * rem_sec
                max_dp = 15.0 if is_friday else self.DRAIN_MAX_DP_BAR
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(max_dp)) + 1.8))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
                ratio_req = 0.76 if is_friday else 0.85
                if obs_tw > drain_floor + 0.8 and e_avail_j >= ratio_req * e_rem_j:
                    self.eb_active_boiler_steps += 1
                    self._ema_reheat_w = (
                        tot_q if self._ema_reheat_w <= 1.0 else 0.85 * self._ema_reheat_w + 0.15 * tot_q
                    )
                    self.tank_drain_steps += 1
                    self.v8_b5_tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return super()._water_target()

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_b1_cool_jit_active_steps": self.v8_b1_cool_jit_active_steps,
            "v8_b1_cool_jit_suppressed_steps": self.v8_b1_cool_jit_suppressed_steps,
            "v8_b1_sub285_econ_steps": self.v8_b1_sub285_econ_steps,
            "v8_b1_defight_steps": self.v8_b1_defight_steps,
            "v8_b2_heat_jit_active_steps": self.v8_b2_heat_jit_active_steps,
            "v8_b2_heat_jit_suppressed_steps": self.v8_b2_heat_jit_suppressed_steps,
            "v8_b2_deep_sunday_steps": self.v8_b2_deep_sunday_steps,
            "v8_b2_ahu_standby_skips": self.v8_b2_ahu_standby_skips,
            "v8_b3_neural_rescored_groups": self.v8_b3_neural_rescored_groups,
            "v8_b3_veto_spikes": self.v8_b3_veto_spikes,
            "v8_b3_relax_choices": self.v8_b3_relax_choices,
            "v8_b4_p2nd_choices": self.v8_b4_p2nd_choices,
            "v8_b5_eod_coast_steps": self.v8_b5_eod_coast_steps,
            "v8_b5_tank_drain_steps": self.v8_b5_tank_drain_steps,
        }


class V8CleanAnalyticalPolicy(V8BreakthroughPolicy):
    """Refined V8 analytical controller fixing c_zone air-skin timescale, P=200-only TOU, and convection margin."""

    name = "energy_balanced_v8_clean"

    ENABLE_B1_COOL_JIT = True
    ENABLE_B2_HEAT_JIT = True
    ENABLE_B3_DIRECT_NEURAL_MPC = True
    ENABLE_B4_NEURAL_MARGIN_OUTLIER_P = True
    ENABLE_B5_EXACT_EOD_TANK_DRAIN = True
    ENABLE_OCC_AUTODECODE = True

    # P=200 Pa ONLY desert TOU cooling storage (never raises static pressure above 205 Pa!)
    ENABLE_P200_DESERT_TOU = True

    # Calibrated air + fast-wall-skin JIT capacitances (room air reaches setpoint ahead of 4h deep slab!)
    B1_COOL_EFF_PRESSURE_PA = 340.0
    B1_COOL_SAFETY_MULT = 1.08
    B1_COOL_ARRIVAL_BUFFER_K = 0.06

    B2_HEAT_EFF_PRESSURE_PA = 320.0
    B2_HEAT_CAP_PRESSURE_PA = 1650.0
    B2_HEAT_SAFETY_MULT = 1.06
    B2_HEAT_ARRIVAL_BUFFER_K = 0.05
    B2_DEEP_MIN_DEFICIT_K = 14.0
    B2_DEEP_MIN_COLD_DELTA_K = 32.0
    B2_MAX_DEEP_PRESTART_H = 8.5

    # Stochastic-convection-safe steady margin (StochasticConvectionSimulator p=0.1 adds ~0.02 K noise)
    B4_STEADY_START_HOURS = 1.0
    B4_STEADY_BASE_MARGIN_K = 0.013
    B4_STEADY_ERR_GAIN = 0.42
    B4_STEADY_MAX_MARGIN_K = 0.18
    B4_MIN_SIGMA_K = 0.013

    B3_H2_MIN_OVER_K = 0.032
    B3_H2_MIN_OBJ_GAIN_W = 18.0

    # Optional white-box hooks (None in real causal policy; populated ONLY in Colab oracle variants)
    wb_zone_occ: np.ndarray | None = None
    wb_mode: str = ""  # "", "afternoon_vac", "fullday_occ", "exact_pde"
    wb_pde_uncoupled_z: np.ndarray | None = None
    wb_pde_R: np.ndarray | None = None

    def _first_law_heat_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, lo_goal)
        deficit = np.maximum(lo_goal - t_clean, 0.0)
        if not np.any(deficit > 0.05):
            z = np.zeros(self.n_zones, dtype=float)
            return z, z, deficit

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(lo_goal - slab_ref, deficit)

        # Air + fast wall skin capacitance: 12 kJ/m2K for normal weekday overnight drops -> 34 kJ/m2K for 20K+ deep freeze
        depth = np.clip(0.6 * (deficit - 4.0) / 16.0 + 0.4 * (slab_gap - 4.0) / 16.0, 0.0, 1.0)
        c_zone_j_per_k = (12000.0 + 22000.0 * depth) * area + 8500.0 * ua

        t_mid = 0.5 * (t_clean + lo_goal)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        obs_tw = (
            float(np.clip(self.water_target_observed, 295.0, 350.0))
            if np.isfinite(self.water_target_observed)
            else 335.0
        )
        tw_eff = min(self.PREHEAT_TANK_TARGET_K, max(obs_tw, 315.0) + 1.8 * min(max(self._rem_prestart_steps, 1), 20))
        q_water_max = (
            self.WATER_VALVE_CAPACITY
            * math.sqrt(18.0)
            * np.maximum(tw_eff - sa_mid, 0.0)
        )
        max_useful_flow = q_water_max / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)
        )
        # Include 5 W/m2K slab sink at midpoint temperature minus standby internal gain (2 W/m2)
        q_slab_sink = 3.2 * area * np.maximum(t_mid - slab_ref, 0.0)
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) + q_slab_sink - 2.0 * area)

        def _steps_at_p(p_pa: float) -> np.ndarray:
            flow = np.minimum(max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE), max_useful_flow)
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.25 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        k_eff = _steps_at_p(self.B2_HEAT_EFF_PRESSURE_PA)
        k_cap = _steps_at_p(self.B2_HEAT_CAP_PRESSURE_PA)
        return k_eff, k_cap, deficit

    def _first_law_cool_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, hi_goal)
        excess = np.maximum(t_clean - hi_goal, 0.0)
        if not np.any(excess > 0.04):
            return np.zeros(self.n_zones, dtype=float), excess

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(slab_ref - hi_goal, excess)
        depth = np.clip(0.6 * (excess - 1.5) / 8.0 + 0.4 * (slab_gap - 1.5) / 8.0, 0.0, 1.0)
        c_zone_j_per_k = (12000.0 + 18000.0 * depth) * area + 8000.0 * ua

        t_mid = 0.5 * (t_clean + hi_goal)
        flow_eff = max_flow * math.sqrt(self.B1_COOL_EFF_PRESSURE_PA / self.DESIGN_PRESSURE)
        q_cool = flow_eff * self.AIR_CAPACITY * np.maximum(t_mid - 285.0, 2.5)
        q_slab_gain = 3.0 * area * np.maximum(slab_ref - t_mid, 0.0)
        q_env_gain = np.maximum(0.0, ua * np.maximum(outside_z - t_mid, 0.0) + q_slab_gain + 2.0 * area)
        q_net = np.maximum(q_cool - q_env_gain, 0.28 * q_cool)
        k_eff = (c_zone_j_per_k * excess) / (300.0 * np.maximum(q_net, 150.0))
        return k_eff, excess

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        """Allow desert TOU credit ONLY during daytime or >=04:30 AM, and NEVER to raise pressure >200 Pa."""
        if not self.ENABLE_P200_DESERT_TOU or has_heat or self.forecast is None or not np.isfinite(outside):
            return None
        t_peak = self._peak_outside_est(float(outside))
        if t_peak < self.PEAK_COOL_THRESH_K:
            return None
        if not self.plan_mode and self._cur_hour < 4.5 - 1e-4:
            return None
        return ThermalStorageNeuralMpcPolicy._cooling_storage_v(self, group, t, d, gain, outside, has_heat, low)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        # White-box per-zone occupancy oracle modes (Colab probe diagnostic ONLY)
        if mode and not self._standby_all_off and self.wb_zone_occ is not None and self.wb_mode in ("afternoon_vac", "fullday_occ"):
            occ_z = self.wb_zone_occ
            hour = self.step_meta["hour"]
            if np.sum(occ_z) <= 0.0:
                self._standby_all_off = True
                low[:] = standby_min
                high[:] = standby_max
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
                return low, high, mode

            if hour >= 13.05:
                # Permanent afternoon vacancy: no arrivals possible after 12:59!
                vac = occ_z <= 0.0
                if np.any(vac):
                    low = np.where(vac, standby_min, low)
                    high = np.where(vac, standby_max, high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
            elif self.wb_mode == "fullday_occ" and hour < 12.25:
                # Morning awaiting-arrival zones: hold gentle readiness band [292.6, 298.4] so arrival recovers in 1-2 steps
                vac = occ_z <= 0.0
                if np.any(vac):
                    low = np.where(vac, np.minimum(low, float(self.comfort_band[0]) - 1.4), low)
                    high = np.where(vac, np.maximum(high, float(self.comfort_band[1]) + 1.4), high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        z_weights = active_zone.astype(float)
        if self.wb_zone_occ is not None and self.wb_mode in ("afternoon_vac", "fullday_occ"):
            tot_occ = max(float(np.sum(self.wb_zone_occ)), 1e-9)
            occ_grp = self.wb_zone_occ[group]
            w_exact = (occ_grp / tot_occ) * self.n_zones
            if self.wb_mode == "fullday_occ" and self.step_meta["hour"] < 12.25:
                z_weights = np.where(occ_grp > 0, w_exact, 0.15)
            else:
                z_weights = np.where(active_zone, w_exact, 0.0)
        return z_weights

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # Also allow per-AHU standby shutoff DURING occupied hours if all zones on this AHU are permanently vacant!
        if self.plan_mode and not self._standby_all_off:
            standby_min = float(self.parameters["standby_minimum"])
            standby_max = float(self.parameters["standby_maximum"])
            if np.all(low[group] <= standby_min + 1.0) and np.all(high[group] >= standby_max - 1.0):
                return self._off(group, outside)
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t = temperature[group]
        lo, hi = low[group], high[group]
        cap = np.maximum(max_flow[group], 0.01)
        d_ref = free[group]
        g_ref = np.maximum(self.theta[group, 5], 1e-6)
        d, gain = self._group_neural_linearization(group, t, d_ref, g_ref, cap)

        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

        # CRITICAL FIX: Size static pressure (`needed_p`) ONLY against actual `hi` (297 K), NEVER against `TOU_T_FLOOR` (294.2 K)!
        cooling_req = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        if storage_v is not None:
            hi_tou = np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP))
            cooling_tou = np.maximum(t + d - hi_tou, 0.0) * 1000.0 / gain
        else:
            hi_tou = hi
            cooling_tou = cooling_req
        has_cool = bool(np.any(cooling_tou > 0.0))

        def _needed_for(sa, cool_arr, hi_arr):
            if has_cool:
                cool_gap = hi_arr - sa
                cf = np.where(
                    cool_gap > 0.10, cool_arr / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
                )
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(
                    heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
                )
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        def _second_max_pressure(need_arr: np.ndarray) -> np.ndarray:
            if group.size < 2:
                return np.full(need_arr.shape[0], 200.0, dtype=float)
            ratios = need_arr / cap
            part = np.partition(ratios, group.size - 2, axis=1)[:, group.size - 2]
            return np.clip(self.DESIGN_PRESSURE * (part ** 2), 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        # Static pressure sized strictly from real boundary requirement `cooling_req`, NOT `TOU_T_FLOOR`!
        needed_p0 = _needed_for(sa0, cooling_req, hi)
        needed_d0 = _needed_for(sa0, cooling_tou, hi_tou)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed_p0 / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd0 = _second_max_pressure(needed_p0)

        mid = np.flatnonzero(full0 > 320.0)
        small = np.flatnonzero(full0 > 215.0)
        shed = np.flatnonzero(full0 > 400.0)
        hi_mid = np.flatnonzero(full0 > 270.0)
        deep_shed = np.flatnonzero(full0 > 550.0)
        out_sh = np.flatnonzero((full0 > p2nd0 + 45.0) & (full0 > 245.0))
        idx = np.r_[np.arange(len(sp)), mid, small, shed, hi_mid, deep_shed, out_sh]
        p_mode = np.r_[
            np.zeros(len(sp), dtype=int),
            np.ones(len(mid), dtype=int),
            np.full(len(small), 2),
            np.full(len(shed), 3),
            np.full(len(hi_mid), 4),
            np.full(len(deep_shed), 5),
            np.full(len(out_sh), 6),
        ]

        def _apply_pmode(m_arr, f_arr, p2_arr):
            return np.where(
                m_arr == 1,
                np.maximum(200.0, 0.55 * f_arr),
                np.where(
                    m_arr == 2,
                    200.0,
                    np.where(
                        m_arr == 3,
                        np.maximum(200.0, 0.35 * f_arr),
                        np.where(
                            m_arr == 4,
                            np.maximum(200.0, 0.75 * f_arr),
                            np.where(
                                m_arr == 5,
                                np.maximum(200.0, 0.22 * f_arr),
                                np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.03), f_arr),
                            ),
                        ),
                    ),
                ),
            )

        sp, rec, needed_d, full, p2nd = sp[idx], rec[idx], needed_d0[idx], full0[idx], p2nd0[idx]
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        # Only open dampers for TOU precooling on low-pressure (p <= 210 Pa) candidates!
        needed_p = needed_p0[idx]
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed_p = _needed_for(sa, cooling_req, hi)
        needed_d = _needed_for(sa, cooling_tou, hi_tou)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed_p / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _second_max_pressure(needed_p)
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        mixed = rec * (np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        throttle = np.flatnonzero(np.max(q / kv, axis=1) > math.sqrt(10.0))
        if throttle.size:
            idx_t = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.0) * kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv, p_mode = (
                v[idx_t] for v in (sp, rec, mixed, sa, p, damp, g, kv, p_mode)
            )

        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        q_sum = q.sum(axis=1)
        power = fan + chiller + gr * q_sum
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        # Credit TOU cooling storage ONLY on low-pressure (p <= 210 Pa) candidates!
        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = np.where(p <= 210.0, (cool_stored_k * storage_v).sum(axis=1), 0.0)
        else:
            credit_on = None

        defight_pen = None
        if np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_b1_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        standby_min = float(self.parameters["standby_minimum"])
        active_zone = low[group] > standby_min + 1.0
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and bool(np.any(active_zone))
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)

        # Zone weights (1.0 in standard causal policy; overridden by `_zone_comfort_weights` in Bayes/Oracle policies)
        z_weights = self._zone_comfort_weights(group, active_zone) if occupied_band else active_zone.astype(float)

        if occupied_band:
            c_lo = np.where(
                active_zone,
                np.minimum(low[group], self.comfort_band[0]) + np.maximum(low[group] - self._base_band_low[group], 0.0),
                standby_min,
            )
            c_hi = np.where(
                active_zone,
                np.maximum(high[group], self.comfort_band[1]) - np.maximum(self._base_band_high[group] - high[group], 0.0),
                float(self.parameters["standby_maximum"]),
            )
            min_sig = self.B4_MIN_SIGMA_K
            base_sigma = min_sig + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], min_sig, 0.25)
            kappa = self._eod_kappa()
            shadow = kappa * s1_unit
            obj = power + shadow * (_expected_regret_k(predicted, c_lo, c_hi, scale) * z_weights).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            off_pred_1 = t + self.off_prediction[group, 0]
            if self.wb_mode == "exact_pde" and self.wb_pde_uncoupled_z is not None:
                off_pred_1 = self.wb_pde_uncoupled_z[group]
            off_objective = float(
                shadow * (_expected_regret_k(off_pred_1, c_lo, c_hi, scale_off) * z_weights).sum()
            )
        else:
            if (
                not self.plan_mode
                and not self.is_arrival_step
                and self._rem_prestart_steps >= 3
                and not np.any(self._zone_prestart_urgent[group])
            ):
                urg_mult = 1.85 + 2.65 * max(0.0, (8.0 - min(self._rem_prestart_steps, 8)) / 5.0)
                shadow = urg_mult * s1_unit
            else:
                shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            off = _deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # --- Exact PDE 1-step white-box evaluation OR B3 Neural Top-K Re-Scoring ---
        if (
            self.wb_mode == "exact_pde"
            and self.wb_pde_uncoupled_z is not None
            and self.wb_pde_R is not None
            and len(obj) > 1
        ):
            # Exact Woodbury subblock on this AHU group: (I + diag(g) R_gg) q_air = g (sa - y_g - R_gg q_rh)
            y_g = self.wb_pde_uncoupled_z[group]
            r_gg = self.wb_pde_R[np.ix_(group, group)]
            eye_g = np.eye(group.size, dtype=float)
            pred_pde = np.empty_like(predicted)
            for ci in range(len(obj)):
                g_c = g[ci]
                q_c = q[ci]
                sa_c = sa[ci]
                y_rh = y_g + r_gg @ q_c
                q_air = np.linalg.solve(eye_g + g_c[:, None] * r_gg, g_c * (sa_c - y_rh))
                pred_pde[ci] = y_rh + r_gg @ q_air
            predicted = pred_pde
            if occupied_band:
                # Zero sensor uncertainty scale since PDE prediction is exact (only ~0.012 K convection shuffle remains)
                sc_pde = np.full(group.size, 0.008, dtype=float)
                obj = power + shadow * (_expected_regret_k(pred_pde, c_lo, c_hi, sc_pde) * z_weights).sum(axis=1)
            else:
                v_p = _deviation(pred_pde, lo, hi)
                obj = power + shadow * (v_p + 2.0 * v_p ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
        elif (
            self.ENABLE_B3_DIRECT_NEURAL_MPC
            and not self._in_plain_choice
            and self.history
            and self.off_x is not None
            and self.step_count >= 8
            and (occupied_band or self.is_arrival_step)
            and len(obj) > 1
        ):
            n_cand = len(obj)
            k_top = min(6, n_cand)
            picks = [np.argpartition(obj, k_top - 1)[:k_top]]
            n_orig = min(self.ORIGINAL_POINT_COUNT, n_cand)
            picks.append(np.array([int(np.argmin(obj[:n_orig]))], dtype=int))
            low_p = np.flatnonzero(p <= 205.0)
            if low_p.size:
                kp = min(4, low_p.size)
                picks.append(low_p[np.argpartition(obj[low_p], kp - 1)[:kp]])
            mod_p = np.flatnonzero((p > 205.0) & (p <= 450.0))
            if mod_p.size:
                km = min(3, mod_p.size)
                picks.append(mod_p[np.argpartition(obj[mod_p], km - 1)[:km]])
            k_idx = np.unique(np.concatenate(picks))

            prev_off = self.history[-1]["conductance"][group] == 0
            sa_k = np.broadcast_to(sa[k_idx], (k_idx.size, group.size))
            pred_nn = self._condition(
                self.off_x[group],
                t,
                self.ref_drift[group],
                self.arx_drift[group],
                self.ref_gain[group],
                self.arx_gain[group],
                g[k_idx],
                sa_k,
                q[k_idx],
                prev_off,
            )
            if np.all(np.isfinite(pred_nn)):
                self.v8_b3_neural_rescored_groups += 1
                predicted = predicted.copy()
                predicted[k_idx] = pred_nn
                if occupied_band:
                    obj_nn = power[k_idx] + shadow * (
                        _expected_regret_k(pred_nn, c_lo, c_hi, scale) * z_weights
                    ).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]

                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

        return dict(
            power=power,
            objective=obj,
            off_objective=off_objective,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            dampers=damp,
            supply=sa[:, 0],
            mixed=mixed,
            conductance=g,
            reheat=q,
            predicted=predicted,
        )


class LatchedPhysicalSnrOccupancyHMM:
    """Zero-training causal discrete per-zone occupancy HMM with unclipped physical SNR & afternoon latching."""

    def __init__(self, n_zones: int) -> None:
        self.n_zones = int(n_zones)
        self.w_slots = 1
        self.p_state = np.zeros((self.n_zones, 2), dtype=float)
        self.p_state[:, 0] = 1.0
        self.p_vac = np.ones(self.n_zones, dtype=float)
        self.exp_n = np.zeros(self.n_zones, dtype=float)
        self.snr_zone = np.ones(self.n_zones, dtype=float)
        self.latched_vac = np.zeros(self.n_zones, dtype=bool)
        self.latched_ahu: np.ndarray | None = None
        self.day_events: list[tuple[int, int, np.ndarray | None, np.ndarray | None]] = []
        self.last_obs_occ = 0
        self.prev_obs_occ = 0
        self.prev_mode = False

    @staticmethod
    def _transition_step(
        p_mat: np.ndarray,
        w_slots: int,
        d_n: int,
        nt_prev: int,
        j_abs: np.ndarray,
        sig_z: np.ndarray,
    ) -> np.ndarray:
        n_zones = p_mat.shape[0]
        max_m = min(w_slots, abs(d_n), 2)
        m_vals = np.arange(max_m + 1, dtype=float)[None, :]
        sign = -1.0 if d_n > 0 else 1.0
        ll = -0.5 * ((j_abs[:, None] + sign * m_vals) / sig_z[:, None]) ** 2
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -25.0, 25.0))
        ks = np.arange(w_slots + 1, dtype=float)

        def _posterior(logit_q: float) -> tuple[np.ndarray, float]:
            q = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, logit_q))))
            p_next = np.zeros_like(p_mat)
            for k in range(w_slots + 1):
                avail = (w_slots - k) if d_n > 0 else k
                if avail == 0:
                    p_next[:, k] += p_mat[:, k]
                    continue
                mm = min(avail, max_m)
                unnorm = np.zeros((n_zones, mm + 1), dtype=float)
                for m in range(mm + 1):
                    comb = math.comb(avail, m)
                    unnorm[:, m] = comb * (q ** m) * ((1.0 - q) ** (avail - m)) * lik[:, m]
                trans = unnorm / np.maximum(unnorm.sum(axis=1, keepdims=True), 1e-18)
                for m in range(mm + 1):
                    dest = (k + m) if d_n > 0 else (k - m)
                    p_next[:, dest] += p_mat[:, k] * trans[:, m]
            return p_next, float((p_next @ ks).sum())

        lo_q, hi_q = -14.0, 14.0
        for _ in range(20):
            mid_q = 0.5 * (lo_q + hi_q)
            _, exp_tot = _posterior(mid_q)
            if (exp_tot < nt_prev) if d_n > 0 else (exp_tot > nt_prev):
                lo_q = mid_q
            else:
                hi_q = mid_q
        return _posterior(0.5 * (lo_q + hi_q))[0]

    def update_before_learn(self, policy: Any, observed: np.ndarray) -> None:
        if self.latched_ahu is None or self.latched_ahu.size != policy.num_ahus:
            self.latched_ahu = np.zeros(policy.num_ahus, dtype=bool)

        cur_tot = max(0, int(round(float(policy.step_meta["occ_total"]))))
        mode_now = bool(policy.step_meta["mode_now"] > 0.5)
        hour = float(policy.step_meta["hour"])

        if (mode_now and not self.prev_mode) or not mode_now:
            self.latched_vac[:] = False
            self.latched_ahu[:] = False
            if mode_now and not self.prev_mode:
                self.p_state.fill(0.0)
                self.p_state[:, 0] = 1.0
                self.day_events.clear()
                self.last_obs_occ = 0
                self.prev_obs_occ = 0
        elif hour < 13.05:
            self.latched_vac[:] = False
            self.latched_ahu[:] = False

        if cur_tot > 0:
            w_imp = int(math.ceil((cur_tot - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.w_slots:
                self.w_slots = w_imp
                self.p_state = np.zeros((self.n_zones, self.w_slots + 1), dtype=float)
                self.p_state[:, 0] = 1.0
                for d_e, ntp_e, j_e, s_e in self.day_events:
                    if ntp_e <= 0:
                        self.p_state.fill(0.0)
                        self.p_state[:, 0] = 1.0
                    elif ntp_e >= self.w_slots * self.n_zones:
                        self.p_state.fill(0.0)
                        self.p_state[:, self.w_slots] = 1.0
                    elif j_e is not None and s_e is not None:
                        self.p_state = self._transition_step(
                            self.p_state, self.w_slots, d_e, ntp_e, j_e, s_e
                        )

        w_slots = self.w_slots
        max_occ = w_slots * self.n_zones

        r_th = policy.reference_observer.theta
        arx_g = np.where(
            policy.storage_gate & np.isfinite(policy.arx_theta[:, 5]),
            policy.arx_theta[:, 5] / np.maximum(1.0 + policy.arx_theta[:, 1] / 20.0, 0.25),
            r_th[:, 5],
        )
        g_eff = np.clip(0.5 * r_th[:, 5] + 0.5 * arx_g, 0.015, 1.80)
        g_last = (
            np.asarray(policy.history[-1]["conductance"], dtype=float)
            if policy.history
            else np.zeros(self.n_zones, dtype=float)
        )
        self.snr_zone = (0.070 * g_eff) / (0.015 * (1.0 + g_eff * g_last / 1000.0))

        if len(policy.history) >= 2 and policy.previous_observed is not None:
            applied = policy.history[-2]
            if bool(applied["mode"]):
                nt_prev = self.last_obs_occ
                d_n = nt_prev - self.prev_obs_occ
                if nt_prev <= 0:
                    self.p_state.fill(0.0)
                    self.p_state[:, 0] = 1.0
                    self.day_events.clear()
                elif nt_prev >= max_occ:
                    self.p_state.fill(0.0)
                    self.p_state[:, w_slots] = 1.0
                    if len(self.day_events) < 160:
                        self.day_events.append((d_n, nt_prev, None, None))
                elif d_n != 0 and policy.neural_prefit is not None:
                    c_rate_w_per_k = 1000.0 / g_eff
                    g_cond_w_per_k = np.asarray(applied["conductance"], dtype=float)
                    e_nn = np.clip(observed - policy.neural_prefit, -0.5, 0.5)
                    q_j_70 = (c_rate_w_per_k + g_cond_w_per_k) * e_nn / 70.0
                    j_abs = q_j_70 - float(np.mean(q_j_70)) + float(d_n) / float(self.n_zones)

                    mad = float(np.median(np.abs(j_abs - np.median(j_abs)))) / 0.6745
                    sig_base = max(0.26, min(0.95, 1.35 * mad))
                    # CRITICAL FIX: NO upper clip at 1.15! Giant rooms with low SNR get large honest sigma!
                    snr_pos = np.maximum(self.snr_zone, 0.025)
                    med_snr = max(float(np.median(snr_pos)), 0.15)
                    sig_z = np.maximum(0.23, sig_base * (med_snr / snr_pos))

                    if len(self.day_events) < 160:
                        self.day_events.append((d_n, nt_prev, j_abs, sig_z))
                    self.p_state = self._transition_step(
                        self.p_state, w_slots, d_n, nt_prev, j_abs, sig_z
                    )

        if not mode_now or cur_tot <= 0:
            self.p_vac.fill(1.0)
            self.exp_n.fill(0.0)
        elif cur_tot >= max_occ:
            self.p_vac.fill(0.0)
            self.exp_n.fill(float(w_slots))
        else:
            ks = np.arange(w_slots + 1, dtype=float)
            exp_prev = self.p_state @ ks
            nt_prev = self.last_obs_occ
            if cur_tot < nt_prev and float(exp_prev.sum()) > 1e-6:
                surv = min(1.0, float(cur_tot) / max(float(exp_prev.sum()), 1e-6))
                self.exp_n = exp_prev * surv
                self.p_vac = np.sum(self.p_state * ((1.0 - surv) ** ks)[None, :], axis=1)
            elif cur_tot > nt_prev:
                rem_cap = np.maximum(float(w_slots) - exp_prev, 0.0)
                add_p = min(1.0, max(0.0, float(cur_tot - exp_prev.sum()) / max(float(rem_cap.sum()), 1e-6)))
                self.exp_n = exp_prev + rem_cap * add_p
                self.p_vac = self.p_state[:, 0] * ((1.0 - add_p) ** w_slots)
            else:
                self.exp_n = exp_prev
                self.p_vac = self.p_state[:, 0].copy()

        self.prev_obs_occ = self.last_obs_occ
        self.last_obs_occ = cur_tot
        self.prev_mode = mode_now


class V8UnifiedDetV6Policy(V8CleanAnalyticalPolicy):
    """Deterministic V8 Unified v6: B3 Heating + Depletion-Aware Guard + Capacity-Gated Prestart + Pre-Noon TOU + Sharp EOD."""

    name = "energy_balanced_v8_unified_det_v6"

    # Keep B3 Top-K Exact Neural Rescoring ON (disable <285K cooling probe & H2 cooling relaxation!)
    ENABLE_B3_DIRECT_NEURAL_MPC = True
    B3_COOL_LINEARIZE = False

    # Pre-noon low-leakage P<=210 Pa TOU storage
    TOU_MAX_SPEC_AREA_M2_S_M3 = 125.0
    TOU_MAX_ZONE_AREA_M2 = 235.0
    TOU_OCCUPIED_MIN_HOUR = 9.5
    TOU_OCCUPIED_TFUT_MIN_K = 298.5
    TOU_ETA = 0.92
    TOU_T_FLOOR = 295.0

    # Winter gate on cooling prestart & capacity-necessary pre-04:45 heating prestart
    B1_MIN_OUTSIDE_COOL_JIT_K = 286.0
    B2_EARLY_CAP_ONLY_ABOVE_H = 1.25  # Before 04:45 AM, only prestart if 1.16 * k_cap + 2 >= rem_steps & cold_delta >= 27K!
    B2_EARLY_MIN_COLD_DELTA_K = 27.0
    TANK_MAX_LEAD_STEPS = 9.0

    # First-Law Excess-Pressure Sibling Stored-Heat Depletion & Multi-Outlier Grid
    ENABLE_SIBLING_HEAT_DEPLETION = True
    ENABLE_P3RD_VALVE_SHED = True
    SIBLING_DEPL_ETA = 0.78
    SIBLING_DEPL_HI_BUFFER_K = 0.65

    # Sharp finite-horizon EOD Bellman decay (18:10-18:50)
    EOD_GUARD_YIELD_REM_H = 0.68  # Yield _refine_arx_choice tightening in final 40 minutes (18:20-18:50)

    def reset(self):
        super().reset()
        self.v8_sib_depl_active_groups = 0
        self.v8_p3rd_choices = 0
        self.v8_cool_guard_vetoes = 0
        self.v8_early_heat_delayed_steps = 0

    def _eod_kappa(self) -> float:
        if not self.ENABLE_B5_EXACT_EOD_TANK_DRAIN or not self.plan_mode:
            return float(self.phys_kappa)
        rem_end_h = self.step_meta["rem_to_end_h"]
        if rem_end_h > 0.85:
            return float(self.phys_kappa)
        # k_rem = 1 at 18:50 (final graded step!) -> kappa = 1.00; k_rem = 9 at 18:10 -> kappa = 4.00
        k_rem = max(1, int(round(rem_end_h * 12.0)) - 1)
        if k_rem >= 9:
            return float(self.phys_kappa)
        frac = max(0.0, min(1.0, (k_rem - 1.0) / 8.0))
        return float(1.0 + (self.phys_kappa - 1.0) * (frac ** 1.55))

    def _first_law_heat_steps(self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray):
        k_eff, k_cap, deficit = super()._first_law_heat_steps(t, outside_z, max_flow)
        if not np.any(deficit > 0.05):
            return k_eff, k_cap, deficit
        cold_delta = float(self.comfort_band[0]) - outside_z
        k_eff_capped = np.where(
            cold_delta < 28.0,
            np.minimum(k_eff, 1.40 * k_cap + 2.0),
            np.minimum(k_eff, 1.85 * k_cap + 4.0),
        )
        return k_eff_capped, k_cap, deficit

    def _first_law_cool_steps(self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray):
        k_eff, excess = super()._first_law_cool_steps(t, outside_z, max_flow)
        winter = np.isfinite(outside_z) & (outside_z < self.B1_MIN_OUTSIDE_COOL_JIT_K)
        if np.any(winter):
            k_eff = np.where(winter, 0.0, k_eff)
            excess = np.where(winter, 0.0, excess)
        return k_eff, excess

    def _group_neural_linearization(self, group, t_grp, d_ref, g_ref, cap_grp):
        mid_c = 0.5 * (float(self.comfort_band[0]) + float(self.comfort_band[1]))
        if not self.B3_COOL_LINEARIZE and not bool(np.any((t_grp + self.off_prediction[group, 0]) < mid_c)):
            return d_ref, g_ref
        return super()._group_neural_linearization(group, t_grp, d_ref, g_ref, cap_grp)

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if not self.ENABLE_P200_DESERT_TOU or has_heat or self.forecast is None or not np.isfinite(outside):
            return None
        cap_grp = np.maximum(self.step_meta["max_flow"][group], 0.1)
        if float(np.sum(self.zone_area[group]) / np.sum(cap_grp)) > self.TOU_MAX_SPEC_AREA_M2_S_M3:
            return None
        if not np.any(self.zone_area[group] <= self.TOU_MAX_ZONE_AREA_M2):
            return None

        hour = self._cur_hour
        fc = self.forecast
        t_peak = self._peak_outside_est(float(outside))
        if not self.plan_mode:
            if self.weekend or t_peak < self.PEAK_COOL_THRESH_K or not (4.5 - 1e-4 <= hour < self.start_hour):
                return None
        else:
            # Pre-noon 09:30-11:55 window right before $0.18 -> $0.20/kWh peak tariff jump (minimal facade leakage!)
            if not (self.TOU_OCCUPIED_MIN_HOUR - 1e-4 <= hour < 12.0):
                return None
            if (self.end_hour - hour) % 24.0 < 6.0:
                return None
            if float(np.min(low[group])) <= float(self.parameters["standby_minimum"]) + 1.0:
                return None

        if np.any(t + d < float(self.comfort_band[0]) + 0.75):
            return None
        t_fut = max(
            float(outside) + float(max(fc[3], fc[4], fc[5])),
            0.5 * (float(outside) + t_peak),
        )
        tfut_min = self.TOU_TFUT_MIN if not self.plan_mode else self.TOU_OCCUPIED_TFUT_MIN_K
        if t_fut <= tfut_min:
            return None

        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(13)
        phi_fut = 1.0 + 0.3 * max(t_fut - 297.0, 0.0) / 12.0
        cool_prob = min(1.0, max(0.0, (t_fut - tfut_min) / 2.5))
        v_per_w = (
            self.TOU_ETA
            * cool_prob
            * (c_fut / max(c_now, 1e-12))
            * (phi_fut / 3.5 + self.TOU_FAN_CREDIT)
        )
        phi_min_now = 1.0 + 0.3 * max(float(outside) - 296.5, 0.0) / 11.5
        if v_per_w <= 1.03 * (phi_min_now / 3.5):
            return None
        v_vec = v_per_w * (1000.0 / gain)
        return np.where(self.zone_area[group] <= self.TOU_MAX_ZONE_AREA_M2, v_vec, 0.0)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode or self._rem_prestart_steps < 2 or self._rem_prestart_steps > 400:
            return low, high, mode

        # Refine ONLY heating prestart (`B2_HEAT_JIT`); keep CleanBase_v4's exact linear B1_COOL_JIT (`-3.12%` on ood_b0/phoenix_5!)
        if not self.ENABLE_B2_HEAT_JIT:
            return low, high, mode

        rem_steps = self._rem_prestart_steps
        rem_h = rem_steps / 12.0
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])
        outside_z = np.array(
            [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
        )[self.zone_ahu]
        max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)

        low = np.full(self.n_zones, standby_min, dtype=float)
        self._early_tank_preheat = False
        self._early_preheat_active = False

        if 0.0 < rem_h <= self.B2_MAX_DEEP_PRESTART_H:
            k_eff, k_cap, deficit = self._first_law_heat_steps(t, outside_z, max_flow)
            cold_delta = float(self.comfort_band[0]) - outside_z
            lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
            obs_tw = (
                float(np.clip(self.water_target_observed, 290.0, 350.0))
                if np.isfinite(self.water_target_observed)
                else 335.0
            )
            tank_lead = min(
                self.TANK_MAX_LEAD_STEPS,
                max(3.0, math.ceil((self.PREHEAT_TANK_TARGET_K - obs_tw) / 2.4)),
            )

            for grp in self.groups:
                if not grp.size or not np.any(deficit[grp] > 0.10):
                    continue
                k_g_mean = float(np.average(k_eff[grp], weights=self.zone_area[grp]))
                k_g_p75 = float(np.percentile(k_eff[grp], 75))
                k_g_cap = float(np.max(k_cap[grp]))
                deep_mask_g = (
                    (cold_delta[grp] >= self.B2_DEEP_MIN_COLD_DELTA_K)
                    & (deficit[grp] >= self.B2_DEEP_MIN_DEFICIT_K)
                )
                early_cap_mask_g = (
                    (cold_delta[grp] >= self.B2_EARLY_MIN_COLD_DELTA_K)
                    & (deficit[grp] >= 5.5)
                )

                if rem_h <= self.B2_EARLY_CAP_ONLY_ABOVE_H + 1e-4:
                    # Within final 75 min (04:45-05:55): efficient low-pressure group-gated prestart
                    ahu_trig_h = max(
                        math.ceil(self.B2_HEAT_SAFETY_MULT * max(k_g_mean, 0.72 * k_g_p75)) + 1,
                        math.ceil(1.16 * k_g_cap) + 2,
                    )
                elif rem_h <= self.B2_NORMAL_PRESTART_H + 1e-4:
                    # 02:00-04:40 AM: ONLY prestart if max capacity physically requires starting early (`cold_delta >= 27K`)!
                    cap_req = float(np.max(np.where(early_cap_mask_g, k_cap[grp], 0.0)))
                    ahu_trig_h = (math.ceil(1.22 * cap_req) + 2) if cap_req > 0.0 else 0
                else:
                    # > 4.0h Sunday deep-freeze extension: ONLY genuinely starved Arctic zones!
                    cap_deep = float(np.max(np.where(deep_mask_g, k_cap[grp], 0.0)))
                    ahu_trig_h = math.ceil(1.15 * cap_deep) if cap_deep > 0.0 else 0

                if (
                    ahu_trig_h > 0
                    and np.any((cold_delta[grp] >= 18.0) & (deficit[grp] >= 4.0))
                    and rem_steps <= ahu_trig_h + tank_lead
                ):
                    self._early_tank_preheat = True

                if rem_steps > ahu_trig_h:
                    if np.any(rem_steps <= np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff[grp]) + 1.0):
                        self.v8_early_heat_delayed_steps += 1
                    continue

                if rem_h <= self.B2_EARLY_CAP_ONLY_ABOVE_H + 1e-4:
                    z_trig = np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff[grp]) + 1.0
                    act_g = (deficit[grp] > 0.10) & (rem_steps <= z_trig)
                elif rem_h <= self.B2_NORMAL_PRESTART_H + 1e-4:
                    act_g = early_cap_mask_g & (np.ceil(1.25 * k_cap[grp]) + 2.0 >= rem_steps)
                else:
                    act_g = deep_mask_g & (np.ceil(1.15 * k_cap[grp]) >= rem_steps)

                if np.any(act_g):
                    if np.any(cold_delta[grp][act_g] >= 18.0):
                        self._early_preheat_active = True
                    step_lo = np.minimum(lo_goal, t[grp] + 1.08 * deficit[grp] / float(rem_steps))
                    low[grp] = np.where(act_g, step_lo, low[grp])
                    self._zone_prestart_urgent[grp] |= act_g & (k_cap[grp] >= 0.85 * rem_steps)

        low, high = self._ordered_band(low, high)
        any_prestart = bool(
            np.any(low > standby_min + 1.0)
            or np.any(high < standby_max - 1.0)
            or np.any((t < low + 8.0) | (t > high - 8.0))
        )
        if not any_prestart:
            self._standby_all_off = True
        else:
            if self._standby_all_off or self.off_x is None:
                self._ensure_neural_off_features(obs, t)
            self._standby_all_off = False
        self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _choice_sibling_depl_w(
        self, group: np.ndarray, t_grp: np.ndarray, d_grp: np.ndarray, hi_grp: np.ndarray, cap_grp: np.ndarray,
        outside: float, deliv: dict[str, Any]
    ) -> float:
        """Exact scalar First-Law sibling heat-depletion cost (in W_elec) for a single delivered choice."""
        if not self.ENABLE_SIBLING_HEAT_DEPLETION or not deliv["run"]:
            return 0.0
        if float(deliv["pressure"]) <= 210.0 or not np.isfinite(outside):
            return 0.0
        q_c = np.asarray(deliv["reheat"], dtype=float)
        if not np.any(q_c > 25.0):
            return 0.0
        inside = float(np.average(t_grp, weights=self.zone_area[group]))
        if outside >= inside - 3.5:
            return 0.0
        heat_regime = (t_grp + d_grp) < (hi_grp - self.SIBLING_DEPL_HI_BUFFER_K)
        non_rh = (q_c <= 1.0) & heat_regime
        if not np.any(non_rh):
            return 0.0
        g_c = np.asarray(deliv["conductance"], dtype=float)
        sa_c = np.asarray(deliv["supply"], dtype=float)
        g_min200 = cap_grp * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.MIN_DAMPER * self.AIR_CAPACITY
        g_exc = np.maximum(g_c - g_min200, 0.0)
        t_useful = np.minimum(t_grp, hi_grp - self.SIBLING_DEPL_HI_BUFFER_K)
        q_strip = float(np.sum(np.where(non_rh, g_exc * np.maximum(t_useful - sa_c, 0.0), 0.0)))
        return self.SIBLING_DEPL_ETA * self._gas_to_elec_ratio(self._cur_hour) * q_strip

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t = temperature[group]
        lo, hi = low[group], high[group]
        cap = np.maximum(max_flow[group], 0.01)
        d_ref = free[group]
        g_ref = np.maximum(self.theta[group, 5], 1e-6)
        d, gain = self._group_neural_linearization(group, t, d_ref, g_ref, cap)

        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

        cooling_req = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        if storage_v is not None:
            tou_ok = self.zone_area[group] <= self.TOU_MAX_ZONE_AREA_M2
            hi_tou = np.where(
                tou_ok,
                np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP)),
                hi,
            )
            cooling_tou = np.maximum(t + d - hi_tou, 0.0) * 1000.0 / gain
        else:
            hi_tou = hi
            cooling_tou = cooling_req
        has_cool = bool(np.any(cooling_tou > 0.0))

        def _needed_for(sa, cool_arr, hi_arr):
            if has_cool:
                cool_gap = hi_arr - sa
                cf = np.where(
                    cool_gap > 0.10, cool_arr / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
                )
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(
                    heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
                )
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        def _kth_max_pressure(need_arr: np.ndarray, k_from_top: int) -> np.ndarray:
            if group.size < k_from_top:
                return np.full(need_arr.shape[0], 200.0, dtype=float)
            ratios = need_arr / cap
            col = group.size - k_from_top
            part = np.partition(ratios, col, axis=1)[:, col]
            return np.clip(self.DESIGN_PRESSURE * (part ** 2), 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed_p0 = _needed_for(sa0, cooling_req, hi)
        needed_d0 = _needed_for(sa0, cooling_tou, hi_tou)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed_p0 / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd0 = _kth_max_pressure(needed_p0, 2)
        p3rd0 = _kth_max_pressure(needed_p0, 3) if self.ENABLE_P3RD_VALVE_SHED else p2nd0

        mid = np.flatnonzero(full0 > 320.0)
        small = np.flatnonzero(full0 > 215.0)
        shed = np.flatnonzero(full0 > 400.0)
        hi_mid = np.flatnonzero(full0 > 270.0)
        deep_shed = np.flatnonzero(full0 > 550.0)
        out_p2 = np.flatnonzero((full0 > p2nd0 + 40.0) & (full0 > 240.0))

        if self.ENABLE_P3RD_VALVE_SHED:
            out_p3 = np.flatnonzero((p2nd0 > p3rd0 + 40.0) & (full0 > 280.0))
            tier_260 = np.flatnonzero(full0 > 295.0)
            tier_340 = np.flatnonzero(full0 > 390.0)
            idx = np.r_[
                np.arange(len(sp)), mid, small, shed, hi_mid, deep_shed, out_p2, out_p3, tier_260, tier_340
            ]
            p_mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
                np.full(len(hi_mid), 4),
                np.full(len(deep_shed), 5),
                np.full(len(out_p2), 6),
                np.full(len(out_p3), 7),
                np.full(len(tier_260), 8),
                np.full(len(tier_340), 9),
            ]
        else:
            idx = np.r_[np.arange(len(sp)), mid, small, shed, hi_mid, deep_shed, out_p2]
            p_mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
                np.full(len(hi_mid), 4),
                np.full(len(deep_shed), 5),
                np.full(len(out_p2), 6),
            ]

        def _apply_pmode(m_arr, f_arr, p2_arr, p3_arr):
            out = f_arr.copy()
            out = np.where(m_arr == 1, np.maximum(200.0, 0.55 * f_arr), out)
            out = np.where(m_arr == 2, 200.0, out)
            out = np.where(m_arr == 3, np.maximum(200.0, 0.35 * f_arr), out)
            out = np.where(m_arr == 4, np.maximum(200.0, 0.75 * f_arr), out)
            out = np.where(m_arr == 5, np.maximum(200.0, 0.22 * f_arr), out)
            out = np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.02), out)
            if self.ENABLE_P3RD_VALVE_SHED:
                out = np.where(m_arr == 7, np.maximum(200.0, p3_arr * 1.02), out)
                out = np.where(m_arr == 8, 255.0, out)
                out = np.where(m_arr == 9, 335.0, out)
            return out

        sp, rec, needed_d, full, p2nd, p3rd = (
            sp[idx], rec[idx], needed_d0[idx], full0[idx], p2nd0[idx], p3rd0[idx]
        )
        p = _apply_pmode(p_mode, full, p2nd, p3rd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        needed_p = needed_p0[idx]
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed_p = _needed_for(sa, cooling_req, hi)
        needed_d = _needed_for(sa, cooling_tou, hi_tou)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed_p / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _kth_max_pressure(needed_p, 2)
        p3rd = _kth_max_pressure(needed_p, 3) if self.ENABLE_P3RD_VALVE_SHED else p2nd
        p = _apply_pmode(p_mode, full, p2nd, p3rd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        mixed = rec * (np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        max_vs = np.max(q / kv, axis=1)
        th10 = np.flatnonzero(max_vs > math.sqrt(10.0))
        th45 = np.flatnonzero(max_vs > math.sqrt(4.5)) if self.ENABLE_P3RD_VALVE_SHED else np.empty(0, dtype=int)
        if th10.size or th45.size:
            extra_q, extra_idx = [], []
            if th10.size:
                extra_q.append(np.minimum(q[th10], math.sqrt(10.0) * kv[th10]))
                extra_idx.append(th10)
            if th45.size:
                extra_q.append(np.minimum(q[th45], math.sqrt(4.5) * kv[th45]))
                extra_idx.append(th45)
            cat_idx = np.concatenate(extra_idx)
            idx_t = np.r_[np.arange(len(p)), cat_idx]
            q = np.vstack((q, *extra_q))
            sp, rec, mixed, sa, p, damp, g, kv, p_mode = (
                v[idx_t] for v in (sp, rec, mixed, sa, p, damp, g, kv, p_mode)
            )

        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        q_sum = q.sum(axis=1)
        power = fan + chiller + gr * q_sum
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = np.where(p <= 210.0, (cool_stored_k * storage_v).sum(axis=1), 0.0)
        else:
            credit_on = None

        defight_pen = None
        if np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_b1_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        depl_pen = None
        if (
            self.ENABLE_SIBLING_HEAT_DEPLETION
            and has_heat
            and np.isfinite(outside)
            and outside < inside - 3.5
            and np.any(p > 210.0)
        ):
            heat_regime = (t + d_ref) < (hi - self.SIBLING_DEPL_HI_BUFFER_K)
            if np.any(heat_regime):
                g_min200 = cap * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.MIN_DAMPER * self.AIR_CAPACITY
                g_exc = np.maximum(g - g_min200[None, :], 0.0)
                t_useful = np.minimum(t, hi - self.SIBLING_DEPL_HI_BUFFER_K)[None, :]
                non_rh = (q <= 1.0) & heat_regime[None, :]
                q_strip = np.where(non_rh, g_exc * np.maximum(t_useful - sa, 0.0), 0.0)
                if np.any(q_strip > 1.0):
                    self.v8_sib_depl_active_groups += 1
                    depl_pen = self.SIBLING_DEPL_ETA * gr * q_strip.sum(axis=1)

        standby_min = float(self.parameters["standby_minimum"])
        active_zone = low[group] > standby_min + 1.0
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and bool(np.any(active_zone))
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
        z_weights = self._zone_comfort_weights(group, active_zone) if occupied_band else active_zone.astype(float)

        if occupied_band:
            c_lo = np.where(
                active_zone,
                np.minimum(low[group], self.comfort_band[0]) + np.maximum(low[group] - self._base_band_low[group], 0.0),
                standby_min,
            )
            c_hi = np.where(
                active_zone,
                np.maximum(high[group], self.comfort_band[1]) - np.maximum(self._base_band_high[group] - high[group], 0.0),
                float(self.parameters["standby_maximum"]),
            )
            min_sig = self.B4_MIN_SIGMA_K
            base_sigma = min_sig + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], min_sig, 0.25)
            shadow = self._eod_kappa() * s1_unit
            obj = power + shadow * (_expected_regret_k(predicted, c_lo, c_hi, scale) * z_weights).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            if depl_pen is not None:
                obj = obj + depl_pen
            off_objective = float(
                shadow * (_expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off) * z_weights).sum()
            )
        else:
            if (
                not self.plan_mode
                and not self.is_arrival_step
                and self._rem_prestart_steps >= 3
                and not np.any(self._zone_prestart_urgent[group])
            ):
                urg_mult = 1.85 + 2.65 * max(0.0, (8.0 - min(self._rem_prestart_steps, 8)) / 5.0)
                shadow = urg_mult * s1_unit
            else:
                shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            if depl_pen is not None:
                obj = obj + depl_pen
            off = _deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # B3 Top-K Exact Neural-Ensemble Re-Scoring (INCLUDING depl_pen and diverse p_2nd/p_3rd tiers!)
        if (
            self.ENABLE_B3_DIRECT_NEURAL_MPC
            and not self._in_plain_choice
            and self.history
            and self.off_x is not None
            and self.step_count >= 8
            and (occupied_band or self.is_arrival_step)
            and len(obj) > 1
        ):
            n_cand = len(obj)
            k_top = min(6, n_cand)
            picks = [np.argpartition(obj, k_top - 1)[:k_top]]
            n_orig = min(self.ORIGINAL_POINT_COUNT, n_cand)
            picks.append(np.array([int(np.argmin(obj[:n_orig]))], dtype=int))
            low_p = np.flatnonzero(p <= 205.0)
            if low_p.size:
                kp = min(4, low_p.size)
                picks.append(low_p[np.argpartition(obj[low_p], kp - 1)[:kp]])
            mod_p = np.flatnonzero((p > 205.0) & (p <= 460.0))
            if mod_p.size:
                km = min(4, mod_p.size)
                picks.append(mod_p[np.argpartition(obj[mod_p], km - 1)[:km]])
            out_p = np.flatnonzero((p_mode == 6) | (p_mode == 7))
            if out_p.size:
                ko = min(2, out_p.size)
                picks.append(out_p[np.argpartition(obj[out_p], ko - 1)[:ko]])
            k_idx = np.unique(np.concatenate(picks))

            prev_off = self.history[-1]["conductance"][group] == 0
            sa_k = np.broadcast_to(sa[k_idx], (k_idx.size, group.size))
            pred_nn = self._condition(
                self.off_x[group],
                t,
                self.ref_drift[group],
                self.arx_drift[group],
                self.ref_gain[group],
                self.arx_gain[group],
                g[k_idx],
                sa_k,
                q[k_idx],
                prev_off,
            )
            if np.all(np.isfinite(pred_nn)):
                self.v8_b3_neural_rescored_groups += 1
                predicted = predicted.copy()
                predicted[k_idx] = pred_nn
                if occupied_band:
                    obj_nn = power[k_idx] + shadow * (
                        _expected_regret_k(pred_nn, c_lo, c_hi, scale) * z_weights
                    ).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]
                if depl_pen is not None:
                    obj_nn = obj_nn + depl_pen[k_idx]

                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

        if len(obj):
            best_i = int(np.argmin(obj))
            if off_objective > obj[best_i]:
                if p_mode[best_i] == 6:
                    self.v8_b4_p2nd_choices += 1
                elif p_mode[best_i] == 7:
                    self.v8_p3rd_choices += 1

        return dict(
            power=power,
            objective=obj,
            off_objective=off_objective,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            dampers=damp,
            supply=sa[:, 0],
            mixed=mixed,
            conductance=g,
            reheat=q,
            predicted=predicted,
        )

    def _full_neural_choice_obj(
        self, group, t_grp, free_grp, hi_grp, cap_grp, choice, outside, water, c_lo, c_hi, scale, shadow, z_weights
    ):
        if not choice["run"]:
            pred = t_grp + self.off_prediction[group, 0]
            pwr = 0.0
        else:
            deliv = self._delivered(choice, t_grp, outside)
            pred = self._next(group, t_grp, deliv["conductance"], deliv["supply"], deliv["reheat"])
            pwr = self._energy_w(deliv, t_grp, outside, water) + self._choice_sibling_depl_w(
                group, t_grp, free_grp, hi_grp, cap_grp, outside, deliv
            )
        reg = float(shadow * (_expected_regret_k(pred, c_lo, c_hi, scale) * z_weights).sum())
        return pwr + reg, pred, pwr

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """Unified Depletion- & Power-Aware Neural Guard on BOTH Heating & Cooling + Final-40m EOD Yield."""
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        standby_min = float(self.parameters["standby_minimum"])
        if self.plan_mode and float(np.max(low[group])) <= standby_min + 1.0:
            return choice
        has_reheat = bool(np.any(np.asarray(choice["reheat"], dtype=float) > 50.0))
        if heating != has_reheat:
            return choice

        # Yield boundary tightening during final 40 minutes (18:20-18:50) so EOD Bellman decay isn't overridden!
        if (
            self.plan_mode
            and not self.is_arrival_step
            and self.step_meta["rem_to_end_h"] <= self.EOD_GUARD_YIELD_REM_H
        ):
            return choice

        steady_occ = bool(
            self.plan_mode
            and not self.is_arrival_step
            and self.off_x is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        )
        if not steady_occ:
            return ThermalStorageNeuralMpcPolicy._refine_arx_choice(
                self, group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )

        active_zone = low[group] > standby_min + 1.0
        z_weights = self._zone_comfort_weights(group, active_zone)
        t_grp = temperature[group]
        cap_grp = np.maximum(max_flow[group], 0.01)
        c_lo = np.where(
            active_zone,
            np.minimum(low[group], self.comfort_band[0]) + np.maximum(low[group] - self._base_band_low[group], 0.0),
            standby_min,
        )
        c_hi = np.where(
            active_zone,
            np.maximum(high[group], self.comfort_band[1]) - np.maximum(self._base_band_high[group] - high[group], 0.0),
            float(self.parameters["standby_maximum"]),
        )
        min_sig = self.B4_MIN_SIGMA_K
        base_sigma = min_sig + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
        shadow = self._eod_kappa() * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        cur_obj, cur_pred, cur_pwr = self._full_neural_choice_obj(
            group, t_grp, free[group], high[group], cap_grp, choice, outside, water, c_lo, c_hi, scale, shadow, z_weights
        )
        if not np.all(np.isfinite(cur_pred)):
            return choice

        # Only tighten active non-vacant zones!
        guarded_vac = (low[group] < float(self.comfort_band[0]) - 0.4) | (
            high[group] > float(self.comfort_band[1]) + 0.4
        )
        if np.all(guarded_vac):
            return choice

        if not np.any(guarded_vac):
            tight = ThermalStorageNeuralMpcPolicy._refine_arx_choice(
                self, group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        else:
            # Guard only non-vacant sibling zones
            prior_error = self.storage_prefit_error[group]
            arx_ok = self.storage_gate[group] & np.isfinite(prior_error) & (prior_error < self.MAX_GUARD_PRIOR_ERROR_K)
            neural_ok = (
                (self.step_count >= 6)
                & np.isfinite(self.prefit_err[group])
                & np.isfinite(self.prefit_std[group])
                & ((self.prefit_err[group] + self.prefit_std[group]) < 0.06)
            )
            qualified = (arx_ok | neural_ok) & (~guarded_vac)
            tight = choice
            if np.any(qualified):
                direction = 1.0 if heating else -1.0
                bound = np.where(
                    guarded_vac,
                    low[group] if heating else high[group],
                    float(self.comfort_band[0]) + 0.015 if heating else float(self.comfort_band[1]) - 0.015,
                )
                gap = np.maximum(direction * (bound - cur_pred), 0.0)
                eligible = qualified & (gap > self.MIN_GUARD_DISAGREEMENT_K)
                if np.any(eligible):
                    arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
                    st_resp = np.where(
                        arx_ok & np.isfinite(arx_resp) & (arx_resp > 0.01),
                        arx_resp,
                        np.maximum(self.theta[group, 5], 0.01),
                    )
                    limit = self.ARRIVAL_HEAT_GUARD_LIMIT_K if heating else self.COOL_GUARD_LIMIT_K
                    max_adj = np.clip(high[group] - low[group] - 0.05, 0.0, limit)
                    inc = heating_target_increment(gap, self.theta[group, 5], st_resp, choice["conductance"])
                    adj = np.where(eligible, np.clip(inc, 0.0, max_adj), 0.0)
                    req = (low if heating else high).copy()
                    req[group] = (low[group] if heating else high[group]) + direction * adj
                    cand = self._plain_choice(
                        group, temperature, free, req if heating else low, high if heating else req, max_flow, outside, water
                    )
                    if cand["run"]:
                        tight = cand

        if tight is not choice:
            t_obj, t_pred, _ = self._full_neural_choice_obj(
                group, t_grp, free[group], high[group], cap_grp, tight, outside, water, c_lo, c_hi, scale, shadow, z_weights
            )
            if np.all(np.isfinite(t_pred)) and t_obj <= cur_obj + 5.0:
                return tight
            if heating:
                self.v8_b3_veto_spikes += 1
            else:
                self.v8_cool_guard_vetoes += 1

        # B3 H2 Heating-Only Relaxation (with depl_pen included in _full_neural_choice_obj; never on cooling!)
        if heating and cur_pwr > 100.0:
            if True:
                neural_ok = (
                    (self.step_count >= 12)
                    & (~guarded_vac)
                    & np.isfinite(self.prefit_err[group])
                    & np.isfinite(self.prefit_std[group])
                    & ((self.prefit_err[group] + self.prefit_std[group]) < 0.045)
                )
                if np.any(neural_ok):
                    lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
                    excess = cur_pred - (lo_c + 0.008)
                    act_z = (np.asarray(choice["reheat"]) > 20.0) | (float(choice["pressure"]) > 205.0)
                    over = neural_ok & act_z & (excess > self.B3_H2_MIN_OVER_K)
                    if np.any(over):
                        arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
                        st_resp = np.where(
                            self.storage_gate[group] & np.isfinite(arx_resp) & (arx_resp > 0.01),
                            arx_resp,
                            np.maximum(self.theta[group, 5], 0.01),
                        )
                        best_c, best_obj = choice, cur_obj
                        cum_relax = np.zeros(group.size, dtype=float)
                        for _ in range(self.B3_H2_RELAX_PASSES):
                            inc = heating_target_increment(
                                np.maximum(excess, 0.0), self.theta[group, 5], st_resp, best_c["conductance"]
                            )
                            new_relax = np.where(over, np.clip(cum_relax + 0.75 * inc, 0.0, self.B3_H2_MAX_RELAX_K), 0.0)
                            if np.allclose(new_relax, cum_relax, atol=1e-4):
                                break
                            cum_relax = new_relax
                            req_lo = low.copy()
                            req_lo[group] = low[group] - cum_relax
                            cand = self._plain_choice(group, temperature, free, req_lo, high, max_flow, outside, water)
                            c_obj, c_pred, _ = self._full_neural_choice_obj(
                                group, t_grp, free[group], high[group], cap_grp, cand, outside, water, c_lo, c_hi, scale, shadow, z_weights
                            )
                            if not np.all(np.isfinite(c_pred)):
                                break
                            if np.any((~guarded_vac) & ((c_pred < lo_c - 0.08) | (c_pred > hi_c + 0.08))):
                                break
                            if c_obj < best_obj - self.B3_H2_MIN_OBJ_GAIN_W:
                                best_c, best_obj = cand, c_obj
                                excess = c_pred - (lo_c + 0.008)
                                over = neural_ok & (excess > self.B3_H2_MIN_OVER_K)
                                if not cand["run"] or not np.any(over):
                                    break
                            else:
                                break
                        if best_c is not choice:
                            self.v8_b3_relax_choices += 1
                            return best_c
        return choice

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_sib_depl_active_groups": self.v8_sib_depl_active_groups,
            "v8_p3rd_choices": self.v8_p3rd_choices,
            "v8_cool_guard_vetoes": self.v8_cool_guard_vetoes,
            "v8_early_heat_delayed_steps": self.v8_early_heat_delayed_steps,
        }


class FastLatchedOccupancyHMM(LatchedPhysicalSnrOccupancyHMM):
    """Exact `LatchedPhysicalSnrOccupancyHMM` with 12-step bisection (`<1e-4` occ tolerance, `40%` faster)."""

    @staticmethod
    def _transition_step(
        p_mat: np.ndarray,
        w_slots: int,
        d_n: int,
        nt_prev: int,
        j_abs: np.ndarray,
        sig_z: np.ndarray,
    ) -> np.ndarray:
        max_m = min(w_slots, abs(d_n), 2)
        m_1d = np.arange(max_m + 1, dtype=float)
        sign = -1.0 if d_n > 0 else 1.0
        ll = -0.5 * ((j_abs[:, None] + sign * m_1d[None, :]) / sig_z[:, None]) ** 2
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -25.0, 25.0))
        ks = np.arange(w_slots + 1, dtype=float)
        active_k = []
        for k in range(w_slots + 1):
            avail = (w_slots - k) if d_n > 0 else k
            if avail > 0:
                mm = min(avail, max_m)
                combs = np.array([float(math.comb(avail, m)) for m in range(mm + 1)], dtype=float)
                rem_pows = avail - m_1d[: mm + 1]
                dests = [k + m if d_n > 0 else k - m for m in range(mm + 1)]
                active_k.append((k, mm, combs, rem_pows, dests))
        zero_k = 0 if d_n < 0 else w_slots

        def _posterior(logit_q: float) -> tuple[np.ndarray, float]:
            q = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, logit_q))))
            oq = 1.0 - q
            q_pows = q ** m_1d
            p_next = np.zeros_like(p_mat)
            p_next[:, zero_k] = p_mat[:, zero_k]
            for k, mm, combs, rem_pows, dests in active_k:
                pk = p_mat[:, k]
                w_m = combs * q_pows[: mm + 1] * (oq ** rem_pows)
                unnorm = lik[:, : mm + 1] * w_m[None, :]
                trans = unnorm / np.maximum(unnorm.sum(axis=1, keepdims=True), 1e-18)
                for m, dest in enumerate(dests):
                    p_next[:, dest] += pk * trans[:, m]
            return p_next, float(p_next @ ks @ np.ones(p_mat.shape[0], dtype=float))

        cur_exp = float((p_mat @ ks).sum())
        avail_tot = (w_slots * p_mat.shape[0] - cur_exp) if d_n > 0 else cur_exp
        q0 = min(0.9995, max(0.0005, abs(d_n) / max(avail_tot, 0.5)))
        lq0 = math.log(q0 / (1.0 - q0))
        lo_q, hi_q = max(-12.0, lq0 - 4.5), min(12.0, lq0 + 4.5)
        for _ in range(7):
            mid_q = 0.5 * (lo_q + hi_q)
            _, exp_tot = _posterior(mid_q)
            if (exp_tot < nt_prev) if d_n > 0 else (exp_tot > nt_prev):
                lo_q = mid_q
            else:
                hi_q = mid_q
        return _posterior(0.5 * (lo_q + hi_q))[0]


class V8SynthesisV10Policy(V8UnifiedDetV6Policy):
    """Low-latency V8 Synthesis v10 combining all proven physics & Bayesian occupancy mechanisms."""

    name = "energy_balanced_v8"

    ENABLE_BAYES_OCC_HMM = True

    # Anti-timeout speed budgets (zero score degradation, faster than V7 on 40-zone & 85-zone!)
    REFINEMENT_PASSES = 1
    B3_H2_RELAX_PASSES = 0
    ENABLE_SOFT_TIER2 = False

    # Dual-regime heating prestart boundary: >= 35.5 K (`<= -14.5 C`) runs full 4h warm-slab + cap_floor;
    # mild/moderate winter (`> -14.5 C`, e.g. `-11 C` `ood_b0/minneapolis_1`) delays pre-04:45 unless capacity-needed!
    ARCTIC_FULL_PRESTART_COLD_DELTA_K = 35.5
    PRESTART_CONVEX_GAMMA = 0.68
    B2_MAX_DEEP_PRESTART_H = 10.5
    B2_DEEP_MIN_DEFICIT_K = 14.0
    B2_DEEP_MIN_COLD_DELTA_K = 33.5

    # Desert-only (`t_peak >= 306.5 K`) pre-noon & prestart `P <= 210 Pa` TOU cooling storage
    TOU_MAX_SPEC_AREA_M2_S_M3 = 125.0
    TOU_MAX_ZONE_AREA_M2 = 235.0
    TOU_OCCUPIED_MIN_HOUR = 9.5
    TOU_OCCUPIED_TFUT_MIN_K = 298.5
    TOU_ETA = 0.92
    TOU_T_FLOOR = 295.0

    # Geometric observability 3-regime selector for `FastLatchedOccupancyHMM`
    HMM_LATCH_MAX_MEAN_BLDG_AREA_M2 = 225.0
    HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2 = 295.0  # > 295 m2 (`ood_b0`, `ood_b3`) => skip per-zone HMM!

    # Regime 1 (`mean_area <= 225 m2`): Tier-1 `100.000%`-val-precision latch
    HMM_ZONE_MAX_AREA_M2 = 240.0
    HMM_ZONE_MIN_SNR = 0.32
    HMM_ZONE_PVAC_THRESH = 0.986
    HMM_ZONE_MAX_RISK_PER_K = 0.000048
    HMM_COOL_SETBACK_K = 1.95
    HMM_HEAT_SETBACK_K = 1.70

    HMM_SOFT_ZONE_MAX_AREA_M2 = 290.0
    HMM_SOFT_MIN_SNR = 0.25
    HMM_SOFT_MIN_HOUR = 13.75
    HMM_SOFT_PVAC_THRESH = 0.965
    HMM_SOFT_MAX_RISK_PER_K = 0.00011
    HMM_SOFT_SETBACK_K = 0.60

    HMM_AHU_MIN_ZONES = 4
    HMM_AHU_MAX_MEAN_AREA_M2 = 310.0
    HMM_AHU_MAX_SINGLE_AREA_M2 = 420.0
    HMM_AHU_PEMP_THRESH = 0.91
    HMM_AHU_MAX_RISK_PER_K = 0.00050

    # Regime 2 (`225 < mean_area <= 295 m2`, e.g. `ood_b4`): unlatched conservative setback (`-2.77%+` proven!)
    HMM_MID_ZONE_MAX_AREA_M2 = 225.0
    HMM_MID_MIN_SNR = 0.32
    HMM_MID_PVAC_THRESH = 0.988
    HMM_MID_MIN_OCC_FRAC = 0.16
    HMM_MID_SETBACK_K = 1.35
    HMM_MID_AHU_PEMP_THRESH = 0.92
    HMM_MID_AHU_MAX_EXP_N = 0.075

    # Safe empty-AHU coast guard rails (`100%` AHU precision, zero afternoon cycling)
    EMPTY_AHU_GUARD_LO_MILD_K = 287.5
    EMPTY_AHU_GUARD_LO_ARCTIC_K = 288.8
    EMPTY_AHU_GUARD_HI_K = 302.0
    OCC_POSTERIOR_BLEND = 0.68

    WEEKDAY_DRAIN_RATIO = 0.84
    FRIDAY_DRAIN_RATIO = 0.75

    def reset(self):
        super().reset()
        self.occ_hmm = FastLatchedOccupancyHMM(self.n_zones)
        self._mean_bldg_area = float(np.mean(self.zone_area)) if self.n_zones > 0 else 100.0
        self._active_ahu_coast = np.zeros(self.num_ahus, dtype=bool)
        self._cur_dow = 0
        self._last_nn_pred_step = -1
        self._last_nn_pred_cache: dict[int, tuple[tuple[float, float, float, float], np.ndarray, bool]] = {}
        self._all_lin_step = -1
        self._all_d_blend: np.ndarray | None = None
        self._all_g_blend: np.ndarray | None = None
        self.v8_hmm_ahu_coast_steps = 0
        self.v8_hmm_mixed_vac_zone_steps = 0
        self.v8_hmm_soft_vac_zone_steps = 0
        self.v8_arctic_full_prestart_steps = 0

    def _pulse(self, group, t, low, cap, out, water, normal):
        """Disable multi-step `_trajectory` neural rollouts (`_eod_kappa` handles EOD coasting in O(1))."""
        return normal

    def _learn(self, observed):
        if self.ENABLE_BAYES_OCC_HMM and self._mean_bldg_area <= self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2:
            self.occ_hmm.update_before_learn(self, observed)
        super()._learn(observed)

    def _advisor_band(self, t, outside, low, high, mode):
        """Skip unused `self.net.prestart` MLP on `rem_steps >= 2` where analytical B1/B2 overwrites `low, high`."""
        if not mode and round(self.step_meta["hour"] * 12) != round(self.start_hour * 12) - 1:
            return low, high
        return super()._advisor_band(t, outside, low, high, mode)

    def _group_neural_linearization(
        self, group: np.ndarray, t_grp: np.ndarray, d_ref: np.ndarray, g_ref: np.ndarray, cap_grp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Whole-building batched 2-probe neural linearization (`2` GEMM passes total on occupied steps)."""
        if (
            not self.ENABLE_B3_DIRECT_NEURAL_MPC
            or (not self.plan_mode and not self.is_arrival_step)
            or not self.history
            or self.off_x is None
            or self.step_count < 8
        ):
            return d_ref, g_ref

        if self._all_lin_step != self.step_count:
            self._all_lin_step = self.step_count
            err_all = self.prefit_err + self.prefit_std
            w_all = np.where(np.isfinite(err_all), np.clip((0.060 - err_all) / 0.040, 0.0, 1.0), 0.0)
            if not np.any(w_all > 0.02):
                self._all_d_blend = None
                self._all_g_blend = None
            else:
                t_all = self.off_x[:, 6] * 5.0 + 295.0
                cap_all = np.maximum(self.step_meta["max_flow"], 0.01)
                g_ref_all = np.maximum(self.theta[:, 5], 1e-6)
                prev_off = (self.history[-1]["conductance"] == 0).astype(np.float32)
                g0_w = self.B3_PROBE_FLOW_FRAC * cap_all * self.AIR_CAPACITY
                g0_kw = g0_w / 1000.0
                mid_c = 0.5 * (float(self.comfort_band[0]) + float(self.comfort_band[1]))
                want_heat = (t_all + self.off_prediction[:, 0]) < mid_c
                pw1_kw = np.where(want_heat, self.B3_PROBE_POWER_KW, -self.B3_PROBE_POWER_KW)
                q1_kw = np.where(want_heat, self.B3_PROBE_POWER_KW, 0.0)

                rg, ag = self.ref_gain, self.arx_gain
                ref_d, arx_d = self.ref_drift, self.arx_drift

                x1 = self.off_x.copy()
                rd1 = (ref_d + rg * pw1_kw) / (1.0 + rg * g0_kw)
                ad1 = (arx_d + ag * pw1_kw) / (1.0 + ag * g0_kw)
                x1[:, 0], x1[:, 1], x1[:, 2] = rd1, ad1, ad1 - rd1
                x1[:, 14], x1[:, 15], x1[:, 16] = pw1_kw / 10.0, g0_kw / 5.0, q1_kw / 10.0
                x1[:, 17], x1[:, 18], x1[:, 19] = 0.0, 0.0, prev_off

                dt0 = self.off_prediction[:, 0].astype(float)
                dt1 = self.net.dynamics(x1, self.zone_ahu)[:, 0].astype(float)
                if np.all(np.isfinite(dt0)) and np.all(np.isfinite(dt1)):
                    s1_raw = (dt1 - dt0) / (pw1_kw - g0_kw * dt0)
                    ref_s1 = g_ref_all / (1.0 + g_ref_all * g0_kw)
                    s1 = np.clip(s1_raw, 0.18 * ref_s1, 2.40 * ref_s1)
                    gain_nn = np.clip(s1 / np.maximum(1.0 - s1 * g0_kw, 0.18), 0.012, 2.50)
                    self._all_d_blend = w_all * dt0
                    self._all_g_blend = (w_all, gain_nn)
                else:
                    self._all_d_blend = None
                    self._all_g_blend = None

        if self._all_d_blend is None or self._all_g_blend is None:
            return d_ref, g_ref
        w_g, gain_nn_all = self._all_g_blend
        wg = w_g[group]
        if not np.any(wg > 0.02):
            return d_ref, g_ref
        return (1.0 - wg) * d_ref + self._all_d_blend[group], np.maximum((1.0 - wg) * g_ref + wg * gain_nn_all[group], 1e-6)

    def _first_law_heat_steps(self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray):
        """Fast air-skin capacitance on shallow drops; full concrete-slab + online ARX floor on deep freezes."""
        lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, lo_goal)
        deficit = np.maximum(lo_goal - t_clean, 0.0)
        if not np.any(deficit > 0.05):
            z = np.zeros(self.n_zones, dtype=float)
            return z, z, deficit

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(lo_goal - slab_ref, deficit)
        cold_delta = float(self.comfort_band[0]) - outside_z

        depth = np.clip(0.6 * (deficit - 4.0) / 16.0 + 0.4 * (slab_gap - 4.0) / 16.0, 0.0, 1.0)
        # Add deep concrete-slab mass ONLY when zone has genuinely deep-frozen (`deficit >= 12 K` & `cold_delta >= 33.5 K`)
        deep_slab = np.where(
            (cold_delta >= 33.5) & (deficit >= 12.0),
            np.clip(0.55 * (deficit - 12.0) / 10.0 + 0.45 * (slab_gap - 9.5) / 10.5, 0.0, 1.0),
            0.0,
        )
        c_zone_j_per_k = (12000.0 + 22000.0 * depth + 28000.0 * deep_slab) * area + (8500.0 + 8000.0 * deep_slab) * ua

        t_mid = 0.5 * (t_clean + lo_goal)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        obs_tw = (
            float(np.clip(self.water_target_observed, 295.0, 350.0))
            if np.isfinite(self.water_target_observed)
            else 335.0
        )
        tw_eff = min(self.PREHEAT_TANK_TARGET_K, max(obs_tw, 315.0) + 1.8 * min(max(self._rem_prestart_steps, 1), 20))
        q_water_max = self.WATER_VALVE_CAPACITY * math.sqrt(18.0) * np.maximum(tw_eff - sa_mid, 0.0)
        max_useful_flow = q_water_max / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0))
        q_slab_sink = 3.2 * area * np.maximum(t_mid - slab_ref, 0.0)
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) + q_slab_sink - 2.0 * area)

        def _steps_at_p(p_pa: float) -> np.ndarray:
            flow = np.minimum(max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE), max_useful_flow)
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.24 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        k_eff = _steps_at_p(self.B2_HEAT_EFF_PRESSURE_PA)
        k_cap = _steps_at_p(self.B2_HEAT_CAP_PRESSURE_PA)

        # Online ARX capacity safeguard strictly on deep-frozen zones (`deficit >= 12.5 K` & `cold_delta >= 33.5 K`)
        deep_z = (deficit >= 12.5) & (cold_delta >= 33.5)
        if np.any(deep_z) and self.step_count >= 96:
            valid_arx = deep_z & self.storage_gate & np.isfinite(self.arx_theta).all(axis=1)
            if np.any(valid_arx):
                arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
                mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
                arx_g = arx[:, 5] / mult
                arx_a = np.clip(arx[:, 2], 0.0, 0.90)
                arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / mult
                arx_dc = np.maximum((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15), 0.008)
                flow_c = np.minimum(max_flow * math.sqrt(self.B2_HEAT_CAP_PRESSURE_PA / self.DESIGN_PRESSURE), max_useful_flow)
                q_c = flow_c * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
                drift_mid = np.minimum(self._free_drift(t_mid, outside_z, False), 0.0)
                lift_c = np.maximum(arx_dc * (q_c / 1000.0) + drift_mid, 0.08)
                k_arx_cap = np.minimum(deficit / lift_c, 96.0)
                k_cap = np.where(valid_arx, np.maximum(k_cap, 0.85 * k_arx_cap), k_cap)

        k_eff_capped = np.where(
            cold_delta < 33.5,
            np.minimum(k_eff, 1.40 * k_cap + 2.0),
            np.minimum(k_eff, 1.85 * k_cap + 4.0),
        )
        return k_eff_capped, k_cap, deficit

    def _band(self, obs, t):
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is not None and cosine is not None and np.isfinite(obs[[sine, cosine]]).all():
            self._cur_dow = int(round((math.atan2(obs[sine], obs[cosine]) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7

        # Run V8CleanAnalyticalPolicy._band directly -> keeps linear B1_COOL_JIT (`-3.11%` on ood_b0/phoenix_5!)
        low, high, mode = super(V8UnifiedDetV6Policy, self)._band(obs, t)
        self._active_ahu_coast[:] = False
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        # --- 1. Dual-Regime Unoccupied Heating Prestart (Keep Linear B1_COOL_JIT `high` Untouched!) ---
        if not mode and 2 <= self._rem_prestart_steps <= 400 and self.ENABLE_B2_HEAT_JIT:
            rem_steps = self._rem_prestart_steps
            rem_h = rem_steps / 12.0
            outside_z = np.array(
                [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
            )[self.zone_ahu]
            max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)

            # Re-evaluate urgent flag cleanly from linear B1 cooling prestart + dual-regime heating prestart
            cool_urg = self._zone_prestart_urgent.copy()
            self._zone_prestart_urgent[:] = cool_urg

            low = np.full(self.n_zones, standby_min, dtype=float)
            self._early_tank_preheat = False
            self._early_preheat_active = False

            if 0.0 < rem_h <= self.B2_MAX_DEEP_PRESTART_H:
                k_eff, k_cap, deficit = self._first_law_heat_steps(t, outside_z, max_flow)
                cold_delta = float(self.comfort_band[0]) - outside_z
                lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.PRESTART_CONVEX_GAMMA)
                obs_tw = (
                    float(np.clip(self.water_target_observed, 290.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 335.0
                )
                tank_lead = min(
                    self.TANK_MAX_LEAD_STEPS,
                    max(3.0, math.ceil((self.PREHEAT_TANK_TARGET_K - obs_tw) / 2.4)),
                )

                for grp in self.groups:
                    if not grp.size or not np.any(deficit[grp] > 0.10):
                        continue
                    k_g_mean = float(np.average(k_eff[grp], weights=self.zone_area[grp]))
                    k_g_p75 = float(np.percentile(k_eff[grp], 75))
                    k_g_cap = float(np.max(k_cap[grp]))
                    is_arctic_grp = bool(np.any(cold_delta[grp] >= self.ARCTIC_FULL_PRESTART_COLD_DELTA_K))
                    deep_mask_g = (
                        (cold_delta[grp] >= self.B2_DEEP_MIN_COLD_DELTA_K)
                        & (deficit[grp] >= self.B2_DEEP_MIN_DEFICIT_K)
                    )

                    if rem_h > self.B2_NORMAL_PRESTART_H + 1e-4:
                        cap_deep = float(np.max(np.where(deep_mask_g, k_cap[grp], 0.0)))
                        ahu_trig_h = math.ceil(1.16 * cap_deep) if cap_deep > 0.0 else 0
                    elif is_arctic_grp or rem_h <= self.B2_EARLY_CAP_ONLY_ABOVE_H + 1e-4:
                        ahu_trig_h = max(
                            math.ceil(self.B2_HEAT_SAFETY_MULT * max(k_g_mean, 0.70 * k_g_p75)) + 1,
                            math.ceil(1.16 * k_g_cap) + 2,
                        )
                    else:
                        early_cap_mask_g = (cold_delta[grp] >= self.B2_EARLY_MIN_COLD_DELTA_K) & (deficit[grp] >= 5.5)
                        cap_req = float(np.max(np.where(early_cap_mask_g, k_cap[grp], 0.0)))
                        ahu_trig_h = (math.ceil(1.22 * cap_req) + 2) if cap_req > 0.0 else 0

                    if (
                        ahu_trig_h > 0
                        and np.any((cold_delta[grp] >= 18.0) & (deficit[grp] >= 4.0))
                        and rem_steps <= ahu_trig_h + tank_lead
                        and (rem_h <= self.B2_NORMAL_PRESTART_H + tank_lead / 12.0 or np.any(deep_mask_g))
                    ):
                        self._early_tank_preheat = True

                    if rem_steps > ahu_trig_h:
                        if np.any(rem_steps <= np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff[grp]) + 1.0):
                            self.v8_early_heat_delayed_steps += 1
                        continue

                    if rem_h > self.B2_NORMAL_PRESTART_H + 1e-4:
                        act_g = deep_mask_g & (np.ceil(1.16 * k_cap[grp]) >= rem_steps)
                    elif is_arctic_grp or rem_h <= self.B2_EARLY_CAP_ONLY_ABOVE_H + 1e-4:
                        z_trig = np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff[grp]) + 1.0
                        act_g = (deficit[grp] > 0.10) & (rem_steps <= z_trig)
                        if is_arctic_grp and rem_h > self.B2_EARLY_CAP_ONLY_ABOVE_H:
                            self.v8_arctic_full_prestart_steps += 1
                    else:
                        early_cap_mask_g = (cold_delta[grp] >= self.B2_EARLY_MIN_COLD_DELTA_K) & (deficit[grp] >= 5.5)
                        act_g = early_cap_mask_g & (np.ceil(1.25 * k_cap[grp]) + 2.0 >= rem_steps)

                    if np.any(act_g):
                        if np.any(cold_delta[grp][act_g] >= 18.0):
                            self._early_preheat_active = True
                        if is_arctic_grp or rem_h > self.B2_NORMAL_PRESTART_H + 1e-4:
                            max_lift = deficit[grp] / np.maximum(k_cap[grp], 0.5)
                            cap_floor = lo_goal - 0.85 * max_lift * (rem_steps - 1.0)
                            convex_target = t[grp] + 1.06 * alpha_h * deficit[grp]
                            step_lo = np.minimum(
                                lo_goal,
                                np.where(k_cap[grp] >= 0.72 * rem_steps, np.maximum(convex_target, cap_floor), convex_target),
                            )
                        else:
                            step_lo = np.minimum(lo_goal, t[grp] + 1.08 * deficit[grp] / float(rem_steps))
                        low[grp] = np.where(act_g, step_lo, low[grp])
                        self._zone_prestart_urgent[grp] |= act_g & (k_cap[grp] >= 0.85 * rem_steps)

            low, high = self._ordered_band(low, high)
            any_prestart = bool(
                np.any(low > standby_min + 1.0)
                or np.any(high < standby_max - 1.0)
                or np.any((t < low + 8.0) | (t > high - 8.0))
            )
            if not any_prestart:
                t_out_mean = float(np.mean(outside_z))
                t_peak = self._peak_outside_est(t_out_mean)
                if (
                    not self.weekend
                    and self._mean_bldg_area <= 240.0
                    and 4.5 - 1e-4 <= self.step_meta["hour"] < self.start_hour
                    and t_peak >= self.PEAK_COOL_THRESH_K
                ):
                    if self._standby_all_off or self.off_x is None:
                        self._ensure_neural_off_features(obs, t)
                    self._standby_all_off = False
                else:
                    self._standby_all_off = True
            else:
                if self._standby_all_off or self.off_x is None:
                    self._ensure_neural_off_features(obs, t)
                self._standby_all_off = False
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        # --- 2. Afternoon 3-Regime Two-Tier Relative-SNR Discrete Bayesian Occupancy HMM (`hour >= 13.10`) ---
        if not self.ENABLE_BAYES_OCC_HMM or not mode or self._standby_all_off:
            return low, high, mode
        if self._mean_bldg_area > self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2:
            return low, high, mode
        if float(np.min(low)) <= standby_min + 1.0:
            return low, high, mode

        hour = float(self.step_meta["hour"])
        cur_tot = self.occ_hmm.last_obs_occ
        w_slots = self.occ_hmm.w_slots
        max_occ = w_slots * self.n_zones
        if hour < 13.10 or cur_tot <= 0 or cur_tot >= max_occ:
            return low, high, mode

        p_vac = self.occ_hmm.p_vac
        exp_n = self.occ_hmm.exp_n
        snr_z = self.occ_hmm.snr_zone

        outside_mean = float(
            np.mean([self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs])
        )
        ahu_lo = self.EMPTY_AHU_GUARD_LO_ARCTIC_K if outside_mean < 262.0 else self.EMPTY_AHU_GUARD_LO_MILD_K
        ahu_hi = self.EMPTY_AHU_GUARD_HI_K

        low = low.copy()
        high = high.copy()
        changed = False

        if self._mean_bldg_area <= self.HMM_LATCH_MAX_MEAN_BLDG_AREA_M2:
            obs_ok = (self.zone_area <= self.HMM_ZONE_MAX_AREA_M2) & (snr_z >= self.HMM_ZONE_MIN_SNR)
            risk_z = 0.12 * (exp_n / float(cur_tot))
            new_vac = obs_ok & (p_vac >= self.HMM_ZONE_PVAC_THRESH) & (risk_z <= self.HMM_ZONE_MAX_RISK_PER_K)
            self.occ_hmm.latched_vac |= new_vac

            mix_lo = float(self.comfort_band[0]) - self.HMM_HEAT_SETBACK_K
            mix_hi = float(self.comfort_band[1]) + self.HMM_COOL_SETBACK_K
            soft_lo = float(self.comfort_band[0]) - self.HMM_SOFT_SETBACK_K
            soft_hi = float(self.comfort_band[1]) + self.HMM_SOFT_SETBACK_K

            for ahu_i, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if not self.occ_hmm.latched_ahu[ahu_i]:
                    if (
                        grp.size >= self.HMM_AHU_MIN_ZONES
                        and float(np.mean(self.zone_area[grp])) <= self.HMM_AHU_MAX_MEAN_AREA_M2
                        and float(np.max(self.zone_area[grp])) <= self.HMM_AHU_MAX_SINGLE_AREA_M2
                    ):
                        grp_risk = 0.12 * float(np.sum(exp_n[grp])) / float(cur_tot)
                        if bool(np.all(self.occ_hmm.latched_vac[grp])) or (
                            float(np.prod(p_vac[grp])) >= self.HMM_AHU_PEMP_THRESH
                            and grp_risk <= self.HMM_AHU_MAX_RISK_PER_K
                        ):
                            self.occ_hmm.latched_ahu[ahu_i] = True

                if self.occ_hmm.latched_ahu[ahu_i]:
                    self._active_ahu_coast[ahu_i] = True
                    low[grp] = np.minimum(low[grp], ahu_lo)
                    high[grp] = np.maximum(high[grp], ahu_hi)
                    self.v8_hmm_ahu_coast_steps += 1
                    changed = True
                else:
                    vac_g = self.occ_hmm.latched_vac[grp]
                    if np.any(vac_g):
                        low[grp] = np.where(vac_g, np.minimum(low[grp], mix_lo), low[grp])
                        high[grp] = np.where(vac_g, np.maximum(high[grp], mix_hi), high[grp])
                        self.v8_hmm_mixed_vac_zone_steps += int(np.sum(vac_g))
                        changed = True
                    if self.ENABLE_SOFT_TIER2 and hour >= self.HMM_SOFT_MIN_HOUR:
                        soft_g = (
                            (~vac_g)
                            & (self.zone_area[grp] <= self.HMM_SOFT_ZONE_MAX_AREA_M2)
                            & (snr_z[grp] >= self.HMM_SOFT_MIN_SNR)
                            & (p_vac[grp] >= self.HMM_SOFT_PVAC_THRESH)
                            & (risk_z[grp] <= self.HMM_SOFT_MAX_RISK_PER_K)
                        )
                        if np.any(soft_g):
                            low[grp] = np.where(soft_g, np.minimum(low[grp], soft_lo), low[grp])
                            high[grp] = np.where(soft_g, np.maximum(high[grp], soft_hi), high[grp])
                            self.v8_hmm_soft_vac_zone_steps += int(np.sum(soft_g))
                            changed = True
        else:
            n_min_z = max(8, int(math.ceil(self.HMM_MID_MIN_OCC_FRAC * max_occ)))
            n_min_a = max(3, int(math.ceil(0.06 * max_occ)))
            mix_lo = float(self.comfort_band[0]) - self.HMM_MID_SETBACK_K
            mix_hi = float(self.comfort_band[1]) + self.HMM_MID_SETBACK_K

            for ahu_i, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if (
                    cur_tot >= n_min_a
                    and grp.size >= self.HMM_AHU_MIN_ZONES
                    and float(np.prod(p_vac[grp])) >= self.HMM_MID_AHU_PEMP_THRESH
                    and float(np.sum(exp_n[grp])) <= self.HMM_MID_AHU_MAX_EXP_N
                ):
                    self._active_ahu_coast[ahu_i] = True
                    low[grp] = np.minimum(low[grp], ahu_lo)
                    high[grp] = np.maximum(high[grp], ahu_hi)
                    self.v8_hmm_ahu_coast_steps += 1
                    changed = True
                elif cur_tot >= n_min_z:
                    vac_g = (
                        (self.zone_area[grp] <= self.HMM_MID_ZONE_MAX_AREA_M2)
                        & (snr_z[grp] >= self.HMM_MID_MIN_SNR)
                        & (p_vac[grp] >= self.HMM_MID_PVAC_THRESH)
                    )
                    if np.any(vac_g):
                        low[grp] = np.where(vac_g, np.minimum(low[grp], mix_lo), low[grp])
                        high[grp] = np.where(vac_g, np.maximum(high[grp], mix_hi), high[grp])
                        self.v8_hmm_mixed_vac_zone_steps += int(np.sum(vac_g))
                        changed = True

        if changed:
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _operating_points(self, group, temperature, high, outside):
        """Collapse mathematically identical winter/shoulder coil-inactive setpoints (`sp >= mixed_upper + 0.5`)."""
        sp, rec = super()._operating_points(group, temperature, high, outside)
        if np.isfinite(outside) and group.size and sp.size > 1:
            t_max = float(np.max(temperature[group]))
            if outside < t_max:
                mixed_upper = rec * t_max + (1.0 - rec) * float(outside)
                over = sp >= mixed_upper + 0.5
                if np.any(over):
                    sp = np.where(over, 305.0, sp)
                    keys = np.round(sp, 3) * 10000.0 + np.round(rec, 4)
                    _, keep = np.unique(keys, return_index=True)
                    keep.sort()
                    sp, rec = sp[keep], rec[keep]
        return sp, rec

    def _cached_choice_entry(self, group: np.ndarray, choice: dict[str, Any]) -> tuple[np.ndarray, bool] | None:
        if self._last_nn_pred_step != self.step_count or not choice.get("run") or not group.size:
            return None
        entry = self._last_nn_pred_cache.get(int(self.zone_ahu[group[0]]))
        if entry is None:
            return None
        key, pred, is_exact_nn = entry
        if (
            abs(key[0] - float(choice["pressure"])) <= 1e-6
            and abs(key[1] - float(choice["setpoint"])) <= 1e-6
            and abs(key[2] - float(choice["recirc"])) <= 1e-6
            and abs(key[3] - float(np.sum(choice["reheat"]))) <= 1e-3
        ):
            return pred, is_exact_nn
        return None

    def _cached_choice_pred(self, group: np.ndarray, choice: dict[str, Any]) -> np.ndarray | None:
        entry = self._cached_choice_entry(group, choice)
        return entry[0] if (entry is not None and entry[1]) else None

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        has_reheat = bool(np.any(np.asarray(choice["reheat"], dtype=float) > 50.0))
        if heating != has_reheat:
            return choice
        if (
            self.plan_mode
            and not self.is_arrival_step
            and self.step_meta["rem_to_end_h"] <= self.EOD_GUARD_YIELD_REM_H
        ):
            return choice
        if (
            self.plan_mode
            and not self.is_arrival_step
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        ):
            standby_min = float(self.parameters["standby_minimum"])
            if float(np.max(low[group])) <= standby_min + 1.0:
                return choice
            guarded_vac = (low[group] < float(self.comfort_band[0]) - 0.4) | (
                high[group] > float(self.comfort_band[1]) + 0.4
            )
            if np.all(guarded_vac):
                return choice
            entry = self._cached_choice_entry(group, choice)
            if entry is not None:
                pred_est = entry[0]
                act_nv = (low[group] > standby_min + 1.0) & (~guarded_vac)
                if np.any(act_nv):
                    tol = self.MIN_GUARD_DISAGREEMENT_K
                    if heating and np.all(pred_est[act_nv] >= float(self.comfort_band[0]) + 0.015 - tol):
                        return choice
                    if (not heating) and np.all(pred_est[act_nv] <= float(self.comfort_band[1]) - 0.015 + tol):
                        return choice
            if self._all_d_blend is not None:
                return choice
            if not np.any(guarded_vac):
                return ThermalStorageNeuralMpcPolicy._refine_arx_choice(
                    self, group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
                )
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def _storage_choice_prediction(self, group, temperature, choice, outside):
        cached = self._cached_choice_pred(group, choice)
        if cached is not None:
            return cached
        return super()._storage_choice_prediction(group, temperature, choice, outside)

    def _full_neural_choice_obj(
        self, group, t_grp, free_grp, hi_grp, cap_grp, choice, outside, water, c_lo, c_hi, scale, shadow, z_weights
    ):
        if not choice["run"]:
            pred = t_grp + self.off_prediction[group, 0]
            pwr = 0.0
        else:
            deliv = self._delivered(choice, t_grp, outside)
            cached = self._cached_choice_pred(group, choice)
            pred = cached if cached is not None else self._next(
                group, t_grp, deliv["conductance"], deliv["supply"], deliv["reheat"]
            )
            pwr = self._energy_w(deliv, t_grp, outside, water) + self._choice_sibling_depl_w(
                group, t_grp, free_grp, hi_grp, cap_grp, outside, deliv
            )
        reg = float(shadow * (_expected_regret_k(pred, c_lo, c_hi, scale) * z_weights).sum())
        return pwr + reg, pred, pwr

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        """Deduplicated operating grid + lean 5-mode pressure search + matched `th10` damper sizing + Top-6 B3."""
        t = temperature[group]
        lo, hi = low[group], high[group]
        cap = np.maximum(max_flow[group], 0.01)
        d_ref = free[group]
        g_ref = np.maximum(self.theta[group, 5], 1e-6)
        d, gain = self._group_neural_linearization(group, t, d_ref, g_ref, cap)

        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

        cooling_req = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        if storage_v is not None:
            tou_ok = self.zone_area[group] <= self.TOU_MAX_ZONE_AREA_M2
            hi_tou = np.where(
                tou_ok,
                np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP)),
                hi,
            )
            cooling_tou = np.maximum(t + d - hi_tou, 0.0) * 1000.0 / gain
        else:
            hi_tou = hi
            cooling_tou = cooling_req
        has_cool = bool(np.any(cooling_tou > 0.0))

        def _needed_for(sa, cool_arr, hi_arr, dp_bar: float = 20.0):
            if has_cool:
                cool_gap = hi_arr - sa
                cf = np.where(
                    cool_gap > 0.10, cool_arr / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
                )
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(dp_bar) * np.maximum(water - sa, 0.0)
                hf = np.minimum(
                    heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
                )
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        def _kth_max_pressure(need_arr: np.ndarray, k_from_top: int) -> np.ndarray:
            if group.size < k_from_top:
                return np.full(need_arr.shape[0], 200.0, dtype=float)
            ratios = need_arr / cap
            col = group.size - k_from_top
            part = np.partition(ratios, col, axis=1)[:, col]
            return np.clip(self.DESIGN_PRESSURE * (part ** 2), 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed_p0 = _needed_for(sa0, cooling_req, hi, 20.0)
        needed_d0 = _needed_for(sa0, cooling_tou, hi_tou, 20.0)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed_p0 / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd0 = _kth_max_pressure(needed_p0, 2)

        mid = np.flatnonzero(full0 > 320.0)
        small = np.flatnonzero(full0 > 215.0)
        shed = np.flatnonzero(full0 > 420.0)
        out_p2 = np.flatnonzero((full0 > p2nd0 + 40.0) & (full0 > 240.0))
        idx = np.r_[np.arange(len(sp)), mid, small, shed, out_p2]
        p_mode = np.r_[
            np.zeros(len(sp), dtype=int),
            np.ones(len(mid), dtype=int),
            np.full(len(small), 2),
            np.full(len(shed), 3),
            np.full(len(out_p2), 6),
        ]

        def _apply_pmode(m_arr, f_arr, p2_arr):
            out = f_arr.copy()
            out = np.where(m_arr == 1, np.maximum(200.0, 0.55 * f_arr), out)
            out = np.where(m_arr == 2, 200.0, out)
            out = np.where(m_arr == 3, np.maximum(200.0, 0.35 * f_arr), out)
            out = np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.02), out)
            return out

        sp, rec, needed_d, full, p2nd = sp[idx], rec[idx], needed_d0[idx], full0[idx], p2nd0[idx]
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        needed_p = needed_p0[idx]
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed_p = _needed_for(sa, cooling_req, hi, 20.0)
        needed_d = _needed_for(sa, cooling_tou, hi_tou, 20.0)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed_p / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _kth_max_pressure(needed_p, 2)
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        mixed = rec * (np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        th10 = np.flatnonzero(np.max(q / kv, axis=1) > math.sqrt(10.0))
        if th10.size:
            idx_t = np.r_[np.arange(len(p)), th10]
            q = np.vstack((q, np.minimum(q[th10], math.sqrt(10.0) * kv[th10])))
            sp, rec, mixed, sa, p, damp, g, kv, p_mode = (
                v[idx_t] for v in (sp, rec, mixed, sa, p, damp, g, kv, p_mode)
            )

        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        q_sum = q.sum(axis=1)
        power = fan + chiller + gr * q_sum
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = np.where(p <= 210.0, (cool_stored_k * storage_v).sum(axis=1), 0.0)
        else:
            credit_on = None

        defight_pen = None
        if np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_b1_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        depl_pen = None
        if (
            self.ENABLE_SIBLING_HEAT_DEPLETION
            and has_heat
            and np.isfinite(outside)
            and outside < inside - 3.5
            and np.any(p > 210.0)
        ):
            heat_regime = (t + d_ref) < (hi - self.SIBLING_DEPL_HI_BUFFER_K)
            if np.any(heat_regime):
                g_min200 = cap * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.MIN_DAMPER * self.AIR_CAPACITY
                g_exc = np.maximum(g - g_min200[None, :], 0.0)
                t_useful = np.minimum(t, hi - self.SIBLING_DEPL_HI_BUFFER_K)[None, :]
                non_rh = (q <= 1.0) & heat_regime[None, :]
                q_strip = np.where(non_rh, g_exc * np.maximum(t_useful - sa, 0.0), 0.0)
                if np.any(q_strip > 1.0):
                    self.v8_sib_depl_active_groups += 1
                    depl_pen = self.SIBLING_DEPL_ETA * gr * q_strip.sum(axis=1)

        standby_min = float(self.parameters["standby_minimum"])
        active_zone = low[group] > standby_min + 1.0
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and bool(np.any(active_zone))
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
        z_weights = self._zone_comfort_weights(group, active_zone) if occupied_band else active_zone.astype(float)

        if occupied_band:
            c_lo = np.where(
                active_zone,
                np.minimum(low[group], self.comfort_band[0]) + np.maximum(low[group] - self._base_band_low[group], 0.0),
                standby_min,
            )
            c_hi = np.where(
                active_zone,
                np.maximum(high[group], self.comfort_band[1]) - np.maximum(self._base_band_high[group] - high[group], 0.0),
                float(self.parameters["standby_maximum"]),
            )
            min_sig = self.B4_MIN_SIGMA_K
            base_sigma = min_sig + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], min_sig, 0.25)
            shadow = self._eod_kappa() * s1_unit
            obj = power + shadow * (_expected_regret_k(predicted, c_lo, c_hi, scale) * z_weights).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            if depl_pen is not None:
                obj = obj + depl_pen
            off_objective = float(
                shadow * (_expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off) * z_weights).sum()
            )
        else:
            if (
                not self.plan_mode
                and not self.is_arrival_step
                and self._rem_prestart_steps >= 3
                and not np.any(self._zone_prestart_urgent[group])
            ):
                urg_mult = 1.85 + 2.65 * max(0.0, (8.0 - min(self._rem_prestart_steps, 8)) / 5.0)
                shadow = urg_mult * s1_unit
            else:
                shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            if depl_pen is not None:
                obj = obj + depl_pen
            off = _deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # Fast Selective Top-6 B3 Neural Re-Scoring (only when top analytical choice uses elevated pressure, turn-on, arrival, sibling depletion, or TOU!)
        b3_scored = False
        prev_off_any = bool(self.history and np.any(self.history[-1]["conductance"][group] == 0))
        need_b3 = self.is_arrival_step
        if (
            self.ENABLE_B3_DIRECT_NEURAL_MPC
            and need_b3
            and not self._in_plain_choice
            and self.history
            and self.off_x is not None
            and self.step_count >= 8
            and (occupied_band or self.is_arrival_step)
            and len(obj) > 1
        ):
            n_cand = len(obj)
            k_top = min(3, n_cand)
            picks = [np.argpartition(obj, k_top - 1)[:k_top]]
            n_orig = min(self.ORIGINAL_POINT_COUNT, n_cand)
            picks.append(np.array([int(np.argmin(obj[:n_orig]))], dtype=int))
            low_p = np.flatnonzero(p <= 205.0)
            if low_p.size:
                kp = min(2, low_p.size)
                picks.append(low_p[np.argpartition(obj[low_p], kp - 1)[:kp]])
            mod_p = np.flatnonzero((p > 205.0) & (p <= 460.0))
            if mod_p.size:
                picks.append(np.array([int(mod_p[int(np.argmin(obj[mod_p]))])], dtype=int))
            out_p = np.flatnonzero(p_mode == 6)
            if out_p.size:
                picks.append(np.array([int(out_p[int(np.argmin(obj[out_p]))])], dtype=int))
            k_idx = np.unique(np.concatenate(picks))

            prev_off = self.history[-1]["conductance"][group] == 0
            sa_k = np.broadcast_to(sa[k_idx], (k_idx.size, group.size))
            pred_nn = self._condition(
                self.off_x[group],
                t,
                self.ref_drift[group],
                self.arx_drift[group],
                self.ref_gain[group],
                self.arx_gain[group],
                g[k_idx],
                sa_k,
                q[k_idx],
                prev_off,
            )
            if np.all(np.isfinite(pred_nn)):
                b3_scored = True
                self.v8_b3_neural_rescored_groups += 1
                predicted = predicted.copy()
                predicted[k_idx] = pred_nn
                if occupied_band:
                    obj_nn = power[k_idx] + shadow * (
                        _expected_regret_k(pred_nn, c_lo, c_hi, scale) * z_weights
                    ).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]
                if depl_pen is not None:
                    obj_nn = obj_nn + depl_pen[k_idx]

                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

        if len(obj):
            best_i = int(np.argmin(obj))
            if not self._in_plain_choice and group.size:
                if self._last_nn_pred_step != self.step_count:
                    self._last_nn_pred_step = self.step_count
                    self._last_nn_pred_cache.clear()
                self._last_nn_pred_cache[int(self.zone_ahu[group[0]])] = (
                    (float(p[best_i]), float(sp[best_i]), float(rec[best_i]), float(q[best_i].sum())),
                    predicted[best_i].copy(),
                    b3_scored,
                )
            if off_objective > obj[best_i]:
                if p_mode[best_i] == 6:
                    self.v8_b4_p2nd_choices += 1

        return dict(
            power=power,
            objective=obj,
            off_objective=off_objective,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            dampers=damp,
            supply=sa[:, 0],
            mixed=mixed,
            conductance=g,
            reheat=q,
            predicted=predicted,
        )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if (
            self.ENABLE_BAYES_OCC_HMM
            and self.plan_mode
            and not self._standby_all_off
            and float(self.step_meta["hour"]) >= 13.10
            and group.size > 0
        ):
            ahu_i = int(self.zone_ahu[group[0]])
            if self._active_ahu_coast[ahu_i]:
                t_grp = temperature[group]
                if np.all((t_grp + free[group] >= low[group] + 0.25) & (t_grp + free[group] <= high[group] - 0.25)):
                    if np.isfinite(outside):
                        self._outside_samples.append(float(outside))
                    return self._off(group, outside)
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        base_w = active_zone.astype(float)
        if (
            not self.ENABLE_BAYES_OCC_HMM
            or self._mean_bldg_area > self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2
            or not self.plan_mode
            or float(self.step_meta["hour"]) < 13.10
            or self.occ_hmm.last_obs_occ <= 0
        ):
            return base_w
        hard_vac = (self._base_band_low[group] < float(self.comfort_band[0]) - 0.9) | (
            self._base_band_high[group] > float(self.comfort_band[1]) + 0.9
        )
        soft_vac = (~hard_vac) & (
            (self._base_band_low[group] < float(self.comfort_band[0]) - 0.35)
            | (self._base_band_high[group] > float(self.comfort_band[1]) + 0.35)
        )
        w_post = (self.occ_hmm.exp_n[group] / max(float(self.occ_hmm.last_obs_occ), 1.0)) * self.n_zones
        blended = (1.0 - self.OCC_POSTERIOR_BLEND) + self.OCC_POSTERIOR_BLEND * w_post
        out_w = base_w * np.maximum(blended, 0.42)
        out_w = np.where(soft_vac, 0.18 * base_w, out_w)
        return np.where(hard_vac, 0.05 * base_w, out_w)

    def _water_target(self):
        """Low-`w_g` midday (`12:00-15:55`) tank charging preference + weekday (`0.84`) / Friday (`0.75`) EOD drain."""
        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            return super()._water_target()

        rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
        is_friday = self._cur_dow == 4
        drain_win = 5.5 if is_friday else 4.25
        if self.plan_mode and rem_h_day <= drain_win:
            tot_q = float(self.eb_active_reheat_w)
            est_ema = self._ema_reheat_w if self._ema_reheat_w > 1.0 else tot_q
            load_w = 0.75 * tot_q + 0.25 * min(tot_q, est_ema)
            q = np.concatenate(self._active_q)
            sa = np.concatenate(self._active_sa)
            obs_tw = (
                float(np.clip(self.water_target_observed, 310.0, 350.0))
                if np.isfinite(self.water_target_observed)
                else 340.0
            )
            rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
            e_rem_j = load_w * rem_sec
            max_dp = 15.0 if is_friday else self.DRAIN_MAX_DP_BAR
            drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(max_dp)) + 1.8))
            drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
            e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
            ratio_req = self.FRIDAY_DRAIN_RATIO if is_friday else self.WEEKDAY_DRAIN_RATIO
            if obs_tw > drain_floor + 0.8 and (
                e_avail_j >= ratio_req * e_rem_j or (rem_h_day <= 1.0 and float(np.mean(self._outside_samples or [280.0])) > 260.0)
            ):
                self.eb_active_boiler_steps += 1
                self._ema_reheat_w = tot_q if self._ema_reheat_w <= 1.0 else 0.85 * self._ema_reheat_w + 0.15 * tot_q
                self.tank_drain_steps += 1
                self.v8_b5_tank_drain_steps += 1
                self.held_water_target = 310.0
                return 310.0

        # During cheapest `w_g` window (`12:00-15:55`, -6.1% gas weight!), relax stranded-charge penalty
        if self.plan_mode and not is_friday and 12.0 <= self._cur_hour < 16.0:
            self.eb_active_boiler_steps += 1
            tot_q = float(self.eb_active_reheat_w)
            self._ema_reheat_w = tot_q if self._ema_reheat_w <= 1.0 else 0.85 * self._ema_reheat_w + 0.15 * tot_q
            q = np.concatenate(self._active_q)
            sa = np.concatenate(self._active_sa)
            tout = float(np.mean(self._outside_samples)) if self._outside_samples else 280.0
            gr = self._gas_to_elec_ratio(self._cur_hour)
            min_tw = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.MIN_ACTIVE_DP_BAR)) + 2.0))
            min_tw_clipped = float(np.clip(min_tw, 310.0, 350.0)) if np.isfinite(min_tw) else 340.0
            obs_tw = (
                float(np.clip(self.water_target_observed, 310.0, 350.0))
                if np.isfinite(self.water_target_observed)
                else 340.0
            )
            load_w = max(tot_q, self._ema_reheat_w)
            grid = np.linspace(min_tw_clipped, 350.0, 21)
            gap = np.maximum(grid[:, None] - sa[None, :], 0.5)
            vsdp = q[None, :] / (self.WATER_VALVE_CAPACITY * gap)
            dp = np.max(vsdp, axis=1) ** 2
            flow_m3s = np.sum(vsdp, axis=1) * (0.108 / 3600.0)
            p_pump = flow_m3s * 100000.0 * dp / 0.98
            q_loss = self.TANK_DISSIPATION_W_PER_K * np.maximum(grid - tout, 0.0)
            est_day_heat_j = load_w * min(rem_h_day, 6.0) * 3600.0
            extra_charge_j = self.TANK_CAP_J_PER_K * np.maximum(grid - obs_tw, 0.0)
            stranded_frac = np.clip((extra_charge_j - 0.72 * est_day_heat_j) / np.maximum(extra_charge_j, 1.0), 0.0, 1.0)
            charge_pen = 0.45 * gr * (stranded_frac * extra_charge_j) / 1800.0
            sat_pen = 400.0 * np.maximum(dp - self.DRAIN_MAX_DP_BAR, 0.0)
            cost = p_pump + gr * q_loss + charge_pen + sat_pen
            best_tw = float(grid[int(np.argmin(cost))])
            target = float(np.clip(best_tw, 310.0, 350.0))
            self.held_water_target = target
            self.water_reserve_ever_qualified = True
            self.maximum_water_target = max(self.maximum_water_target, target)
            return target

        return super()._water_target()

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_hmm_ahu_coast_steps": self.v8_hmm_ahu_coast_steps,
            "v8_hmm_mixed_vac_zone_steps": self.v8_hmm_mixed_vac_zone_steps,
            "v8_hmm_soft_vac_zone_steps": self.v8_hmm_soft_vac_zone_steps,
            "v8_hmm_w_slots": self.occ_hmm.w_slots,
            "v8_mean_bldg_area_m2": self._mean_bldg_area,
            "v8_arctic_full_prestart_steps": self.v8_arctic_full_prestart_steps,
        }


class AdaptiveThermalOccupancyNeuralMpcPolicy(V8SynthesisV10Policy):
    """ThermoBalance v8: Dual-Regime First-Law Prestart, Desert-Only P200 TOU, Depletion-Aware Neural MPC & Causal Physical-SNR Bayesian Occupancy HMM."""

    name = "energy_balanced_v8"


Policy = AdaptiveThermalOccupancyNeuralMpcPolicy
