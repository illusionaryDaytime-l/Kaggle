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



# Frozen Task 009 B7 inference and weights.
import base64
import hashlib
import json
import zlib


WEIGHTS_SHA256 = "7549d9849222f430746bcbdb2ff7f1bcf608bd65d54e7080e915218b19ddf72b"
EMBEDDED_WEIGHTS_JSON = r'''{
  "version": 1,
  "sha256": "7549d9849222f430746bcbdb2ff7f1bcf608bd65d54e7080e915218b19ddf72b",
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


class V5NeuralRuntime:
    """Inference accepts dense zones plus their AHU assignments in any order."""
    def __init__(self,weights):
        raw = zlib.decompress(base64.b64decode(weights['payload'],validate=True))
        if (weights['version'] != 1 or weights['sha256'] != WEIGHTS_SHA256
                or hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA256):
            raise ValueError('Invalid V5 weights')
        end = 4+int.from_bytes(raw[:4],'little')
        self.w = {k:np.frombuffer(raw,dtype=d,count=math.prod(s),offset=end+off).reshape(s).astype('f4')
                  for k,(s,d,off) in json.loads(raw[4:end]).items()}

    @staticmethod
    def sigmoid(x):
        return 1/(1+np.exp(-np.clip(x,-60,60)))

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
        h = h/np.sqrt((h*h).mean(axis=-1,keepdims=True)+1e-5)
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

    def dynamics(self,x,idx):
        h = self.encoder(np.clip((x-self.w['mean'])/self.w['std'],-12,12),'zone')
        inv,order,starts,counts = self.topology(idx)
        mean = np.add.reduceat(h[order],starts,axis=0)/counts
        y = self.head(np.concatenate((h,mean[inv]),axis=-1),'zone.head')
        w = self.sigmoid(y[:,0]+4*x[:,3]-2)
        return np.stack((x[:,0]+w*(x[:,1]-x[:,0])+.5*np.tanh(y[:,1]),
                         .003+.45*self.sigmoid(y[:,2]-3),2*np.tanh(y[:,3])),axis=-1)

    def advisor(self,x,idx):
        h = self.encoder(x,'advisor')
        inv,order,starts,counts = self.topology(idx)
        sorted_h = h[order]
        pool = np.concatenate((np.add.reduceat(sorted_h,starts,axis=0)/counts,
                               np.maximum.reduceat(sorted_h,starts,axis=0)),axis=-1)
        z = self.head(np.concatenate((h,pool[inv]),axis=-1),'advisor.zone_head')
        a = self.head(pool,'advisor.ahu_head')[:,0]
        b = self.head(pool.mean(axis=0),'advisor.boiler_head')
        return (bound(z,np.array([-8,-4,-.04,-.04],dtype='f4'),np.array([4,8,.25,.25],dtype='f4')),
                bound(a,-2.2,.5),np.array([bound(b[0],-15,8),b[1]],dtype='f4'))

    def dynamics_group(self,x):
        """Independent candidates × all terminals of one AHU × 36 features."""
        h = self.encoder(np.clip((x-self.w['mean'])/self.w['std'],-12,12),'zone')
        pooled = np.broadcast_to(h.mean(axis=-2,keepdims=True),h.shape)
        y = self.head(np.concatenate((h,pooled),axis=-1),'zone.head')
        return x[...,0]+self.sigmoid(y[...,0]+4*x[...,3]-2)*(x[...,1]-x[...,0])+.5*np.tanh(y[...,1])


class NeuralHybridMpcPolicy(FlowSlabMpcPolicy):
    """B7 neural delay observer, action-conditioned guards and full-strength prestart advisor."""
    name = "energy_balanced_v5"

    def __init__(self, building_meta_data, action_spec, parameters=None):
        self.net = V5NeuralRuntime(json.loads(EMBEDDED_WEIGHTS_JSON))
        super().__init__(building_meta_data, action_spec, parameters)

    def reset(self):
        super().reset()
        self.ahu_area = np.maximum(np.bincount(self.zone_ahu,weights=self.zone_area,minlength=self.num_ahus),1e-9)
        self.reference_observer._group_temperature = self._group_temperature
        self.weather_history = deque(maxlen=289)
        self.prior_meta = self.neural_prefit = None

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
        return action

    def _free_drift(self,t,outside,mode):
        if self.arx_observer_mode and self.history and self.prior_meta is not None:
            last = self.history[-1]
            before = self.history[-2] if len(self.history)>1 else None
            frame = observer_frame(self,t,last,before,self.arx_current_delta,self.prior_meta)
            delta = self.net.dynamics(zone_features(frame,self.prior_forecast),self.zone_ahu)[:,0]
            self.neural_prefit = t+delta
            gain = self.theta[:,5]/1000
            return delta*(1+gain*last['conductance'])-gain*(last['conductance']*(last['supply']-t)+last['reheat'])
        return super()._free_drift(t,outside,mode)


    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        m = self.step_meta
        outside = np.array([self._temperature(obs,i,'outside_air_temperature_sensor',290.)
                            for i in self.outside_obs])[self.zone_ahu]
        zero = np.zeros_like(t)
        cmd = dict(outside=outside,conductance=zero,reheat=zero,supply=outside,slow=self.slow_temperature,
                   slab_fast=self.slab_fast,slab_slow=self.slab_slow)
        frame = observer_frame(self,t,cmd,self.history[-1] if self.history else None,
                              t-self.arx_observed if self.arx_observed is not None else zero,m)
        self.off_x = zone_features(frame,self.forecast)
        self.off_prediction = self.net.dynamics(self.off_x,self.zone_ahu)
        self.ref_drift = frame['ref_free_drift']
        self.arx_drift = frame['arx_pred']-t
        self.ref_gain = self.reference_observer.theta[:,5]
        self.arx_gain = self.arx_theta[:,5]/(1+self.arx_theta[:,1]/20)
        hour,rem = m['hour'], m['rem_to_start_h']
        pre = 2<=hour<6 and 0<rem<=4
        if pre:
            low, high = self._advisor_band(t, outside, low, high, mode)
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
        zones, _, _ = self.net.advisor(x, self.zone_ahu)
        zl,zh = zones[:,:2].T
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
        """Update just the command-dependent columns for one or many candidates."""
        g,q = np.asarray(g)/1000.,np.asarray(q)/1000.
        pw = g*(sa-t)+q
        rd,ad = (ref+rg*pw)/(1+rg*g),(arx+ag*pw)/(1+ag*g)
        shape = (*pw.shape,36)
        x = np.broadcast_to(x,shape).copy()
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

    def _candidate_objectives(self,group,temperature,free,low,high,max_flow,outside,water):
        data = super()._candidate_objectives(group,temperature,free,low,high,max_flow,outside,water)
        t,lo,hi = temperature[group],low[group],high[group]
        off_lo,off_hi = lo,hi
        if self.plan_mode and self._cur_hour<self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group]>.02)
            off_lo = np.minimum(lo,self.comfort_band[0]+reserve)
            off_hi = np.maximum(hi,self.comfort_band[1]-reserve)
        off = _deviation(t+self.off_prediction[group,0],off_lo,off_hi)
        data['off_objective'] = self.parameters['comfort_cost']*(off+2*off**2).sum()
        return data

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


Policy = NeuralHybridMpcPolicy
