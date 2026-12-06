"""Colab CPU worker for the frozen V3 diagnostic. See run_diag_v3_colab.py."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time

WORK = Path("/content/work")
KIT = WORK / "starter-kit"
OOD = WORK / "ood_scenarios"
TRAIN = KIT / "smart_buildings/training_scenarios"
STEPS = 8640
TRAIN_KEYS = [f"building_train_{pair}" for pair in (
    "1/fairbanks_1", "8/fairbanks_8", "2/fairbanks_2", "1/phoenix_5",
    "8/phoenix_4", "4/singapore_3", "4/denver_2", "7/atlanta_8",
)]
WEATHERS = ["minneapolis_1", "phoenix_5", "fairbanks_3", "singapore_2", "denver_1",
            "atlanta_4", "minneapolis_2", "phoenix_7", "fairbanks_1", "singapore_5"]
OOD_KEYS = [f"ood_b{i // 2}/{w}" for i, w in enumerate(WEATHERS)]
SLOTS = [f"18:{m:02d}" for m in range(30, 60, 5)]
BUCKETS = ["weekend_or_holiday", "night_idle", "early_prestart", "prestart_ramp", "step_0555",
           "morning_0600_0700", "morning_0700_1200", "afternoon_1200_1730", "late_1730_1830", *SLOTS]
METERS = ["blower", "chiller", "pump", "burner"]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote_setup():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))


def building_stats(config, zone_map, n_zones, n_ahus):
    from smart_buildings.smart_control.utils import scenario_generator as sg
    from smart_buildings.smart_control.utils.materials import envelope_capacity, facade_u
    import numpy as np

    mats = config["materials"]
    area = float(np.count_nonzero(zone_map == 0) * (sg.CONTROL_VOLUME_CM / 100) ** 2)
    return dict(seed=config["seed"], config=config, grid_shape=list(zone_map.shape),
                grid_cvs=int(zone_map.size), n_zones=n_zones, n_ahus=n_ahus,
                area_m2=area, area_per_ahu=area / n_ahus,
                occ_per_zone=config["simulation"]["occupants_per_zone"], U=facade_u(mats),
                C_MJ_m3K=envelope_capacity(mats) / 1e6, mass_rho=mats["interior_mass_cv_density"])


def prepare():
    import numpy as np
    import yaml
    from smart_buildings import run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg

    scan, valid = [], []
    limit = 450_000
    for seed in range(500, 1000):
        config = fg.build_config(seed, f"candidate_{seed}", "composite")
        sc = sg.scenario_config_from_dict(config)
        random.seed(seed)
        np.random.seed(seed)
        generator = sg._create_floor_plan_generator(sc.floor_plan)
        generator.generate()
        grid = generator.export_zone_map()
        record = dict(seed=seed, grid_shape=list(grid.shape), grid_cvs=int(grid.size))
        try:
            fg.check_zone_floor_areas(sc)
        except ValueError as exc:
            record.update(valid=False, reason=str(exc))
        else:
            zones = generator.get_num_rooms()
            ahus = max(sc.ahu.num_ahus, sg.required_ahus(zones, sc.ahu.max_zones_per_ahu))
            valid.append((seed, grid.size, zones, ahus, record["grid_shape"]))
            record["valid"] = True
        scan.append(record)
        candidates = [r for r in valid if r[1] <= limit]
        if len(candidates) >= 5:
            break
        if seed == 540:
            limit = 550_000
            candidates = [r for r in valid if r[1] <= limit]
            if len(candidates) >= 5:
                break
    if len(candidates) < 5:
        raise RuntimeError("Insufficient valid OOD geometries")
    selected = candidates[:5]
    seeds = [r[0] for r in selected]
    material_seed = int.from_bytes(hashlib.sha256(repr(seeds).encode()).digest()[:8], "big")
    mats = fg.draw_materials(random.Random(material_seed), 5)
    buildings, pairs = {}, []
    for i, ((seed, size, zones, ahus, _), materials) in enumerate(zip(selected, mats)):
        name = f"ood_b{i}"
        cfg = fg.build_config(seed, name, "composite", materials)
        for weather in WEATHERS[2*i:2*i+2]:
            folder = generate_pair(cfg, weather)
            grid = np.load(folder / "zone_map.npy", mmap_mode="r")
            if size != grid.size:
                raise ValueError("Generated grid differs from scanned geometry")
            stats = building_stats(cfg, grid, zones, ahus)
            weather_path = KIT / "smart_buildings/weather" / f"{weather}.yaml"
            strip = yaml.safe_load(weather_path.read_text())
            pairs.append(dict(building=name, weather=weather, weather_config=strip,
                              seen_in_train30=any(TRAIN.glob(f"*/{weather}/config.gin")),
                              weather_csv_sha256=digest(weather_path.parent / strip["weather_csv"]),
                              file_sha256={p: digest(folder / p) for p in
                                           ("floor_plan.npy", "zone_map.npy", "config.gin")}))
        buildings[name] = stats
    spec = dict(steps=STEPS, selected_seeds=seeds, cv_limit=limit, scan=scan,
                material_rng_seed=material_seed, default_ranges=fg.DEFAULT_RANGES,
                buildings=buildings, pairs=pairs)
    write_json(WORK / "ood10_spec.json", spec)
    print("Frozen OOD seeds", seeds, flush=True)


def generate_pair(config, weather):
    import yaml
    from smart_buildings.smart_control.utils import scenario_generator as sg
    OOD.mkdir(parents=True, exist_ok=True)
    # Each process owns its scenario directory, including its input YAML.
    folder = OOD / config["name"] / weather
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "building.yaml"
    path.write_text(yaml.safe_dump(config))
    sc = sg.load_scenario_from_parts(str(path), weather, str(OOD))
    return Path(sg.generate_scenario_from_config(sc)["output_dir"])


def pair_directory(key):
    if key in TRAIN_KEYS:
        return TRAIN / key
    spec = json.loads((WORK / "ood10_spec.json").read_text())
    name, weather = key.split("/")
    pair = next(p for p in spec["pairs"] if (p["building"], p["weather"]) == (name, weather))
    folder = generate_pair(spec["buildings"][name]["config"], weather)
    for filename, expected in pair["file_sha256"].items():
        if digest(folder / filename) != expected:
            raise ValueError(f"Frozen file mismatch in {key}/{filename}")
    csv = KIT / "smart_buildings/weather" / pair["weather_config"]["weather_csv"]
    if digest(csv) != pair["weather_csv_sha256"]:
        raise ValueError(f"Frozen weather mismatch in {key}")
    return folder


def marginal_weights(fn, info):
    from smart_buildings.smart_control.utils.conversion_utils import proto_to_pandas_timestamp
    start = proto_to_pandas_timestamp(info.start_timestamp)
    end = proto_to_pandas_timestamp(info.end_timestamp)
    e, g = fn._electricity_energy_cost, fn._natural_gas_energy_cost
    weights = [0.0, 0.0]
    for e_fn, g_fn, weight in ((e.cost, g.cost, fn.energy_cost_weight),
                                (e.carbon, g.carbon, fn.carbon_emission_weight)):
        denom = e_fn(start, end, fn._max_electricity_rate) + g_fn(start, end, fn._max_natural_gas_rate)
        if denom > 0:
            weights[0] += weight * e_fn(start, end, 1.0) / denom
            weights[1] += weight * g_fn(start, end, 1.0) / denom
    return weights


def bucket(minute):
    for upper, name in ((120, "night_idle"), (300, "early_prestart"), (355, "prestart_ramp"),
                        (360, "step_0555"), (420, "morning_0600_0700"), (720, "morning_0700_1200"),
                        (1050, "afternoon_1200_1730"), (1110, "late_1730_1830")):
        if minute < upper:
            return name
    return SLOTS[(minute-1110)//5] if minute < 1140 else "night_idle"


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def reference_error(policy, obs):
    """Mirror CausalIdentifiedReservePolicy's pre-fit forecast before get_action updates it."""
    import numpy as np
    old = policy.previous_observed
    delay = int(policy.parameters["observation_delay"])
    if old is None or len(policy.history) <= delay:
        return 0.0, 0
    action = policy.history[-delay-1]
    ref = policy.reference_observer
    features = ref._features(old, action["outside"], action["mode"], action["slow"])
    drift = np.einsum("ij,ij->i", ref.theta[:, :5], features) + ref.residual
    gain = ref.theta[:, 5] / 1000.0
    prediction = (old + drift + gain * (action["conductance"] * action["supply"] + action["reheat"])) / (
        1 + gain * action["conductance"])
    observed = policy._zone_temperatures(np.asarray(obs, dtype=float).reshape(-1))
    valid = np.isfinite(observed - prediction) & (np.abs(observed-old) <= 8)
    return float(np.abs(observed[valid] - prediction[valid]).sum()), int(valid.sum())


def close(a, b, name, tol=1e-6):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > tol:
        raise ValueError(f"{name}: {a} vs {b}")


class Plant:
    """Record actual coil/tank calculations, passing through the original return values."""
    def __init__(self, sim):
        self.sim = sim
        self.hvac = sim.hvac
        self.hws = self.hvac.hot_water_system
        self.ahus = self.hvac.air_handler.ahus
        self.groups = defaultdict(list)
        self.coils = {}
        self.tank_w = None
        for key, v in self.hvac.vavs.items():
            rooms = self.hvac.get_zones_for_vav(key)
            # Generated competition scenarios have a single terminal per room.
            if len(rooms) != 1 or len(self.hvac.get_vav_ids_for_zone(rooms[0])) != 1:
                raise ValueError("Unexpected shared terminal topology")
            self.groups[v.air_handler.device_id()].append(
                (key, v, rooms[0], len(sim.building.room_dict[rooms[0]])))
            self.tap(v, "compute_reheat_energy_rate", lambda value, k=key: self.coils.__setitem__(k, value))
        self.tap(self.hws._heat_source, "compute_thermal_dissipation_rate",
                 lambda value: setattr(self, "tank_w", value))
        self.sums = Counter()
        self.dp = []
        self.weight_range = [[float("inf"), 0.0], [float("inf"), 0.0]]

    @staticmethod
    def tap(device, name, record):
        calculate = getattr(device, name)
        def measured(*args, **kwargs):
            result = calculate(*args, **kwargs)
            record(result)
            return result
        setattr(device, name, measured)

    def start(self):
        self.coils.clear()
        self.tank_w = None

    def record(self, fn, info, start_temps, outside, ec):
        import numpy as np
        s = self.sums
        kw_hours_per_watt = self.sim.time_step_sec / 3_600_000
        if len(self.coils) != len(self.hvac.vavs) or self.tank_w is None:
            raise ValueError("Missing plant measurements")
        w_e, w_g = marginal_weights(fn, info)
        for bounds, w in zip(self.weight_range, [w_e, w_g]):
            bounds[:] = min(bounds[0], w), max(bounds[1], w)
        ah, boilers = info.air_handler_reward_infos.values(), info.boiler_reward_infos.values()
        if not len(boilers) or len(info.heat_pump_reward_infos):
            raise ValueError("Expected a gas boiler")
        rates = [sum(a.blower_electrical_energy_rate for a in ah),
                 sum(abs(a.air_conditioning_electrical_energy_rate) for a in ah),
                 sum(b.pump_electrical_energy_rate for b in boilers),
                 sum(b.natural_gas_heating_energy_rate for b in boilers)]
        attributed = 0.0
        for name, rate, w in zip(METERS, rates, (w_e, w_e, w_e, w_g)):
            fuel = "gas" if name == "burner" else "elec"
            s[f"{name}_{fuel}_kwh"] += rate * kw_hours_per_watt
            s[f"{name}_reward_loss"] += rate * w
            attributed += rate * w
        close(attributed, ec, "meter attribution")
        s["coil_reheat_kwh"] += sum(self.coils.values()) * kw_hours_per_watt
        s["tank_loss_kwh"] += self.tank_w * kw_hours_per_watt
        overlap = False
        on_count = 0
        for ahu in self.ahus:
            group = self.groups[ahu.device_id()]
            occupied = any(info.zone_reward_infos[z].average_occupancy > 0 for _, _, z, _ in group)
            s["occupied_ahu_steps"] += int(occupied)
            if ahu.run_command != 1:
                continue
            on_count += 1
            s["on_occupied"] += int(occupied)
            s["on_steps"] += 1
            dp = ahu.supply_air_static_pressure_sensor
            dampers = [v.damper_setting for _, v, _, _ in group]
            s["minimum_pressure"] += int(dp <= 220)
            s["light"] += int(sum(v.damper_setting > .15 or self.coils[k] > 10 for k, v, _, _ in group) <= 2)
            s["pressure_outlier"] += int(dp > 400 and max(dampers) > .5 and np.median(dampers) <= .15)
            area_t = sum(start_temps[z]*a for _, _, z, a in group) / sum(a for _, _, _, a in group)
            flow = [v.unrestricted_flow_rate_demand if v.damper_setting > 0 and v.max_air_flow_rate > 0 else 0.
                    for _, v, _, _ in group]
            flow_t = (sum(f*start_temps[z] for f, (_, _, z, _) in zip(flow, group)) / sum(flow)
                      if sum(flow) else area_t)
            mismatch = abs(flow_t-area_t)
            s["return_abs"] += mismatch
            s["return_max"] = max(s["return_max"], mismatch)
            load = ahu.air_flow_rate * (1-ahu.recirculation) * 1.2 * 1006 * (flow_t-outside)
            s["ventilation_heat_loss_kwh"] += max(0., load)*kw_hours_per_watt
            s["ventilation_cool_load_kwh"] += max(0., -load)*kw_hours_per_watt
            coil = sum(self.coils[k] for k, _, _, _ in group)
            # Both thermal loads use the same applied interval's entering temperatures.
            if abs(ahu.compute_cooling_electrical_energy_rate(flow_t, outside)) > 10 and coil > 10:
                overlap = True
                s["simultaneous_reheat_ahu_steps"] += 1
                s["simultaneous_reheat_kwh"] += coil * kw_hours_per_watt
        s["simultaneous_reheat_chiller_steps"] += int(overlap)
        if self.hws._pump.run_status == 1:
            self.dp.append(self.hws.differential_pressure_setpoint)
            valves = [v.reheat_valve_setting for v in self.hvac.vavs.values()]
            s["pump_ratio"] += max(valves) / max(np.mean(valves), 1e-6)
        return on_count

    def result(self, n):
        import numpy as np
        s = self.sums
        keys = ["coil_reheat_kwh", "tank_loss_kwh", "ventilation_heat_loss_kwh", "ventilation_cool_load_kwh",
                "simultaneous_reheat_chiller_steps", "simultaneous_reheat_ahu_steps", "simultaneous_reheat_kwh"]
        plant = {k: s[k] for k in keys}
        for m in METERS:
            key = f"{m}_{'gas' if m == 'burner' else 'elec'}_kwh"
            plant[key] = s[key]
            plant[m+"_reward_loss"] = s[m+"_reward_loss"] / n
        plant.update(w_e_step_range=self.weight_range[0], w_g_step_range=self.weight_range[1])
        control = dict(occupied_ahu_steps=s["occupied_ahu_steps"], on_ahu_steps=s["on_steps"],
                       on_occupied_ahu_steps=s["on_occupied"], pump_on_steps=len(self.dp),
                       ahu_on_frac_occupied=ratio(s["on_occupied"], s["occupied_ahu_steps"]),
                       ahu_min_pressure_frac=ratio(s["minimum_pressure"], s["on_steps"]),
                       ahu_light_zone_frac=ratio(s["light"], s["on_steps"]),
                       ahu_pressure_outlier_frac=ratio(s["pressure_outlier"], s["on_steps"]),
                       t_ret_area_vs_flow_mae_k=ratio(s["return_abs"], s["on_steps"]),
                       t_ret_area_vs_flow_max_k=s["return_max"] if s["on_steps"] else None,
                       pump_dp_mean_when_on=float(np.mean(self.dp)) if self.dp else None,
                       pump_dp_p90_when_on=float(np.percentile(self.dp, 90)) if self.dp else None,
                       pump_outlier_ratio_mean=ratio(s["pump_ratio"], len(self.dp)))
        return plant, control


def count_comfort_windows(s, in_comfort_mode, graded_minute, occupied):
    if not in_comfort_mode:
        return
    windows = ["all"]
    if 360 <= graded_minute < 390:
        windows.append("0600_0630")
    if 1020 <= graded_minute <= 1135:
        windows.append("1700_1855")
    for window in windows:
        s["mode_"+window] += 1
        s["empty_"+window] += int(not occupied)


def comfort_window_metrics(s):
    metrics = {}
    for window in ("all", "0600_0630", "1700_1855"):
        suffix = "" if window == "all" else "_"+window
        metrics["comfort_mode_steps"+suffix] = s["mode_"+window]
        metrics["zero_occ_comfort_mode_steps"+suffix] = s["empty_"+window]
        metrics["pct_comfort_mode_steps_with_zero_occ"+suffix] = ratio(100*s["empty_"+window], s["mode_"+window])
    return metrics


class Comfort:
    def __init__(self, comfort_band):
        self.comfort_band = tuple(comfort_band)
        self.s = Counter()
        self.daily = defaultdict(lambda: defaultdict(Counter))
        self.day_occ = Counter()
        self.coast = None
        self.coasts = []
        self.last_on = None

    def record(self, action_ts, grade_ts, graded_comfort_mode, info, reward, c, ec, n_on, before):
        import numpy as np
        s = self.s
        rows = info.zone_reward_infos
        ids = list(before)
        temp = np.fromiter((rows[z].zone_air_temperature for z in ids), float)
        people = np.fromiter((rows[z].average_occupancy for z in ids), float)
        heat = np.fromiter((rows[z].heating_setpoint_temperature for z in ids), float)
        cool = np.fromiter((rows[z].cooling_setpoint_temperature for z in ids), float)
        if graded_comfort_mode != ((heat[0], cool[0]) == self.comfort_band):
            raise ValueError("Schedule mode and graded zone setpoints disagree")
        dev = np.maximum.reduce([heat-temp, temp-cool, np.zeros_like(temp)])
        occ = people.sum()
        s["max_dev"] = max(s["max_dev"], dev.max())
        self.day_occ[grade_ts.date()] += occ
        if occ:
            s["occupied"] += 1
            s["violation"] += int(np.any((people > 0) & (dev > 0)))
            s["max_occ_dev"] = max(s["max_occ_dev"], dev[people > 0].max())
            zone_loss = .6 * people / occ * np.where(dev <= 5., dev/5., 1 + ((dev-5.)/5.)**2)
            close(zone_loss.sum(), c, "occupied zone decomposition")
            for key, mask in (("linear", dev <= 5), ("quadratic", dev > 5),
                              ("cold", temp < heat), ("hot", temp > cool)):
                s[key] += zone_loss[mask].sum()
        minute = action_ts.hour*60 + action_ts.minute
        graded_minute = grade_ts.hour*60 + grade_ts.minute
        count_comfort_windows(s, graded_comfort_mode, graded_minute, occ > 0)
        slot = bucket(minute)
        b = self.daily[action_ts.date()][slot]
        b.update(step_count=1, comfort_loss=c, energy_carbon_loss=ec, total_loss=abs(reward))
        if slot in SLOTS:
            b["below"] += np.maximum(294-temp, 0).mean()
            b["above"] += np.maximum(temp-297, 0).mean()
        if minute == 1135 and n_on == 0:
            self.coast = dict(date=action_ts.date().isoformat(), elapsed=0,
                              previous_on=bool(self.last_on), base=np.array([before[z] for z in ids]),
                              keys=ids, samples={})
            self.coasts.append(self.coast)
        if self.coast:
            event = self.coast
            if n_on:
                self.coast = None
            else:
                event["elapsed"] += 5
                elapsed = event["elapsed"]
                if elapsed in (5, 30, 60):
                    delta = np.array([rows[z].zone_air_temperature for z in event["keys"]]) - event["base"]
                    event["samples"][elapsed] = dict(signed_mean_k=float(delta.mean()),
                        mean_abs_k=float(np.abs(delta).mean()), mean_drop_k=float(np.maximum(-delta, 0).mean()),
                        mean_rise_k=float(np.maximum(delta, 0).mean()), min_k=float(delta.min()), max_k=float(delta.max()))
                if elapsed == 60:
                    self.coast = None
        self.last_on = n_on

    def result(self, n):
        import pandas as pd
        from smart_buildings.smart_control.utils.conversion_utils import is_work_day
        combined = {k: Counter() for k in BUCKETS}
        nonworking = set()
        for day, slots in self.daily.items():
            # At episode edges only a fraction of a weekday may be observed.
            # Require the occupied window or the occupancy model's holiday calendar.
            empty = self.day_occ[day] == 0
            observed_daytime = slots.get("morning_0700_1200", {}).get("step_count", 0) == 60
            if day.weekday() >= 5 or (empty and (observed_daytime or not is_work_day(pd.Timestamp(day)))):
                nonworking.add(day.isoformat())
            for key, counters in slots.items():
                combined["weekend_or_holiday" if day.isoformat() in nonworking else key].update(counters)
        buckets, eod = {}, {}
        for key, b in combined.items():
            count = b["step_count"]
            buckets[key] = {field: b[field] for field in ("step_count", "comfort_loss", "energy_carbon_loss", "total_loss")}
            if key in SLOTS:
                eod[key] = dict(step_count=count, mean_comfort_loss=ratio(b["comfort_loss"], count),
                    mean_energy_carbon_loss=ratio(b["energy_carbon_loss"], count),
                    mean_zone_delta_below_294_k=ratio(b["below"], count), mean_zone_delta_above_297_k=ratio(b["above"], count))
        coast = {}
        for horizon in (5, 30, 60):
            events = [e for e in self.coasts if e["date"] not in nonworking and horizon in e["samples"]]
            samples = [e["samples"][horizon] for e in events]
            coast[f"dT_{horizon}min"] = dict(windows=len(events), prior_on_windows=sum(e["previous_on"] for e in events),
                **{k: ratio(sum(sample[k] for sample in samples), len(samples)) for k in
                   ("signed_mean_k", "mean_abs_k", "mean_drop_k", "mean_rise_k")},
                min_zone_change_k=min((x["min_k"] for x in samples), default=None),
                max_zone_change_k=max((x["max_k"] for x in samples), default=None))
        eod["18:55"]["mean_free_drift_magnitude_k"] = coast["dT_5min"]["mean_abs_k"]
        s = self.s
        comfort = {k+"_comfort_loss": s[k]/n for k in ("linear", "quadratic", "cold", "hot")}
        comfort.update(max_zone_dev_k=s["max_dev"], max_occupied_zone_dev_k=s["max_occ_dev"],
                       occupied_steps=s["occupied"], violating_occupied_steps=s["violation"],
                       pct_occupied_steps_with_any_violation=ratio(100*s["violation"], s["occupied"]))
        comfort.update(comfort_window_metrics(s))
        return comfort, buckets, eod, coast, sorted(nonworking)


def rollout(key):
    remote_setup()
    import numpy as np
    import yaml
    from smart_buildings import evaluate as ev
    from energy_balanced_v3 import ArcticWaterBalancedPolicy

    t0 = time.monotonic()
    folder = pair_directory(key)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = ev.create_building_meta_data(env, folder)
    policy = ev.initialize_policy(ArcticWaterBalancedPolicy, meta, env.action_spec())
    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    if (fn.productivity_weight, fn.energy_cost_weight, fn.carbon_emission_weight,
        fn._min_productivity_personhour_usd, fn._productivity_deviation_ref, sim.time_step_sec) != (.6,.2,.2,0.,5.,300):
        raise ValueError("Unexpected reward weights, comfort scale or step interval")
    plant, comfort = Plant(sim), Comfort(sim.hvac.schedule.comfort_temp_window)
    n = 0
    sums = Counter()
    outside_min, outside_max = math.inf, -math.inf
    for step in range(STEPS):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)
        outside_min, outside_max = min(outside_min, outside), max(outside_max, outside)
        err, count = reference_error(policy, obs)
        sums["ref_abs"] += err
        sums["ref_count"] += count
        action = ev.validate_action(ev.get_policy_action(policy, obs), env.action_spec())
        plant.start()
        obs, reward, terminated, truncated, _ = env.step(action)
        info, rr = env.get_reward_info_and_response()
        c = .6 * abs(rr.normalized_productivity_regret)
        energy = .2 * rr.normalized_energy_cost
        carbon = .2 * rr.normalized_carbon_emission
        total = abs(float(reward))
        close(total, c+energy+carbon, "reward decomposition")
        close(reward, rr.agent_reward_value, "reward re-read")
        ec = energy+carbon
        n_on = plant.record(fn, info, before, outside, ec)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        # The schedule internally localizes its input. Give it the simulator clock exactly once.
        comfort.record(local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp), info, reward, c, ec, n_on, before)
        sums.update(total_score=total, comfort_score=c, energy_score=energy, carbon_score=carbon, outside=outside)
        n += 1
        if n % 1440 == 0 or n == 1:
            print(key, n, f"{time.monotonic()-t0:.0f}s", flush=True)
        if terminated or truncated:
            break
    if n != STEPS:
        raise ValueError(f"{key} terminated after {n} steps")
    score = {k: sums[k]/n for k in ("total_score", "comfort_score", "energy_score", "carbon_score")}
    subsystem, control = plant.result(n)
    details, times, eod, coast, holidays = comfort.result(n)
    close(sum(b["step_count"] for b in times.values()), n, "bucket count")
    close(sum(b["total_loss"] for b in times.values())/n, score["total_score"], "bucket loss")
    close(sum(subsystem[m+"_reward_loss"] for m in METERS), score["energy_score"]+score["carbon_score"], "meter sum")
    for a,b in (("linear","quadratic"), ("cold","hot")):
        close(details[a+"_comfort_loss"]+details[b+"_comfort_loss"], score["comfort_score"], "comfort sum")
    control.update(obs_1step_ref_mae_k=ratio(sums["ref_abs"], sums["ref_count"]),
                   obs_1step_arx_mae_k=ratio(policy.arx_error_sum, policy.arx_error_count),
                   ref_zone_samples=sums["ref_count"], arx_zone_samples=policy.arx_error_count)
    name = key.split("/")[0]
    cfg_path = folder / "building.yaml" if key in OOD_KEYS else KIT / f"smart_buildings/buildings/{name}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    geometry = building_stats(cfg, meta["zone_map"], policy.n_zones, len(plant.ahus))
    geometry.pop("config")
    return dict(scenario=key, steps=n, finite_reward_steps=n, score=score, subsystems=subsystem,
                comfort=details, control=control, time_of_day=times, eod_step_by_step=eod, coast=coast,
                nonworking_dates=holidays, policy_diagnostics=policy.experiment_diagnostics(),
                geometry=geometry, outdoor_k=dict(min=outside_min, mean=sums["outside"]/n, max=outside_max),
                policy_sha256=digest(WORK/"energy_balanced_v3.py"), wall_seconds=round(time.monotonic()-t0, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("keys", nargs="*")
    args = parser.parse_args()
    remote_setup()
    if args.mode == "prepare":
        prepare()
        return
    if not args.keys or any(k not in TRAIN_KEYS+OOD_KEYS for k in args.keys):
        raise ValueError("Expected known diagnostic scenario keys")
    workers = min(len(args.keys), len(os.sched_getaffinity(0)))
    print("CPUs", len(os.sched_getaffinity(0)), "workers", workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(rollout, k): k for k in args.keys}
        for future in as_completed(futures):
            row = future.result()
            write_json(WORK/"diagnostics"/(row["scenario"].replace("/", "__")+".json"), row)


if __name__ == "__main__":
    main()
