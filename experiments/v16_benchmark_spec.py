"""Fast Representative 6-Climate Held-Out Benchmark (`Eval-18`) & Colab Scenario Resolver.

Matches starter-kit/README.md line 274 ("drawn from the same generator and parameter
ranges as the shipped six") plus 2 medium DEFAULT_RANGES buildings (<= 535k CVs,
including a 106-zone large_dense building), paired across all 6 weather stations
(3 strips per station = 18 episodes) so every 30-day episode finishes in 3–8 min.

ALL simulator/floor-generator calls in this module are strictly for remote
execution inside Google Colab (`/content/work`). ZERO local simulations!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

# Parameter ranges matching shipped building_train_1..8.yaml (README.md line 274).
SHIPPED_RANGES = dict(
    width=(315, 440),
    height=(185, 310),
    num_floors=(2, 4),
    min_room_size=(25, 36),
    room_size_span=(11, 16),
    shape_ratio=(0.28, 0.40),
    composite_coverage=(0.65, 0.85),
    composite_style="architectural",
    num_ahus=(3, 9),
    occupants_per_zone=(1, 2),
)

# 6 held-out generated buildings x 3 weather strips = 18 episodes (3 per station x 6 stations).
# Each building gets 1 cold-winter strip, 1 hot-cooling strip, and 1 continental/mild strip.
EVAL18_WEATHERS: list[tuple[str, str]] = [
    ("eval_b0", "fairbanks_3"),
    ("eval_b0", "phoenix_2"),
    ("eval_b0", "denver_1"),
    ("eval_b1", "minneapolis_1"),
    ("eval_b1", "singapore_2"),
    ("eval_b1", "atlanta_4"),
    ("eval_b2", "fairbanks_6"),
    ("eval_b2", "phoenix_7"),
    ("eval_b2", "denver_4"),
    ("eval_b3", "minneapolis_4"),
    ("eval_b3", "singapore_5"),
    ("eval_b3", "atlanta_7"),
    ("eval_b4", "fairbanks_1"),
    ("eval_b4", "phoenix_5"),
    ("eval_b4", "denver_6"),
    ("eval_b5", "minneapolis_7"),
    ("eval_b5", "singapore_7"),
    ("eval_b5", "atlanta_1"),
]

EVAL18_KEYS: list[str] = [f"{b}/{w}" for b, w in EVAL18_WEATHERS]

# Fast 14-scenario ablation screen (8 Eval-18 across all 6 climates & large_dense + 4 OD10 + 2 Train).
SCREEN14_KEYS: list[str] = [
    "eval_b0/fairbanks_3",
    "eval_b0/phoenix_2",
    "eval_b1/minneapolis_1",
    "eval_b1/singapore_2",
    "eval_b2/denver_4",
    "eval_b3/atlanta_7",
    "eval_b4/fairbanks_1",
    "eval_b5/minneapolis_7",
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "ood_b4/singapore_5",
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
]

STEPS_30D = 8640
STEPS_10D = 2880

WORK = Path("/content/work")
KIT = WORK / "starter-kit"
EVAL_DIR = WORK / "eval18_scenarios"
OOD_DIR = WORK / "ood_scenarios"
TRAIN_DIR = KIT / "smart_buildings/training_scenarios"
EVAL_SPEC_PATH = WORK / "eval18_spec.json"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _generate_pair_in(base_dir: Path, config: dict, weather: str) -> Path:
    import yaml
    from smart_buildings.smart_control.utils import scenario_generator as sg

    base_dir.mkdir(parents=True, exist_ok=True)
    folder = base_dir / config["name"] / weather
    folder.mkdir(parents=True, exist_ok=True)
    yaml_path = folder / "building.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    sc = sg.load_scenario_from_parts(str(yaml_path), weather, str(base_dir))
    return Path(sg.generate_scenario_from_config(sc)["output_dir"])


def prepare_eval18_on_colab() -> dict:
    """Run ONLY on Colab: sample 4 SHIPPED_RANGES (seeds >= 800) + 2 DEFAULT_RANGES (700, 701)."""
    import numpy as np
    import yaml
    from experiments import diag_v3_worker as diag
    from smart_buildings import run_floor_generator as fg
    from smart_buildings.smart_control.utils import config_generator as cg
    from smart_buildings.smart_control.utils import scenario_generator as sg

    diag.remote_setup()
    selected: list[tuple[int, str, dict, int, int, int, list[int]]] = []
    scan = []

    # 1. First 4 valid buildings from SHIPPED_RANGES (seeds >= 800)
    for seed in range(800, 900):
        cfg = cg.generate_config(
            name=f"eval_cand_{seed}",
            seed=seed,
            building_shape="composite",
            **SHIPPED_RANGES,
        )
        sc = sg.scenario_config_from_dict(cfg)
        random.seed(seed)
        np.random.seed(seed)
        gen = sg._create_floor_plan_generator(sc.floor_plan)
        gen.generate()
        grid = gen.export_zone_map()
        rec = dict(
            seed=seed,
            source="shipped_ranges",
            grid_shape=list(grid.shape),
            grid_cvs=int(grid.size),
            num_floors=int(cfg["floor_plan"]["num_floors"]),
        )
        try:
            fg.check_zone_floor_areas(sc)
        except ValueError as exc:
            rec.update(valid=False, reason=str(exc))
        else:
            zones = int(gen.get_num_rooms())
            ahus = int(max(sc.ahu.num_ahus, sg.required_ahus(zones, sc.ahu.max_zones_per_ahu)))
            rec.update(valid=True, n_zones=zones, n_ahus=ahus)
            selected.append((seed, "shipped_ranges", cfg, int(grid.size), zones, ahus, rec["grid_shape"]))
        scan.append(rec)
        if len(selected) >= 4:
            break

    # 2. Add 2 medium DEFAULT_RANGES buildings: seeds 700 (49z, 530k CVs) & 701 (106z, 477k CVs)
    for seed in (700, 701):
        cfg = fg.build_config(seed, f"eval_cand_{seed}", "composite")
        sc = sg.scenario_config_from_dict(cfg)
        random.seed(seed)
        np.random.seed(seed)
        gen = sg._create_floor_plan_generator(sc.floor_plan)
        gen.generate()
        grid = gen.export_zone_map()
        fg.check_zone_floor_areas(sc)
        zones = int(gen.get_num_rooms())
        ahus = int(max(sc.ahu.num_ahus, sg.required_ahus(zones, sc.ahu.max_zones_per_ahu)))
        rec = dict(
            seed=seed,
            source="default_ranges",
            grid_shape=list(grid.shape),
            grid_cvs=int(grid.size),
            num_floors=int(cfg["floor_plan"]["num_floors"]),
            valid=True,
            n_zones=zones,
            n_ahus=ahus,
        )
        scan.append(rec)
        selected.append((seed, "default_ranges", cfg, int(grid.size), zones, ahus, rec["grid_shape"]))

    seeds = [r[0] for r in selected]
    material_seed = int.from_bytes(hashlib.sha256(repr(seeds).encode()).digest()[:8], "big")
    mats = fg.draw_materials(random.Random(material_seed), len(selected))

    buildings, pairs = {}, []
    for i, ((seed, src, base_cfg, size, zones, ahus, _), materials) in enumerate(zip(selected, mats)):
        name = f"eval_b{i}"
        cfg = dict(base_cfg)
        cfg["name"] = name
        cfg["materials"] = materials
        b_weathers = [w for b, w in EVAL18_WEATHERS if b == name]
        stats = None
        for weather in b_weathers:
            folder = _generate_pair_in(EVAL_DIR, cfg, weather)
            grid = np.load(folder / "zone_map.npy", mmap_mode="r")
            if size != grid.size:
                raise ValueError(f"Grid size mismatch for {name}/{weather}: {size} != {grid.size}")
            stats = diag.building_stats(cfg, grid, zones, ahus)
            stats["num_floors"] = int(cfg["floor_plan"]["num_floors"])
            stats["source"] = src
            weather_path = KIT / "smart_buildings/weather" / f"{weather}.yaml"
            strip = yaml.safe_load(weather_path.read_text())
            pairs.append(dict(
                building=name,
                weather=weather,
                weather_config=strip,
                seen_in_train30=any(TRAIN_DIR.glob(f"*/{weather}/config.gin")),
                weather_csv_sha256=_digest(weather_path.parent / strip["weather_csv"]),
                file_sha256={
                    p: _digest(folder / p) for p in ("floor_plan.npy", "zone_map.npy", "config.gin")
                },
            ))
        buildings[name] = stats

    spec = dict(
        steps=STEPS_30D,
        selected_seeds=seeds,
        scan=scan,
        material_rng_seed=material_seed,
        shipped_ranges=SHIPPED_RANGES,
        default_ranges=fg.DEFAULT_RANGES,
        buildings=buildings,
        pairs=pairs,
    )
    _write_json(EVAL_SPEC_PATH, spec)
    return spec


def pair_directory_any(key: str) -> Path:
    """Resolve scenario directory on Colab for `eval_*`, `ood_*`, or `building_train_*`."""
    from experiments import diag_v3_worker as diag

    if key.startswith("building_train_"):
        return TRAIN_DIR / key
    if key.startswith("ood_"):
        return diag.pair_directory(key)
    if key.startswith("eval_"):
        spec_path = EVAL_SPEC_PATH
        if not spec_path.exists():
            alt = WORK / "results/v16_diagnostic/eval18_spec.json"
            if alt.exists():
                spec_path = alt
        spec = json.loads(spec_path.read_text())
        name, weather = key.split("/")
        pair = next(p for p in spec["pairs"] if (p["building"], p["weather"]) == (name, weather))
        folder = EVAL_DIR / name / weather
        if not (folder / "config.gin").exists():
            folder = _generate_pair_in(EVAL_DIR, spec["buildings"][name]["config"], weather)
        for filename, expected in pair["file_sha256"].items():
            if _digest(folder / filename) != expected:
                raise ValueError(f"Frozen Eval18 file mismatch in {key}/{filename}")
        return folder
    raise ValueError(f"Unknown scenario prefix: {key}")
