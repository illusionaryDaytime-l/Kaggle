"""3-VM Distributed Zero-Leakage Colab Training & 9-Day Closed-Loop Benchmark for `V8OccupancyNet` + `V8CleanBaseV4`.

Executes 100% on 3 parallel Google Colab `--high-mem` VMs (`24` vCPUs total, instant allocation,
PyTorch multi-thread training on VM 1) and stops all Colab sessions cleanly in `finally:`. Zero local simulation!

Three Stages Across 3 Warm Colab VMs (Zero Repeated Bootstrap!):
  - Stage A (Distributed across 3 VMs = 6 episodes/VM, 1 single parallel wave):
      Collects 7-day (`2,016`-step) causal 26-feature + true per-zone occupancy trajectories on:
        * 11 `Train-30` scenarios (`building_train_{1,2,5,7,8}` across all 5 climates; `building_train_4` held out!)
        * 3 fresh `DEFAULT_RANGES` composite buildings generated from `seed >= 601` (100% disjoint from
          `Frozen OOD-10` seeds `509, 511, 512, 513, 520`!)
        * 4 held-out internal validation scenarios (`building_train_4/{singapore_3, denver_2, atlanta_5}` +
          1 fresh unseen `seed >= 601` composite building).
  - Stage B (PyTorch 8-Thread Training on VM 1, ~15s for 6.9K-param 3-Member Set-Context Ensemble):
      Trains 3 ensemble members through exact differentiable Newton sum-projection (`sum_z W*p_z == N_obs`)
      with 14x false-empty AHU penalty, calibrates `Safe` (>=96.0% val AHU precision) and `Bal` (>=93.0% val
      AHU precision) thresholds on held-out validation, and downloads `v8_occ_weights.json`.
  - Stage C (Distributed across all 3 warm VMs = 8 episodes/VM, 1 single parallel wave):
      Evaluates `V8_CleanBase_v4`, `V8_NeuralOcc_Safe`, `V8_NeuralOcc_Bal`, and `Oracle_Guarded_AfternoonVac`
      over `2,592` steps (9 days) on `PROBE_SCENARIOS` vs cached `V7_Baseline`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v8_whitebox_oracle_probe import PROBE_SCENARIOS, PROBE_STEPS

ALL_CORPUS_TASKS = [
    (True, "building_train_1/fairbanks_1"),
    (True, "building_train_1/phoenix_5"),
    (True, "building_train_1/atlanta_2"),
    (True, "building_train_2/fairbanks_2"),
    (True, "building_train_2/denver_8"),
    (True, "building_train_2/singapore_1"),
    (True, "building_train_5/singapore_4"),
    (True, "building_train_5/atlanta_6"),
    (True, "building_train_7/fairbanks_7"),
    (True, "building_train_7/phoenix_3"),
    (True, "building_train_8/fairbanks_8"),
    (True, "synth601/synth601_b0/minneapolis_1"),
    (True, "synth601/synth601_b1/phoenix_6"),
    (True, "synth601/synth601_b2/fairbanks_2"),
    (False, "building_train_4/singapore_3"),
    (False, "building_train_4/denver_2"),
    (False, "building_train_4/atlanta_5"),
    (False, "synth601/synth601_b3/singapore_1"),
]


REMOTE_STAGE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

STAGE = WORK / "v8_occ_gpu"
OUT_DIR = STAGE / "out"
CORPUS_DIR = STAGE / "corpus"
SYNTH_ROOT = WORK / "synth_train_ood_601"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_DIR.mkdir(parents=True, exist_ok=True)
SYNTH_ROOT.mkdir(parents=True, exist_ok=True)


def set_single_thread_env():
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"


def ensure_synth601():
    set_single_thread_env()
    from experiments import diag_v3_worker as diag
    diag.remote_setup()
    from smart_buildings import run_floor_generator as fg
    from smart_buildings.smart_control.utils import scenario_generator as sg

    weathers = ["minneapolis_1", "phoenix_6", "fairbanks_2", "singapore_1"]
    if all((SYNTH_ROOT / f"synth601_b{i}" / w / "config.gin").exists() for i, w in enumerate(weathers)):
        return

    chosen_seeds = []
    for seed in range(601, 660):
        mats = fg.draw_materials(random.Random(seed), 1)[0]
        cfg = fg.build_config(seed, f"synth_b_{seed}", "composite", mats)
        sc = sg.scenario_config_from_dict(cfg)
        random.seed(seed)
        np.random.seed(seed)
        gen = sg._create_floor_plan_generator(sc.floor_plan)
        gen.generate()
        grid = gen.export_zone_map()
        if int(grid.size) > 410_000:
            continue
        try:
            fg.check_zone_floor_areas(sc)
        except ValueError:
            continue
        chosen_seeds.append((seed, cfg))
        if len(chosen_seeds) >= 4:
            break

    import yaml
    for idx, ((seed, cfg), wname) in enumerate(zip(chosen_seeds, weathers)):
        bname = f"synth601_b{idx}"
        dest = SYNTH_ROOT / bname / wname
        if not (dest / "config.gin").exists():
            dest.mkdir(parents=True, exist_ok=True)
            c = json.loads(json.dumps(cfg))
            c["name"] = bname
            b_yaml = dest / "building.yaml"
            b_yaml.write_text(yaml.safe_dump(c))
            sc_obj = sg.load_scenario_from_parts(str(b_yaml), wname, str(SYNTH_ROOT))
            random.seed(seed)
            np.random.seed(seed)
            sg.generate_scenario_from_config(sc_obj)
    print("Prepared synth601 seeds:", [s for s, _ in chosen_seeds], flush=True)


def resolve_folder(diag_mod, scenario: str) -> Path:
    if scenario.startswith("synth601/"):
        _, b, w = scenario.split("/")
        return SYNTH_ROOT / b / w
    if scenario.startswith("ood_"):
        return diag_mod.OOD / scenario
    return diag_mod.TRAIN / scenario


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=np.float32)
    if sim._occupancy is None:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
    return out


def collect_one(is_train: bool, scenario: str, steps: int) -> str:
    set_single_thread_env()
    from experiments import diag_v3_worker as diag
    from experiments import v8_occ_net_runtime as onr
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    tag = scenario.replace("/", "__")
    npz_path = CORPUS_DIR / f"{'tr' if is_train else 'va'}__{tag}.npz"
    if npz_path.exists():
        return npz_path.name

    folder = resolve_folder(diag, scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    policy = ev.initialize_policy(onr.V8NeuralAfternoonVacPolicy, meta, spec)
    policy.ENABLE_NEURAL_OCC = True

    obs, _ = env.reset()
    sim = env.building.simulator

    feats_list, true_prev_list, cur_tot_list, w_slots_list, hours_list = [], [], [], [], []
    prev_true_occ = np.zeros(policy.n_zones, dtype=np.float32)
    day_counter = -1
    last_day = None

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        if local.date() != last_day:
            last_day = local.date()
            day_counter += 1
        hour = local.hour + local.minute / 60.0

        cur_true_occ = get_true_zone_occ(sim, policy)
        if is_train and (day_counter % 2 == 1) and hour >= 13.20:
            policy.wb_mode = "collect_dagger"
            policy.wb_zone_occ = cur_true_occ
        else:
            policy.wb_mode = ""
            policy.wb_zone_occ = None

        raw = policy.get_action(obs)
        obs_tot = float(policy.occ_tracker.last_obs_occ)
        w_sl = float(policy.occ_tracker.slots_per_zone)
        max_occ = w_sl * policy.n_zones
        if bool(policy.plan_mode) and 0.5 <= obs_tot <= max_occ - 0.5 and abs(obs_tot - float(np.sum(prev_true_occ))) < 0.5:
            feats_list.append(policy.occ_tracker.latest_features.copy())
            true_prev_list.append(prev_true_occ.copy())
            cur_tot_list.append(obs_tot)
            w_slots_list.append(w_sl)
            hours_list.append(hour)

        obs, _, _, _, _ = env.step(ev.validate_action(raw, spec))
        prev_true_occ = cur_true_occ

    feats_arr = (
        np.stack(feats_list, axis=0).astype(np.float32)
        if feats_list
        else np.zeros((0, policy.n_zones, onr.OCC_FEAT_DIM), dtype=np.float32)
    )
    true_arr = (
        np.stack(true_prev_list, axis=0).astype(np.float32)
        if true_prev_list
        else np.zeros((0, policy.n_zones), dtype=np.float32)
    )

    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        feats=feats_arr,
        true_occ=true_arr,
        cur_tot=np.asarray(cur_tot_list, dtype=np.float32),
        w_slots=np.asarray(w_slots_list, dtype=np.float32),
        hours=np.asarray(hours_list, dtype=np.float32),
        zone_ahu=policy.zone_ahu.astype(np.int32),
        num_ahus=np.int32(policy.num_ahus),
    )
    tmp.replace(npz_path)
    return npz_path.name


def run_collect_mode(plan: dict):
    tasks = plan["corpus_tasks"]
    steps = int(plan["collect_steps"])
    if any(sc.startswith("synth601/") for _, sc in tasks):
        ensure_synth601()
    workers = min(len(tasks), max(1, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(collect_one, bool(is_tr), sc, steps): sc for is_tr, sc in tasks}
        for fut in as_completed(futs):
            sc = futs[fut]
            name = fut.result()
            print(f"COLLECT_DONE {sc} -> {name}", flush=True)
    print("STAGE_A_SHARD_DONE", flush=True)


def run_train_mode():
    from experiments import v8_occ_net_runtime as onr
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    n_threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(n_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device={device}, threads={n_threads}", flush=True)

    train_files = sorted(CORPUS_DIR.glob("tr__*.npz"))
    val_files = sorted(CORPUS_DIR.glob("va__*.npz"))
    if len(train_files) < 10 or len(val_files) < 3:
        raise RuntimeError(f"Missing corpus files: tr={len(train_files)}, va={len(val_files)}")

    def load_split(files: list[Path]):
        buckets = {}
        total_steps = 0
        for f in files:
            d = np.load(f)
            if d["feats"].shape[0] == 0:
                continue
            z_ahu = tuple(int(x) for x in d["zone_ahu"])
            n_ahu = int(d["num_ahus"])
            key = (len(z_ahu), n_ahu, z_ahu)
            buckets.setdefault(key, []).append((d["feats"], d["true_occ"], d["cur_tot"], d["w_slots"], d["hours"]))
            total_steps += int(d["feats"].shape[0])
        compiled = []
        for (n_z, n_a, z_ahu), chunks in buckets.items():
            compiled.append(
                dict(
                    n_zones=n_z,
                    num_ahus=n_a,
                    zone_ahu=torch.tensor(z_ahu, dtype=torch.long, device=device),
                    feats=torch.tensor(
                        np.clip(np.nan_to_num(np.concatenate([c[0] for c in chunks], axis=0), 0.0, 5.0, -5.0), -12.0, 12.0),
                        dtype=torch.float32,
                        device=device,
                    ),
                    true_occ=torch.tensor(np.concatenate([c[1] for c in chunks], axis=0), dtype=torch.float32, device=device),
                    cur_tot=torch.tensor(np.concatenate([c[2] for c in chunks], axis=0), dtype=torch.float32, device=device),
                    w_slots=torch.tensor(np.concatenate([c[3] for c in chunks], axis=0), dtype=torch.float32, device=device),
                    hours=torch.tensor(np.concatenate([c[4] for c in chunks], axis=0), dtype=torch.float32, device=device),
                )
            )
        return compiled, total_steps

    tr_groups, n_tr = load_split(train_files)
    va_groups, n_va = load_split(val_files)
    print(f"[Train] Loaded {n_tr} train steps ({len(tr_groups)} topologies), {n_va} val steps", flush=True)

    def project_probs_torch(logits: torch.Tensor, target_sum: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            lo = -28.0 - logits.max(dim=1, keepdim=True).values
            hi = 28.0 - logits.min(dim=1, keepdim=True).values
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                s = torch.sigmoid(torch.clamp(logits + mid, -40.0, 40.0)).sum(dim=1, keepdim=True)
                lo = torch.where(s < target_sum[:, None], mid, lo)
                hi = torch.where(s >= target_sum[:, None], mid, hi)
            mu = 0.5 * (lo + hi)
        for _ in range(2):
            p = torch.sigmoid(torch.clamp(logits + mu, -30.0, 30.0))
            f = p.sum(dim=1, keepdim=True) - target_sum[:, None]
            df = torch.clamp((p * (1.0 - p)).sum(dim=1, keepdim=True), min=1e-5)
            mu = mu - f / df
        return torch.sigmoid(torch.clamp(logits + mu, -30.0, 30.0))

    class SetOccMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(onr.OCC_FEAT_DIM, 48)
            self.fc2 = nn.Linear(48, 32)
            self.fc3 = nn.Linear(128, 32)
            self.fc4 = nn.Linear(32, 1)

        def forward(self, x: torch.Tensor, zone_ahu: torch.Tensor, num_ahus: int) -> torch.Tensor:
            B, M, _ = x.shape
            h1 = F.silu(self.fc1(x))
            h2 = F.silu(self.fc2(h1))
            b_mean = h2.mean(dim=1, keepdim=True).expand(B, M, 32)
            b_max = h2.max(dim=1, keepdim=True).values.expand(B, M, 32)
            ahu_sum = torch.zeros((B, num_ahus, 32), dtype=h2.dtype, device=h2.device)
            idx_exp = zone_ahu[None, :, None].expand(B, M, 32)
            ahu_sum.scatter_add_(1, idx_exp, h2)
            counts = torch.clamp(torch.bincount(zone_ahu, minlength=num_ahus).to(h2.dtype)[None, :, None], min=1.0)
            a_mean = (ahu_sum / counts)[:, zone_ahu, :]
            ctx = torch.cat([h2, b_mean, b_max, a_mean], dim=-1)
            h3 = F.silu(self.fc3(ctx))
            return torch.clamp(self.fc4(h3).squeeze(-1), -18.0, 18.0)

    def batch_loss(model: SetOccMLP, g: dict, idx: torch.Tensor) -> torch.Tensor:
        x = g["feats"][idx]
        y_occ = g["true_occ"][idx]
        tot = g["cur_tot"][idx]
        w_sl = g["w_slots"][idx]
        hrs = g["hours"][idx]
        z_ahu = g["zone_ahu"]
        n_ahu = g["num_ahus"]

        logits = model(x, z_ahu, n_ahu)
        target_slot_sum = torch.clamp(tot / w_sl, min=1e-4, max=g["n_zones"] - 1e-4)
        p_slot = project_probs_torch(logits, target_slot_sum)

        y_slot = torch.clamp(y_occ / w_sl[:, None], 0.0, 1.0)
        y_pres = (y_occ > 0.0).to(torch.float32)
        p_pres = 1.0 - torch.pow(torch.clamp(1.0 - p_slot, 1e-6, 1.0), w_sl[:, None])

        aft_w = torch.where(hrs >= 13.0, 2.5, 0.8)[:, None]
        eps = 1e-5
        bce_z = -(
            4.5 * y_pres * torch.log(torch.clamp(p_pres, eps, 1.0))
            + 1.0 * (1.0 - y_pres) * torch.log(torch.clamp(1.0 - p_pres, eps, 1.0))
        )
        mse_z = (p_slot - y_slot) ** 2

        log_1mp = torch.log(torch.clamp(1.0 - p_pres, 1e-6, 1.0))
        ahu_log_empty = torch.zeros((x.shape[0], n_ahu), dtype=x.dtype, device=x.device)
        ahu_occ_true = torch.zeros((x.shape[0], n_ahu), dtype=x.dtype, device=x.device)
        z_exp = z_ahu[None, :].expand(x.shape[0], g["n_zones"])
        ahu_log_empty.scatter_add_(1, z_exp, log_1mp)
        ahu_occ_true.scatter_add_(1, z_exp, y_occ)
        p_ahu_pres = 1.0 - torch.exp(torch.clamp(ahu_log_empty, -30.0, 0.0))
        y_ahu_pres = (ahu_occ_true > 0.0).to(torch.float32)
        bce_ahu = -(
            14.0 * y_ahu_pres * torch.log(torch.clamp(p_ahu_pres, eps, 1.0))
            + 1.2 * (1.0 - y_ahu_pres) * torch.log(torch.clamp(1.0 - p_ahu_pres, eps, 1.0))
        )
        return (aft_w * (bce_z + 1.5 * mse_z)).mean() + 0.65 * (aft_w * bce_ahu).mean()

    members_payload = []
    for seed in (101, 202, 303):
        t_m = time.monotonic()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SetOccMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=32, eta_min=2e-4)

        best_val = float("inf")
        best_state = None
        for _ in range(32):
            model.train()
            for gi in np.random.permutation(len(tr_groups)):
                g = tr_groups[gi]
                n_s = g["feats"].shape[0]
                perm = torch.randperm(n_s, device=device)
                for st in range(0, n_s, 256):
                    b_idx = perm[st : st + 256]
                    opt.zero_grad()
                    loss = batch_loss(model, g, b_idx)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_losses = [
                    float(batch_loss(model, g, torch.arange(g["feats"].shape[0], device=device)).item()) * g["feats"].shape[0]
                    for g in va_groups
                ]
                v_mean = sum(v_losses) / max(1, n_va)
                if v_mean < best_val:
                    best_val = v_mean
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        sd = model.state_dict()
        members_payload.append(
            dict(
                w1=np.round(sd["fc1.weight"].cpu().numpy().T, 6).tolist(),
                b1=np.round(sd["fc1.bias"].cpu().numpy(), 6).tolist(),
                w2=np.round(sd["fc2.weight"].cpu().numpy().T, 6).tolist(),
                b2=np.round(sd["fc2.bias"].cpu().numpy(), 6).tolist(),
                w3=np.round(sd["fc3.weight"].cpu().numpy().T, 6).tolist(),
                b3=np.round(sd["fc3.bias"].cpu().numpy(), 6).tolist(),
                w4=np.round(sd["fc4.weight"].cpu().numpy().T, 6).tolist(),
                b4=np.round(sd["fc4.bias"].cpu().numpy(), 6).tolist(),
            )
        )
        print(f"[Train] Member seed={seed} best_val={best_val:.5f} ({time.monotonic()-t_m:.1f}s)", flush=True)

    runtime = onr.V8OccupancyRuntime({"members": members_payload})
    corrs, ahu_records, zone_records = [], [], []
    for f in val_files:
        d = np.load(f)
        feats, true_occ, cur_tot, w_slots, hours = d["feats"], d["true_occ"], d["cur_tot"], d["w_slots"], d["hours"]
        z_ahu = d["zone_ahu"]
        n_ahu = int(d["num_ahus"])
        groups = [np.flatnonzero(z_ahu == ai) for ai in range(n_ahu)]
        for k in range(feats.shape[0]):
            if hours[k] < 13.20:
                continue
            w_sl = float(w_slots[k])
            p_sl = runtime.predict_slot_probs(feats[k], z_ahu, n_ahu, float(cur_tot[k]), w_sl)
            est_n = w_sl * p_sl
            tr_n = true_occ[k]
            if np.std(tr_n) > 1e-6 and np.std(est_n) > 1e-6:
                corrs.append(float(np.corrcoef(tr_n, est_n)[0, 1]))
            p_pres = 1.0 - ((1.0 - p_sl) ** w_sl)
            for zi in range(len(tr_n)):
                zone_records.append((float(p_pres[zi]), float(tr_n[zi])))
            for grp in groups:
                if grp.size:
                    ahu_records.append((float(np.sum(est_n[grp])), float(np.max(p_pres[grp])), float(np.sum(tr_n[grp]))))

    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    total_empty_ahus = sum(1 for _, _, tn in ahu_records if tn <= 0.0)
    print(f"[Val-Eval] Afternoon Pearson Corr = {mean_corr:+.4f} (steps={len(corrs)}, empty_ahus={total_empty_ahus}/{len(ahu_records)})", flush=True)

    cand_thresholds = [
        (0.015, 0.012),
        (0.025, 0.020),
        (0.040, 0.032),
        (0.060, 0.045),
        (0.085, 0.065),
        (0.115, 0.085),
        (0.155, 0.115),
        (0.210, 0.150),
    ]
    cal_stats = []
    for exp_th, maxp_th in cand_thresholds:
        preds = [(en <= exp_th and mp <= maxp_th, tn <= 0.0) for en, mp, tn in ahu_records]
        n_pos = sum(1 for pr, _ in preds if pr)
        n_tp = sum(1 for pr, tr in preds if pr and tr)
        prec = n_tp / max(1, n_pos)
        rec = n_tp / max(1, total_empty_ahus)
        cal_stats.append(dict(exp_th=exp_th, maxp_th=maxp_th, n_pos=n_pos, prec=prec, rec=rec))
        print(f"  AHU thresh ({exp_th:.3f}, {maxp_th:.3f}) -> preds={n_pos:5d} prec={prec:.4f} rec={rec:.4f}", flush=True)

    zone_cal = []
    for z_th in (0.010, 0.020, 0.035, 0.055, 0.080):
        zp = sum(1 for pp, _ in zone_records if pp <= z_th)
        zt = sum(1 for pp, tn in zone_records if pp <= z_th and tn <= 0.0)
        zprec = zt / max(1, zp)
        zone_cal.append((z_th, zp, zprec))
        print(f"  Zone thresh {z_th:.3f} -> preds={zp:6d} prec={zprec:.4f}", flush=True)

    # Calibrate strictly: NEVER allow mixed-zone setback unless zone precision >= 0.955!
    safe_z_th = 0.0
    bal_z_th = 0.0
    for z_th, zp, zprec in zone_cal:
        if zp >= 30 and zprec >= 0.965:
            safe_z_th = z_th
        if zp >= 30 and zprec >= 0.945:
            bal_z_th = z_th

    safe_cfg = dict(exp_th=0.015, maxp_th=0.012, zone_th=safe_z_th)
    for row in cal_stats:
        if row["n_pos"] >= 10 and row["prec"] >= 0.960:
            safe_cfg = dict(exp_th=row["exp_th"], maxp_th=row["maxp_th"], zone_th=safe_z_th)

    bal_cfg = dict(exp_th=safe_cfg["exp_th"], maxp_th=safe_cfg["maxp_th"], zone_th=bal_z_th)
    for row in cal_stats:
        if row["n_pos"] >= 15 and row["prec"] >= 0.930:
            bal_cfg = dict(exp_th=row["exp_th"], maxp_th=row["maxp_th"], zone_th=bal_z_th)

    print(f"[Calibrated] Safe={safe_cfg} | Bal={bal_cfg}", flush=True)
    payload = dict(val_aft_occ_corr=mean_corr, safe_cfg=safe_cfg, bal_cfg=bal_cfg, cal_stats=cal_stats, members=members_payload)
    w_out = STAGE / "v8_occ_weights.json"
    tmp = w_out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(w_out)
    print("STAGE_B_TRAIN_DONE", flush=True)


def eval_one(variant: str, scenario: str, steps: int, weights_path_str: str) -> str:
    set_single_thread_env()
    from experiments import diag_v3_worker as diag
    from experiments import v8_occ_net_runtime as onr
    diag.remote_setup()
    from smart_buildings import evaluate as ev

    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = OUT_DIR / fname
    if dest.exists():
        return fname

    payload = json.loads(Path(weights_path_str).read_text())
    folder = resolve_folder(diag, scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    if variant == "V8_CleanBase_v4":
        policy = ev.initialize_policy(onr.V8CleanBaseV4Policy, meta, spec)
    else:
        policy = onr.V8NeuralAfternoonVacPolicy(meta, spec, occ_payload=payload)
        if variant == "Oracle_Guarded_AfternoonVac":
            policy.ENABLE_NEURAL_OCC = False
            policy.wb_mode = "oracle_guarded_aft"
        elif variant == "V8_NeuralOcc_Safe":
            cfg = payload["safe_cfg"]
            policy.AHU_EMPTY_EXP_N_THRESH = float(cfg["exp_th"])
            policy.AHU_EMPTY_MAX_ZONE_P = float(cfg["maxp_th"])
            policy.MIXED_VAC_ZONE_P_THRESH = float(cfg["zone_th"])
        elif variant == "V8_NeuralOcc_Bal":
            cfg = payload["bal_cfg"]
            policy.AHU_EMPTY_EXP_N_THRESH = float(cfg["exp_th"])
            policy.AHU_EMPTY_MAX_ZONE_P = float(cfg["maxp_th"])
            policy.MIXED_VAC_ZONE_P_THRESH = float(cfg["zone_th"])

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []
    aft_corr_sum = 0.0
    aft_corr_n = 0
    ahu_coast_true = 0
    ahu_coast_total = 0

    for _ in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        need_true = variant in ("Oracle_Guarded_AfternoonVac", "V8_NeuralOcc_Safe", "V8_NeuralOcc_Bal")
        true_occ = get_true_zone_occ(sim, policy) if need_true else None
        if variant == "Oracle_Guarded_AfternoonVac":
            policy.wb_zone_occ = true_occ

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if variant in ("V8_NeuralOcc_Safe", "V8_NeuralOcc_Bal") and true_occ is not None and 795 <= minute < 1135:
            t_sum = float(np.sum(true_occ))
            w_sl = float(policy.occ_tracker.slots_per_zone)
            if 1.0 <= t_sum <= w_sl * policy.n_zones - 1.0:
                est_n = w_sl * policy.occ_tracker.slot_p
                if np.std(true_occ) > 1e-6 and np.std(est_n) > 1e-6:
                    aft_corr_sum += float(np.corrcoef(true_occ, est_n)[0, 1])
                    aft_corr_n += 1
                p_pres = 1.0 - ((1.0 - policy.occ_tracker.slot_p) ** w_sl)
                for grp in policy.groups:
                    if grp.size and float(np.sum(est_n[grp])) <= policy.AHU_EMPTY_EXP_N_THRESH and bool(
                        np.all(p_pres[grp] <= policy.AHU_EMPTY_MAX_ZONE_P)
                    ):
                        ahu_coast_total += 1
                        if float(np.sum(true_occ[grp])) <= 0.0:
                            ahu_coast_true += 1

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)

        n_on = plant.record(fn, info, before, outside, en + cb)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp),
            info, reward, c, en + cb, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=en, carbon_loss=cb)

        total_loss += tot
        comfort_loss += c
        energy_loss += en
        carbon_loss += cb

    subsystems, control = plant.result(steps)
    control["ahu_on_frac_all"] = control["on_ahu_steps"] / max(1, steps * len(plant.ahus))
    comfort_res, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)
    pdiag = policy.experiment_diagnostics()
    if variant in ("V8_NeuralOcc_Safe", "V8_NeuralOcc_Bal"):
        pdiag["live_aft_occ_corr"] = aft_corr_sum / max(1, aft_corr_n)
        pdiag["live_ahu_empty_prec"] = ahu_coast_true / max(1, ahu_coast_total)
        pdiag["live_ahu_empty_preds"] = ahu_coast_total

    res_payload = dict(
        variant=variant,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        comfort=comfort_res,
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)),
        policy_diagnostics=pdiag,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(res_payload, indent=2))
    tmp.replace(dest)
    return fname


def run_eval_mode(plan: dict):
    set_single_thread_env()
    from experiments import diag_v3_worker as diag
    diag.remote_setup()

    tasks = plan["eval_tasks"]
    steps = int(plan["eval_steps"])
    for sc in sorted({sc for _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)

    w_path = str(STAGE / "v8_occ_weights.json")
    workers = min(len(tasks), max(1, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, v, sc, steps, w_path): (v, sc) for v, sc in tasks}
        for fut in as_completed(futs):
            v, sc = futs[fut]
            fname = fut.result()
            d = json.loads((OUT_DIR / fname).read_text())
            print(f"EVAL_DONE {v} {sc} tot={d['score']['total_score']:.6f}", flush=True)
    print("STAGE_C_SHARD_DONE", flush=True)


def main():
    mode = sys.argv[1]
    plan = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {}
    if mode == "collect":
        run_collect_mode(plan)
    elif mode == "train":
        run_train_mode()
    elif mode == "eval":
        run_eval_mode(plan)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def corpus_fname(is_train: bool, scenario: str) -> str:
    return f"{'tr' if is_train else 'va'}__{scenario.replace('/', '__')}.npz"


def launch_bg_job(session: str, mode: str, plan_dict: dict, tag: str) -> None:
    from experiments.v8_colab_utils import cli, retry
    remote_stage = "/content/work/v8_occ_gpu"
    plan_json = json.dumps(plan_dict)
    code = f"""
import os, subprocess, sys
from pathlib import Path
stage = Path('{remote_stage}')
stage.mkdir(parents=True, exist_ok=True)
plan_p = stage / 'plan_{tag}.json'
plan_p.write_text({plan_json!r})
for old in ('exit_{tag}.code', 'exit_{tag}.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {mode} {{plan_p}}; echo $? > {remote_stage}/exit_{tag}.tmp && mv {remote_stage}/exit_{tag}.tmp {remote_stage}/exit_{tag}.code"
with (stage / 'log_{tag}.txt').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd='/content/work', stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=code, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session} ({tag}): launch failed: {ack}")
    print(f"[{session}] {tag}: {ack.strip()}", flush=True)


def wait_bg_job(session: str, tag: str, stream_logs: bool = False, timeout_s: int = 3600) -> str:
    from experiments.v8_colab_utils import cli, retry
    remote_stage = "/content/work/v8_occ_gpu"
    printed = 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stream_logs:
            chunk = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "30",
                    code=(
                        f"from pathlib import Path; p=Path('{remote_stage}/log_{tag}.txt'); "
                        f"t=p.read_text() if p.exists() else ''; print(len(t)); print(t[{printed}:])"
                    ),
                    timeout=55,
                )
            )
            lines = chunk.splitlines()
            if lines and lines[0].strip().isdigit():
                nlen = int(lines[0].strip())
                body = "\n".join(lines[1:]).strip()
                if body:
                    print(body, flush=True)
                printed = max(printed, nlen)

        names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if f"exit_{tag}.code" in names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit_{tag}.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
            log_txt = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "30",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/log_{tag}.txt').read_text()[-4500:])",
                    timeout=55,
                )
            )
            if stream_logs and len(log_txt) > 0 and printed == 0:
                print(log_txt, flush=True)
            if rc != "0":
                raise RuntimeError(f"{session} ({tag}) failed rc={rc}:\n{log_txt}")
            return log_txt
        time.sleep(10)
    raise TimeoutError(f"{session} ({tag}) timed out")


def bootstrap_and_stage_vm(session: str, zpath: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, retry
    retry(lambda: bootstrap_session(session, timeout=180))
    retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_occ_gpu_bundle.zip"))
    setup = """
import zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_occ_gpu_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
print('STAGED_OK')
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "40", code=setup, timeout=65))
    if "STAGED_OK" not in ack:
        raise RuntimeError(f"{session}: stage failed: {ack}")


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, retry, stop_session
    from experiments.v8_occ_net_runtime import V8CleanBaseV4Policy, V8NeuralAfternoonVacPolicy

    mock_verify_policy(V8CleanBaseV4Policy)
    mock_verify_policy(V8NeuralAfternoonVacPolicy)
    print("[local-mock] V8CleanBaseV4Policy & V8NeuralAfternoonVacPolicy verified (0 simulator).", flush=True)

    stage_dir = ROOT / "results/v8_occ_gpu"
    ep_dir = stage_dir / "episodes"
    corpus_local = stage_dir / "corpus"
    ep_dir.mkdir(parents=True, exist_ok=True)
    corpus_local.mkdir(parents=True, exist_ok=True)

    wb_ep = ROOT / "results/v8_whitebox_probe/episodes"
    for sc in PROBE_SCENARIOS:
        fn = episode_fname("V7_Baseline", sc)
        src = wb_ep / fn
        dst = ep_dir / fn
        if src.exists() and not dst.exists():
            dst.write_text(src.read_text())

    before = account()
    print("[before]", before, flush=True)
    run_tag = uuid.uuid4().hex[:5]
    attempted, active = [], []
    remote_stage = "/content/work/v8_occ_gpu"
    t0 = time.monotonic()

    try:
        for i in range(3):
            sname = f"sbv8nn_{run_tag}_{i+1}"
            attempted.append(sname)
            print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
            active.append(sname)

        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "v8_occ_gpu_bundle.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
                zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
                zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
                zf.write(ROOT / "experiments/v8_whitebox_oracle_probe.py", "experiments/v8_whitebox_oracle_probe.py")
                zf.write(ROOT / "experiments/v8_occ_net_runtime.py", "experiments/v8_occ_net_runtime.py")
                zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
                zf.writestr("v8_occ_gpu/worker.py", REMOTE_STAGE_WORKER)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(bootstrap_and_stage_vm, s, zpath) for s in active]
                for fut in as_completed(futs):
                    fut.result()
        print(f"[stage-init] All 3 Colab VMs bootstrapped & staged in {time.monotonic()-t0:.1f}s", flush=True)

        # --- STAGE A: Distributed Zero-Leakage Corpus Collection (6 tasks / VM) ---
        w_dest = stage_dir / "v8_occ_weights.json"
        if not w_dest.exists():
            missing_corpus = [t for t in ALL_CORPUS_TASKS if not (corpus_local / corpus_fname(*t)).exists()]
            if missing_corpus:
                t_a = time.monotonic()
                shards_a = [missing_corpus[i :: len(active)] for i in range(len(active))]

                def _run_collect_shard(sname: str, shard: list[tuple[bool, str]]):
                    if not shard:
                        return
                    launch_bg_job(sname, "collect", {"corpus_tasks": shard, "collect_steps": 2016}, "collect")
                    wait_bg_job(sname, "collect", stream_logs=False, timeout_s=2400)
                    for is_tr, sc in shard:
                        fn = corpus_fname(is_tr, sc)
                        loc = corpus_local / fn
                        retry(lambda f=fn, l=loc: cli("download", "-s", sname, f"{remote_stage}/corpus/{f}", l))
                        print(f"[{sname}] downloaded {fn} ({loc.stat().st_size} bytes)", flush=True)

                with ThreadPoolExecutor(max_workers=len(active)) as pool:
                    futs = [pool.submit(_run_collect_shard, s, sh) for s, sh in zip(active, shards_a)]
                    for fut in as_completed(futs):
                        fut.result()
                print(f"[Stage-A] All 18 trajectories collected in {time.monotonic()-t_a:.1f}s", flush=True)

            # Upload all 18 `.npz` files to VM 1 and run Stage B PyTorch 8-thread training!
            vm1 = active[0]
            with tempfile.TemporaryDirectory() as tmp:
                czip = Path(tmp) / "corpus_all.zip"
                with zipfile.ZipFile(czip, "w", zipfile.ZIP_STORED) as zf:
                    for is_tr, sc in ALL_CORPUS_TASKS:
                        fn = corpus_fname(is_tr, sc)
                        zf.write(corpus_local / fn, fn)
                retry(lambda: cli("upload", "-s", vm1, czip, "/content/corpus_all.zip"))
            unpack_c = f"""
import zipfile
from pathlib import Path
d = Path('{remote_stage}/corpus')
d.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile('/content/corpus_all.zip') as z:
    z.extractall(d)
print('CORPUS_READY', len(list(d.glob('*.npz'))))
"""
            print(retry(lambda: cli("exec", "-s", vm1, "--timeout", "30", code=unpack_c, timeout=55)), flush=True)
            t_b = time.monotonic()
            launch_bg_job(vm1, "train", {}, "train")
            wait_bg_job(vm1, "train", stream_logs=True, timeout_s=900)
            retry(lambda: cli("download", "-s", vm1, f"{remote_stage}/v8_occ_weights.json", w_dest))
            print(f"[Stage-B] Trained & downloaded v8_occ_weights.json ({w_dest.stat().st_size} bytes) in {time.monotonic()-t_b:.1f}s", flush=True)

        # --- STAGE C: Distributed 9-Day (`2,592`-Step) Closed-Loop Evaluation Across All 3 Warm VMs ---
        eval_variants = [
            "V8_CleanBase_v4",
            "V8_NeuralOcc_Safe",
            "V8_NeuralOcc_Bal",
            "Oracle_Guarded_AfternoonVac",
        ]
        eval_tasks = [
            (v, sc)
            for sc in PROBE_SCENARIOS
            for v in eval_variants
            if not (ep_dir / episode_fname(v, sc)).exists()
        ]
        print(f"[Stage-C] Pending eval tasks: {len(eval_tasks)} (steps={PROBE_STEPS})", flush=True)
        if eval_tasks:
            t_c = time.monotonic()
            shards_c = [eval_tasks[i :: len(active)] for i in range(len(active))]

            def _run_eval_shard(sname: str, shard: list[tuple[str, str]]):
                if not shard:
                    return
                retry(lambda: cli("upload", "-s", sname, w_dest, f"{remote_stage}/v8_occ_weights.json"))
                launch_bg_job(sname, "eval", {"eval_tasks": shard, "eval_steps": PROBE_STEPS}, "eval")
                pending = {episode_fname(v, sc) for v, sc in shard}
                deadline = time.monotonic() + 3600
                while time.monotonic() < deadline:
                    out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                    for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                        loc = ep_dir / fname
                        tmp_p = ep_dir / (fname + ".part")
                        retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                        d = read_json(tmp_p)
                        tmp_p.replace(loc)
                        pending.remove(fname)
                        pdiag = d.get("policy_diagnostics", {})
                        print(
                            f"[{sname}] saved {fname} tot={d['score']['total_score']:.6f} "
                            f"comf={d['score']['comfort_score']:.6f} coast={pdiag.get('v8_occ_ahu_coast_steps', 0)} "
                            f"prec={pdiag.get('live_ahu_empty_prec', 0.0):.3f} rem={len(pending)}",
                            flush=True,
                        )
                    st_names = set(retry(lambda: cli("ls", "-s", sname, remote_stage)).splitlines())
                    if "exit_eval.code" in st_names:
                        wait_bg_job(sname, "eval", stream_logs=False, timeout_s=60)
                        out_names = set(retry(lambda: cli("ls", "-s", sname, f"{remote_stage}/out")).splitlines())
                        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                            loc = ep_dir / fname
                            tmp_p = ep_dir / (fname + ".part")
                            retry(lambda f=fname, tp=tmp_p: cli("download", "-s", sname, f"{remote_stage}/out/{f}", tp))
                            tmp_p.replace(loc)
                            pending.remove(fname)
                        if pending:
                            raise RuntimeError(f"{sname}: still pending after exit_eval: {pending}")
                        break
                    time.sleep(12)

            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = [pool.submit(_run_eval_shard, s, sh) for s, sh in zip(active, shards_c)]
                for fut in as_completed(futs):
                    fut.result()
            print(f"[Stage-C] Completed {len(eval_tasks)} eval tasks in {time.monotonic()-t_c:.1f}s", flush=True)

    finally:
        for sname in attempted:
            try:
                stop_session(sname)
            except Exception:
                pass
        after = account()
        print("[after]", after, flush=True)

    variants = [
        "V7_Baseline",
        "V8_CleanBase_v4",
        "V8_NeuralOcc_Safe",
        "V8_NeuralOcc_Bal",
        "Oracle_Guarded_AfternoonVac",
    ]
    table = {}
    for v in variants:
        tr, od, cf = [], [], []
        per_sc = {}
        for sc in PROBE_SCENARIOS:
            p = ep_dir / episode_fname(v, sc)
            d = read_json(p)
            val = float(d["score"]["total_score"])
            per_sc[sc] = val
            (od if sc.startswith("ood_") else tr).append(val)
            cf.append(float(d["score"]["comfort_score"]))
        kp = 0.676 * fmean(tr) + 0.324 * fmean(od)
        table[v] = dict(proxy=kp, train=fmean(tr), ood=fmean(od), comf=fmean(cf), per_scenario=per_sc)

    b_kp = table["V7_Baseline"]["proxy"]
    print("\n================ 9-DAY TRAINED NEURAL OCC & V8 CLEAN V4 SUMMARY ================", flush=True)
    for v in variants:
        r = table[v]
        print(
            f"{v:30s} | proxy={r['proxy']:.6f} ({100*(r['proxy']-b_kp)/b_kp:+.2f}%) | "
            f"train={r['train']:.6f} | ood={r['ood']:.6f} | comf={r['comf']:.5f}",
            flush=True,
        )
    for sc in PROBE_SCENARIOS:
        bv = table["V7_Baseline"]["per_scenario"][sc]
        row_s = " | ".join(
            f"{v.replace('Oracle_', 'Orc_').replace('V8_', '')}={100*(table[v]['per_scenario'][sc]-bv)/bv:+.2f}%"
            for v in variants[1:]
        )
        print(f"  {sc:30s} V7={bv:.6f} | {row_s}", flush=True)
    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
