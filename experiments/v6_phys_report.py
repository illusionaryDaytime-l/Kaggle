"""Aggregate downloaded 14-day results and write the Task 011b decision record."""
from __future__ import annotations

from statistics import mean

from experiments import run_v6_phys_ablation_colab as run

COHORTS = {"Train-6": run.TRAIN6, "Train-8": run.TRAIN8, "OOD-4": run.OOD, "Combined-10": run.TRAIN6+run.OOD}
NAMES = [*run.BASES, *run.D_VARIANTS]
WINDOWS = [*(s[0] for s in run.SLICES), "weekend_or_holiday"]
FIELDS = (*run.SCORES, *run.METERS)
SHORT = {n: (n.split("_")[1] if n.startswith("V6_") else n) for n in NAMES}
TASK = run.ROOT/".codex-tasks/011b-v6-phys-mpc-and-fixes-colab-summary.md"


def loss(records, name, keys):
    return mean(records[name,k]["total_score"] for k in keys)


def pct(value, ref):
    return 100*(value/ref-1)


def wtl(records, name, base, keys):
    diffs = [records[name,k]["total_score"]-records[base,k]["total_score"] for k in keys]
    return [sum(d < -1e-10 for d in diffs), sum(abs(d) <= 1e-10 for d in diffs), sum(d > 1e-10 for d in diffs)]


def compare(records, worst):
    result = {}
    for cohort, keys in COHORTS.items():
        rows = {}
        for name in NAMES:
            coverage = [k for k in keys if (name,k) in records]
            if len(coverage) < len(keys):
                rows[name] = dict(scenarios=len(coverage), missing=[k for k in keys if k not in coverage])
                continue
            items = [records[name,k] for k in keys]
            m = {f:mean(r[f] for r in items) for f in FIELDS}
            m.update(scenarios=len(keys), simultaneous_reheat_kwh=sum(r["simultaneous_reheat_kwh"] for r in items),
                     worst_dev_k=worst[cohort]["V3"]["worst_dev_k"] if name == "V3" else max(r["worst_dev_k"] for r in items))
            for ref in ("V3", "V5_Ref", run.C2):
                m["delta_pct_"+ref] = pct(m["total_score"],loss(records,ref,keys)) if all((ref,k) in records for k in keys) else None
            m["wtl_vs_v5"] = wtl(records,name,"V5_Ref",keys)
            m["wtl_vs_c2"] = wtl(records,name,run.C2,keys)
            m["tod"] = {s:mean(r["tod"][s] for r in items) if all(s in r.get("tod",{}) for r in items) else None for s in WINDOWS}
            m["tod_deltas"] = {}
            for base in ("V5_Ref", run.C2, next(iter(run.D_VARIANTS))):
                windows = {}
                for s in WINDOWS:
                    paired = [k for k in keys if s in records[name,k].get("tod",{}) and s in records[base,k].get("tod",{})]
                    windows[s] = dict(n=len(paired), scenarios=paired, mean_delta=mean(
                        records[name,k]["tod"][s]-records[base,k]["tod"][s] for k in paired) if paired else None)
                m["tod_deltas"][base] = windows
            rows[name] = m
        result[cohort] = rows
    return result


def validate_checks(provenance, new):
    import math
    smoke = run.read(run.OUT/"colab_smoke.json")
    latency = run.read(run.OUT/"colab_latency.json")
    if set(smoke) != set(run.D_VARIANTS) or set(latency["variants"]) != set(run.VARIANTS):
        raise ValueError("Smoke or latency coverage is incomplete")
    for name, r in smoke.items():
        if not (r["variant"] == name and r["bounded_action_steps"] == r["finite_reward_steps"] == r["steps"] == 24
                and r["max_reward_error"] < 1e-6 and r["max_meter_error"] < 1e-6
                and not r["nonworking_dates"] and r["scenario"] == "synthetic_tuesday_0500"):
            raise ValueError(f"Invalid weekday smoke: {name}")
    if not (latency["zones"] == 40 and latency["warmup"] == 24 and latency["steps"] == 288 and latency["passes"] == 3
            and latency["blas_threads"] == 1 and latency["bit_verified_actions"] == 3*312*len(run.VARIANTS)
            and latency["weight_file_sha256"] == run.FILE_SHA and latency["interleaved"]):
        raise ValueError("Unexpected latency protocol")
    for n, stats in latency["variants"].items():
        if any(not math.isfinite(stats[k]) or stats[k] <= 0 for k in ("median_ms","p95_ms","occupied_median_ms")):
            raise ValueError(f"Invalid timing: {n}")
    accounts = run.read(run.OUT/"compute.json")
    hosts = {m["name"] for a in accounts for m in a["machines"] if "allocation" in m}
    receipts = [run.read(run.OUT/f"verification_{h}.json") for h in sorted({r["session"] for r in new})]
    if (not receipts or any(r["files"] != provenance["files"] or r["inputs"] != provenance["inputs"]
                            or r["manifest_sha256"] != run.prior.SPEC_SHA or r["payload_sha256"] != run.PAYLOAD_SHA
                            or r["weights_sha256"] != run.FILE_SHA for r in receipts)
            or any(r["session"] not in hosts for r in new) or accounts[-1]["errors"]
            or "No active sessions found on server." not in accounts[-1]["sessions"]):
        raise ValueError("VM input or termination receipt missing")
    return latency, accounts


def report():
    inputs, records = run.reference_data()
    provenance = run.read(run.OUT/"provenance.json")
    if (provenance["inputs"] != inputs or any(run.prior.digest(run.ROOT/f) != h for f,h in provenance["files"].items())
            or run.prior.digest(run.OLD/"ablation_summary.json") != provenance["archive_sha256"]):
        raise ValueError("Downloaded results differ from current study provenance")
    expected = {run.row_file(n,k) for n,k in run.JOBS}
    if len(expected) != 89 or {p.name for p in run.EPISODES.glob("*.json")} != expected:
        raise ValueError("Expected exactly 89 unique episode files")
    historical_score = records[run.REPRO]["total_score"]
    new = []
    for n,k in run.JOBS:
        row = run.read(run.EPISODES/run.row_file(n,k))
        run.validate(row, n, k, provenance, historical_score)
        new.append(row)
        if (n,k) == run.REPRO:
            # The repeat supplements the missing holiday bucket in the archived row.
            old = records[n,k]
            records[n,k] = dict(old, tod={**old["tod"], "weekend_or_holiday":row["tod"]["weekend_or_holiday"]})
            reproduced = row["total_score"]
        else:
            records[n,k] = row
    # Selection and choice of per-scenario columns consume training rows only.
    candidates = [run.C2, *run.D_VARIANTS]
    rank = sorted(candidates, key=lambda n:(loss(records,n,run.TRAIN8),loss(records,n,run.TRAIN6),n))
    train6_rank = sorted(candidates, key=lambda n:(loss(records,n,run.TRAIN6),n))
    winner = rank[0]
    top4 = [n for n in rank if n in run.D_VARIANTS][:4]
    decision = dict(winner=winner, rule="Lowest Train-8 mean loss, with Train-6 mean loss as tie-break and cross-check",
                    train8_ranking=rank, train6_ranking=train6_rank, training_top4_D=top4)
    result = compare(records, run.read(run.OLD/"ablation_comparison.json"))
    latency, accounts = validate_checks(provenance, new)
    safety = dict(episodes=len(new), steps=sum(r["steps"] for r in new),
                  finite_reward_steps=sum(r["finite_reward_steps"] for r in new),
                  bounded_action_steps=sum(r["bounded_action_steps"] for r in new),
                  max_reward_error=max(r["max_reward_error"] for r in new), max_meter_error=max(r["max_meter_error"] for r in new))
    summary = dict(rows=[records[n,k] for n in NAMES for k in run.PANEL if (n,k) in records],
                   safety=safety, steps_per_episode=run.STEPS, new_episodes=len(new), new_steps=safety["steps"],
                   inputs=inputs, ood_spec_sha256=run.prior.SPEC_SHA, weights_file_sha256=run.FILE_SHA,
                   weights_payload_sha256=run.PAYLOAD_SHA, reproducibility=dict(scenario=run.REPRO[1], archived=historical_score,
                       replayed=reproduced, absolute_difference=abs(reproduced-historical_score)),
                   reference_source="Task 011 ablation_summary.json, C2 Singapore-3 holiday bucket from exact-score replay",
                   v3_provenance="Source/checkpoint and frozen manifest verified. Historical V3 rows lack per-file input_sha256.",
                   selection=decision)
    run.remote.atomic_json(run.OUT/"ablation_summary.json",summary)
    run.remote.atomic_json(run.OUT/"ablation_comparison.json",result)
    lines = ["# Task 011b · Physics-calibrated MPC", "", f"**Task 012 recommendation — freeze `{winner}`.** "
             f"It ranked first on Train-8 and {ordinal(train6_rank.index(winner)+1)} on Train-6 among the eight V6 policies. "
             f"Against C2, mean loss changed by {fmt_pct(result['Train-8'][winner]['delta_pct_'+run.C2])} on Train-8 "
             f"and {fmt_pct(result['OOD-4'][winner]['delta_pct_'+run.C2])} on the held-out OOD-4. "
             f"OOD-4 recorded {counts(result['OOD-4'][winner]['wtl_vs_c2'])} wins/ties/losses against C2.", "",
             "Selection used the lowest unweighted Train-8 mean loss. Train-6 provided the tie-break and cross-check. "
             "The paired OOD-4 check followed selection. Every episode covers 4,032 five-minute steps.", "",
             f"On Train-8, simultaneous reheat fell from {result['Train-8'][run.C2]['simultaneous_reheat_kwh']:,.1f} kWh "
             f"under C2 to {result['Train-8'][winner]['simultaneous_reheat_kwh']:,.1f} kWh under {SHORT[winner]}. "
             f"The weighted comfort component changed from {result['Train-8'][run.C2]['comfort_score']:.8f} to "
             f"{result['Train-8'][winner]['comfort_score']:.8f}. On OOD-4, worst occupied deviation changed from "
             f"{result['OOD-4'][run.C2]['worst_dev_k']:.4f} K to {result['OOD-4'][winner]['worst_dev_k']:.4f} K.", "",
             "## Paired comparisons", "",
             "Lower loss is better. Comfort, energy, carbon and the four meter columns are mean weighted loss per step. "
             "SimRh sums simultaneous reheat across the cohort. Worst K is the maximum occupied-zone deviation. "
             "W/T/L uses a tie tolerance of 1e−10. Percent changes use the comparator’s cohort mean.", ""]
    for c, rows in result.items():
        lines.extend([f"### {c}", ""])
        body = []
        for n in NAMES:
            m = rows[n]
            if "missing" in m:
                body.append([SHORT[n]]+["—"]*15)
                continue
            body.append([SHORT[n], ff(m["total_score"]), *(fmt_pct(m["delta_pct_"+ref]) for ref in ("V5_Ref",run.C2,"V3")),
                         *(ff(m[f]) for f in FIELDS[1:]), f"{m['simultaneous_reheat_kwh']:.1f}", f"{m['worst_dev_k']:.3f}",
                         counts(m["wtl_vs_v5"]), counts(m["wtl_vs_c2"])])
        table(lines, ["Policy","Loss","Δ V5","Δ C2","Δ V3","Comfort","Energy","Carbon","Fan","Chiller","Pump","Gas",
                      "SimRh kWh","Worst K","W/T/L V5","W/T/L C2"], body)
        if c == "Train-8":
            lines.extend(["The archived V3 and V4 references cover six of the eight scenarios at this horizon. The two extra "
                          "scenarios have 30-day reference summaries only. Their missing 14-day values also leave Δ V3 unavailable.", ""])
    lines.extend(["## Per-scenario loss", "", "The four D columns follow the Train-8 ranking. Each entry is total mean loss per step.", ""])
    names = ["V5_Ref", run.C2, *top4]
    table(lines, ["Scenario",*(SHORT[n] for n in names)], [[k,*(ff(records[n,k]["total_score"],9) for n in names)] for k in run.PANEL])
    d1,d2,d3,d4,d5,d6,d7 = run.D_VARIANTS
    changes = [(d1,run.C2), (d2,d1), (d3,d1), (d4,d1), (d5,d1), (d6,d4), (d7,d6)]
    lines.extend(["## Component isolation", "", "The four cohort columns give paired change in mean loss. The remaining columns "
                  "give changes in Train-8 weighted components and total simultaneous reheat.", ""])
    isolation = []
    for child,parent in changes:
        cm, pm = result["Train-8"][child], result["Train-8"][parent]
        isolation.append([f"{SHORT[child]} vs {SHORT[parent]}", *(fmt_pct(pct(result[c][child]["total_score"],result[c][parent]["total_score"])) for c in COHORTS),
                          *(f"{cm[f]-pm[f]:+.7f}" for f in ("comfort_score","fan","chiller","pump","gas")),
                          f"{cm['simultaneous_reheat_kwh']-pm['simultaneous_reheat_kwh']:+.1f}"])
    table(lines, ["Change",*COHORTS,"Comfort","Fan","Chiller","Pump","Gas","SimRh kWh"],isolation)
    best_k = min((d3,d4,d5), key=lambda n:loss(records,n,run.TRAIN8))
    t8 = result["Train-8"]
    lines.extend([f"D2’s boiler-only head changed Train-8 gas by {t8[d2]['gas']-t8[d1]['gas']:+.7f} and pump "
                  f"by {t8[d2]['pump']-t8[d1]['pump']:+.7f} loss per step. Of the three fixed comfort multipliers, "
                  f"{SHORT[best_k]} had the lowest Train-8 loss, {fmt_pct(pct(t8[best_k]['total_score'],t8[d1]['total_score']))} "
                  "relative to D1. The isolated D1 comparison includes both bug fixes and the fourth pressure level.", "",
                  f"D1 recorded {counts(t8[d1]['wtl_vs_c2'])} wins/ties/losses against C2 on Train-8. "
                  "In the official training configs the HVAC setpoint schedule defaults to an empty weekday-holiday list. "
                  "The simulator computes comfort_mode_soon from that schedule one hour ahead. Occupancy uses a separate "
                  "workday calendar, so a weekday can enter the diagnostic holiday bucket while the observed "
                  "comfort_mode_soon flag still enables prestart.", "",
                  "The occupied-mode objective uses the 0.12 linear comfort slope and assumes equal occupancy per zone. "
                  "The evaluator weights zones by observed occupancy. Logistic integration smooths the linear band violation. "
                  "The controller adds the specified quadratic tail at the predicted temperature above 5 K deviation.", ""])
    lines.extend(["## Time of day", "", "Values are candidate minus comparator mean loss, multiplied by 10⁶ and normalized by "
                  "all episode steps. The five clock windows include every date. The overlapping holiday bucket follows "
                  "the full-evaluation weekend/zero-occupancy date rule. The JSON records per-window pairing counts for every policy.", ""])
    time_rows = []
    for c in ("Train-8","Train-6","OOD-4","Combined-10"):
        for n,ref in ((winner,"V5_Ref"),(winner,run.C2),(winner,d1)):
            m = result[c][n]["tod_deltas"][ref]
            def window(s):
                row = m[s]
                if not row["n"]:
                    return "—"
                value = f"{1e6*row['mean_delta']:+.2f}"
                return value if row["n"] == len(COHORTS[c]) else f"{value} ({row['n']}/{len(COHORTS[c])})"
            time_rows.append([c,f"{SHORT[n]} vs {SHORT[ref]}",*(window(s) for s in WINDOWS)])
    table(lines, ["Cohort","Change",*WINDOWS],time_rows)
    lines.extend(["The original Task 011 episode rows omit the holiday bucket. Parentheses show available pairs for "
                  "that column. All D-to-D comparisons cover the full cohort.", "", "## Colab 40-zone latency", "",
                  "Seed 900 and Denver-2 generated the 40-zone building. Three interleaved replays each used 24 warmup "
                  "and 288 measured calls per policy with one BLAS thread. All 8,424 replay actions matched the closed-loop "
                  "actions byte for byte. Occupied timing covers 06:00–18:55.", ""])
    table(lines, ["Policy","Median ms","P95 ms","Occupied median ms"],
          [[n,*(f"{latency['variants'][n][k]:.3f}" for k in ("median_ms","p95_ms","occupied_median_ms"))] for n in run.VARIANTS])
    repro = summary["reproducibility"]
    lines.extend(["## Reproducibility and compute", "",
                  f"- The Singapore-3 C2 replay gave {reproduced:.15f}. Its absolute difference from Task 011 was {repro['absolute_difference']:.3g}.",
                  f"- All {safety['steps']:,} scored Colab steps had finite rewards and bounded actions. The maximum absolute reward "
                  f"and meter reconciliation errors were {safety['max_reward_error']:.3g} and {safety['max_meter_error']:.3g}. "
                  "All seven synthetic Tuesday smoke runs also passed 24 steps each.",
                  f"- Every participating VM verified the 12 sets of config, floor-plan, zone-map and weather digests. "
                  f"The frozen manifest at `{run.prior.SPEC}` hashed to `{run.prior.SPEC_SHA}`. "
                  f"The export and decompressed payload hashed to `{run.FILE_SHA}` and `{run.PAYLOAD_SHA}`.",
                  "- The Task 011 V4, V5 and C2 reference rows contain the matching scenario hashes. V3 has only the historical "
                  "source and manifest fingerprints. Its row equality was checked against the original checkpoint. V3 cohort Worst K "
                  "comes from the Task 011 certified maxima.",
                  f"- Colab supplied high-memory CPU VMs. The lifecycle record covers {sum(a['end']-a['start'] for a in accounts)/60:.1f} "
                  "wall-clock minutes across allocation attempts. The final session query returned `No active sessions found on server.` "
                  "The Mac ran zero simulator steps.", ""])
    (run.OUT/"report.md").write_text("\n".join(lines))
    brief = ["# Task 011b summary", "", lines[2], ""]
    table(brief, ["Cohort","Mean loss","Δ V5","Δ C2","W/T/L C2"], [[c,ff(result[c][winner]["total_score"],9),
        fmt_pct(result[c][winner]["delta_pct_V5_Ref"]),fmt_pct(result[c][winner]["delta_pct_"+run.C2]),counts(result[c][winner]["wtl_vs_c2"])] for c in COHORTS])
    brief.extend([f"All 89 episodes passed {safety['steps']:,} graded steps. The C2 replay differed from the archive by "
                  f"{repro['absolute_difference']:.3g}. The winner’s Colab median/P95 were "
                  f"{latency['variants'][winner]['median_ms']:.3f}/{latency['variants'][winner]['p95_ms']:.3f} ms. "
                  "All sessions stopped. Zero local simulations.", "",
                  "The exact 89-run matrix supplies V5/C2 and all D variants on Train-8. V3/V4 have 14-day references "
                  "on the original ten scenarios. The report identifies partial holiday coverage in the historical references.", "",
                  "## Files", "", "- `experiments/v6_phys_candidates.py` defines D1–D7 and verifies the frozen export.",
                  "- `experiments/run_v6_phys_ablation_colab.py` deploys, verifies, checkpoints and shuts down the Colab workers.",
                  "- `experiments/v6_phys_report.py` validates the downloaded files and generates the comparison tables.",
                  "- `results/v6_phys_ablation/episodes/*.json` contains 89 individually verified episode checkpoints.",
                  "- `results/v6_phys_ablation/provenance.json` pins deployment and scenario digests. The sibling "
                  "`verification_*.json` files record each VM’s checks.",
                  "- `results/v6_phys_ablation/colab_smoke.json` and `colab_latency.json` record the synthetic smoke and timing runs.",
                  "- `results/v6_phys_ablation/compute.json` records allocations, usage and shutdown.",
                  "- `results/v6_phys_ablation/ablation_summary.json`, `ablation_comparison.json` and `report.md` "
                  "contain the paired rows, cohort metrics and technical report.", ""])
    TASK.write_text("\n".join(brief))


def ff(value, digits=7):
    return f"{value:.{digits}f}"


def fmt_pct(value):
    return "—" if value is None else f"{value:+.3f}%"


def counts(values):
    return "/".join(map(str,values))


def ordinal(n):
    return {1:"first",2:"second",3:"third",4:"fourth",5:"fifth",6:"sixth",7:"seventh",8:"eighth"}[n]


def table(lines, columns, rows):
    lines.extend(["| "+" | ".join(columns)+" |", "| "+" | ".join("---" for _ in columns)+" |"])
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(f"Malformed table row: {row}")
        lines.append("| "+" | ".join(row)+" |")
    lines.append("")
