"""Independently replay the preregistered 14-day solver-selection experiment."""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import tempfile

import aggregate_abc as legacy
from experiment_abc import common_input_digest, source_digests
from option3_rolling import daily_history
from rolling_selection_study import selection_sources
from simulate import Rolling

DAILY = (20, 30)
CONDITIONS = ("base", "park", "staff", "pk30")
ARMS = ("FULL", "LNS", "SELECT")
PAIRS = (("FULL", "SELECT"), ("LNS", "SELECT"), ("FULL", "LNS"))
SEEDS = {"pilot": tuple(range(101, 104)), "full": tuple(range(101, 111))}
NAME = re.compile(r"d(20|30)_(base|park|staff|pk30)_s(\d+)_(FULL|LNS|SELECT)\.selection\.json")
METRICS = ("F", "Z", "weekend_F", "nonweekend_F", "normal_deliveries")


def inventory(folder, expected):
    files = {}
    for path in sorted(folder.rglob("*.selection.json")):
        match = NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected result file: {path}")
        daily, condition, seed, arm = match.groups()
        key = (int(daily), condition, int(seed), arm)
        if key not in expected or key in files:
            raise ValueError(f"Duplicate or unregistered result: {path}")
        files[key] = path
    missing = sorted(expected - files.keys())
    if missing:
        raise ValueError(f"{len(missing)} missing policy runs: {missing[:12]}")
    return files


def reg_solver(arm, first, active, initial_f):
    if arm != "SELECT":
        return arm
    if initial_f > 1e-5 and (first or active >= 60):
        return "LNS"
    return "FULL"


def check_record(record, case, arm, instance, epochs):
    daily, condition, seed = case
    require = legacy.require
    require((record["daily"], record["condition"], record["input_seed"], record["arm"]) ==
            (daily, condition, seed, arm), "case metadata conflicts with filename")
    vehicle_hash = legacy.vehicle_sha(instance)
    require(record["vehicle_input_sha256"] == vehicle_hash and
            record["input_sha256"] == common_input_digest(instance, vehicle_hash), "exogenous input identity differs")
    require((record["obs_days"], record["budget"], record["q_max"], record["m"], record["search_seed"],
             record["solver_threads"]) == (14, 120, 3, 1, 11, 1), "wrong study settings")
    require(record["status"] == "complete" and record["checker_ok"] is True and
            record["independently_feasible"] is True and record["n_viol"] == 0, "incomplete or infeasible run")
    # The C menu is a transport-menu identifier for the existing independent checker.
    # The studied solver is verified separately at every decision epoch below.
    f, z, checked, trajectory = legacy.replay(instance, dict(record, arm="C"), with_trajectory=True)
    days = daily_history(instance, record, checked, trajectory)
    weekend_f = sum(d["F"] for d in days if d["weekend"])
    legacy.near(record["F"], f, "F")
    legacy.near(record["Z"], z, "Z")
    legacy.near(record["weekend_F"], weekend_f, "weekend F")
    require(record["day_history"] == days, "archived daily trajectory summary disagrees with replay")

    logs = record["log"]
    selections = record["selection_log"]
    require([x["t0"] for x in logs] == list(epochs) == [x["t0"] for x in selections],
            "decision epochs incomplete, extra or reordered")
    require(len(logs) == record["replans"] == record["replans_valid"], "replan counts do not match")
    rows = []
    for index, (raw, selection) in enumerate(zip(logs, selections)):
        active = selection["active_n"]
        initial_f = legacy.finite(selection["initial_F"], "initial F")
        elapsed = legacy.finite(selection["elapsed_s"], "elapsed seconds")
        first = index == 0
        require(type(active) is int and active >= 0 and initial_f >= -1e-5, "invalid selector input")
        require(selection["first"] is first and active == raw["n_veh"], "selector state classification mismatch")
        legacy.near(initial_f, raw["init_F"], "initial schedule shortage")
        legacy.near(elapsed, raw["total_s"], "replan time")
        require(0 <= elapsed <= 120.00001, "replanning exceeded 120 seconds")
        require(type(raw["deadline_fallback"]) is bool and selection["deadline_fallback"] is raw["deadline_fallback"],
                "deadline fallback flags differ")
        kind = raw["checkpoint_kind"]
        require(kind in ("seed", "improved", "final") and raw["deadline_fallback"] is (kind != "final"),
                "termination indicator conflicts with checkpoint type")
        ready = legacy.finite(raw["incumbent_ready_s"], "incumbent ready time")
        require(0 <= ready <= elapsed + 1e-5, "invalid checked-incumbent time")
        solver = selection["selected_solver"]
        require(solver == reg_solver(arm, first, active, initial_f), "solver does not match the registered rule")
        require(raw["valid"] is True and raw["prefix_check"] is True and selection["independently_feasible"] is True,
                "candidate or executable prefix failed validation")
        outside = not 40 <= active <= 80
        require(selection["outside_training_size"] is outside, "training-range flag differs")
        rows.append(dict(epoch=index+1, t0=raw["t0"], first=first, active_n=active,
                         outside_training_size=outside, initial_F=initial_f, initial_Z=raw["init_obj"],
                         selected_solver=solver, elapsed_s=elapsed,
                         cutoff=raw["deadline_fallback"], checkpoint_kind=kind, incumbent_ready_s=ready))
    return (dict(F=f, Z=z, weekend_F=weekend_f, nonweekend_F=f-weekend_f,
                 normal_deliveries=record["normal_deliveries"]), days, rows)


def groups(runs):
    for condition in ("all", *CONDITIONS):
        for daily in ("all", *DAILY):
            group = [r for r in runs if (condition == "all" or r["condition"] == condition)
                     and (daily == "all" or r["daily"] == daily)]
            yield dict(condition=condition, daily=daily), group


def case_comparisons(case_groups):
    pairs = []
    for meta, rows in case_groups:
        for base, other in PAIRS:
            a, b = rows[base], rows[other]
            changes = legacy.compare(a["F"], a["Z"], b["F"], b["Z"])
            for metric in ("weekend_F", "nonweekend_F", "normal_deliveries"):
                changes[metric+"_first"] = a[metric]
                changes[metric+"_second"] = b[metric]
                changes[metric+"_second_minus_first"] = b[metric]-a[metric]
            pairs.append(dict(**meta, base_arm=base, compared_arm=other, **changes))
    return pairs


def pair_summary(group):
    summary = legacy.summarize(group)
    summary["lex_worse"] = sum(row["lex_order"] < 0 for row in group)
    for metric in METRICS:
        changes = [row[metric+"_second"]-row[metric+"_first"] for row in group]
        summary.update({metric+"_change_mean": mean(changes), metric+"_change_median": median(changes),
                        metric+"_change_min": min(changes), metric+"_change_max": max(changes)})
    return summary


def arm_summaries(runs):
    records = []
    for meta, group in groups(runs):
        for arm in ARMS:
            sub = [r for r in group if r["arm"] == arm]
            row = dict(**meta, arm=arm, n=len(sub), input_seeds=len({r["input_seed"] for r in sub}),
                       positive_F=sum(r["F"] > 0 for r in sub))
            for metric in METRICS:
                values = [r[metric] for r in sub]
                for name, statistic in (("mean", mean), ("median", median), ("min", min), ("max", max)):
                    row[metric+"_"+name] = statistic(values)
            records.append(row)
    return records


def decision_summary(rows):
    result = []
    for meta, group in groups(rows):
        for arm in ARMS:
            sub = [r for r in group if r["arm"] == arm]
            times = [r["elapsed_s"] for r in sub]
            result.append(dict(**meta, arm=arm, decisions=len(sub),
                               full_count=sum(r["selected_solver"] == "FULL" for r in sub),
                               lns_count=sum(r["selected_solver"] == "LNS" for r in sub),
                               active_below_40=sum(r["active_n"] < 40 for r in sub),
                               active_above_80=sum(r["active_n"] > 80 for r in sub),
                               cutoff_count=sum(r["cutoff"] for r in sub),
                               cutoff_seed=sum(r["checkpoint_kind"] == "seed" for r in sub),
                               cutoff_improved=sum(r["checkpoint_kind"] == "improved" for r in sub),
                               time_mean_s=mean(times), time_median_s=median(times), time_max_s=max(times)))
    return result


def audit(folder, output, stage):
    cases = list(product(DAILY, CONDITIONS, SEEDS[stage]))
    files = inventory(folder, {(*c, a) for c in cases for a in ARMS})
    runs, all_days, all_states, case_groups = [], [], [], []
    versions, commits, sources, study_hashes = set(), set(), set(), set()
    for case in cases:
        instance = legacy.get_instance(case)
        epochs = Rolling(instance).replan_times()
        meta = dict(zip(("daily", "condition", "input_seed"), case))
        arm_results, initial = {}, {}
        for arm in ARMS:
            path = files[(*case, arm)]
            raw = path.read_bytes()
            record = json.loads(raw)
            try:
                summary, days, decisions = check_record(record, case, arm, instance, epochs)
            except Exception as error:
                raise ValueError(f"{path}: {error}") from error
            versions.add(json.dumps(record["versions"], sort_keys=True))
            commits.add(record["git_commit"])
            sources.add(json.dumps(record["source_sha256"], sort_keys=True))
            study_hashes.add(json.dumps(record["selection_source_sha256"], sort_keys=True))
            head = decisions[0]
            if initial:
                legacy.require(initial["active_n"] == head["active_n"], "first decision does not share vehicle count")
                for name in ("initial_Z", "initial_F"):
                    legacy.near(initial[name], head[name], "common initial "+name)
            else:
                initial = head
            row = dict(**meta, arm=arm, **summary,
                       **{name:record["eval"][name] for name in legacy.COST_COMPONENTS}, replans=len(decisions),
                       max_replan_s=max(l["elapsed_s"] for l in decisions), wall_s=record["wall_s"],
                       vehicle_input_sha256=record["vehicle_input_sha256"], input_sha256=record["input_sha256"],
                       result_sha256=sha256(raw).hexdigest(), independently_replayed=True)
            arm_results[arm] = row
            runs.append(row)
            all_days.extend(dict(**meta, arm=arm, **day) for day in days)
            all_states.extend(dict(**meta, arm=arm, **decision) for decision in decisions)
        case_groups.append((meta, arm_results))
    legacy.require(len(versions) == len(commits) == len(sources) == 1, "mixed worker source or environment")
    expected_sources = source_digests()
    study_sources = selection_sources()
    expected_sources.update({name: study_sources[name] for name in ("option3_compare.py", "sw_engine.py")})
    legacy.require(json.loads(next(iter(sources))) == expected_sources, "engine source differs from audit checkout")
    legacy.require(len(study_hashes) == 1 and json.loads(next(iter(study_hashes))) == study_sources,
                   "selection implementation differs from audit checkout")
    commit = next(iter(commits))
    if os.environ.get("GITHUB_SHA"):
        legacy.require(commit == os.environ["GITHUB_SHA"], "worker commit differs from audit checkout")
    pairs = case_comparisons(case_groups)
    group_rows, seed_rows = [], []
    for identity, group in groups(pairs):
        for base, other in PAIRS:
            matched = [r for r in group if r["base_arm"] == base and r["compared_arm"] == other]
            group_rows.append(dict(**identity, base_arm=base, compared_arm=other,
                                   input_seeds=len({r["input_seed"] for r in matched}), **pair_summary(matched)))
    for seed in SEEDS[stage]:
        for base, other in PAIRS:
            cluster = [r for r in pairs if r["input_seed"] == seed and
                       r["base_arm"] == base and r["compared_arm"] == other]
            seed_rows.append(dict(input_seed=seed, base_arm=base, compared_arm=other, **pair_summary(cluster)))
    tables = dict(runs=runs, daily=all_days, replans=all_states, pairs=pairs,
                  groups=group_rows, arms=arm_summaries(runs), seed_clusters=seed_rows,
                  solver_decisions=decision_summary(all_states))
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        for key, rows in tables.items():
            legacy.write_csv(staging / (key+".csv"), rows)
        with (staging/"replans.jsonl").open("w", encoding="utf-8") as f:
            for decision in all_states:
                f.write(json.dumps(decision, ensure_ascii=False, allow_nan=False)+"\n")
        checksum = {key+".csv":sha256((staging/(key+".csv")).read_bytes()).hexdigest() for key in tables}
        checksum["replans.jsonl"] = sha256((staging/"replans.jsonl").read_bytes()).hexdigest()
        report = dict(ok=True, stage=stage, cases=len(cases), raw_runs=len(runs),
                      independently_replayed=len(runs), seed_clusters=len(SEEDS[stage]), seeds=list(SEEDS[stage]),
                      comparisons=len(pairs), policy_epochs=len(all_states), budget_seconds=120,
                      max_elapsed_s=max(r["elapsed_s"] for r in all_states), worker_git_commit=commit,
                      versions=json.loads(next(iter(versions))), source_sha256=json.loads(next(iter(sources))),
                      selection_source_sha256=json.loads(next(iter(study_hashes))),
                      meaning="F and Z are lower-is-better. Pair changes are second minus first; reductions are first minus second. Each paired row covers a whole 14-day trajectory. Shared scenario seeds are reported by cluster.",
                      hashes=checksum)
        (staging/"audit.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
        for key in tables:
            (staging/(key+".csv")).replace(output/(key+".csv"))
        (staging/"replans.jsonl").replace(output/"replans.jsonl")
        (staging/"audit.json").replace(output/"audit.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=SEEDS)
    args = parser.parse_args()
    print(json.dumps(audit(args.input, args.output, args.stage), indent=2))
