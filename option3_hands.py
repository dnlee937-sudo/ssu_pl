"""Check prespecified boundary schedules against both the model and trajectory checker."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from checker import check
from instance import DEFAULT_CAPS, STAFF, Instance, Vehicle, build_modes, make_trip_types
from model import WindowModel
from simulate import Rolling


def vehicle(vid, tasks=(), location="IN", arrival=None, reply=None):
    return Vehicle(vid, arrival, location, list(tasks), build_modes(list(tasks)),
                   deadline=4000, response_delay=reply)


def probe(name, vehicles, expected, *, t0=108, t1=144, trips=(), modes=(), exits=(),
          crew=None, spaces=3, outbound_tow=None, staff_back=None, expected_f=None, message=None,
          rejected_rows=()):
    capacities = dict(DEFAULT_CAPS, gen=3, insp=1, supportcar=2)
    inst = Instance(4032, vehicles, capacities, STAFF.copy(), {"IN": spaces, "OUT": 8},
                    3, 5000, make_trip_types())
    if outbound_tow is not None:
        inst.trip_types[6] = replace(inst.trip_types[6], move=outbound_tow, back=outbound_tow)
    if staff_back is not None:
        inst.trip_types[0] = replace(inst.trip_types[0], back=staff_back)
    state = Rolling(inst, policy="init", m=1, budget=0)
    model = WindowModel(state.window_state(t0, t1), m=1, elastic=True)
    plan = dict(trips=list(trips), modes=list(modes), exits=list(exits), crew=crew or {}, rent={})
    # Compose directly from the stipulated plan, including its invalid events.
    trajectory = state.compose(model, plan)
    checked = check(inst, trajectory, t_end=t1, info_time=t0)
    model_f = None
    failed_groups = []
    try:
        vector = model.encode(plan)
    except KeyError:
        model_valid = False  # An action is missing from its admissible candidate set.
    else:
        model_valid = model.max_violation(vector) < 1e-6
        model_f = float(model.F(vector))
        if not model_valid:
            activity = model.A @ vector
            violated = (activity < model.rlo - 1e-6) | (activity > model.rhi + 1e-6)
            for group, (start, size) in model.row_groups.items():
                if violated[start:start + size].any():
                    failed_groups.append(group)
    if rejected_rows:
        assert expected and not model_valid and set(failed_groups) == set(rejected_rows), (
            name, "simultaneous-event discrepancy", model_valid, failed_groups)
    else:
        assert model_valid == expected, (name, "model", model_valid, expected)
    assert checked["ok"] == expected, (name, "checker", checked["violations"])
    if message:
        assert any(message in v for v in checked["violations"]), (name, checked["violations"])
    excess = int(np.maximum(checked["occ_in"][t0:t1] - spaces, 0).sum()) * 5
    if expected_f is not None:
        assert expected_f == excess and abs(model_f - expected_f) < 1e-6, (name, model_f, excess)
    return dict(case=name, expected_feasible=expected, model_feasible=bool(model_valid),
                checker_feasible=checked["ok"], expected_F=expected_f, window_F=excess,
                model_F=model_f, checker_violations=checked["violations"], rejected_row_groups=failed_groups)


def hand_checks():
    cases = []
    # A finished, uncollected car occupies IN until it is released.
    # With two such cars and one space, 36 five-minute slots give 180 space-minutes.
    cases.append(probe("finished_waiting", [vehicle(0), vehicle(1)], True,
                       spaces=1, expected_f=180))
    cases.append(probe("no_reply_release", [vehicle(0)], False,
                       exits=[(0, 120)], message="without customer reply"))
    # Initial completion 0 + immediate reply -> next business day at 10:00, slot 408.
    for slot in [402, 408, 414]:
        cases.append(probe(f"pickup_{slot}", [vehicle(0, reply=0)], slot >= 408,
                           t0=396, t1=420, exits=[(0, slot)],
                           message="before customer pickup" if slot < 408 else None))
    # Staff outbound trip at 120. Return at 124 and 2 rest slots -> free at 126.
    # Vary the return duration in synthetic boundary fixtures; all scheduled
    # starts (120, 126, 132) belong to the model's admissible half-hour grid.
    for back, slot in [(4, 120), (5, 126), (4, 126)]:
        allowed = slot >= 120 + back + 2
        cases.append(probe(f"inspector_return_{back}_start_{slot}", [vehicle(0), vehicle(1, ["insp"])],
                           allowed, trips=[(0, 0, 120)], modes=[(1, 0, slot)],
                           staff_back=back, crew={(0, 120): {"insp": 1}},
                           message="resource insp over capacity" if not allowed else None))
    # Staff leave at 124 to recover at 126. The preceding tow departs at
    # 120; only arrivals no later than 124 provide continuous OUT waiting.
    for duration in [3, 4, 5, 6]:
        allowed = duration <= 4
        cases.append(probe(f"recovery_after_tow_{duration}", [vehicle(0)], allowed,
                           trips=[(0, 6, 120), (0, 1, 126)], outbound_tow=duration,
                           # The model requires the car to be parked in the preceding slot,
                           # while the independent physical checker accepts arrival at departure.
                           rejected_rows=("precond",) if duration == 4 else (),
                           message="not at OUT when staff left" if not allowed else None))
    return cases


def standard_transfer_timing():
    """Check the exact arrival/crew-departure tie on the standard trip menu."""
    inst = Instance(4032, [vehicle(0)], DEFAULT_CAPS.copy(), STAFF.copy(), {"IN": 3, "OUT": 8},
                    3, 5000, make_trip_types())
    sim = Rolling(inst, policy="init", m=1, budget=0)
    model = WindowModel(sim.window_state(108, 216), m=1, elastic=True)
    inbound_times, crew_leave_times = set(), set()
    for key, slot in zip(model.wk, model.ws):
        trip = inst.trip_types[key]
        if trip.dst == "OUT":
            inbound_times.add(int(slot + trip.move))
        elif trip.src == "OUT" and trip.mode == "staff":
            crew_leave_times.add(int(slot - trip.pre))
    assert inbound_times and crew_leave_times and not inbound_times.intersection(crew_leave_times)
    return dict(window_slots=[108, 216], standard_outbound_arrival_residues_mod_6=sorted(
                {slot % 6 for slot in inbound_times}), standard_crew_departure_residues_mod_6=sorted(
                {slot % 6 for slot in crew_leave_times}), simultaneous_standard_transfers=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = hand_checks()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    differences = [c["case"] for c in cases if c["model_feasible"] != c["checker_feasible"]]
    report = dict(cases=cases, n_cases=len(cases), cross_checks_matched=len(cases)-len(differences),
                  physical_expectations_matched=sum(c["expected_feasible"] == c["checker_feasible"] for c in cases),
                  boundary_differences=differences,
                  standard_transfer_timing=standard_transfer_timing(),
                  interpretation="For simultaneous external arrival and staff departure, the frozen model "
                                 "requires prior-slot parking. The physical checker accepts equality. "
                                 "The test uses a synthetic 20-minute tow.")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(cases)} physical judgments verified; {len(differences)} model/checker differences: {differences}")
