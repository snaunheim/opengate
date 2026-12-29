#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PhaseSpaceSource with event_id_key (several rows in one event) and time_key
(start time of every particle).

We write a phase space with random events of 1 to 8 particles, shoot it in
vacuum and store the first step of every track. The result must be the same
list of particles as in the file, in the same events.
"""

import subprocess
import sys

import numpy as np
import uproot

import opengate as gate
from opengate.tests import utility

paths = utility.get_default_test_paths(__file__, output_folder="test060")

sec = gate.g4_units.s
ps = gate.g4_units.ps
cm = gate.g4_units.cm
MeV = gate.g4_units.MeV
Bq = gate.g4_units.Bq

N_EVENTS = 200


def create_phsp():
    rng = np.random.default_rng(1234)
    sizes = rng.integers(1, 9, N_EVENTS)
    # the last event has the same number as the first one, they must stay separate
    numbers = np.arange(N_EVENTS) * 3 + 10
    numbers[-1] = numbers[0]
    n = np.sum(sizes)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    data = {
        "EventNumber": np.repeat(numbers, sizes),
        "StartTime": rng.uniform(0, 100, n) * ps,
        "PDGCode": rng.choice([11, -11, 22, 2212], n).astype(np.int32),
        "KineticEnergy": rng.uniform(0.01, 1, n) * MeV,
        "Weight": rng.uniform(0.1, 2, n),
        "EventNumberFloat": np.repeat(numbers, sizes).astype(float),
        "NegativeTime": -rng.uniform(1, 100, n) * ps,
    }
    for i, axis in enumerate("XYZ"):
        data[f"PrePosition_{axis}"] = rng.uniform(-10, 10, n) * cm
        data[f"PreDirection_{axis}"] = direction[:, i]
    # the two formats that uproot can write
    with uproot.recreate(paths.output / "test060_events_ttree.root") as f:
        f.mktree("phsp", {k: v.dtype for k, v in data.items()})
        f["phsp"].extend(data)
    with uproot.recreate(paths.output / "test060_events_default.root") as f:
        f["phsp"] = data
    # event index of each row
    data["event"] = np.repeat(np.arange(N_EVENTS), sizes)
    return data


def create_simulation(output, phsp="ttree", intervals=None, threads=1, **options):
    sim = gate.Simulation()
    sim.output_dir = paths.output
    sim.verbose_level = gate.logger.NONE
    sim.random_seed = 4321
    sim.number_of_threads = threads
    sim.world.size = [1 * gate.g4_units.m] * 3
    sim.world.material = "G4_Galactic"
    if intervals is not None:
        sim.run_timing_intervals = intervals

    source = sim.add_source("PhaseSpaceSource", "source")
    source.phsp_file = paths.output / f"test060_events_{phsp}.root"
    source.position_key = "PrePosition"
    source.direction_key = "PreDirection"
    source.global_flag = True
    for key, value in options.items():
        setattr(source, key, value)

    actor = sim.add_actor("PhaseSpaceActor", "phsp")
    actor.attached_to = "world"
    actor.steps_to_store = "first"
    actor.attributes = [
        "RunID",
        "EventID",
        "TrackID",
        "PDGCode",
        "KineticEnergy",
        "Weight",
        "PrePosition",
        "PreDirection",
        "PreGlobalTime",
    ]
    actor.output_filename = f"test060_events_out_{output}.root"
    sim.add_actor("SimulationStatisticsActor", "stats")
    return sim


def run(output, **options):
    sim = create_simulation(output, **options)
    sim.run(start_new_process=True)
    out = uproot.open(sim.get_actor("phsp").get_output_path())["phsp"]
    out = out.arrays(library="np")
    # the tracks of an event have the order of the rows in the file
    order = np.lexsort((out["TrackID"], out["EventID"], out["RunID"]))
    out = {k: v[order] for k, v in out.items()}
    # number the events through all the runs
    new_event = (np.diff(out["EventID"]) != 0) | (np.diff(out["RunID"]) != 0)
    out["event"] = np.concatenate([[0], np.cumsum(new_event)])
    return out, sim.get_actor("stats").counts.events


def check(name, data, n_events=None, first_event=0, event_times=None, **options):
    """If event_times is None, only the time differences in an event are compared."""
    n_primaries = options.get("number_of_primaries")
    print(f"\n{name}")
    out, n_generated = run(name.replace(" ", "_"), **options)
    if n_primaries is not None:
        n_events = np.sum(n_primaries)
    else:
        n_events = n_generated
    ok = utility.print_test(n_generated == n_events > 0, f"{n_generated} events")

    # expected rows, the file restarts at its end
    n_repeat = (first_event + n_events) // N_EVENTS + 1
    ref = {k: np.tile(v, n_repeat) for k, v in data.items()}
    ref["event"] = np.repeat(np.arange(n_repeat), len(data["event"])) * N_EVENTS
    ref["event"] += np.tile(data["event"], n_repeat) - first_event
    mask = (ref["event"] >= 0) & (ref["event"] < n_events)
    ref = {k: v[mask] for k, v in ref.items()}

    same = np.array_equal(out["event"], ref["event"])
    ok = utility.print_test(same, f"{len(ref['event'])} particles in events") and ok
    if not same:
        return False
    ok = utility.print_test(np.all(out["PDGCode"] == ref["PDGCode"]), "type") and ok
    keys = ["KineticEnergy", "Weight"]
    keys += [f"PrePosition_{a}" for a in "XYZ"] + [f"PreDirection_{a}" for a in "XYZ"]
    for key in keys:
        # the source reads these columns in single precision
        b = np.allclose(out[key], ref[key], rtol=1e-6, atol=1e-6)
        ok = utility.print_test(b, key) and ok

    if event_times is not None:
        diff = out["PreGlobalTime"] - (event_times[out["RunID"]] + ref["StartTime"])
    else:
        _, first = np.unique(ref["event"], return_index=True)
        t = out["PreGlobalTime"] - out["PreGlobalTime"][first][ref["event"]]
        t_ref = ref["StartTime"] - ref["StartTime"][first][ref["event"]]
        diff = t - t_ref
    d = np.max(np.abs(diff)) / ps
    ok = utility.print_test(d < 0.2, f"time, max difference {d:.1e} ps") and ok
    return ok


def check_time_only(data):
    """time_key without event_id_key: one event per row, also with threads."""
    print("\ntime_key only, 2 threads")
    n = len(data["event"])
    out, n_generated = run(
        "time_only", threads=2, time_key="StartTime", number_of_primaries=n
    )
    b = n_generated == n == len(out["event"])
    ok = utility.print_test(b, f"{n_generated} events with one particle")
    # find the row of each particle with its energy
    order = np.argsort(data["KineticEnergy"])
    energies = data["KineticEnergy"][order]
    i = np.searchsorted(energies, out["KineticEnergy"] - 1e-7 * MeV)
    row = order[np.minimum(i, n - 1)]
    b = np.allclose(data["KineticEnergy"][row], out["KineticEnergy"], atol=1e-6)
    ok = utility.print_test(b, "KineticEnergy") and ok
    d = np.max(np.abs(out["PreGlobalTime"] - data["StartTime"][row])) / ps
    return utility.print_test(d < 1e-3, f"time, max difference {d:.1e} ps") and ok


def check_default(data):
    """Without the new options, every row is one event at the event time."""
    print("\nno event_id_key, no time_key")
    n = len(data["event"])
    out, n_generated = run("default", number_of_primaries=n)
    b = n_generated == n and np.array_equal(out["event"], np.arange(n))
    ok = utility.print_test(b, f"{n_generated} events with one particle")
    return utility.print_test(np.all(out["PreGlobalTime"] == 0), "time is 0") and ok


# options that must be refused, with a part of the message
ERRORS = {
    "threads": (dict(threads=2), "multithreading"),
    "two_ways": (dict(generate_until_next_primary=True), "not both"),
    "no_column": (dict(event_id_key="Nothing"), "'Nothing' not found"),
    "no_time_column": (dict(time_key="Nothing"), "'Nothing' not found"),
    "not_integer": (dict(event_id_key="EventNumberFloat"), "integers"),
    "negative_time": (dict(time_key="NegativeTime"), "must be >= 0"),
    "inside_event": (dict(entry_start="inside"), "in the middle of event"),
}


def run_error(name):
    options = dict(event_id_key="EventNumber", number_of_primaries=5)
    options.update(ERRORS[name][0])
    if options.get("entry_start") == "inside":
        with uproot.open(paths.output / "test060_events_ttree.root") as f:
            number = f["phsp"]["EventNumber"].array(library="np")
        options["entry_start"] = int(np.flatnonzero(np.diff(number) == 0)[0]) + 1
    create_simulation(f"error_{name}", **options).run()
    print("RUN ENDED")


def check_errors():
    print("\nerrors")
    processes = {
        name: subprocess.Popen(
            [sys.executable, __file__, name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for name in ERRORS
    }
    ok = True
    for name, process in processes.items():
        out, _ = process.communicate(timeout=300)
        b = process.returncode != 0 and ERRORS[name][1] in out
        b = b and "RUN ENDED" not in out
        ok = utility.print_test(b, f"refused: {name}") and ok
        if not b:
            print(out[-3000:])
    return ok


def main():
    data = create_phsp()
    keys = dict(event_id_key="EventNumber", time_key="StartTime")
    zero = np.zeros(2)
    ok = True

    # small batches end inside an event, and the file is read 2.5 times
    n = int(2.5 * N_EVENTS)
    for batch_size in [1, 7, 10000]:
        ok = (
            check(
                f"batch size {batch_size}",
                data,
                event_times=zero,
                batch_size=batch_size,
                number_of_primaries=n,
                **keys,
            )
            and ok
        )

    ok = (
        check(
            "default uproot format",
            data,
            event_times=zero,
            phsp="default",
            batch_size=50,
            number_of_primaries=n,
            **keys,
        )
        and ok
    )

    # start at the first row of event 20
    ok = (
        check(
            "entry start",
            data,
            first_event=20,
            event_times=zero,
            entry_start=int(np.flatnonzero(data["event"] == 20)[0]),
            number_of_primaries=50,
            **keys,
        )
        and ok
    )

    # two runs, the second one starts late
    ok = (
        check(
            "two runs",
            data,
            event_times=np.array([0, 1000 * sec]),
            intervals=[[0, 1 * sec], [1000 * sec, 1001 * sec]],
            batch_size=20,
            number_of_primaries=[30, 100],
            **keys,
        )
        and ok
    )

    # random and late event times
    ok = (
        check(
            "activity",
            data,
            intervals=[[1000 * sec, 1001 * sec]],
            batch_size=20,
            activity=500 * Bq,
            **keys,
        )
        and ok
    )

    ok = check_time_only(data) and ok
    ok = check_default(data) and ok
    ok = check_errors() and ok
    utility.test_ok(ok)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_error(sys.argv[1])
    else:
        main()
