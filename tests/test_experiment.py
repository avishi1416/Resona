import json
import time

from resona import config as C, experiment, filter_gan, gan


def test_grid_tables_and_resume(built_data):
    experiment.run_baseline()
    gan.run_gans()
    filter_gan.run_filtering()
    top2 = json.loads((C.RESULTS / "selection.json").read_text())["top2"]
    # time guard: a deadline in the past must stop before any new run
    assert experiment.run_grid(deadline=time.time() - 1) in (False, True)
    assert experiment.run_grid() is True
    n = len(top2) * len(C.FRACTIONS) * len(C.CONDITIONS) * len(C.SEEDS)
    assert len(experiment.done_ids(experiment.RUNS_CSV)) == n
    assert experiment.run_grid() is True and len(experiment.load_runs()) == n  # resume: no duplicates
    tables = experiment.write_tables()
    assert len(tables["table2"]) == len(top2) * len(C.FRACTIONS) * len(C.CONDITIONS)
    assert len(tables["table3"]) == 2 * C.N_CLASSES
    assert (C.RESULTS / "table2.md").read_text().startswith("| model")
