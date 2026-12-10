"""Run the whole Resona pipeline (or chosen stages). Every stage is resumable.

  python -m resona.run_all                      all stages, real data from RESONA_INPUT
  python -m resona.run_all --stages gan,filter  only some stages
  python -m resona.run_all --synthetic          make fake wavs first (local smoke test)

Stages can also be chosen with the RESONA_STAGES environment variable ("all" by default).
"""
import argparse
import os
import time

from . import config as C

STAGES = ["data", "baseline", "gan", "filter", "experiment", "analysis", "export"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stages", default=os.environ.get("RESONA_STAGES", "all"))
    p.add_argument("--synthetic", action="store_true", help="generate fake CREMA-D/RAVDESS wavs")
    args = p.parse_args(argv)
    stages = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; choose from {STAGES}")

    import torch
    C.log(f"Resona | stages {stages} | FAST_DEBUG={C.FAST_DEBUG} | work dir {C.WORK} | "
          f"device {'cuda: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    for d in (C.DATA, C.RESULTS, C.FIGURES, C.CKPT):
        d.mkdir(parents=True, exist_ok=True)

    input_root = C.INPUT
    if args.synthetic:
        from .data import make_fake_dataset
        input_root = make_fake_dataset(C.WORK / "fake_input")

    for stage in stages:
        t0 = time.time()
        C.log(f"===== stage: {stage} =====")
        if stage == "data":
            from .data import build
            build(input_root, C.DATA)
        elif stage == "baseline":
            from .experiment import run_baseline
            run_baseline()
        elif stage == "gan":
            from .gan import run_gans
            run_gans()
        elif stage == "filter":
            from .filter_gan import run_filtering
            run_filtering()
        elif stage == "experiment":
            from .experiment import run_grid
            if not run_grid():
                C.log("grid incomplete (time budget). Later stages use the runs finished so far.")
        elif stage == "analysis":
            from .analysis import write_results_md
            write_results_md()
        elif stage == "export":
            from .export import run_export
            run_export()
        C.log(f"stage {stage} finished in {(time.time() - t0) / 60:.1f} min")
    C.log("all requested stages done")


if __name__ == "__main__":
    main()
