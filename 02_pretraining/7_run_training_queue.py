"""Run pending manifest entries concurrently, one process per GPU."""

import os
import sys
import time
import shutil
import argparse
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import manifest_lib as lib

PYTHON_BIN = sys.executable
PRETRAIN_PY = Path(__file__).resolve().parent / "6_pretrain.py"
LOG_DIR = Path(os.environ["FRAGBART_DATA_ROOT"]) / "FM" / "logs" / "training"
N_GPUS = 6
POLL_SECONDS = 15


def time_elapsed(t0):
    s = int(time.time() - t0)
    return f"{s//3600:02d}h {(s%3600)//60:02d}m {s%60:02d}s"


def launch(row, gpu_id):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{row['run_id']}.out"
    log_f = open(log_path, "w")  # noqa: SIM115 - returned with the child process
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    proc = subprocess.Popen(
        [PYTHON_BIN, str(PRETRAIN_PY), "--config", row["config_path"]],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    return proc, log_f, log_path


def main():
    parser = argparse.ArgumentParser(description="FM training queue")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--retry_failed", action="store_true")
    parser.add_argument("--n_gpus", type=int, default=N_GPUS)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    if args.n_gpus < 1:
        print(f"[Error] --n_gpus must be >= 1, got {args.n_gpus}")
        sys.exit(1)

    t0 = time.time()
    runs = lib.load_runs()
    if args.only:
        wanted = set(args.only)
        runs = [r for r in runs if r["run_id"] in wanted]

    to_launch, skipped_completed, skipped_failed = [], [], []
    for row in runs:
        state, detail = lib.training_status(row)
        if state == "completed":
            skipped_completed.append(row["run_id"])
            continue
        if state == "failed":
            if args.retry_failed:
                print(f"[Retry] {row['run_id']}: {detail} -- deleting existing output")
                if not args.dry_run:
                    shutil.rmtree(Path(row["output_dir"]), ignore_errors=True)
                    shutil.rmtree(Path(row["output_dir_best"]), ignore_errors=True)
                to_launch.append(row)
            else:
                skipped_failed.append((row["run_id"], detail))
            continue
        to_launch.append(row)

    print("=" * 60)
    print(f"FM training queue -- {len(runs)} runs considered")
    print(f"  already completed (validated): {len(skipped_completed)}")
    print(f"  failed, skipped (pass --retry_failed to retry): {len(skipped_failed)}")
    for rid, detail in skipped_failed:
        print(f"    - {rid}: {detail}")
    print(f"  queued to launch: {len(to_launch)}")
    print("=" * 60, flush=True)

    if args.dry_run or not to_launch:
        for row in to_launch:
            print(f"  would launch: {row['run_id']}")
        return

    running = {}
    pending = list(to_launch)
    results = {"completed": [], "failed": []}
    free_gpus = list(range(args.n_gpus))

    while pending or running:
        while pending and free_gpus:
            gpu_id = free_gpus.pop(0)
            row = pending.pop(0)
            proc, log_f, log_path = launch(row, gpu_id)
            running[gpu_id] = (row, proc, log_f, log_path, time.time())
            print(
                f"[Launch] gpu={gpu_id} run_id={row['run_id']}  ({len(pending)} still pending)",
                flush=True,
            )

        time.sleep(POLL_SECONDS)

        for gpu_id in list(running.keys()):
            row, proc, log_f, log_path, start_time = running[gpu_id]
            ret = proc.poll()
            if ret is None:
                continue
            log_f.close()
            state, detail = lib.training_status(row)
            elapsed = time_elapsed(start_time)
            if state == "completed":
                print(
                    f"[Done] gpu={gpu_id} run_id={row['run_id']} exit_code={ret} elapsed={elapsed} -- VALIDATED complete",
                    flush=True,
                )
                results["completed"].append(row["run_id"])
            else:
                print(
                    f"[FAIL] gpu={gpu_id} run_id={row['run_id']} exit_code={ret} elapsed={elapsed} "
                    f"-- state={state} ({detail}) -- see {log_path}",
                    flush=True,
                )
                results["failed"].append(row["run_id"])
            del running[gpu_id]
            free_gpus.append(gpu_id)

    print("\n" + "=" * 60)
    print(
        f"[Summary] {len(results['completed'])} completed, {len(results['failed'])} failed, "
        f"total elapsed {time_elapsed(t0)}"
    )
    if results["failed"]:
        print("  failed run_ids:", results["failed"])
    print("=" * 60)
    sys.exit(1 if results["failed"] else 0)


if __name__ == "__main__":
    main()
