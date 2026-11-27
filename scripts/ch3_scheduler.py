#!/usr/bin/env python3
"""Submit the chapter 3 re-run jobs with fleche within per-partition job limits.

CREATE limits how many jobs one user can have in each partition, queued jobs
included. This keeps a local task list and, every POLL seconds, submits the next
eligible tasks to the first preferred partition with a free slot.

A task is eligible when it is not on hold and every task in its `after` list has
completed. Holds are how results get checked before their dependents run: a task
stays held until someone edits the tasks file.

The scheduler exits as soon as a submitted job finishes (completed, failed or
cancelled), so the result can be checked before anything else is submitted. Run it
again to continue; the state file remembers what was submitted.

Usage: ch3_scheduler.py TASKS_JSON STATE_JSON  (run from the workspace root)

Tasks file: a JSON list of objects with
  name        unique task name
  job         fleche job name (fleche.toml)
  partitions  preferred partitions, in order
  env         {VAR: value} passed with --env (optional)
  note        fleche note (optional)
  args        extra fleche run arguments, e.g. ["--time", "0:40:00"] (optional)
  after       task names that must complete first (optional)
  hold        true to skip for now (optional)
"""

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LIMITS = {"gpu": 8, "interruptible_gpu": 8, "he_gpu": 4}
# GPUs with at least 40 GB that torch 2.3.1 (CUDA 12.1) supports, per partition.
CONSTRAINTS = {
    "gpu": "a100|h200|l40s",
    "interruptible_gpu": "a100|h100|l40s|a40",
    "he_gpu": "a100",
}
FINISHED = {"completed", "failed", "cancelled", "timeout"}
POLL = 120


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def sh(cmd: list[str], timeout: int = 180) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
    return out.stdout


def squeue_jobs() -> list[tuple[str, str, str]]:
    """(slurm id, job name, partition) of this user's queued and running jobs."""
    out = sh(["fleche", "exec", "--no-sync", "squeue -u $USER -h -o '%i|%j|%P'"])
    jobs = []
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3 and parts[0].isdigit():
            jobs.append((parts[0], parts[1], parts[2]))
    return jobs


def cancel_duplicates(jobs: list[tuple[str, str, str]], tracked: dict[str, str]) -> None:
    """Cancel Slurm jobs that share a tracked fleche job's name but not its Slurm ID.

    A slow SSH call during `fleche run` can make fleche retry sbatch, leaving an
    untracked copy that would write to the same output directory.
    """
    for slurm_id, name, _ in jobs:
        if name in tracked and tracked[name] and slurm_id != tracked[name]:
            sh(["fleche", "exec", "--no-sync", f"scancel {slurm_id}"])
            log(f"CANCELLED duplicate Slurm job {slurm_id} of {name}")


def partition_counts(jobs: list[tuple[str, str, str]]) -> dict[str, int]:
    counts = dict.fromkeys(LIMITS, 0)
    for _, _, part in jobs:
        if part in counts:
            counts[part] += 1
    return counts


def fleche_jobs() -> dict[str, dict]:
    data = json.loads(sh(["fleche", "status", "--json", "-n", "200"]))
    return {j["id"]: j for j in data}


def live_counts(state: dict) -> dict[str, int]:
    """Current per-partition job counts from squeue, after cancelling duplicates.

    Counts every job of this user in each partition, including ones not submitted by
    this scheduler, since the cluster limits apply to all of them.
    """
    fjobs = fleche_jobs()
    jobs = squeue_jobs()
    tracked = {
        i["job_id"]: str(fjobs.get(i["job_id"], {}).get("slurm_id") or "")
        for i in state.values()
    }
    cancel_duplicates(jobs, tracked)
    jobs = [
        j for j in jobs if not (j[1] in tracked and tracked[j[1]] and j[0] != tracked[j[1]])
    ]
    return partition_counts(jobs)


def submit(task: dict, partition: str, commit: str) -> str:
    cmd = ["fleche", "run", task["job"], "--bg"]
    cmd += ["--partition", partition, "--constraint", CONSTRAINTS[partition]]
    for key, val in task.get("env", {}).items():
        cmd += ["--env", f"{key}={val}"]
    cmd += ["--tag", f"exp={task['name']}", "--tag", f"commit={commit}"]
    cmd += ["--tag", f"partition={partition}"]
    if note := task.get("note"):
        cmd += ["--note", note]
    cmd += task.get("args", [])
    out = sh(cmd, timeout=600)
    match = re.search(r"Job ID: (\S+)", out)
    if not match:
        raise RuntimeError(f"No job ID in fleche output:\n{out}")
    return match.group(1)


def main() -> None:
    tasks_path, state_path = map(Path, sys.argv[1:3])
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    commit = sh(["jj", "log", "-r", "@-", "--no-graph", "-T", "commit_id.short(7)"])
    commit = commit.strip()

    while True:
        tasks = json.loads(tasks_path.read_text())
        fjobs = fleche_jobs()
        for name, info in state.items():
            job = fjobs.get(info["job_id"], {})
            info["status"] = job.get("status", info.get("status", "?"))

        newly_done = [
            n for n, i in state.items() if i["status"] in FINISHED and not i.get("seen")
        ]
        if newly_done:
            for name in newly_done:
                state[name]["seen"] = True
                log(f"FINISHED {name}: {state[name]['status']} ({state[name]['job_id']})")
            state_path.write_text(json.dumps(state, indent=2))
            return

        counts = live_counts(state)
        done = {n for n, i in state.items() if i["status"] == "completed"}
        for task in tasks:
            name = task["name"]
            if name in state or task.get("hold"):
                continue
            if not set(task.get("after", [])) <= done:
                continue
            free = [p for p in task["partitions"] if counts[p] < LIMITS[p]]
            if not free:
                continue
            part = free[0]
            job_id = submit(task, part, commit)
            state[name] = {"job_id": job_id, "partition": part, "status": "pending"}
            state_path.write_text(json.dumps(state, indent=2))
            log(f"SUBMITTED {name} -> {part} ({job_id})")
            # Recount from squeue after every submission (catches a double sbatch
            # straight away) and never stay over a limit.
            counts = live_counts(state)
            if counts[part] > LIMITS[part]:
                sh(["fleche", "cancel", job_id, "-y"], timeout=300)
                del state[name]
                state_path.write_text(json.dumps(state, indent=2))
                log(f"OVER LIMIT on {part} ({counts[part]}); cancelled {name} ({job_id})")
                counts = live_counts(state)

        remaining = [
            t["name"] for t in tasks if t["name"] not in state and not t.get("hold")
        ]
        active = [n for n, i in state.items() if i["status"] not in FINISHED]
        if not remaining and not active:
            log("Nothing left to submit or wait for.")
            return
        log(
            f"slots {counts} | active {len(active)} | waiting to submit {len(remaining)}"
        )
        time.sleep(POLL)


if __name__ == "__main__":
    main()
