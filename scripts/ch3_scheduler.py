#!/usr/bin/env python3
"""Submit the chapter 3 re-run jobs with fleche within per-partition job limits.

CREATE limits how many jobs one user can have in each partition, queued jobs
included. This keeps a local task list and, every POLL seconds, submits the next
eligible tasks to the first preferred partition with a free slot. Counts always come
from squeue, so they include every job of this user, not only this scheduler's.

A task is eligible when it is not on hold and every task in its `after` list has
completed. Holds are how results get checked before their dependents run: a task
stays held until someone edits the tasks file.

The scheduler exits as soon as a submitted job finishes (completed, failed,
cancelled or timed out), so the result can be checked before anything else is
submitted. Run it again to continue; the state file remembers what was submitted.

`fleche run` can time out on a slow sbatch and still submit the job, sometimes twice,
sometimes without recording it. So after every submission attempt the scheduler
reads squeue: duplicates are cancelled, a job submitted by a failed attempt is
adopted, and a partition over its limit loses the job just submitted. Jobs fleche
has no record of are tracked by Slurm ID (squeue while queued, sacct afterwards).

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
  small_gpu   true to also allow 24 GB GPUs (optional; small models only)
"""

import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

LIMITS = {"gpu": 8, "interruptible_gpu": 8, "he_gpu": 4}
# GPUs with at least 40 GB that torch 2.3.1 (CUDA 12.1) supports, per partition.
CONSTRAINTS = {
    "gpu": "a100|h200|l40s",
    "interruptible_gpu": "a100|h100|l40s|a40",
    "he_gpu": "a100",
}
# Small-model jobs (peak ~11 GB: evaluators, learning curve, BERT-base tagging) can
# also use 24 GB cards with the same batch sizes. Tasks opt in with "small_gpu": true.
CONSTRAINTS_SMALL = {
    "gpu": "a100|h200|l40s",
    "interruptible_gpu": "a100|h100|l40s|a40|a30|rtx6000",
    "he_gpu": "a100",
}
FINISHED = {"completed", "failed", "cancelled", "timeout"}

# Scratch quota guard. On 2026-11-27 14:15 our scratch hit its quota and every job of
# ours died with exit 1 and no traceback (writes, including stderr, failed). The quota
# limit is shown by CREATE's `quotas` command, but its usage is a periodic snapshot, so
# measure: a small probe write every poll, and `du` of the scratch root every DU_EVERY
# against an assumed QUOTA_GB. No submissions while either check fails.
SCRATCH = "/scratch/users/$USER"
# From CREATE's `quotas` command (/usr/local/bin/quotas): /scratch/users/<user> is 200
# GB. Its usage column is a periodic snapshot, not live, so usage is measured with du.
QUOTA_GB = 200
MARGIN_GB = 25
DU_EVERY = timedelta(minutes=30)
SACCT_STATES = {
    "COMPLETED": "completed",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
    "TIMEOUT": "timeout",
    "OUT_OF_MEMORY": "failed",
    "NODE_FAIL": "failed",
    "PREEMPTED": "cancelled",
}
POLL = 120

Job = tuple[str, str, str]  # (slurm id, job name, partition)


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def sh(cmd: list[str], timeout: int = 180) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
    return out.stdout


_last_du: dict[str, object] = {"when": None, "gb": None}


def disk_ok() -> tuple[bool, str]:
    """Probe-write to scratch; every DU_EVERY also measure total usage."""
    probe = f"{SCRATCH}/.ch3_probe"
    try:
        out = remote(
            f"dd if=/dev/zero of={probe} bs=1M count=16 status=none && rm -f {probe}"
            " && echo PROBE_OK || { rm -f " + probe + "; echo PROBE_FAIL; }"
        )
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        return False, f"probe error: {str(exc).splitlines()[-1] if str(exc) else exc}"
    if "PROBE_OK" not in out:
        return False, "probe write failed (quota full?)"
    now = datetime.now()
    if _last_du["when"] is None or now - _last_du["when"] > DU_EVERY:
        try:
            out = remote(f"du -s --block-size=1G {SCRATCH}/ | cut -f1", timeout=420)
            _last_du.update(when=now, gb=int(out.strip().splitlines()[-1]))
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            log(f"DISK du failed ({exc}); relying on the probe")
            _last_du.update(when=now)
    gb = _last_du["gb"]
    if gb is not None and gb > QUOTA_GB - MARGIN_GB:
        return False, f"scratch at {gb} GB (limit {QUOTA_GB} - margin {MARGIN_GB})"
    return True, f"scratch {gb} GB" if gb is not None else "probe ok"


def remote(command: str, timeout: int = 180) -> str:
    return sh(["fleche", "exec", "--no-sync", command], timeout=timeout)


def squeue_jobs() -> list[Job]:
    """This user's queued and running jobs."""
    jobs = []
    for line in remote("squeue -u $USER -h -o '%i|%j|%P'").splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3 and parts[0].isdigit():
            jobs.append((parts[0], parts[1], parts[2]))
    return jobs


def sacct_status(slurm_id: str) -> str | None:
    out = remote(f"sacct -j {slurm_id} -n -X -o State%30")
    for line in out.splitlines():
        state = line.strip().split(" ")[0].rstrip("+")
        if state in SACCT_STATES:
            return SACCT_STATES[state]
    return None


def pending_ids() -> set[str]:
    return set(remote("squeue -u $USER -h -t PD -o '%i'").split())


def migrate_one(tasks: list[dict], state: dict, counts: dict[str, int]) -> str | None:
    """Move one still-pending job to a more preferred partition with a free slot.

    Cancels the pending copy and drops it from the state, so the normal submission
    loop resubmits it (to the first free preferred partition) on the next poll.
    Running jobs are never touched.
    """
    pending = pending_ids()
    for task in tasks:
        info = state.get(task["name"])
        if not info or info.get("slurm_id") not in pending:
            continue
        prefs = task["partitions"]
        if info["partition"] not in prefs:
            continue
        better = prefs[: prefs.index(info["partition"])]
        if any(counts[p] < LIMITS[p] for p in better):
            scancel(info["slurm_id"])
            del state[task["name"]]
            return f"{task['name']} (was pending on {info['partition']})"
    return None


def scancel(slurm_id: str) -> None:
    remote(f"scancel {slurm_id}")


def fleche_jobs() -> dict[str, dict]:
    data = json.loads(sh(["fleche", "status", "--json", "-n", "200"]))
    return {j["id"]: j for j in data}


def refresh(state: dict, fjobs: dict[str, dict], jobs: list[Job]) -> None:
    """Update each task's status, preferring fleche's record, else Slurm's."""
    queued = {sid for sid, _, _ in jobs}
    for info in state.values():
        fjob = fjobs.get(info["job_id"])
        if fjob is not None:
            info["status"] = fjob["status"]
            info["slurm_id"] = info.get("slurm_id") or str(fjob.get("slurm_id") or "")
        elif info.get("slurm_id") and info.get("status") not in FINISHED:
            if info["slurm_id"] in queued:
                info["status"] = "queued"
            else:
                info["status"] = sacct_status(info["slurm_id"]) or info["status"]


def cancel_duplicates(state: dict, jobs: list[Job]) -> list[Job]:
    """Cancel Slurm jobs named like a tracked job but with another Slurm ID."""
    tracked = {i["job_id"]: i.get("slurm_id") for i in state.values()}
    kept = []
    for sid, name, part in jobs:
        if name in tracked and tracked[name] and sid != tracked[name]:
            scancel(sid)
            log(f"CANCELLED duplicate Slurm job {sid} of {name}")
        else:
            kept.append((sid, name, part))
    return kept


def counts_of(jobs: list[Job]) -> dict[str, int]:
    counts = dict.fromkeys(LIMITS, 0)
    for _, _, part in jobs:
        if part in counts:
            counts[part] += 1
    return counts


def fleche_id_time(job: str, name: str) -> datetime | None:
    """Creation time encoded in a fleche job ID such as rl-20261127-045518-250-ovk6."""
    m = re.fullmatch(rf"{re.escape(job)}-(\d{{8}})-(\d{{6}})-\d{{3}}-\w+", name)
    if not m:
        return None
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def adopt_orphan(task: dict, state: dict, started: datetime) -> dict | None:
    """Find a job a failed `fleche run` submitted anyway; cancel any extra copies."""
    time.sleep(30)
    known = {i["job_id"] for i in state.values()}
    fjobs = fleche_jobs()
    jobs = squeue_jobs()
    cands = []
    for sid, name, part in jobs:
        created = fleche_id_time(task["job"], name)
        if name not in known and created and created >= started - timedelta(minutes=1):
            cands.append((int(sid), sid, name, part))
    if not cands:
        return None
    cands.sort()
    _, sid, name, part = cands[0]
    for _, extra_sid, extra_name, _ in cands[1:]:
        scancel(extra_sid)
        log(f"CANCELLED extra orphan Slurm job {extra_sid} ({extra_name})")
    untracked = name not in fjobs
    return {
        "job_id": name,
        "slurm_id": sid,
        "partition": part,
        "status": "queued",
        "untracked_by_fleche": untracked,
    }


def submit(task: dict, partition: str, commit: str) -> dict:
    cmd = ["fleche", "run", task["job"], "--bg"]
    constraints = CONSTRAINTS_SMALL if task.get("small_gpu") else CONSTRAINTS
    cmd += ["--partition", partition, "--constraint", constraints[partition]]
    for key, val in task.get("env", {}).items():
        cmd += ["--env", f"{key}={val}"]
    cmd += ["--tag", f"exp={task['name']}", "--tag", f"commit={commit}"]
    cmd += ["--tag", f"partition={partition}"]
    if note := task.get("note"):
        cmd += ["--note", note]
    cmd += task.get("args", [])
    out = sh(cmd, timeout=600)
    job = re.search(r"Job ID: (\S+)", out)
    slurm = re.search(r"Slurm ID: (\d+)", out)
    if not job:
        raise RuntimeError(f"No job ID in fleche output:\n{out}")
    return {
        "job_id": job.group(1),
        "slurm_id": slurm.group(1) if slurm else "",
        "partition": partition,
        "status": "pending",
    }


def main() -> None:
    tasks_path, state_path = map(Path, sys.argv[1:3])
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    commit = sh(["jj", "log", "-r", "@-", "--no-graph", "-T", "commit_id.short(7)"])
    commit = commit.strip()

    def save() -> None:
        state_path.write_text(json.dumps(state, indent=2))

    while True:
        tasks = json.loads(tasks_path.read_text())
        jobs = squeue_jobs()
        refresh(state, fleche_jobs(), jobs)
        save()

        newly_done = [
            n for n, i in state.items() if i["status"] in FINISHED and not i.get("seen")
        ]
        if newly_done:
            for name in newly_done:
                state[name]["seen"] = True
                log(f"FINISHED {name}: {state[name]['status']} ({state[name]['job_id']})")
            save()
            return

        counts = counts_of(cancel_duplicates(state, jobs))
        done = {n for n, i in state.items() if i["status"] == "completed"}
        submitted = False
        ok, why = disk_ok()
        if not ok:
            log(f"DISK: not submitting: {why}")
        for task in tasks if ok else []:
            name = task["name"]
            if name in state or task.get("hold"):
                continue
            if not set(task.get("after", [])) <= done:
                continue
            free = [p for p in task["partitions"] if counts[p] < LIMITS[p]]
            if not free:
                continue
            part = free[0]
            started = datetime.now()
            try:
                state[name] = submit(task, part, commit)
                log(f"SUBMITTED {name} -> {part} ({state[name]['job_id']})")
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                log(f"SUBMIT ERROR {name} -> {part}: {str(exc).splitlines()[-1]}")
                orphan = adopt_orphan(task, state, started)
                if orphan is None:
                    log(f"No job found for {name}; will retry on the next poll")
                    counts = counts_of(cancel_duplicates(state, squeue_jobs()))
                    continue
                state[name] = orphan
                log(f"ADOPTED {name}: {orphan['job_id']} (Slurm {orphan['slurm_id']})")
            save()
            submitted = True
            # Recount from squeue after every submission and never stay over a limit.
            counts = counts_of(cancel_duplicates(state, squeue_jobs()))
            part = state[name]["partition"]
            if counts[part] > LIMITS[part]:
                if state[name].get("slurm_id"):
                    scancel(state[name]["slurm_id"])
                else:
                    sh(["fleche", "cancel", state[name]["job_id"], "-y"], timeout=300)
                log(f"OVER LIMIT on {part} ({counts[part]}); cancelled {name}")
                del state[name]
                save()
                time.sleep(10)
                counts = counts_of(cancel_duplicates(state, squeue_jobs()))

        # squeue can lag a fresh submission, so its count may still look free:
        # only migrate on polls that submitted nothing.
        if ok and not submitted and (moved := migrate_one(tasks, state, counts)):
            save()
            log(f"MIGRATING {moved}: cancelled, resubmitting next poll")
            time.sleep(10)
            counts = counts_of(cancel_duplicates(state, squeue_jobs()))

        remaining = [
            t["name"] for t in tasks if t["name"] not in state and not t.get("hold")
        ]
        active = [n for n, i in state.items() if i["status"] not in FINISHED]
        log(f"slots {counts} | active {len(active)} | waiting to submit {len(remaining)}")
        if not remaining and not active:
            log("Nothing left to submit or wait for.")
            return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
