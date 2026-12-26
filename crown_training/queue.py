"""python -m crown_training.queue go | stop | status

Runs the jobs in WORK/queue/*.json one at a time, in filename order. A finished job is skipped, a stopped job
continues from its last save, and a failed job stops the queue. `stop` lets the trainer save before it exits.

CROWN_GPU_RUNNER can name a script that takes a job file and holds a machine-wide GPU lock while it runs. If it
exits with code 75 the GPU is busy, and the job is tried again after five minutes.
"""

import json
import os
import signal
import subprocess
import sys
import time

from .paths import DATA, DINO, PACKAGE, WORK

QUEUE, RUNS, GO = WORK / "queue", WORK / "runs", WORK / "queue/GO"
TRAINER = "crown_training.train"
BUSY = 75
# A GPU runner may start jobs in another directory without our environment, so its job restores both.
BOOT = (
    "import json,os,runpy,sys; repo,env=sys.argv[1:3]; os.chdir(repo); sys.path.insert(0,repo); "
    "os.environ.update(json.loads(env)); del sys.argv[:3]; runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)"
)


def jobs():
    return [json.loads(p.read_text()) for p in sorted(QUEUE.glob("[0-9]*.json"))]


def output(job):
    return RUNS / job["name"] / job["output"]


def command(job):
    """Trainer module and its arguments. Sets aside a run that was stopped before its first save."""
    run = RUNS / job["name"]
    args = [TRAINER, job["name"], *(a.replace("{work}", str(WORK.resolve())) for a in job["args"])]
    if (run / "last.pth").exists():
        args.append("--resume")
    elif run.exists():
        run.rename(run.with_name(f"{job['name']}_aborted_{time.strftime('%Y%m%d_%H%M%S')}"))
    return args


def launch(job):
    args, runner = command(job), os.environ.get("CROWN_GPU_RUNNER")
    if not runner:
        return subprocess.call([sys.executable, "-m", *args])
    spec = QUEUE / "current.json"
    env = dict(CROWN_DATA=str(DATA.resolve()), CROWN_DINO=str(DINO.resolve()), CROWN_WORK=str(WORK.resolve()))
    args = ["-c", BOOT, str(PACKAGE.parent), json.dumps(env), *args]
    spec.write_text(
        json.dumps(dict(name=job["name"], min_free_mib=job["min_free_mib"], python_args=args, outputs=[str(output(job).resolve())]))
    )
    return subprocess.call([sys.executable, runner, str(spec)])


def go():
    GO.touch()
    try:
        for job in jobs():
            while not output(job).exists():
                print("starting", job["name"], flush=True)
                code = launch(job)
                if not GO.exists():
                    print("queue stopped")
                    return
                if code == BUSY:
                    print("GPU busy, waiting", flush=True)
                    time.sleep(300)
                    if not GO.exists():
                        print("queue stopped")
                        return
                elif code or not output(job).exists():
                    sys.exit(f"{job['name']} failed with exit code {code}; queue stopped")
        print("all jobs finished")
    finally:
        GO.unlink(missing_ok=True)


def stop():
    GO.unlink(missing_ok=True)
    for job in jobs():
        pid = RUNS / job["name"] / "pid"
        if not pid.exists():
            continue
        # a pid can be reused, so check that it is still this run's trainer
        args = subprocess.run(["ps", "-o", "args=", "-p", pid.read_text()], capture_output=True, text=True).stdout.split()
        if TRAINER in args and job["name"] in args:
            os.kill(int(pid.read_text()), signal.SIGTERM)
            print("asked", job["name"], "to save and exit")


def status():
    print("running" if GO.exists() else "on hold")
    for job in jobs():
        scores = sorted((RUNS / job["name"]).glob("val_*.json"))
        print(f"{job['name']}: {'finished' if output(job).exists() else scores[-1].stem if scores else 'not started'}")


if __name__ == "__main__":
    {"go": go, "stop": stop, "status": status}[sys.argv[1] if len(sys.argv) == 2 else "status"]()
