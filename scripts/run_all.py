"""Run the whole Waterbirds experiment: 4 arms x 3 lr/wd settings x seeds, one job per GPU.

Arms
  erm  : plain ERM. These runs are also JTT's identification models (paper: same hyperparameters).
  cb   : class-balanced ERM (every waterbird upsampled CB_UPWEIGHT extra times; no group labels).
  jtt  : JTT, upsampling the ERM model's training mistakes at epoch T by lambda.
  mr   : matched random. Same number of landbirds/waterbirds as JTT's error set, but random ones.
  repl : one JTT run at the paper's best setting for REPL_EPOCHS epochs (replication + cap check).
  cbsub: EXPLORATORY, added after the main results: class-balanced ERM by subsampling. Trains on all
         1113 training waterbirds plus a random 1113 training landbirds (a new draw per seed, shared
         across lr/wd settings); validation and test sets are unchanged. Not part of either hypothesis.

Usage (from /workspace/jtt, inside tmux):
  python run_all.py              start, or resume after a crash/restart (finished runs are kept)
  python run_all.py --status     progress report; safe to run any time in another terminal
  python run_all.py --dry-run    list the jobs without running anything
"""
import argparse, glob, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
EPOCHS      = 150                      # training epochs for every arm (paper: 300)
SEEDS       = [0, 1, 2]
LR_WD       = [(1e-3, 1e-4), (1e-4, 1e-1), (1e-5, 1.0)]   # paper Table 10
LAMBDAS     = [20, 50, 100]            # JTT / matched-random upweight grid (paper)
T           = 60                       # epoch whose training mistakes form the error set (paper)
CB_UPWEIGHT = 2                        # each waterbird appears 3x -> 3339 vs 3682 landbirds
N_WATERBIRD_TRAIN = 1113               # cbsub keeps all of these and the same number of landbirds
REPL        = dict(lr=1e-5, wd=1.0, lam=100, seed=0)       # paper's best JTT setting
REPL_EPOCHS = 300
AUTO_SHUTDOWN = True                   # stop the pod when everything is finished
OUT      = "results/CUB/main"
DATA_DIR = "cub/data/waterbird_complete95_forest2water2"
GROUPS   = {0: "landbird/land", 1: "landbird/water", 2: "waterbird/land", 3: "waterbird/water"}
N_TRAIN, N_EVAL = 4795, 1199 + 5794    # images trained / evaluated per epoch (before upsampling)
IMG_PER_SEC_PER_GPU = 500              # measured on an RTX 4090 with 4 jobs sharing the pod (~22 s per plain epoch)


RUNNING = []


def tag(lr, wd):
    return f"lr{lr:g}_wd{wd:g}"


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- jobs
class Job:
    def __init__(self, arm, lr, wd, seed, epochs, lam=0, needs=None):
        self.arm, self.lr, self.wd, self.seed, self.epochs, self.lam = arm, lr, wd, seed, epochs, lam
        self.needs = needs                    # key of the error set this job needs, or None
        cfg = tag(lr, wd) + (f"_lam{lam}" if arm in ("jtt", "mr", "repl") else "")
        self.name = f"{arm}/{cfg}/s{seed}"
        self.dir = os.path.join(OUT, "runs", self.name)
        self.log_dir = os.path.join(self.dir, "model_outputs")
        self.state, self.proc, self.gpu, self.n_aug = "pending", None, None, 0
        self.meta_csv, self.n_train = "metadata.csv", N_TRAIN   # cbsub: its own subsampled metadata file

    def cost(self):                           # images processed over the whole run
        return self.epochs * (self.n_train + self.lam * self.n_aug + N_EVAL)

    def command(self, meta_path=None, aug_col=None):
        c = [sys.executable, "run_expt.py", "-s", "confounder", "-d", "CUB",
             "-t", "waterbird_complete95", "-c", "forest2water2", "--root_dir", "./cub",
             "--batch_size", "64", "--model", "resnet50", "--use_bert_params", "0",
             "--loss_type", "erm", "--metadata_csv_name", self.meta_csv,
             "--n_epochs", str(self.epochs), "--lr", str(self.lr), "--weight_decay", str(self.wd),
             "--seed", str(self.seed), "--log_dir", self.log_dir,
             "--save_step", "100000000",          # no periodic model checkpoints (saves ~1.4 GB/run)
             "--up_weight", str(self.lam), "--aug_col", aug_col or "None"]
        if meta_path:
            c += ["--metadata_path", meta_path]
        return c

    def epochs_done(self):
        p = os.path.join(self.log_dir, "val.csv")
        try:
            return int(pd.read_csv(p, usecols=["epoch"])["epoch"].max()) + 1
        except Exception:
            return 0


def build_jobs():
    jobs = []
    for seed in SEEDS:
        for lr, wd in LR_WD:
            key = (lr, wd, seed)
            jobs.append(Job("erm", lr, wd, seed, EPOCHS))
            jobs.append(Job("cb", lr, wd, seed, EPOCHS, lam=CB_UPWEIGHT))
            for lam in LAMBDAS:
                jobs.append(Job("jtt", lr, wd, seed, EPOCHS, lam=lam, needs=key))
                jobs.append(Job("mr", lr, wd, seed, EPOCHS, lam=lam, needs=key))
    jobs.append(Job("repl", REPL["lr"], REPL["wd"], REPL["seed"], REPL_EPOCHS,
                    lam=REPL["lam"], needs=(REPL["lr"], REPL["wd"], REPL["seed"])))
    for j in jobs:
        if j.arm == "cb":
            j.n_aug = 1113
    for seed in SEEDS:                     # exploratory arm, added after the main results
        for lr, wd in LR_WD:
            j = Job("cbsub", lr, wd, seed, EPOCHS)
            j.meta_csv, j.n_train = cbsub_csv_name(seed), 2 * N_WATERBIRD_TRAIN
            jobs.append(j)
    return jobs


def cbsub_csv_name(seed):
    return f"metadata_cbsub_s{seed}.csv"   # lives in DATA_DIR: the repo reads --metadata_csv_name from there


def write_cbsub_metadata(meta):
    """All val/test rows, all training waterbirds, and a random equal number of training landbirds.
    Written once per seed and never overwritten, so a resumed run trains on the same subset."""
    train = meta[meta["split"] == 0]
    wb, lb = train.index[train["y"] == 1], train.index[train["y"] == 0]
    assert len(wb) == N_WATERBIRD_TRAIN, f"expected {N_WATERBIRD_TRAIN} training waterbirds, got {len(wb)}"
    for seed in SEEDS:
        path = os.path.join(DATA_DIR, cbsub_csv_name(seed))
        if os.path.exists(path):
            continue
        rng = np.random.default_rng([seed, 1000])
        keep = rng.choice(lb, len(wb), replace=False)
        meta.drop(index=lb.difference(keep)).to_csv(path, index=False)


# ---------------------------------------------------------------- error sets
def errset_path(key):
    lr, wd, seed = key
    return os.path.join(OUT, "errorsets", f"{tag(lr, wd)}_s{seed}.csv")


def build_error_set(key, erm_job):
    """Same logic as the repo's process_training.py, plus the matched-random column."""
    lr, wd, seed = key
    out = pd.read_csv(os.path.join(erm_job.log_dir, f"output_train_epoch_{T}.csv"))
    r = f"None_epoch_{T}_val"
    meta = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"))
    train = meta[meta["split"] == 0].copy()
    assert len(out) == len(train) and out[f"indices_{r}"].is_unique, "train predictions incomplete"
    wrong = pd.Series((out[f"y_pred_{r}"] != out[f"y_true_{r}"]).astype(int).values,
                      index=out[f"indices_{r}"].values)
    ytrue = pd.Series(out[f"y_true_{r}"].values, index=out[f"indices_{r}"].values)
    assert (ytrue.reindex(train.index).values == train["y"].values).all(), "index mismatch"
    train["wrong_1_times"] = wrong.reindex(train.index).values

    # matched random: same landbird/waterbird counts as the error set, different draw per seed
    cfg_i = [tag(a, b) for a, b in LR_WD].index(tag(lr, wd))
    rng = np.random.default_rng([seed, cfg_i])
    train["matched_random"] = 0
    pos = train.columns.get_loc("matched_random")
    for y in (0, 1):
        n = int(((train["wrong_1_times"] == 1) & (train["y"] == y)).sum())
        pick = rng.choice(np.where(train["y"].values == y)[0], n, replace=False)
        train.iloc[pick, pos] = 1
    os.makedirs(os.path.dirname(errset_path(key)), exist_ok=True)
    train.to_csv(errset_path(key), index=False)
    return report_error_set(key, train)


def report_error_set(key, train):
    lr, wd, seed = key
    g = (2 * train["y"] + train["place"]).values
    err = train["wrong_1_times"].values == 1
    n_err = int(err.sum())
    row = dict(lr=lr, wd=wd, seed=seed, error_set_size=n_err)
    parts = []
    for gi, gname in GROUPS.items():
        n_g, e_g = int((g == gi).sum()), int((err & (g == gi)).sum())
        enrich = (e_g / n_err) / (n_g / len(g)) if n_err else float("nan")
        row[f"n_{gname}"], row[f"enrich_{gname}"], row[f"recall_{gname}"] = e_g, enrich, e_g / n_g
        parts.append(f"{gname} {e_g} ({enrich:.1f}x)")
    p = os.path.join(OUT, "errorset_report.csv")
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    if len(old):
        old = old[~((old.lr == lr) & (old.wd == wd) & (old.seed == seed))]
    pd.concat([old, pd.DataFrame([row])]).to_csv(p, index=False)
    log(f"error set {tag(lr, wd)} s{seed}: {n_err} examples | " + " | ".join(parts))
    land_err = int((err & (train["y"].values == 0)).sum())
    if n_err and land_err == 0:
        log("  WARNING: error set has no landbirds -> it is just 'the waterbirds'.")
    if 0 < n_err < 20:
        log(f"  WARNING: only {n_err} training errors at epoch {T}: the model has nearly memorized the "
            "training set at this lr/wd, so JTT and matched random will behave almost like ERM.")
    return n_err


# ---------------------------------------------------------------- scheduler
def mark(job, state, note=""):
    job.state = state
    with open(os.path.join(job.dir, state.upper()), "w") as f:
        f.write(note)


def finished_ok(job):
    return job.epochs_done() >= job.epochs


def launch(job, gpu, errsets):
    if os.path.exists(job.dir):
        shutil.rmtree(job.dir)               # unfinished leftovers from an earlier attempt
    os.makedirs(job.log_dir)
    if job.arm in ("jtt", "repl"):
        cmd = job.command(errset_path(job.needs), "wrong_1_times")
    elif job.arm == "mr":
        cmd = job.command(errset_path(job.needs), "matched_random")
    elif job.arm == "cb":
        cmd = job.command(os.path.join(OUT, "cb_metadata.csv"), "is_waterbird")
    else:
        cmd = job.command()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE="disabled")
    with open(os.path.join(job.dir, "command.txt"), "w") as f:
        f.write(" ".join(cmd) + "\n")
    job.stdout = open(os.path.join(job.dir, "stdout.log"), "w")
    job.proc = subprocess.Popen(cmd, stdout=job.stdout, stderr=subprocess.STDOUT, env=env)
    RUNNING.append(job.proc)
    job.gpu, job.state, job.started = gpu, "running", time.time()
    log(f"start  {job.name}  on GPU {gpu}  ({job.epochs} epochs)")


def eta(jobs, n_gpus):
    left = 0
    for j in jobs:
        if j.state in ("pending", "ready"):
            left += j.cost() if (j.needs is None or j.n_aug) else j.epochs * (N_TRAIN + 300 * j.lam + N_EVAL)
        elif j.state == "running":
            left += j.cost() * max(0, 1 - j.epochs_done() / j.epochs)
    return left / (IMG_PER_SEC_PER_GPU * n_gpus)


def write_status(jobs, n_gpus):
    counts = pd.Series([j.state for j in jobs]).value_counts().to_dict()
    lines = [f"updated {datetime.now():%Y-%m-%d %H:%M}",
             "jobs: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"  (total {len(jobs)})"]
    for j in sorted([j for j in jobs if j.state == "running"], key=lambda j: j.gpu):
        lines.append(f"  GPU {j.gpu}: {j.name}  epoch {j.epochs_done()}/{j.epochs}")
    left = eta(jobs, n_gpus)
    lines.append(f"rough time left: {left / 3600:.1f} h  (finish ~{datetime.now() + timedelta(seconds=left):%a %H:%M})")
    for j in jobs:
        if j.state in ("failed", "skipped"):
            lines.append(f"  {j.state.upper()}: {j.name}")
    with open(os.path.join(OUT, "status.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def recover(jobs):
    """On (re)start: keep finished runs and error sets, redo everything else."""
    for j in jobs:
        if os.path.exists(os.path.join(j.dir, "DONE")):
            j.state = "done"
    erm = {(j.lr, j.wd, j.seed): j for j in jobs if j.arm == "erm"}
    errsets = {}
    for key, ej in erm.items():
        if ej.state == "done" and os.path.exists(errset_path(key)):
            errsets[key] = int(pd.read_csv(errset_path(key))["wrong_1_times"].sum())
    for j in jobs:
        if j.state == "pending" and j.needs in errsets and errsets[j.needs] <= 0:
            os.makedirs(j.dir, exist_ok=True)
            mark(j, "skipped", "empty error set")
    return erm, errsets


def run(n_gpus):
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"))
    cb = meta[meta["split"] == 0].copy()
    cb["is_waterbird"] = (cb["y"] == 1).astype(int)
    cb.to_csv(os.path.join(OUT, "cb_metadata.csv"), index=False)
    write_cbsub_metadata(meta)

    jobs = build_jobs()
    erm, errsets = recover(jobs)
    for j in jobs:
        if j.needs in errsets:
            j.n_aug = errsets[j.needs]
    done0 = sum(j.state == "done" for j in jobs)
    log(f"=== starting: {len(jobs)} jobs, {done0} already finished, {n_gpus} GPUs, {EPOCHS} epochs ===")
    free = list(range(n_gpus))
    last_status = 0

    while True:
        # 1. collect finished processes
        for j in [j for j in jobs if j.state == "running"]:
            rc = j.proc.poll()
            if rc is None:
                continue
            j.stdout.close()
            free.append(j.gpu)
            if rc == 0 and finished_ok(j):
                for f in glob.glob(os.path.join(j.log_dir, "*_model.pth")):
                    os.remove(f)
                mark(j, "done")
                log(f"done   {j.name}  ({(time.time() - j.started) / 60:.0f} min)")
            else:
                mark(j, "failed", f"exit code {rc}")
                log(f"FAILED {j.name} (exit code {rc}); see {j.dir}/stdout.log")

        # 2. build error sets once the ERM model has passed epoch T
        for key, ej in erm.items():
            if key in errsets:
                continue
            ready_file = os.path.join(ej.log_dir, f"output_train_epoch_{T + 1}.csv")
            if ej.state == "done" or (ej.state == "running" and os.path.exists(ready_file)):
                try:
                    errsets[key] = build_error_set(key, ej)
                except Exception as e:
                    log(f"FAILED to build error set {key}: {e}")
                    errsets[key] = -1
                for j in jobs:
                    if j.needs == key and j.state == "pending":
                        j.n_aug = max(errsets[key], 0)
                        if errsets[key] <= 0:
                            os.makedirs(j.dir, exist_ok=True)
                            mark(j, "skipped", "empty or missing error set")
                            log(f"skip   {j.name} (empty or missing error set)")
            elif ej.state == "failed":
                errsets[key] = -1
                for j in jobs:
                    if j.needs == key and j.state == "pending":
                        os.makedirs(j.dir, exist_ok=True)
                        mark(j, "skipped", "its ERM run failed")

        # 3. start ready jobs: ERM first (they unblock others), then longest first
        ready = [j for j in jobs if j.state == "pending" and (j.needs is None or errsets.get(j.needs, 0) > 0)]
        ready.sort(key=lambda j: (j.arm != "erm", -j.cost()))
        while free and ready:
            launch(ready.pop(0), free.pop(0), errsets)

        # 4. status
        if time.time() - last_status > 300:
            write_status(jobs, n_gpus)
            last_status = time.time()
        if all(j.state in ("done", "failed", "skipped") for j in jobs):
            break
        time.sleep(15)

    write_status(jobs, n_gpus)
    n_fail = sum(j.state == "failed" for j in jobs)
    log(f"=== all jobs finished ({n_fail} failed) ===")
    subprocess.run([sys.executable, "summarize.py"])
    if n_fail:
        log("Some runs failed, so the pod is left running for you to look. Rerun: python run_all.py")
    elif AUTO_SHUTDOWN:
        shutdown()


def shutdown():
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        log("auto-shutdown: RUNPOD_POD_ID not set, leaving the pod running. Stop it yourself!")
        return
    log("auto-shutdown: stopping the pod in 60 s (results are on the network volume)")
    time.sleep(60)
    for cmd in (["runpodctl", "pod", "stop", pod], ["runpodctl", "stop", "pod", pod]):
        try:
            if subprocess.run(cmd).returncode == 0:
                return
        except FileNotFoundError:
            break
    log("auto-shutdown FAILED. Stop or terminate the pod yourself from the RunPod page.")


def count_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except FileNotFoundError:
        return 1


def preflight():
    ok = True
    if not os.path.exists("run_expt.py"):
        print("ERROR: run this from /workspace/jtt"); return False
    m = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"))
    counts = m[m.split == 0].groupby(["y", "place"]).size().tolist()
    if counts != [3498, 184, 56, 1057]:
        print("ERROR: unexpected Waterbirds train groups:", counts); ok = False
    if "pass  # removed" not in open("data/folds.py").read():
        print("ERROR: data/folds.py not patched (run setup_pod.sh)"); ok = False
    if EPOCHS < T + 2:
        print("ERROR: EPOCHS must be at least T + 2"); ok = False
    if not os.path.ismount("/workspace"):
        print("WARNING: /workspace is not a separate volume; results are lost if the pod stops.")
    free_gb = shutil.disk_usage(".").free / 1e9
    if free_gb < 40:
        print(f"WARNING: only {free_gb:.0f} GB free; the experiment needs ~15-30 GB.")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--no-shutdown", action="store_true")
    a = ap.parse_args()
    n = a.gpus or count_gpus()
    if a.no_shutdown:
        AUTO_SHUTDOWN = False
    if a.status:
        p = os.path.join(OUT, "status.txt")
        print(open(p).read() if os.path.exists(p) else "no status yet")
        p = os.path.join(OUT, "progress.log")
        if os.path.exists(p):
            print("last events:"); print("".join(open(p).readlines()[-8:]))
        sys.exit()
    if a.dry_run:
        js = build_jobs()
        for j in js:
            print(j.name, f"{j.epochs} epochs", f"(after error set {j.needs})" if j.needs else "")
        print(f"{len(js)} jobs on {n} GPUs")
        sys.exit()
    if not preflight():
        sys.exit(1)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    try:
        run(n)
    finally:  # never leave orphan training jobs behind if this script dies
        for p in RUNNING:
            if p.poll() is None:
                p.terminate()