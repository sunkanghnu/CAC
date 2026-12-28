"""Queue driver for the 16-replicate resampling campaign.

All resampling cells are recomputed under one code version (ERFS intercept=True,
the production default), so the split axis, the pool axis and the crossed cells
share a single implementation.  The criterion phase of a single run is
effectively serial, so throughput comes from running many runs at once with
--jobs 1 rather than from wide single runs.

Layout (under --root):
  data/{sonar,spambase}_split/s<seed>/      -> cac_replicate_<ds>.csv
  data/{sonar,spambase}_pool/p<pool>/       -> cac_pool_axis_<ds>.csv + poolcell npz
  data/cross/<ds>/s<seed>/                  -> cross_<ds>_s<seed>_p<pool>_k<k>.npz
  logs/<kind>_<ds>_<tag>.log
  queue_status.json, manifest.json
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

def _find_experiment_root(start):
    """Locate the directory containing the fseval package."""
    starts = [os.path.abspath(start)]
    env = os.environ.get("CAC_PROJECT_ROOT")
    if env:
        starts.insert(0, os.path.abspath(env))
    for base in starts:
        cur = base
        while True:
            if os.path.isdir(os.path.join(cur, "fseval")):
                return cur
            nested = os.path.join(cur, "experiment")
            if os.path.isdir(os.path.join(nested, "fseval")):
                return nested
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("fseval package not found from %s" % start)


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _find_experiment_root(HERE)
EXP_ROOT = PROJECT_ROOT
PACKAGE_ROOT = os.path.dirname(os.path.dirname(HERE))
CODE = os.path.join(HERE, "engine")
PY = os.path.join(EXP_ROOT, ".venv", "Scripts", "python.exe")

KS = "6,12,18"
NEW_POOLS = [1100, 1119, 1138, 1157, 1176, 1195, 1214, 1233, 1252, 1271]
OLD_POOLS = [1001, 1002, 1003, 1004, 1005, 1006]
SPLITS = [42] + list(range(101, 116))
SPLIT_BASE_S = {"sonar": 300, "spambase": 1050}        # per split, 3 k, jobs=1
POOL_BASE_S = {"sonar": 300, "spambase": 1050}
CROSS_BASE_S = {"sonar": 900, "spambase": 3150}        # 3 pools x 3 k per split
CROSS_SPLITS = {"sonar": [104, 113, 115], "spambase": [106, 110, 114]}
CROSS_POOLS = [1100, 1119, 1138]


def build_items(root):
    items = []
    for ds in ("sonar", "spambase"):
        for sd in CROSS_SPLITS[ds]:
            items.append({"kind": "cross", "ds": ds, "tag": "s%d" % sd,
                          "out": os.path.join(root, "data", "cross", ds, "s%d" % sd),
                          "pools": CROSS_POOLS, "splits": [sd],
                          "est": CROSS_BASE_S[ds]})
        for sd in SPLITS:
            items.append({"kind": "split", "ds": ds, "tag": "s%d" % sd,
                          "out": os.path.join(root, "data", "%s_split" % ds, "s%d" % sd),
                          "seeds": [sd], "est": SPLIT_BASE_S[ds]})
        for ps in OLD_POOLS + NEW_POOLS:
            items.append({"kind": "pool", "ds": ds, "tag": "p%d" % ps,
                          "out": os.path.join(root, "data", "%s_pool" % ds, "p%d" % ps),
                          "pools": [ps], "est": POOL_BASE_S[ds]})
    items.sort(key=lambda it: -it["est"])
    return items


def done(it):
    ks = [6, 12, 18]
    out = it["out"]
    if it["kind"] == "split":
        for f in (os.path.join(out, "cac_replicate_%s_%s.csv" % (it["ds"], it["tag"]), ),
                  os.path.join(out, "cac_replicate_%s.csv" % it["ds"])):
            if os.path.exists(f):
                with open(f, "r", encoding="utf-8") as fh:
                    if sum(1 for _ in fh) - 1 == 30 * len(ks):
                        return True
        return False
    if it["kind"] == "pool":
        return all(os.path.exists(os.path.join(out, "poolcell_%s_p%d_k%d.npz"
                                              % (it["ds"], it["pools"][0], k))) for k in ks)
    return all(os.path.exists(os.path.join(out, "cross_%s_s%d_p%d_k%d.npz"
                                          % (it["ds"], it["splits"][0], p, k)))
               for p in it["pools"] for k in ks)


def cmd_for(it):
    if it["kind"] == "split":
        return [PY, "-X", "utf8", os.path.join(CODE, "cac_replicate.py"),
                "--dataset", it["ds"], "--seeds", ",".join(str(s) for s in it["seeds"]),
                "--ks", KS, "--jobs", "1", "--out", it["out"], "--tag", it["tag"]]
    if it["kind"] == "pool":
        return [PY, "-X", "utf8", os.path.join(CODE, "cac_pool_axis.py"),
                "--dataset", it["ds"], "--pools", ",".join(str(p) for p in it["pools"]),
                "--ks", KS, "--jobs", "1", "--out", it["out"]]
    return [PY, "-X", "utf8", os.path.join(CODE, "cac_cross.py"),
            "--dataset", it["ds"], "--splits", ",".join(str(s) for s in it["splits"]),
            "--pools", ",".join(str(p) for p in it["pools"]), "--ks", KS,
            "--jobs", "1", "--out", it["out"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--slots", type=int, default=18)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    for sub in ("data", "logs"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    items = build_items(root)
    todo = [it for it in items if not done(it)]
    print("[queue] %d items, %d already complete, %d to run, %d slots"
          % (len(items), len(items) - len(todo), len(todo), args.slots), flush=True)
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False, indent=2)

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    lock = threading.Lock()
    state = {"running": {}, "completed": [], "failed": [], "t0": time.time()}
    status_path = os.path.join(root, "queue_status.json")

    def dump():
        with lock:
            s = {"elapsed_s": round(time.time() - state["t0"], 1),
                 "n_items": len(items), "n_done": len(state["completed"]),
                 "n_failed": len(state["failed"]), "running": state["running"],
                 "completed": state["completed"], "failed": state["failed"]}
        tmp = status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, status_path)

    def heartbeat():
        while True:
            time.sleep(30)
            dump()

    threading.Thread(target=heartbeat, daemon=True).start()

    def run(it):
        name = "%s_%s_%s" % (it["kind"], it["ds"], it["tag"])
        log = os.path.join(root, "logs", name + ".log")
        t0 = time.time()
        with lock:
            state["running"][name] = {"elapsed_s": 0}
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd_for(it), cwd=EXP_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        dt = round(time.time() - t0, 1)
        with lock:
            state["running"].pop(name, None)
            rec = {"name": name, "rc": rc, "wall_s": dt, "log": log}
            (state["completed"] if rc == 0 else state["failed"]).append(rec)
        print("[queue] %-26s rc=%d wall=%.0fs  done=%d/%d failed=%d"
              % (name, rc, dt, len(state["completed"]), len(items), len(state["failed"]), ), flush=True)
        dump()

    sem = threading.BoundedSemaphore(args.slots)
    threads = []
    for it in todo:
        sem.acquire()
        t = threading.Thread(target=lambda it=it: (run(it), sem.release()))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    dump()
    print("[queue] finished in %.1f min: %d ok, %d failed"
          % ((time.time() - state["t0"]) / 60.0, len(state["completed"]), len(state["failed"]), ), flush=True)
    for f in state["failed"]:
        print("[queue] FAILED %s rc=%d log=%s" % (f["name"], f["rc"], f["log"]), flush=True)


if __name__ == "__main__":
    main()
