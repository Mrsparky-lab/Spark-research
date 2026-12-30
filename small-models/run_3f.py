"""Part 3f: quality vs true bits per weight. Runs a queue of train.py jobs one at a time.

Queue file: one run per line, "<name> <train.py args...>"; lines starting with # are skipped.
Runs that already have a summary.json are skipped, so the chain can be restarted. Before each run
the chain waits while another heavy GPU job is active on the machine (--busy_cmd prints "busy").
Usage: python -I run_3f.py --code <dir with train.py> --out <runs dir> --data <tok dir> --queue <file>
"""
import argparse, json, os, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
p.add_argument("--data", required=True)
p.add_argument("--queue", required=True)
p.add_argument("--py", default=sys.executable)
p.add_argument("--busy_cmd", default="", help="shell command; if it prints 'busy', wait before the next run")
p.add_argument("--tokens", default="130e6")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
STATUS = os.path.join(args.out, "status.txt")


def status(s):
    with open(STATUS, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + s + "\n")


def queue():
    out = []
    for ln in open(args.queue):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            name, *rest = ln.split()
            out.append((name, rest))
    return out


done = set()
while True:
    todo = [(n, a) for n, a in queue() if n not in done and not os.path.exists(os.path.join(args.out, n, "summary.json"))]
    if not todo:
        break
    name, extra = todo[0]
    waited = False
    while args.busy_cmd:
        r = subprocess.run(args.busy_cmd, shell=True, capture_output=True, text=True)
        if "busy" not in r.stdout:
            break
        if not waited:
            status(f"paused before {name}: {r.stdout.strip()}")
            waited = True
        time.sleep(60)
    if waited:
        status("resumed")
        continue  # re-read the queue: it may have been edited while waiting
    status(f"start {name}")
    cmd = [args.py, "-I", os.path.join(args.code, "train.py"), "--name", name, "--layers", "8", "--dim", "448",
           "--lr", "2e-3", "--tokens", args.tokens, "--data", args.data, "--out", args.out, "--max_minutes", "75"] + extra
    with open(os.path.join(args.out, name + ".out"), "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    summ = os.path.join(args.out, name, "summary.json")
    if r.returncode != 0 or not os.path.exists(summ):
        status(f"FAILED {name} rc={r.returncode}")
        done.add(name)
        continue
    s = json.load(open(summ))
    ck = os.path.join(args.out, name, "ckpt.pt")
    if os.path.exists(ck):
        os.remove(ck)  # checkpoints are not needed for this sweep
    status(f"done {name} val {s['final_val_loss']:.4f} bpw {s['linear_bits_per_weight']:.3f} tok/s {s['tok_s']:.0f}")
    done.add(name)
status("CHAIN DONE")
