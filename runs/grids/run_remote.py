"""Run grid rows on a shared server: at most 2 of these runs at once, a new run starts only when
the 1-minute load minus our own running runs is under 3. Nothing is ever killed."""
import json, os, subprocess, sys, time
grid, out = sys.argv[1], sys.argv[2]
jobs = [json.loads(l) for l in open(grid) if l.strip()]
done = set()
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["tag"])
        except Exception: pass
todo = [j for j in jobs if j["tag"] not in done]
print(len(todo), "to run", flush=True)
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
running = []
while todo or running:
    running = [p for p in running if p.poll() is None]
    load = float(open("/proc/loadavg").read().split()[0])
    if todo and len(running) < 2 and load - len(running) < 3:
        j = todo.pop(0)
        cmd = ["nice", "-n", "10", "/opt/venv/bin/python", "testbed/train.py"] + j["args"].split() + ["--tag", j["tag"], "--out", out]
        running.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
        time.sleep(3)
    time.sleep(1)
print("done", flush=True)
