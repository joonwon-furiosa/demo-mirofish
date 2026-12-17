"""Board-power sampler shared by every demo app.

Prints one line per period: "<unix_ts> <watts_dev0> <watts_dev1> ...".
Runs in its own interpreter so it needs no device runtime, and can be piped
over ssh without copying anything to the host:

    ssh rngd-host python3 -u - rngd 0,1 0.5 < sampler.py
    python3 -u sampler.py nvidia 0 0.5

RNGD reads furiosa_smi_py power_consumption, NVIDIA reads NVML power usage
(both are board power, so the numbers are comparable).
"""
import sys
import time

backend = sys.argv[1] if len(sys.argv) > 1 else "rngd"
ids_arg = sys.argv[2] if len(sys.argv) > 2 else "all"
period = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

if backend == "rngd":
    import furiosa_smi_py as s

    s.init()
    devs = s.list_devices()
    if ids_arg != "all":
        devs = [devs[int(i)] for i in ids_arg.split(",")]
    read = lambda: [d.power_consumption() for d in devs]
elif backend == "nvidia":
    import pynvml as n

    n.nvmlInit()
    count = n.nvmlDeviceGetCount()
    ids = range(count) if ids_arg == "all" else [int(i) for i in ids_arg.split(",")]
    hs = [n.nvmlDeviceGetHandleByIndex(i) for i in ids]
    read = lambda: [n.nvmlDeviceGetPowerUsage(h) / 1000.0 for h in hs]
else:
    sys.exit(f"unknown backend {backend!r} (rngd | nvidia)")

nxt = time.time()
while True:
    print(f"{time.time():.3f} " + " ".join(f"{w:.2f}" for w in read()), flush=True)
    nxt += period
    time.sleep(max(0.0, nxt - time.time()))
