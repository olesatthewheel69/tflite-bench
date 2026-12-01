import csv
import glob
import os
import platform
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
    runtime = "ai-edge-litert " + version("ai-edge-litert")
except ImportError:
    import tensorflow
    from tensorflow.lite import Interpreter
    runtime = "tensorflow " + tensorflow.__version__

FLAGS = ["avx2", "avx512f", "avx512_vnni", "amx_int8",
         "asimddp", "i8mm", "sve", "sve2", "bf16"]
WARMUP = 30
REPEATS = 400
# кілька окремих серій: між серіями порядок моделей змінюється,
# тож розкид між серіями показує й мінливість середовища
SERIES = int(os.environ.get("BENCH_SERIES", "3"))
THREADS = [int(t) for t in os.environ.get("BENCH_THREADS", "1").split(",")]

cpu = platform.processor() or "unknown"
flags = []
family = model_id = stepping = ""
try:
    import cpuinfo
    info = cpuinfo.get_cpu_info()
    cpu = info.get("brand_raw") or cpu
    have = {flag.replace("_", "").lower() for flag in info.get("flags", [])}
    flags = [flag for flag in FLAGS if flag.replace("_", "").lower() in have]
    family = info.get("family", "")
    model_id = info.get("model", "")
    stepping = info.get("stepping", "")
except Exception:
    pass

samples = np.load("bench/samples.npy").astype("float32")
labels = np.load("bench/labels.npy")
run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
name = re.sub(r"[^A-Za-z0-9]+", "-", cpu).strip("-")[:40]
paths = sorted(glob.glob("bench/*.tflite"))
print(cpu, platform.machine(), flags, f"family {family} model {model_id}",
      runtime, len(paths), "files")


def prepare(path, threads):
    interpreter = Interpreter(model_path=path, num_threads=threads)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()[0]
    output = interpreter.get_output_details()[0]
    scale, zero = details["quantization"]
    data = samples
    if details["dtype"] == np.int8:
        data = np.round(samples / scale + zero)
        data = np.clip(data, -128, 127).astype(np.int8)
    return interpreter, details, output, data


accuracy = {}
for path in paths:
    interpreter, details, output, data = prepare(path, 1)
    correct = 0
    for k in range(len(data)):
        interpreter.set_tensor(details["index"], data[k][None])
        interpreter.invoke()
        predicted = interpreter.get_tensor(output["index"]).argmax()
        correct += int(predicted == labels[k])
    accuracy[path] = correct / len(data)

rows = []
for threads in THREADS:
    for series in range(SERIES):
        order = paths if series % 2 == 0 else paths[::-1]
        for path in order:
            model, mode = os.path.basename(path)[:-len(".tflite")].rsplit(
                "_", 1)
            interpreter, details, output, data = prepare(path, threads)
            times = []
            for k in range(WARMUP + REPEATS):
                interpreter.set_tensor(details["index"],
                                       data[k % len(data)][None])
                begin = time.perf_counter()
                interpreter.invoke()
                if k >= WARMUP:
                    times.append(time.perf_counter() - begin)
            ms = 1000 * np.array(times)
            q05, q25, q50, q75, q95 = np.percentile(ms, [5, 25, 50, 75, 95])
            rows.append({"run": run, "platform": name, "cpu": cpu,
                         "cpu_family": family, "cpu_model": model_id,
                         "cpu_stepping": stepping,
                         "arch": platform.machine(), "flags": ";".join(flags),
                         "runtime": runtime, "threads": threads,
                         "series": series, "model": model, "mode": mode,
                         "ms": round(q50, 4), "q25": round(q25, 4),
                         "q75": round(q75, 4), "q05": round(q05, 4),
                         "q95": round(q95, 4),
                         "accuracy": round(accuracy[path], 4)})
            print(threads, series, model, mode, rows[-1]["ms"],
                  rows[-1]["q25"], rows[-1]["q75"])

filename = f"result-{name}-{run}.csv"
with open(filename, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("saved", filename)
