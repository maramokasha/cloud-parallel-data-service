
"""
Calculate mean runtime, speedup, and efficiency
from measured Spark runs.

Baseline: 2 workers.

Input CSV columns:
task,workers,run,runtime_seconds,dataset,parameters,notes
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BASELINE_WORKERS = 2

if len(sys.argv) < 2:
    raise SystemExit(
        "Usage: python tools/calculate_performance.py "
        "experiments/performance_runs.csv"
    )

source = Path(sys.argv[1])
groups = defaultdict(list)

with source.open(newline="", encoding="utf-8-sig") as handle:
    for row in csv.DictReader(handle):
        task = row["task"].strip()
        workers = int(row["workers"])
        runtime = float(row["runtime_seconds"])

        if workers < 1 or runtime <= 0:
            raise ValueError(f"Invalid workers/runtime: {row}")

        groups[(task, workers)].append(runtime)

if not groups:
    raise SystemExit("No measurement rows found.")

means = {
    key: statistics.mean(values)
    for key, values in groups.items()
}

results = []
tasks = sorted({task for task, _ in means})

for task in tasks:
    baseline = means.get((task, BASELINE_WORKERS))

    if baseline is None:
        print(
            f"WARNING: task '{task}' has no "
            f"{BASELINE_WORKERS}-worker baseline."
        )

    for (current_task, workers), average in sorted(means.items()):
        if current_task != task:
            continue

        speedup = baseline / average if baseline else None

        efficiency = (
            speedup / (workers / BASELINE_WORKERS) * 100
            if speedup is not None else None
        )

        results.append({
            "task": task,
            "workers": workers,
            "runs": len(groups[(task, workers)]),
            "average_runtime_seconds": round(average, 4),
            "speedup": round(speedup, 4) if speedup is not None else "",
            "efficiency_percent": (
                round(efficiency, 2) if efficiency is not None else ""
            ),
        })

output = source.with_name("performance_results.csv")

with output.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print(f"Saved results: {output}")

for row in results:
    print(row)

try:
    import matplotlib.pyplot as plt

    for task in tasks:
        task_rows = [
            row for row in results if row["task"] == task
        ]

        workers = [row["workers"] for row in task_rows]
        runtimes = [
            row["average_runtime_seconds"] for row in task_rows
        ]

        plt.figure()
        plt.plot(workers, runtimes, marker="o")
        plt.xlabel("Workers")
        plt.ylabel("Average runtime (seconds)")
        plt.title(f"{task}: execution time vs workers")
        plt.xticks(workers)
        plt.grid(True)
        plt.savefig(
            source.with_name(f"{task}_execution_time.png"),
            dpi=160,
            bbox_inches="tight"
        )
        plt.close()

        speed_rows = [
            row for row in task_rows if row["speedup"] != ""
        ]

        if speed_rows:
            plt.figure()
            plt.plot(
                [row["workers"] for row in speed_rows],
                [row["speedup"] for row in speed_rows],
                marker="o"
            )
            plt.xlabel("Workers")
            plt.ylabel("Speedup")
            plt.title(f"{task}: speedup vs workers")
            plt.xticks([row["workers"] for row in speed_rows])
            plt.grid(True)
            plt.savefig(
                source.with_name(f"{task}_speedup.png"),
                dpi=160,
                bbox_inches="tight"
            )
            plt.close()

    print("Charts saved beside the input CSV.")

except ImportError:
    print(
        "matplotlib is not installed; CSV calculations completed, "
        "but charts were not generated."
    )

