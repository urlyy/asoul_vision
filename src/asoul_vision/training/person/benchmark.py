"""Benchmark batch-one desktop person detection on fixed real frames in a fresh process."""

import argparse
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from asoul_vision.assets import digest, write_json
from asoul_vision.data import rgb
from asoul_vision.detector import PersonDetector

from ..paths import parse_selection
from .samples import Examples


def process_gpu_memory_mib():
    """Dedicated GPU memory of this PID, including the execution provider and driver context."""
    pid = os.getpid()
    if os.name == "nt":
        query = (
            "$result=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | "
            f"Where-Object {{$_.Name -like 'pid_{pid}_*'}} | Measure-Object -Property DedicatedUsage -Sum; "
            "[Console]::Write([long]$result.Sum)"
        )
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query]
    else:
        command = ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip()
        if os.name == "nt":
            return int(out) / 2**20
        return sum(
            float(row.split(",")[1].strip())
            for row in out.splitlines()
            if row.split(",")[0].strip() == str(pid)
        )
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parse_selection(parser)
    if min(args.frames, args.repeats, args.warmup) < 1:
        raise ValueError("Use positive measurement counts")
    data = Examples(args.dataset, args.selection)
    rows = data.full_frames("val")
    indices = np.random.default_rng(80017).permutation(len(rows))[: args.frames]
    frames = [rgb(data.root / rows[i]["image"]) for i in indices]
    os.environ["ZV_CPU"] = "1" if args.provider == "cpu" else "0"
    os.environ["ZV_REQUIRE_CUDA"] = "1" if args.provider == "cuda" else "0"
    baseline_memory = process_gpu_memory_mib() if args.provider == "cuda" else None
    detector = PersonDetector(str(args.model.resolve()), size=640)
    detector.threshold = 0.5
    for i in range(args.warmup):
        detector._last_detection = None
        detector.boxes(frames[i % len(frames)])
    timings, memory = [], []
    for _ in range(args.repeats):
        for pixels in frames:
            detector._last_detection = None
            start = perf_counter()
            detector.boxes(pixels)
            timings.append(1000 * (perf_counter() - start))
        if args.provider == "cuda":
            allocation = process_gpu_memory_mib()
            if allocation is not None:
                memory.append(allocation)
    report = dict(
        model_sha256=digest(args.model),
        model_bytes=args.model.stat().st_size,
        provider=detector.model.get_providers()[0],
        onnxruntime=ort.__version__,
        os=platform.platform(),
        dataset=data.plan["annotations_sha256"],
        frame_ids=[rows[i]["id"] for i in indices],
        warmup=args.warmup,
        repeats=args.repeats,
        samples=len(timings),
        batch=1,
        long_side=640,
        median_ms=float(np.median(timings)),
        p95_ms=float(np.percentile(timings, 95)),
        mean_ms=float(np.mean(timings)),
        baseline_process_gpu_mib=baseline_memory,
        resident_process_gpu_mib=max(memory) if memory else None,
    )
    if args.provider == "cuda":
        try:
            inventory = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            report["gpu_and_driver"] = inventory.stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    write_json(args.output, report)
    print({k: v for k, v in report.items() if k != "frame_ids"})


if __name__ == "__main__":
    main()
