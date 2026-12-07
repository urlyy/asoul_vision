"""First-run setup for the Windows desktop recognition worker."""
import ctypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MIRRORS = ("https://pypi.tuna.tsinghua.edu.cn/simple", "https://mirrors.ustc.edu.cn/pypi/simple")


def cuda_available():
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


def run(command, **kwargs):
    return subprocess.run(command, cwd=ROOT, **kwargs)


def prepare(mode):
    requirements = ROOT / f"requirements-{mode}.txt"
    version = hashlib.sha256(requirements.read_bytes()).hexdigest()[:12]
    folder = ROOT / "environments" / f"{mode}-{version}"
    folder.parent.mkdir(exist_ok=True)
    interpreter = folder / "Scripts/python.exe"
    uv = ROOT / "uv.exe"
    with (folder.parent / f"{mode}-{version}.lock").open("a+b") as lock:
        while True:
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(.25)
        ready = folder / ".ready"
        if not ready.is_file() or not interpreter.is_file():
            if not interpreter.is_file():
                run([uv, "--no-config", "venv", "--python", sys.executable, folder],
                    stdout=sys.stderr, check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
            for mirror in MIRRORS:
                result = run([uv, "--no-config", "pip", "sync", "--python", interpreter, "--require-hashes",
                              "--default-index", mirror, requirements], env=env, stdout=sys.stderr)
                if result.returncode == 0:
                    ready.touch()
                    break
            else:
                raise RuntimeError("国内镜像下载或校验失败，请检查网络后重试。")
    return interpreter


def worker_env(mode):
    env = os.environ.copy()
    env.update(ZV_HOME=str(ROOT), PYTHONPATH=str(ROOT),
               ZV_CPU="0" if mode == "gpu" else "1", ZV_REQUIRE_CUDA="1" if mode == "gpu" else "0")
    return env


def main():
    requested = os.environ.get("ZV_DEVICE", "auto")
    has_cuda = requested != "cpu" and cuda_available()
    if requested == "gpu" and not has_cuda:
        raise RuntimeError("CUDA GPU 不可用，请选择自动或 CPU。")
    mode = "gpu" if has_cuda else "cpu"
    if sys.argv[1:] == ["worker"]:
        print(json.dumps({"status": "dependencies"}), flush=True)
    interpreter = prepare(mode)
    if sys.argv[1:] == ["worker"]:
        env = worker_env(mode)
        if mode == "gpu":
            env["ZV_WORKER_CUDA_PROBE"] = "1"
        return run([interpreter, "-u", "-m", "src", "worker"], env=env).returncode
    if mode == "gpu":
        result = run([interpreter, "-m", "src", "predict", ROOT / "probe.webp"],
                     env=worker_env(mode), stdout=subprocess.DEVNULL)
        if result.returncode:
            print("CUDA 模型试跑失败，改用 CPU。", file=sys.stderr)
            mode = "cpu"
            interpreter = prepare(mode)
    return run([interpreter, "-u", "-m", "src", *sys.argv[1:]], env=worker_env(mode)).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        sys.exit(1)
