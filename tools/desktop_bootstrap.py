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
import traceback

ROOT = Path(__file__).resolve().parent
MIRRORS = (
    ("清华镜像", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("中科大镜像", "https://mirrors.ustc.edu.cn/pypi/simple"),
    ("PyPI", "https://pypi.org/simple"),
)
WORKER = sys.argv[1:] == ["worker"]


def status(stage):
    if WORKER:
        print(json.dumps({"status": stage}), flush=True)


def log(message):
    print(message, file=sys.stderr, flush=True)


def cuda_available():
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


def run(command, **kwargs):
    return subprocess.run(command, cwd=ROOT, **kwargs)


def sync_dependencies(command, env):
    downloading = False
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            log(line.rstrip())
            message = line.strip()
            if message.startswith("Downloading ") and not downloading:
                downloading = True
                status("download")
            elif message.startswith(("Prepared ", "Installed ")):
                status("installing")
        return process.wait()


class DependencySyncError(RuntimeError):
    pass


def prepare(mode):
    status("dependencies")
    requirements = ROOT / f"requirements-{mode}.txt"
    version = hashlib.sha256(requirements.read_bytes()).hexdigest()[:12]
    folder = ROOT / "environments" / f"{mode}-{version}"
    folder.parent.mkdir(exist_ok=True)
    interpreter = folder / "Scripts/python.exe"
    uv = ROOT / "uv.exe"
    log(f"准备 {mode.upper()} 环境: {folder}")
    with (folder.parent / f"{mode}-{version}.lock").open("a+b") as lock:
        deadline = time.monotonic() + 30
        while True:
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError("等待另一个识别进程准备环境超时。请关闭其他 App 窗口后重试。") from exc
                time.sleep(.25)
        ready = folder / ".ready"
        if not ready.is_file() or not interpreter.is_file():
            if not interpreter.is_file():
                run([uv, "--no-config", "venv", "--no-python-downloads", "--python", sys.executable, folder],
                    stdout=sys.stderr, check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
            for source, mirror in MIRRORS:
                status("resolving")
                log(f"从 {source} 获取锁定依赖: {mirror}")
                code = sync_dependencies(
                    [uv, "--no-config", "--color", "never", "pip", "sync", "--python", interpreter,
                     "--require-hashes", "--only-binary", ":all:", "--default-index", mirror, requirements],
                    env,
                )
                log(f"{source} 同步退出码: {code}")
                if code == 0:
                    ready.touch()
                    break
            else:
                raise DependencySyncError(
                    "无法安装运行所需依赖。请检查网络和磁盘空间后重试，详细原因见日志。"
                )
        else:
            log(f"使用已有 {mode.upper()} 环境")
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
    try:
        interpreter = prepare(mode)
    except DependencySyncError:
        if requested != "auto" or mode != "gpu":
            raise
        traceback.print_exc(file=sys.stderr)
        mode = "cpu"
        status("cpu_fallback")
        interpreter = prepare(mode)
    if WORKER:
        env = worker_env(mode)
        env["ZV_DESKTOP"] = "1"
        if mode == "gpu":
            env["ZV_WORKER_CUDA_PROBE"] = "1"
        status("engine")
        code = run([interpreter, "-u", "-m", "src", "worker"], env=env).returncode
        log(f"识别进程退出码: {code}")
        return code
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
        traceback.print_exc(file=sys.stderr)
        if isinstance(exc, PermissionError):
            message = "无法写入推理环境。请确认当前用户可写入安装目录。"
        elif isinstance(exc, FileNotFoundError):
            message = "推理环境缺少必要文件。请重新安装 App，缺少的文件名见日志。"
        elif isinstance(exc, subprocess.CalledProcessError):
            message = "无法创建 Python 推理环境。请检查安装目录权限和磁盘空间，详细原因见日志。"
        else:
            message = str(exc)
        print(json.dumps({"error": message}), flush=True)
        sys.exit(1)
