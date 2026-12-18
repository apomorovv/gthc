"""Worker-local resource policy, progress reporting and optional JAX execution."""

import math
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CPU_INITIAL_CPUS = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
CPU_INITIAL_AFFINITY = len(CPU_INITIAL_CPUS) or os.cpu_count() or 1

GIB = 2**30
SEED = 7
STOP_PATH = None
CPU_THREADS = 1
RESOURCE_POLICY = None
JAX_CACHE_DIRECTORY = None


@dataclass(frozen=True)
class FitSettings:
    product_region_aos: int = 144
    product_candidate_factor: float = 8.0
    product_selection_probes: int = 128
    product_decay_cutoff: float = 1e-7
    product_metric_rcond: float = 1e-10
    residual_weight: float = 0.005
    dual_ao_rtol: float = 1e-13
    potential_rtol: float = 2e-13
    dual_checkpoint_seconds: float = 180.0
    checkpoint_seconds: float = 180.0
    ridge_relative: float = 1e-10
    metric_check_rows: int = 256
    metric_check_columns: int = 8
    cpu_tile: int = 1024
    cpu_factor_panel: int = 1024
    cpu_memory_fraction: float = 0.95
    gpu_memory_fraction: float = 1.0
    gpu_reserve_gib: float = 0.0


cfg = FitSettings()
_output_lock = threading.RLock()
_active_stages = []
_last_message = 0.0


def say(message):
    global _last_message
    with _output_lock:
        print(message, flush=True)
        _last_message = time.monotonic()


def check_cancel():
    if STOP_PATH is not None and STOP_PATH.is_file():
        STOP_PATH.unlink(missing_ok=True)
        raise KeyboardInterrupt("Stop requested. Run the same build with this workdir to resume.")


_last_print = {}


def progress_update(key, message, force=False):
    check_cancel()
    now = time.monotonic()
    if force or now - _last_print.get(key, -math.inf) >= 8:
        _last_print[key] = now
        say(message)


@contextmanager
def live_stage(label, announce=True):
    check_cancel()
    if not announce:
        yield
        return
    start = time.perf_counter()
    stop = threading.Event()
    with _output_lock:
        _active_stages.append(stop)

    def heartbeat():
        while not stop.wait(30):
            with _output_lock:
                if _active_stages[-1] is stop and time.monotonic() - _last_message >= 12:
                    say(f"  Running {label} ({time.perf_counter() - start:.0f} s elapsed)")

    reporter = threading.Thread(target=heartbeat, daemon=True)
    say(f"Start {label}")
    reporter.start()
    try:
        yield
    except BaseException as exc:
        say(f"Stopped {label} after {time.perf_counter() - start:.1f} s ({type(exc).__name__})")
        raise
    else:
        say(f"Done {label} in {time.perf_counter() - start:.2f} s")
    finally:
        stop.set()
        reporter.join()
        with _output_lock:
            _active_stages.remove(stop)


class NumericalConvergenceError(ArithmeticError):
    pass


class CPUFallbackRequired(RuntimeError):
    pass


def available_cpu_threads(requested=None):
    counts = [os.cpu_count() or 1]
    try:
        counts.append(CPU_INITIAL_AFFINITY)
    except (OSError, AttributeError):
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            counts.append(max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    try:
        base = Path("/sys/fs/cgroup/cpu")
        quota = int((base / "cpu.cfs_quota_us").read_text())
        period = int((base / "cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            counts.append(max(1, quota // period))
    except (OSError, ValueError):
        pass
    for key in ["SLURM_CPUS_PER_TASK", "PBS_NP"]:
        if os.environ.get(key, "").isdigit():
            counts.append(int(os.environ[key]))
    if requested is not None:
        counts.append(max(1, int(requested)))
    return max(1, min(counts))


def host_available_bytes():
    try:
        import psutil

        available = int(psutil.virtual_memory().available)
    except ImportError:
        if Path("/proc/meminfo").exists():
            values = {
                l.split(":")[0]: int(l.split()[1]) * 1024
                for l in Path("/proc/meminfo").read_text().splitlines()
                if ":" in l
            }
            available = values.get("MemAvailable", values["MemFree"])
        elif sys.platform == "darwin":
            import subprocess

            info = subprocess.check_output(["vm_stat"], text=True).splitlines()
            page_bytes = int(info[0].split("page size of ")[1].split()[0])
            pages = dict(line.rstrip(".").split(":", 1) for line in info[1:] if ":" in line)
            available = page_bytes * sum(
                int(pages.get(k, 0)) for k in ("Pages free", "Pages inactive", "Pages speculative")
            )
        else:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    # The container limit can be much smaller than the host's reported RAM.
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text())
        stats = dict(l.split() for l in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
        reclaim = int(stats.get("inactive_file", 0))
        if limit != "max":
            available = min(available, max(0, int(limit) - used + reclaim))
    except (OSError, ValueError):
        pass
    try:
        base = Path("/sys/fs/cgroup/memory")
        cap = int((base / "memory.limit_in_bytes").read_text())
        used = int((base / "memory.usage_in_bytes").read_text())
        available = min(available, max(0, cap - used))
    except (OSError, ValueError):
        pass
    return max(1, available)


def gpu_oom_error(exc):
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or any(
        x in text
        for x in [
            "resource_exhausted",
            "out of memory",
            "cuda_error_out_of_memory",
            "failed to allocate",
        ]
    )


JAX_DEVICE_INDEX = 0
JAX_RANK_BLOCK = 256
JAX_EXECUTABLE_CACHE_SIZE = 48


class GPUMemoryProbe:
    """Read the free VRAM for the first visible NVIDIA GPU."""

    @staticmethod
    def snapshot(device_index=0, device_kind=None):
        import subprocess

        try:
            p = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            devices = [[s.strip() for s in line.split(",")] for line in p.stdout.splitlines()]
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible is not None:
                devices = [
                    r
                    for token in visible.split(",")
                    for r in devices
                    if token.strip() and (r[0] == token.strip() or r[1].startswith(token.strip()))
                ]
            if device_kind:
                matches = [r for r in devices if device_kind in r[2] or r[2] in device_kind]
                if len(matches) == 1:
                    devices, device_index = matches, 0
            i, uid, name, total, free = devices[device_index]
            return dict(name=name, total=int(total) * 2**20, free=int(free) * 2**20)
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            return None


class ResourcePolicy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.gpu = GPUMemoryProbe()
        self.last_gpu = None
        self.last_gpu_time = 0.0
        self.jax_device = None

    def host_budget(self):
        return int(self.cfg.cpu_memory_fraction * host_available_bytes())

    def tile(self, width, arrays=4, maximum=None):
        maximum = self.cfg.cpu_tile if maximum is None else maximum
        work = max(2**20, self.host_budget() * 0.08)
        return max(1, min(maximum, int(work / max(8 * width * arrays, 1))))

    def gpu_snapshot(self, fresh=False, device_kind=None):
        # Query the driver occasionally. Read the process allocator counters on every
        # check because live tensors and reusable pool space change within one tile.
        if fresh or time.monotonic() - self.last_gpu_time > 2.0:
            self.last_gpu = self.gpu.snapshot(JAX_DEVICE_INDEX, device_kind)
            self.last_gpu_time = time.monotonic()
        if self.last_gpu is None:
            if self.jax_device is None:
                return None
            try:
                stats = self.jax_device.memory_stats() or {}
                cap = int(stats.get("bytes_limit") or 0)
                if cap <= 0:
                    return None
                self.last_gpu = dict(
                    name=self.jax_device.device_kind,
                    total=cap,
                    free=max(0, cap - int(stats.get("bytes_in_use") or 0)),
                )
            except (RuntimeError, AttributeError, NotImplementedError):
                return None
        info = dict(self.last_gpu)
        info["driver_free"] = info["free"]
        if self.jax_device is not None:
            try:
                stats = self.jax_device.memory_stats() or {}
                live = int(stats.get("bytes_in_use") or 0)
                pool = max(int(stats.get(k) or 0) for k in ("pool_bytes", "bytes_reserved"))
                cap = int(stats.get("bytes_limit") or info["total"])
                info.update(allocator_limit=cap, live=live)
                info["free"] = max(
                    0, min(info["total"], cap - live, info["driver_free"] + max(0, pool - live))
                )
            except (RuntimeError, AttributeError, NotImplementedError):
                pass
        return info

    def gpu_budget(self, info):
        if not info:
            return 0
        cap = self.cfg.gpu_memory_fraction * info["total"] - info.get("live", 0)
        return int(max(0, min(cap, info["free"]) - self.cfg.gpu_reserve_gib * GIB))

    def require_gpu_bytes(self, amount, label, device_kind=None):
        if amount < 16 * 2**20:
            return
        info = self.gpu_snapshot(device_kind=device_kind)
        if info is None:
            raise CPUFallbackRequired(f"Cannot confirm available GPU memory before {label}")
        if amount > self.gpu_budget(info):
            raise CPUFallbackRequired(
                f"{label} needs about {amount / GIB:.2f} GiB additional GPU memory; "
                f"free={info['free'] / GIB:.2f} GiB"
            )


class Backend:
    """Float64 JAX on one explicit device, with reusable shape-specialized programs."""

    name = "jax"

    def __init__(self, requested="cuda"):

        os.environ["JAX_ENABLE_X64"] = "1"
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_default_matmul_precision", "highest")
        jax.config.update("jax_compilation_cache_dir", str(JAX_CACHE_DIRECTORY))
        devices = jax.devices("cpu" if requested == "cpu" else "gpu")
        self.device_obj = devices[JAX_DEVICE_INDEX]
        self.jax, self.xp = jax, jnp
        self.platform = self.device_obj.platform
        self.device = f"{self.device_obj} / {self.device_obj.device_kind}"
        self.version = jax.__version__
        self.compile_seconds = 0.0
        self.executables = OrderedDict()
        jax.config.update("jax_default_device", self.device_obj)
        say(f"JAX {self.version}: {self.device}; float64")
        with live_stage("JAX float64 Cholesky and GEMM warm-up"):
            self.call(
                "warm_up",
                lambda a: jnp.linalg.cholesky(a) + a @ a,
                self.array(np.eye(4)),
            )

    def array(self, value):
        value = np.asarray(value, dtype=np.float64)
        if self.platform == "gpu" and RESOURCE_POLICY is not None:
            RESOURCE_POLICY.require_gpu_bytes(
                value.nbytes, "device transfer", self.device_obj.device_kind
            )
        return self.jax.device_put(value, self.device_obj)

    def padded_array(self, value, shape):
        """Stage FP64 input once. Padding on the host avoids a second device allocation."""
        value = np.asarray(value, dtype=np.float64)
        if value.shape == tuple(shape):
            return self.array(np.ascontiguousarray(value))
        padded = np.zeros(shape, dtype=np.float64)
        padded[tuple(slice(0, n) for n in value.shape)] = value
        return self.array(padded)

    def integer(self, value):
        return self.jax.device_put(np.asarray(value, dtype=np.int32), self.device_obj)

    def host(self, value):
        return np.array(self.jax.device_get(value), copy=True)

    def ready(self, value):
        return self.jax.block_until_ready(value)

    def bucket(self, n, block=None):
        block = JAX_RANK_BLOCK if block is None else block
        return max(block, math.ceil(n / block) * block)

    def call(self, label, function, *args, static=(), donate=()):
        dynamic = [a for i, a in enumerate(args) if i not in static]
        leaves, tree = self.jax.tree_util.tree_flatten(dynamic)
        signature = (
            label,
            function,
            str(tree),
            tuple((np.shape(a), str(getattr(a, "dtype", type(a)))) for a in leaves),
            tuple((i, repr(args[i])) for i in static),
            tuple(donate),
        )
        if signature not in self.executables:
            started = time.perf_counter()
            with live_stage(f"JAX compile/load: {label}", announce=False):
                compiled = (
                    self.jax.jit(function, static_argnums=static, donate_argnums=donate)
                    .lower(*args)
                    .compile()
                )
            duration = time.perf_counter() - started
            self.compile_seconds += duration
            progress_update("compilation", f"JAX ready: {label}, compile/load={duration:.2f}s")
            extra = 0
            if self.platform == "gpu":
                try:
                    analysis = compiled.memory_analysis()
                    if analysis is not None:
                        extra = max(
                            0,
                            analysis.temp_size_in_bytes
                            + analysis.output_size_in_bytes
                            - analysis.alias_size_in_bytes,
                        )
                except (AttributeError, NotImplementedError):
                    pass
            self.executables[signature] = compiled, extra
            while len(self.executables) > JAX_EXECUTABLE_CACHE_SIZE:
                self.executables.popitem(last=False)
        else:
            self.executables.move_to_end(signature)
        compiled, extra = self.executables[signature]
        if extra and RESOURCE_POLICY is not None:
            RESOURCE_POLICY.require_gpu_bytes(extra, label, self.device_obj.device_kind)
        return self.ready(compiled(*dynamic))

    def pad(self, a, shape, identity=False):
        if tuple(a.shape) == tuple(shape):
            return a
        out = (
            self.xp.eye(shape[0], dtype=self.xp.float64)
            if identity
            else self.xp.zeros(shape, dtype=self.xp.float64)
        )
        return out.at[tuple(slice(0, n) for n in a.shape)].set(a)


def open_gpu(execution, policy):
    if execution == "cpu":
        return None
    try:
        with live_stage("Initialize JAX float64 GPU"):
            device = Backend("cuda")
            policy.jax_device = device.device_obj
            info = policy.gpu_snapshot(fresh=True, device_kind=device.device_obj.device_kind)
            if info:
                cap = info.get("allocator_limit")
                limit = f"{cap / GIB:.2f} GiB" if cap is not None else "unreported"
                say(
                    f"VRAM total {info['total'] / GIB:.2f} GiB, driver free "
                    f"{info['driver_free'] / GIB:.2f} GiB, allocator limit {limit}, "
                    f"available to this worker {info['free'] / GIB:.2f} GiB."
                )
            return device
    except Exception as exc:
        say(f"GPU unavailable ({type(exc).__name__}: {exc}). Using parallel CPU.")
        return None


class TileDevice:
    """Choose a backend per contraction using a real synchronized tile."""

    def __init__(self, gpu, mode):
        self.gpu, self.mode = gpu, mode
        self.choices = {}
        self.timings = {}

    def can_use(self, label):
        return self.gpu is not None and self.mode != "cpu" and self.choices.get(label) != "cpu"

    def run(self, label, cpu, gpu=None, cpu_work_fraction=1.0):
        if gpu is None or not self.can_use(label):
            self.choices.setdefault(label, "cpu")
            return cpu()
        if self.choices.get(label) == "gpu" or self.mode == "gpu":
            try:
                result = gpu()
                self.choices[label] = "gpu"
                return result
            except Exception as exc:
                if not isinstance(exc, CPUFallbackRequired) and not gpu_oom_error(exc):
                    raise
                say(f"{label}: GPU memory exhausted. Continuing with CPU BLAS.")
            self.choices[label] = "cpu"
            return cpu()

        started = time.perf_counter()
        host = cpu()
        cpu_s = time.perf_counter() - started
        compiled = self.gpu.compile_seconds
        started = time.perf_counter()
        try:
            device = gpu()
        except Exception as exc:
            if not isinstance(exc, CPUFallbackRequired) and not gpu_oom_error(exc):
                raise
            say(f"{label}: GPU tile exceeds memory. Using CPU BLAS.")
            self.choices[label] = "cpu"
            return host
        wall = time.perf_counter() - started
        compile_s = self.gpu.compile_seconds - compiled
        gpu_s = max(0.0, wall - compile_s)
        delta = np.linalg.norm(np.asarray(device) - host) / max(np.linalg.norm(host), 1e-300)
        consistent = np.isfinite(delta) and delta <= 1e-9
        choice = "gpu" if consistent and gpu_s < cpu_s * cpu_work_fraction else "cpu"
        if not consistent:
            say(f"{label}: device pilot disagreed with CPU. Continuing with CPU BLAS.")
        self.choices[label] = choice
        self.timings[label] = dict(
            cpu_s=cpu_s, gpu_s=gpu_s, compile_s=compile_s, relative_delta=float(delta)
        )
        say(
            f"{label} pilot: CPU={cpu_s:.3f}s GPU={gpu_s:.3f}s "
            f"compile/load={compile_s:.3f}s relative_delta={delta:.2e} selected={choice}"
        )
        return device if choice == "gpu" else host


def resource_limits(policy, gpu):
    host = policy.host_budget()
    info = policy.gpu_snapshot(fresh=True, device_kind=gpu.device_obj.device_kind) if gpu else None
    return host, policy.gpu_budget(info)
