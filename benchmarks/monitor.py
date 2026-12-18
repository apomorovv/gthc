"""Sample host and GPU memory during construction or timed J/K calculations."""

import os
import shutil
import subprocess
import threading
from pathlib import Path

import psutil


class Sampler:
    """Absolute RSS in this worker and process VRAM; peak samples underestimate short spikes."""

    def __init__(self, disk_root=None, *, include_children=False):
        self.include_children = include_children
        self.disk_root = disk_root
        self.disk_peak = self.disk_start = 0
        self.proc = psutil.Process()
        self.stop = threading.Event()
        self.rss = 0
        self.vram = None
        self.pid = os.getpid()
        self.nv = None
        self.smi = shutil.which("nvidia-smi")
        if self.smi:
            try:
                import pynvml as nv

                nv.nvmlInit()
                self.nv = nv
                self.handles = [
                    nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())
                ]
            except Exception:
                pass

    def gpu_bytes(self, pids):
        if not self.smi and self.nv is None:
            return None
        try:
            if self.nv:
                return sum(
                    int(p.usedGpuMemory)
                    for h in self.handles
                    for p in self.nv.nvmlDeviceGetComputeRunningProcesses(h)
                    if p.pid in pids and 0 <= p.usedGpuMemory < 2**60
                )
            rows = subprocess.check_output(
                [
                    self.smi,
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            return sum(
                int(v) * 2**20
                for row in rows.splitlines()
                if "," in row
                for pid, v in [row.split(",")]
                if int(pid.strip()) in pids
            )
        except Exception:
            return None

    def tick(self, gpu=True):
        usage = self.proc.memory_info().rss
        pids = {self.pid}
        if self.include_children:
            # Construction runs in an isolated Python process. Sample it while
            # it is alive, including compiler children during kernel setup.
            for child in self.proc.children(recursive=True):
                try:
                    usage += child.memory_info().rss
                    pids.add(child.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        self.rss = max(self.rss, usage)
        if gpu:
            v = self.gpu_bytes(pids)
            if v is not None:
                self.vram = max(self.vram or 0, v)

    def disk_sample(self):
        if self.disk_root is None:
            return
        seen = set()
        size = 0

        def add(path):
            nonlocal size
            try:
                st = path.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen:
                    seen.add(key)
                    size += st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size
            except OSError:
                pass

        roots = self.disk_root if isinstance(self.disk_root, tuple) else (self.disk_root,)
        for root in roots:
            for base, dirs, files in os.walk(root):
                for name in files:
                    add(Path(base) / name)
        fd = Path("/proc/self/fd")
        if fd.is_dir():
            for path in fd.iterdir():
                try:
                    if os.readlink(path).endswith(" (deleted)"):
                        add(path)
                except OSError:
                    pass
        self.disk_peak = max(size, self.disk_peak)

    def __enter__(self):
        self.tick()
        self.disk_sample()
        self.disk_start = self.disk_peak
        self.base_rss, self.base_gpu = self.rss, self.vram

        def run():
            i = 0
            while not self.stop.wait(0.05):
                i += 1
                self.tick(self.nv is not None or i % 10 == 0)
                if i % 100 == 0:
                    self.disk_sample()

        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.t.join()
        self.tick()
        if self.nv:
            try:
                self.nv.nvmlShutdown()
            except Exception:
                pass

    def fields(self):
        self.disk_sample()
        return dict(
            case_disk_sample_peak_bytes=self.disk_peak if self.disk_root else None,
            case_disk_sample_growth_bytes=(
                self.disk_peak - self.disk_start if self.disk_root else None
            ),
            cpu_peak_bytes=self.rss,
            gpu_peak_bytes=self.vram,
            cpu_base_bytes=self.base_rss,
            gpu_base_bytes=self.base_gpu,
        )
