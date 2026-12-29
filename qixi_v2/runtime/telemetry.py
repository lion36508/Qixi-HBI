"""Latency and NVML energy meters (§10.2 axis 6)."""
from __future__ import annotations

import threading
import time

import numpy as np
import torch


class LatencyMeter:
    def __init__(self):
        self.ms: list[float] = []

    def add(self, ms):
        self.ms.append(ms)

    def summary(self):
        if not self.ms:
            return {}
        a = np.asarray(self.ms)
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                "p99": float(np.percentile(a, 99)), "n": len(a)}


def integrate_power(samples) -> float:
    """[(t_s, watts)] -> joules by trapezoidal integration."""
    return float(sum(0.5 * (p0 + p1) * (t1 - t0) for (t0, p0), (t1, p1) in zip(samples, samples[1:])))


class EnergyMeter:
    """Uses the cumulative NVML counter when present, else polls power."""

    def __init__(self, index=0, poll_ms=20, nvml=None, clock=time.perf_counter):
        self.period, self.clock, self.nvml = poll_ms / 1000, clock, nvml
        self.available, self.counter = False, False
        self.joules, self.seconds, self.samples = None, 0.0, []
        try:
            if self.nvml is None:
                import pynvml
                self.nvml = pynvml
            self.nvml.nvmlInit()
            self.h = self.nvml.nvmlDeviceGetHandleByIndex(index)
            self.available = True
        except Exception:
            return
        try:
            self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.counter = True
        except Exception:
            self.counter = False

    @property
    def method(self):
        return "unavailable" if not self.available else "nvml_counter" if self.counter else "nvml_power_integration"

    def _watts(self):
        return self.nvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def _poll(self):
        while not self._stop.wait(self.period):
            self.samples.append((self.clock(), self._watts()))

    def __enter__(self):
        self.t0 = self.clock()
        self.samples = []
        if self.available and self.counter:
            self.e0 = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
        elif self.available:
            self.samples.append((self.t0, self._watts()))
            self._stop = threading.Event()
            self._th = threading.Thread(target=self._poll, daemon=True)
            self._th.start()
        return self

    def __exit__(self, *exc):
        t1 = self.clock()
        self.seconds = t1 - self.t0
        if self.available and self.counter:
            self.joules = (self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h) - self.e0) / 1000.0
        elif self.available:
            self._stop.set()
            self._th.join()
            self.samples.append((max(t1, self.samples[-1][0]), self._watts()))
            self.joules = integrate_power(self.samples)
        return False

    def idle_watts(self, seconds=30.0, sleep=time.sleep):
        if not self.available:
            return None
        with self:
            sleep(seconds)
        return self.joules / max(self.seconds, 1e-9)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
