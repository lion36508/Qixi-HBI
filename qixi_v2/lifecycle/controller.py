"""Wake / idle / sleep state machine (§7.2)."""
from __future__ import annotations

import time
from collections import deque

from ..types import LifeSignals, Mode

SCAR_PRESSURE, PLASTIC_PRESSURE, PRESSURE_MAX = 0.05, 0.002, 1.5
SLEEP_P, SLEEP_CORT, SLEEP_CORT_P, SLEEP_MIN_ENERGY, FALLBACK_GUARD = 1.0, 0.8, 0.5, 0.3, 20
IDLE_NE, IDLE_D, WAKE_VITAL_CHANGE = 0.15, 0.3, 0.05
IDLE_SLEEP_P, IDLE_LONG_S, IDLE_LONG_P, IDLE_SLEEP_MIN_REPLAY = 0.7, 300.0, 0.3, 256


class LifeCycleController:
    def __init__(self, cfg, clock=time.monotonic, sleep_fn=time.sleep, min_replay=IDLE_SLEEP_MIN_REPLAY):
        self.c, self.clock, self._sleep, self.min_replay = cfg.lifecycle, clock, sleep_fn, min_replay
        self.mode = Mode.WAKE
        self.pressure = 0.0
        self._last = self._since = self._calm_since = None
        self._fb = deque(maxlen=FALLBACK_GUARD)

    def _go(self, mode, now):
        self.mode, self._since, self._calm_since = mode, now, None

    def tick(self, now: float, sig: LifeSignals) -> Mode:
        if self._last is None:
            self._last = self._since = now
        dt, self._last = max(0.0, now - self._last), now
        if self.mode is Mode.SLEEP:
            return self.mode
        self.pressure = min(PRESSURE_MAX, self.pressure + dt / self.c.pressure_tau_s
                            + SCAR_PRESSURE * sig.new_scar + PLASTIC_PRESSURE * sig.plastic)
        P, can_sleep = self.pressure, self.c.consolidation
        if self.mode is Mode.WAKE:
            self._fb.append(sig.fallback)
            if (can_sleep and (P >= SLEEP_P or (sig.cort > SLEEP_CORT and P >= SLEEP_CORT_P))
                    and not any(self._fb) and sig.energy > SLEEP_MIN_ENERGY):
                self._go(Mode.SLEEP, now)
                return self.mode
            calm = not (sig.stimulus or sig.user_event) and sig.ne < IDLE_NE and sig.distress < IDLE_D
            self._calm_since = (now if self._calm_since is None else self._calm_since) if calm else None
            if sig.episode_over or (calm and now - self._calm_since >= self.c.idle_after_s):
                self._go(Mode.IDLE, now)
        elif self.mode is Mode.IDLE:
            if sig.stimulus or sig.user_event or sig.vital_change > WAKE_VITAL_CHANGE:
                self._go(Mode.WAKE, now)
            elif can_sleep and sig.replay_items >= self.min_replay and (
                    P >= IDLE_SLEEP_P or (now - self._since >= IDLE_LONG_S and P >= IDLE_LONG_P)):
                self._go(Mode.SLEEP, now)
        return self.mode

    def sleep_done(self, now=None):
        self.pressure = 0.0
        self._last = self.clock() if now is None else now
        self._fb.clear()
        self._go(Mode.WAKE, self._last)

    def period(self):
        return {Mode.WAKE: 1 / self.c.wake_hz, Mode.IDLE: 1 / self.c.idle_hz, Mode.SLEEP: 0.0}[self.mode]

    def pace(self, started: float):
        left = self.period() - (self.clock() - started)
        if left > 0:
            self._sleep(left)
