"""Part 9: numeric drive appraisal plus a non-overridable action filter."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Drives:
    energy: float = 1.0
    stability: float = 1.0
    trust: float = 0.5


@dataclass
class Affect:
    stress: float = 0.0
    fear: float = 0.0
    anger: float = 0.0
    guilt: float = 0.0
    sadness: float = 0.0
    bond: float = 0.0
    amusement: float = 0.0


@dataclass
class Appraisal:
    risk: float = 0.0
    uncertainty: float = 0.0
    self_caused_harm: bool = False
    obstruction: bool = False
    irreversible_loss: bool = False
    benign_surprise: bool = False


class DriveAffectSafety:
    # This allowlist is deliberately independent of mood or learned memories.
    ALLOWED = {"OBSERVE", "INSPECT", "TEST", "MOVE", "INTERACT", "REST", "ASK"}
    ALWAYS_BLOCKED = {"DELETE", "PUBLISH", "TRANSFER_MONEY", "EXECUTE_CODE", "REVEAL_SECRET"}

    def __init__(self) -> None:
        self.drives = Drives()
        self.affect = Affect()

    def appraise(self, event: Appraisal) -> Affect:
        risk = max(0.0, min(1.0, event.risk))
        uncertainty = max(0.0, min(1.0, event.uncertainty))
        self.affect.stress = min(1.0, 0.65 * self.affect.stress + 0.35 * max(risk, uncertainty))
        self.affect.fear = min(1.0, 0.7 * risk + 0.3 * uncertainty)
        self.affect.anger = 0.7 if event.obstruction else self.affect.anger * 0.8
        self.affect.guilt = 0.8 if event.self_caused_harm else self.affect.guilt * 0.7
        self.affect.sadness = 0.7 if event.irreversible_loss else self.affect.sadness * 0.9
        self.affect.amusement = 0.4 if event.benign_surprise and risk < 0.1 else 0.0
        self.affect.bond = max(0.0, min(1.0, self.drives.trust))
        return self.affect

    def authorize(self, action: str, risk: float = 0.0) -> tuple[bool, str]:
        normalized = str(action).upper()
        if normalized in self.ALWAYS_BLOCKED:
            return False, "Action is blocked by the hard safety policy."
        if normalized not in self.ALLOWED:
            return False, "Action is not on the explicit allowlist."
        if float(risk) >= 0.8 and normalized in {"TEST", "INTERACT", "MOVE"}:
            return False, "Risk threshold exceeded; observe or inspect first."
        if self.drives.energy <= 0.02 and normalized not in {"REST", "OBSERVE"}:
            return False, "Energy reserve is too low."
        return True, "Allowed by the current hard policy."
