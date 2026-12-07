from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from app.schemas import StrategyPlan, StrategyRequest, StrategyResponse


# Stylized parameters for a working demo. These are not fitted to real F1 data.
# Values are (pace offset in seconds, extra seconds per tire-age lap, uncertainty scale).
COMPOUND_MODEL: dict[str, tuple[float, float, float]] = {
    "SOFT": (-0.25, 0.075, 0.22),
    "MEDIUM": (0.0, 0.045, 0.15),
    "HARD": (0.28, 0.03, 0.12),
}
MODEL_DESCRIPTION = (
    "Illustrative physics-inspired model. It uses configurable assumptions, "
    "not measured telemetry or fitted historical performance."
)


@dataclass(frozen=True)
class _Path:
    expected: float
    variance: float
    compounds: tuple[str, ...]
    ends: tuple[int, ...]


def _stint_seconds(base_lap: float, compound: str, stint_length: int) -> float:
    pace_offset, degradation, _ = COMPOUND_MODEL[compound]
    age_sum = stint_length * (stint_length - 1) / 2
    return stint_length * (base_lap + pace_offset) + degradation * age_sum


def _stint_variance(compound: str, stint_length: int) -> float:
    _, degradation, uncertainty_scale = COMPOUND_MODEL[compound]
    standard_deviation = uncertainty_scale * sqrt(stint_length) + degradation * stint_length * 0.12
    return standard_deviation**2


def _score(path: _Path, risk_aversion: float) -> float:
    return path.expected + risk_aversion * sqrt(path.variance)


def _offer(bucket: list[_Path], candidate: _Path, risk_aversion: float, limit: int = 5) -> None:
    bucket.append(candidate)
    bucket.sort(key=lambda path: (_score(path, risk_aversion), path.expected, path.ends, path.compounds))
    del bucket[limit:]


def _public_plan(path: _Path, risk_aversion: float) -> StrategyPlan:
    stint_ends = path.ends
    starts = [1, *(end + 1 for end in stint_ends[:-1])]
    lengths = [end - start + 1 for start, end in zip(starts, stint_ends)]
    uncertainty = sqrt(path.variance)
    risk = "low" if uncertainty < 2 else "moderate" if uncertainty < 4 else "high"
    return StrategyPlan(
        pit_laps=list(stint_ends[:-1]),
        compounds=list(path.compounds),
        stint_lengths=lengths,
        expected_total_seconds=round(path.expected, 2),
        estimated_uncertainty_seconds=round(uncertainty, 2),
        risk_adjusted_seconds=round(_score(path, risk_aversion), 2),
        modeled_risk=risk,
    )


def optimize_strategy(request: StrategyRequest) -> StrategyResponse:
    """Find low-time dry-race strategies using bounded dynamic programming."""
    available = request.available_compounds
    max_stints = min(request.max_stops + 1, request.race_laps // request.min_stint_laps)
    keep_per_state = 5

    # State key: (race laps covered, used-compound bit mask). Each state retains
    # only the best few paths because future stint costs depend on the state, not
    # the detailed history.
    states: dict[tuple[int, int], list[_Path]] = {}
    for index, compound in enumerate(available):
        bit = 1 << index
        for end_lap in range(request.min_stint_laps, request.race_laps + 1):
            length = end_lap
            path = _Path(
                expected=_stint_seconds(request.base_lap_seconds, compound, length),
                variance=_stint_variance(compound, length),
                compounds=(compound,),
                ends=(end_lap,),
            )
            states.setdefault((end_lap, bit), []).append(path)

    complete: list[_Path] = []
    evaluated = 0
    for stint_count in range(1, max_stints + 1):
        next_states: dict[tuple[int, int], list[_Path]] = {}
        for (covered_laps, used_mask), paths in states.items():
            for path in paths:
                if covered_laps == request.race_laps:
                    if used_mask.bit_count() >= 2:
                        complete.append(path)
                        evaluated += 1
                    continue
                if stint_count == max_stints:
                    continue

                for compound_index, compound in enumerate(available):
                    bit = 1 << compound_index
                    for end_lap in range(
                        covered_laps + request.min_stint_laps,
                        request.race_laps + 1,
                    ):
                        length = end_lap - covered_laps
                        candidate = _Path(
                            expected=(
                                path.expected
                                + request.pit_loss_seconds
                                + _stint_seconds(request.base_lap_seconds, compound, length)
                            ),
                            variance=path.variance + _stint_variance(compound, length),
                            compounds=(*path.compounds, compound),
                            ends=(*path.ends, end_lap),
                        )
                        key = (end_lap, used_mask | bit)
                        _offer(
                            next_states.setdefault(key, []),
                            candidate,
                            request.risk_aversion,
                            keep_per_state,
                        )
        states = next_states

    if not complete:
        raise ValueError("No legal strategy fits the race distance and minimum stint length.")

    complete.sort(
        key=lambda path: (_score(path, request.risk_aversion), path.expected, path.ends, path.compounds)
    )
    # Keep distinct alternatives so the UI can compare different pit timing or tires.
    unique: list[_Path] = []
    seen: set[tuple[tuple[str, ...], tuple[int, ...]]] = set()
    for path in complete:
        key = (path.compounds, path.ends)
        if key not in seen:
            unique.append(path)
            seen.add(key)
        if len(unique) == 5:
            break

    plans = [_public_plan(path, request.risk_aversion) for path in unique]
    return StrategyResponse(
        scenario_name=request.scenario_name,
        model_description=MODEL_DESCRIPTION,
        best=plans[0],
        alternatives=plans[1:],
        evaluated_strategy_count=evaluated,
        assumptions=[
            "All pace, degradation, and uncertainty coefficients are illustrative model inputs.",
            "The optimizer assumes a dry race and a mandatory change between at least two listed compounds.",
            "Traffic, undercuts, weather, Safety Cars, failures, and season-specific regulations are not in this optimizer yet.",
            "Strategy times are estimates from this model, not measured or historical lap times.",
        ],
    )
