from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Compound = Literal["SOFT", "MEDIUM", "HARD"]


class RequestModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)


class StrategyRequest(RequestModel):
    scenario_name: str = Field(default="Illustrative dry race", min_length=1, max_length=80)
    race_laps: int = Field(default=57, ge=5, le=100)
    base_lap_seconds: float = Field(default=92.0, ge=50, le=180)
    pit_loss_seconds: float = Field(default=22.0, ge=10, le=60)
    max_stops: int = Field(default=2, ge=1, le=3)
    min_stint_laps: int = Field(default=5, ge=3, le=30)
    risk_aversion: float = Field(default=0.5, ge=0, le=3)
    available_compounds: list[Compound] = Field(
        default_factory=lambda: ["SOFT", "MEDIUM", "HARD"],
        min_length=2,
        max_length=3,
    )

    @model_validator(mode="after")
    def validate_compounds(self) -> "StrategyRequest":
        if len(set(self.available_compounds)) != len(self.available_compounds):
            raise ValueError("Available compounds must not contain duplicates.")
        if len(set(self.available_compounds)) < 2:
            raise ValueError("At least two different compounds are required for a dry-race strategy.")
        if self.min_stint_laps * 2 > self.race_laps:
            raise ValueError("Race distance is too short for two minimum-length stints.")
        return self


class StrategyPlan(BaseModel):
    pit_laps: list[int]
    compounds: list[Compound]
    stint_lengths: list[int]
    expected_total_seconds: float
    estimated_uncertainty_seconds: float
    risk_adjusted_seconds: float
    modeled_risk: Literal["low", "moderate", "high"]


class StrategyResponse(BaseModel):
    scenario_name: str
    classification: Literal["simulated"] = "simulated"
    model_description: str
    best: StrategyPlan
    alternatives: list[StrategyPlan]
    evaluated_strategy_count: int = Field(
        description="Number of complete candidate plans retained by the bounded dynamic program and ranked."
    )
    assumptions: list[str]


class CarPlanInput(RequestModel):
    name: str = Field(min_length=1, max_length=40)
    pace_delta_seconds: float = Field(default=0, ge=-5, le=5)
    pit_laps: list[int] = Field(min_length=1, max_length=3)
    compounds: list[Compound] = Field(min_length=2, max_length=4)


class RaceSimulationRequest(RequestModel):
    scenario_name: str = Field(default="Illustrative race simulation", min_length=1, max_length=80)
    race_laps: int = Field(default=57, ge=5, le=100)
    base_lap_seconds: float = Field(default=92.0, ge=50, le=180)
    pit_loss_seconds: float = Field(default=22.0, ge=10, le=60)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    cars: list[CarPlanInput] = Field(min_length=2, max_length=10)
    safety_car_laps: list[int] = Field(default_factory=list, max_length=10)
    rain_laps: list[int] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def validate_race_inputs(self) -> "RaceSimulationRequest":
        names = [car.name.casefold() for car in self.cars]
        if len(names) != len(set(names)):
            raise ValueError("Car names must be unique.")

        for car in self.cars:
            if len(car.compounds) != len(car.pit_laps) + 1:
                raise ValueError(f"{car.name}: provide one compound for each stint.")
            if len(set(car.compounds)) < 2:
                raise ValueError(f"{car.name}: a dry race strategy must use at least two compounds.")
            if car.pit_laps != sorted(set(car.pit_laps)):
                raise ValueError(f"{car.name}: pit laps must be unique and in ascending order.")
            if any(lap < 2 or lap >= self.race_laps for lap in car.pit_laps):
                raise ValueError(f"{car.name}: pit laps must fall between lap 2 and the final lap.")
            stint_edges = [0, *car.pit_laps, self.race_laps]
            if any(right - left < 2 for left, right in zip(stint_edges, stint_edges[1:])):
                raise ValueError(f"{car.name}: each stint must last at least two laps.")

        for event_laps in (self.safety_car_laps, self.rain_laps):
            if event_laps != sorted(set(event_laps)):
                raise ValueError("Event laps must be unique and in ascending order.")
            if any(lap < 1 or lap > self.race_laps for lap in event_laps):
                raise ValueError("Event laps must be within the race distance.")
        return self


class LapResult(BaseModel):
    lap_number: int
    lap_time_seconds: float
    tire_compound: Compound
    tire_age_laps: int
    pit_stop: bool
    position: int


class CarResult(BaseModel):
    name: str
    pace_delta_seconds: float
    finishing_position: int
    total_time_seconds: float
    pit_laps: list[int]
    compounds: list[Compound]
    laps: list[LapResult]


class RaceSimulationResponse(BaseModel):
    simulation_id: int
    scenario_name: str
    classification: Literal["simulated"] = "simulated"
    model_description: str
    race_laps: int
    random_seed: int
    safety_car_laps: list[int]
    rain_laps: list[int]
    cars: list[CarResult]


class RaceSummary(BaseModel):
    simulation_id: int
    scenario_name: str
    created_at: str
    race_laps: int
    winner_name: str
    winner_time_seconds: float
    classification: Literal["simulated"] = "simulated"
