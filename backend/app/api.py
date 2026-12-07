from __future__ import annotations

from datetime import timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db import get_db
from app.models import RaceSimulation, SimulatedCar, SimulatedEvent, SimulatedLap, SimulatedStint
from app.schemas import (
    CarResult,
    LapResult,
    RaceSimulationRequest,
    RaceSimulationResponse,
    RaceSummary,
    StrategyRequest,
    StrategyResponse,
)
from app.services.race_simulator import simulate_race
from app.services.strategy_optimizer import MODEL_DESCRIPTION, optimize_strategy

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "f1-strategy-simulator"}


@router.get("/meta")
def metadata() -> dict:
    return {
        "classification": "simulated",
        "model_description": MODEL_DESCRIPTION,
        "available_compounds": ["SOFT", "MEDIUM", "HARD"],
        "maximum_race_laps": 100,
        "maximum_competitors": 10,
    }


@router.post("/strategy/optimize", response_model=StrategyResponse)
def optimize(request: StrategyRequest) -> StrategyResponse:
    try:
        return optimize_strategy(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/races/simulate", response_model=RaceSimulationResponse)
def run_race(
    request: RaceSimulationRequest,
    db: Session = Depends(get_db),
) -> RaceSimulationResponse:
    result = simulate_race(request)
    record = RaceSimulation(
        scenario_name=result["scenario_name"],
        race_laps=result["race_laps"],
        random_seed=result["random_seed"],
    )
    for event_type, event_laps in (
        ("safety_car", result["safety_car_laps"]),
        ("rain", result["rain_laps"]),
    ):
        for lap_number in event_laps:
            record.events.append(SimulatedEvent(event_type=event_type, lap_number=lap_number))

    for car_data in result["cars"]:
        car_record = SimulatedCar(
            name=car_data["name"],
            pace_delta_seconds=car_data["pace_delta_seconds"],
            finishing_position=car_data["finishing_position"],
            total_time_seconds=car_data["total_time_seconds"],
        )
        for stint_number, compound in enumerate(car_data["compounds"], start=1):
            pit_lap_after = (
                car_data["pit_laps"][stint_number - 1]
                if stint_number <= len(car_data["pit_laps"])
                else None
            )
            car_record.stints.append(
                SimulatedStint(
                    stint_number=stint_number,
                    tire_compound=compound,
                    pit_lap_after=pit_lap_after,
                )
            )
        for lap_data in car_data["laps"]:
            car_record.laps.append(SimulatedLap(**lap_data))
        record.cars.append(car_record)

    db.add(record)
    db.commit()
    db.refresh(record)
    result["simulation_id"] = record.id
    return RaceSimulationResponse.model_validate(result)


def _simulation_response(record: RaceSimulation) -> RaceSimulationResponse:
    cars = []
    for car in record.cars:
        cars.append(
            CarResult(
                name=car.name,
                pace_delta_seconds=car.pace_delta_seconds,
                finishing_position=car.finishing_position,
                total_time_seconds=car.total_time_seconds,
                pit_laps=[
                    stint.pit_lap_after
                    for stint in car.stints
                    if stint.pit_lap_after is not None
                ],
                compounds=[stint.tire_compound for stint in car.stints],
                laps=[
                    LapResult(
                        lap_number=lap.lap_number,
                        lap_time_seconds=lap.lap_time_seconds,
                        tire_compound=lap.tire_compound,
                        tire_age_laps=lap.tire_age_laps,
                        pit_stop=lap.pit_stop,
                        position=lap.position,
                    )
                    for lap in car.laps
                ],
            )
        )

    return RaceSimulationResponse(
        simulation_id=record.id,
        scenario_name=record.scenario_name,
        race_laps=record.race_laps,
        random_seed=record.random_seed,
        safety_car_laps=[
            event.lap_number for event in record.events if event.event_type == "safety_car"
        ],
        rain_laps=[event.lap_number for event in record.events if event.event_type == "rain"],
        cars=cars,
        model_description=MODEL_DESCRIPTION,
    )


@router.get("/races/history", response_model=list[RaceSummary])
def race_history(db: Session = Depends(get_db)) -> list[RaceSummary]:
    records = db.scalars(
        select(RaceSimulation)
        .options(selectinload(RaceSimulation.cars))
        .order_by(RaceSimulation.created_at.desc())
        .limit(20)
    ).all()
    summaries = []
    for record in records:
        winner = min(record.cars, key=lambda car: car.finishing_position)
        created_at = record.created_at
        if created_at.tzinfo is None:
            # SQLite does not retain timezone metadata, but values are written in UTC.
            created_at = created_at.replace(tzinfo=timezone.utc)
        summaries.append(
            RaceSummary(
                simulation_id=record.id,
                scenario_name=record.scenario_name,
                created_at=created_at.isoformat(),
                race_laps=record.race_laps,
                winner_name=winner.name,
                winner_time_seconds=winner.total_time_seconds,
            )
        )
    return summaries


@router.get("/races/{simulation_id}", response_model=RaceSimulationResponse)
def get_race(simulation_id: int, db: Session = Depends(get_db)) -> RaceSimulationResponse:
    record = db.scalar(
        select(RaceSimulation)
        .where(RaceSimulation.id == simulation_id)
        .options(
            selectinload(RaceSimulation.cars).selectinload(SimulatedCar.laps),
            selectinload(RaceSimulation.cars).selectinload(SimulatedCar.stints),
            selectinload(RaceSimulation.events),
        )
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Simulation not found.")
    return _simulation_response(record)
