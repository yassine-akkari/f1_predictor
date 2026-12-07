from __future__ import annotations

import random

from app.schemas import RaceSimulationRequest, RaceSimulationResponse
from app.services.strategy_optimizer import COMPOUND_MODEL, MODEL_DESCRIPTION


def simulate_race(request: RaceSimulationRequest) -> dict:
    """Run a seeded lap-by-lap simulation with explicit modeled events."""
    rng = random.Random(request.random_seed)
    running = []

    for car in request.cars:
        compound_index = 0
        tire_age = 0
        elapsed = 0.0
        laps = []

        for lap_number in range(1, request.race_laps + 1):
            if lap_number > 1 and lap_number - 1 in car.pit_laps:
                compound_index += 1
                tire_age = 0

            compound = car.compounds[compound_index]
            pace_offset, degradation, _ = COMPOUND_MODEL[compound]
            tire_loss = degradation * tire_age
            rain = lap_number in request.rain_laps
            safety_car = lap_number in request.safety_car_laps
            noise = rng.gauss(0, 0.75 if rain else 0.2)
            event_loss = (request.base_lap_seconds * 0.18 if safety_car else 0.0)
            event_loss += rng.uniform(3.0, 6.0) if rain else 0.0
            pit_stop = lap_number in car.pit_laps
            pit_loss = request.pit_loss_seconds * (0.4 if safety_car else 1.0) if pit_stop else 0.0
            lap_time = (
                request.base_lap_seconds
                + car.pace_delta_seconds
                + pace_offset
                + tire_loss
                + event_loss
                + noise
                + pit_loss
            )
            elapsed += lap_time
            laps.append(
                {
                    "lap_number": lap_number,
                    "lap_time_seconds": round(lap_time, 3),
                    "tire_compound": compound,
                    "tire_age_laps": tire_age,
                    "pit_stop": pit_stop,
                    "position": 0,
                }
            )
            tire_age += 1

        running.append(
            {
                "name": car.name,
                "pace_delta_seconds": car.pace_delta_seconds,
                "pit_laps": list(car.pit_laps),
                "compounds": list(car.compounds),
                "total_time_seconds": round(elapsed, 3),
                "laps": laps,
            }
        )

    # Rank cars after each lap so replay positions are derived from simulation
    # times, rather than being pre-filled demo data.
    for lap_index in range(request.race_laps):
        ranked = sorted(
            running,
            key=lambda car: sum(lap["lap_time_seconds"] for lap in car["laps"][: lap_index + 1]),
        )
        for position, car in enumerate(ranked, start=1):
            car["laps"][lap_index]["position"] = position

    running.sort(key=lambda car: car["total_time_seconds"])
    for finishing_position, car in enumerate(running, start=1):
        car["finishing_position"] = finishing_position

    return {
        "scenario_name": request.scenario_name,
        "classification": "simulated",
        "model_description": MODEL_DESCRIPTION,
        "race_laps": request.race_laps,
        "random_seed": request.random_seed,
        "safety_car_laps": list(request.safety_car_laps),
        "rain_laps": list(request.rain_laps),
        "cars": running,
    }
