from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class RaceSimulation(Base):
    __tablename__ = "race_simulations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scenario_name: Mapped[str] = mapped_column(String(80), nullable=False)
    classification: Mapped[str] = mapped_column(String(16), nullable=False, default="simulated")
    race_laps: Mapped[int] = mapped_column(Integer, nullable=False)
    random_seed: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    cars: Mapped[list["SimulatedCar"]] = relationship(
        back_populates="simulation",
        cascade="all, delete-orphan",
        order_by="SimulatedCar.finishing_position",
    )
    events: Mapped[list["SimulatedEvent"]] = relationship(
        back_populates="simulation",
        cascade="all, delete-orphan",
        order_by="SimulatedEvent.lap_number",
    )


class SimulatedCar(Base):
    __tablename__ = "simulated_cars"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    simulation_id: Mapped[int] = mapped_column(
        ForeignKey("race_simulations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(40), nullable=False)
    pace_delta_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    finishing_position: Mapped[int] = mapped_column(Integer, nullable=False)
    total_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    simulation: Mapped[RaceSimulation] = relationship(back_populates="cars")
    stints: Mapped[list["SimulatedStint"]] = relationship(
        back_populates="car",
        cascade="all, delete-orphan",
        order_by="SimulatedStint.stint_number",
    )
    laps: Mapped[list["SimulatedLap"]] = relationship(
        back_populates="car",
        cascade="all, delete-orphan",
        order_by="SimulatedLap.lap_number",
    )


class SimulatedLap(Base):
    __tablename__ = "simulated_laps"
    __table_args__ = (
        UniqueConstraint("car_id", "lap_number", name="uq_simulated_lap_car_number"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    car_id: Mapped[int] = mapped_column(
        ForeignKey("simulated_cars.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    lap_number: Mapped[int] = mapped_column(Integer, nullable=False)
    lap_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    tire_compound: Mapped[str] = mapped_column(String(8), nullable=False)
    tire_age_laps: Mapped[int] = mapped_column(Integer, nullable=False)
    pit_stop: Mapped[bool] = mapped_column(nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)

    car: Mapped[SimulatedCar] = relationship(back_populates="laps")


class SimulatedStint(Base):
    __tablename__ = "simulated_stints"
    __table_args__ = (
        UniqueConstraint("car_id", "stint_number", name="uq_simulated_stint_car_number"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    car_id: Mapped[int] = mapped_column(
        ForeignKey("simulated_cars.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stint_number: Mapped[int] = mapped_column(Integer, nullable=False)
    tire_compound: Mapped[str] = mapped_column(String(8), nullable=False)
    pit_lap_after: Mapped[int | None] = mapped_column(Integer, nullable=True)

    car: Mapped[SimulatedCar] = relationship(back_populates="stints")


class SimulatedEvent(Base):
    __tablename__ = "simulated_events"
    __table_args__ = (
        UniqueConstraint(
            "simulation_id",
            "event_type",
            "lap_number",
            name="uq_simulated_event_type_lap",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    simulation_id: Mapped[int] = mapped_column(
        ForeignKey("race_simulations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(24), nullable=False)
    lap_number: Mapped[int] = mapped_column(Integer, nullable=False)

    simulation: Mapped[RaceSimulation] = relationship(back_populates="events")


class DataImport(Base):
    """Latest import state for each external historical data provider."""

    __tablename__ = "data_imports"

    provider: Mapped[str] = mapped_column(String(32), primary_key=True)
    source_name: Mapped[str] = mapped_column(String(120), nullable=False)
    source_reference: Mapped[str] = mapped_column(String(500), nullable=False)
    source_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    earliest_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latest_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class HistoricalCircuit(Base):
    __tablename__ = "historical_circuits"

    circuit_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    location: Mapped[str | None] = mapped_column(String(100), nullable=True)
    country: Mapped[str | None] = mapped_column(String(100), nullable=True)


class HistoricalConstructor(Base):
    __tablename__ = "historical_constructors"

    constructor_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    nationality: Mapped[str | None] = mapped_column(String(100), nullable=True)


class HistoricalDriver(Base):
    __tablename__ = "historical_drivers"

    driver_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str | None] = mapped_column(String(12), nullable=True)
    forename: Mapped[str] = mapped_column(String(100), nullable=False)
    surname: Mapped[str] = mapped_column(String(100), nullable=False)
    nationality: Mapped[str | None] = mapped_column(String(100), nullable=True)


class HistoricalRace(Base):
    __tablename__ = "historical_races"

    race_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    round: Mapped[int] = mapped_column(Integer, nullable=False)
    circuit_id: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    date: Mapped[str | None] = mapped_column(String(32), nullable=True)


class HistoricalResult(Base):
    __tablename__ = "historical_results"

    result_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    race_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    driver_id: Mapped[int] = mapped_column(Integer, nullable=False)
    constructor_id: Mapped[int] = mapped_column(Integer, nullable=False)
    grid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    position: Mapped[str | None] = mapped_column(String(12), nullable=True)
    position_order: Mapped[int] = mapped_column(Integer, nullable=False)
    points: Mapped[float] = mapped_column(Float, nullable=False)
    laps: Mapped[int] = mapped_column(Integer, nullable=False)
    total_time: Mapped[str | None] = mapped_column(String(48), nullable=True)
    milliseconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fastest_lap: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fastest_lap_time: Mapped[str | None] = mapped_column(String(32), nullable=True)


class HistoricalLap(Base):
    __tablename__ = "historical_laps"
    __table_args__ = (
        UniqueConstraint("race_id", "driver_id", "lap_number", name="uq_historical_lap"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    race_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    driver_id: Mapped[int] = mapped_column(Integer, nullable=False)
    lap_number: Mapped[int] = mapped_column(Integer, nullable=False)
    position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lap_time: Mapped[str | None] = mapped_column(String(32), nullable=True)
    milliseconds: Mapped[int | None] = mapped_column(Integer, nullable=True)


class HistoricalPitStop(Base):
    __tablename__ = "historical_pit_stops"
    __table_args__ = (
        UniqueConstraint("race_id", "driver_id", "stop_number", name="uq_historical_pit_stop"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    race_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    driver_id: Mapped[int] = mapped_column(Integer, nullable=False)
    stop_number: Mapped[int] = mapped_column(Integer, nullable=False)
    lap_number: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_milliseconds: Mapped[int | None] = mapped_column(Integer, nullable=True)


class ProviderSession(Base):
    __tablename__ = "provider_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(16), nullable=False)
    external_key: Mapped[str] = mapped_column(String(80), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    meeting_name: Mapped[str] = mapped_column(String(160), nullable=False)
    session_name: Mapped[str] = mapped_column(String(80), nullable=False)
    session_date: Mapped[str | None] = mapped_column(String(48), nullable=True)
    lap_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    laps: Mapped[list["ProviderLap"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    __table_args__ = (
        UniqueConstraint("provider", "external_key", name="uq_provider_session_key"),
    )


class ProviderLap(Base):
    __tablename__ = "provider_laps"
    __table_args__ = (
        UniqueConstraint("session_id", "driver_number", "lap_number", name="uq_provider_lap"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("provider_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    driver_number: Mapped[str] = mapped_column(String(12), nullable=False)
    driver_code: Mapped[str | None] = mapped_column(String(12), nullable=True)
    driver_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    lap_number: Mapped[int] = mapped_column(Integer, nullable=False)
    lap_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    compound: Mapped[str | None] = mapped_column(String(24), nullable=True)
    tyre_age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_pit_out_lap: Mapped[bool] = mapped_column(nullable=False, default=False)

    session: Mapped[ProviderSession] = relationship(back_populates="laps")


class OpenMeteoGeocodeCache(Base):
    """Cached Open-Meteo geocoding results, keyed by normalized user query."""

    __tablename__ = "openmeteo_geocoding_cache"

    query_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    query: Mapped[str] = mapped_column(String(160), nullable=False)
    results_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class OpenMeteoDailyCache(Base):
    """One daily Open-Meteo forecast or observation for a coordinate/date pair."""

    __tablename__ = "openmeteo_daily_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    date: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    dataset_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    timezone_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    location_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    country: Mapped[str | None] = mapped_column(String(100), nullable=True)
    temperature_2m_min_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    temperature_2m_max_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    relative_humidity_2m_mean_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_sum_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_10m_max_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    weather_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    classification: Mapped[str] = mapped_column(String(32), nullable=False)
    available: Mapped[bool] = mapped_column(nullable=False, default=False)
    prediction_safe: Mapped[bool] = mapped_column(nullable=False, default=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class HistoricalRaceWeather(Base):
    """Associate a RaceData race with its cached weather for the event date."""

    __tablename__ = "historical_race_weather"

    race_id: Mapped[int] = mapped_column(
        ForeignKey("historical_races.race_id", ondelete="CASCADE"), primary_key=True
    )
    weather_cache_key: Mapped[str] = mapped_column(
        ForeignKey("openmeteo_daily_cache.cache_key", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    location_query: Mapped[str] = mapped_column(String(200), nullable=False)
    associated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    weather: Mapped[OpenMeteoDailyCache] = relationship()
