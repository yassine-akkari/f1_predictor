import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { environment } from '../environments/environment';

export type Compound = 'SOFT' | 'MEDIUM' | 'HARD';

export interface StrategyPlan {
  pit_laps: number[];
  compounds: Compound[];
  stint_lengths: number[];
  expected_total_seconds: number;
  estimated_uncertainty_seconds: number;
  risk_adjusted_seconds: number;
  modeled_risk: 'low' | 'moderate' | 'high';
}

export interface StrategyRequest {
  scenario_name: string;
  race_laps: number;
  base_lap_seconds: number;
  pit_loss_seconds: number;
  max_stops: number;
  min_stint_laps: number;
  risk_aversion: number;
  available_compounds: Compound[];
}

export interface StrategyResponse {
  scenario_name: string;
  classification: 'simulated';
  model_description: string;
  best: StrategyPlan;
  alternatives: StrategyPlan[];
  evaluated_strategy_count: number;
  assumptions: string[];
}

export interface CarPlanInput {
  name: string;
  pace_delta_seconds: number;
  pit_laps: number[];
  compounds: Compound[];
}

export interface RaceSimulationRequest {
  scenario_name: string;
  race_laps: number;
  base_lap_seconds: number;
  pit_loss_seconds: number;
  random_seed: number;
  cars: CarPlanInput[];
  safety_car_laps: number[];
  rain_laps: number[];
}

export interface LapResult {
  lap_number: number;
  lap_time_seconds: number;
  tire_compound: Compound;
  tire_age_laps: number;
  pit_stop: boolean;
  position: number;
}

export interface CarResult {
  name: string;
  pace_delta_seconds: number;
  finishing_position: number;
  total_time_seconds: number;
  pit_laps: number[];
  compounds: Compound[];
  laps: LapResult[];
}

export interface RaceSimulationResponse {
  simulation_id: number;
  scenario_name: string;
  classification: 'simulated';
  model_description: string;
  race_laps: number;
  random_seed: number;
  safety_car_laps: number[];
  rain_laps: number[];
  cars: CarResult[];
}

export interface RaceSummary {
  simulation_id: number;
  scenario_name: string;
  created_at: string;
  race_laps: number;
  winner_name: string;
  winner_time_seconds: number;
  classification: 'simulated';
}

export interface DataImportSummary {
  source_name: string;
  source_reference: string;
  source_filename?: string | null;
  row_count: number;
  earliest_year: number | null;
  latest_year: number | null;
  imported_at: string;
}

export interface DataSourcesResponse {
  sources: Array<{
    key: string;
    name: string;
    reference: string;
    available: boolean;
    classification: string;
    description: string;
    authentication: string;
  }>;
  imports: Record<string, DataImportSummary>;
}

export interface ArchiveImportResponse {
  provider: string;
  source_name: string;
  classification: string;
  row_count: number;
  earliest_year: number | null;
  latest_year: number | null;
  table_counts: Record<string, number>;
  imported_at: string;
}

export interface HistoricalRace {
  race_id: number;
  year: number;
  round: number;
  name: string;
  date: string | null;
  country: string | null;
  result_count: number;
  lap_count: number;
}

export interface HistoricalRaceDetail {
  classification: 'historical';
  source: string;
  source_reference: string;
  race: {
    race_id: number;
    year: number;
    round: number;
    name: string;
    date: string | null;
    circuit: string | null;
    country: string | null;
  };
  results: Array<{
    position: number;
    driver: string;
    driver_code: string | null;
    constructor: string;
    grid: number | null;
    points: number;
    laps: number;
    total_time: string | null;
    fastest_lap_time: string | null;
  }>;
  lap_times: Array<{
    driver: string;
    driver_code: string | null;
    lap: number;
    position: number | null;
    time: string | null;
    milliseconds: number | null;
  }>;
  pit_stops: Array<{
    driver: string;
    driver_code: string | null;
    stop: number;
    lap: number;
    duration_seconds: number | null;
  }>;
}

export interface ProviderSession {
  id: number;
  provider: 'openf1' | 'fastf1';
  external_key: string;
  year: number;
  meeting_name: string;
  session_name: string;
  session_date: string | null;
  lap_count: number;
  classification: string;
  imported_at: string;
}

export interface ProviderSessionDetail extends ProviderSession {
  laps: Array<{
    driver_number: string;
    driver_code: string | null;
    driver_name: string | null;
    lap_number: number;
    lap_time_seconds: number;
    position: number | null;
    compound: string | null;
    tyre_age: number | null;
    is_pit_out_lap: boolean;
  }>;
}

export interface LapTimeModelStatus {
  trained: boolean;
  device: string;
  gpu_available: boolean;
  message: string;
  source_name?: string;
  training_rows: number;
  source_sessions: number;
  trained_at: string | null;
  validation_mae_seconds: number | null;
  training_mae_seconds: number | null;
  baseline_mae_seconds: number | null;
  baseline_name: string | null;
  beats_baseline: boolean;
  improvement_over_baseline_percent: number | null;
  generalization_gap_seconds: number | null;
  rolling_cv_mae_seconds: number | null;
  rolling_cv_baseline_mae_seconds: number | null;
  rolling_cv_years: number[];
  iteration_count: number | null;
  holdout_year: number | null;
  safe_weather_examples: number;
  safe_weather_groups: number;
  weather_coverage_pct: number | null;
  weather_coverage_by_year: Array<{
    year: number;
    examples: number;
    safe_weather_examples: number;
    safe_coverage_pct: number;
    linked_weather_groups: number;
  }>;
  identity_features_excluded: boolean;
  model_version: string | null;
}

export interface LapTimePredictionRequest {
  circuit_name: string;
  latitude: number;
  longitude: number;
  race_date: string;
  session_name: 'Race';
  weather_code: number | null;
  temperature_2m_min_c: number | null;
  temperature_2m_max_c: number | null;
  relative_humidity_2m_mean_pct: number | null;
  precipitation_sum_mm: number | null;
  wind_speed_10m_max_kmh: number | null;
  weather_prediction_safe: boolean;
  weather_source_name?: string;
  compound: PredictionCompound;
  tyre_age_laps: number;
  lap_number: number;
  total_laps: number;
  previous_lap_time_seconds: number;
  previous_3_lap_mean_seconds?: number | null;
  position?: number | null;
}

export interface LapTimePredictionResponse {
  predicted_lap_time_seconds: number;
  estimated_error_seconds: number | null;
  model_version: string;
  device: string;
  weather_prediction_safe: boolean;
  weather_source_name: string;
  circuit_name: string;
  race_date: string;
  lap_number: number;
  target_lap: number;
  total_laps: number;
  race_progress: number | null;
}

export type PredictionCompound = Compound | 'INTER' | 'INTERMEDIATE' | 'WET';

export interface WeatherLocation {
  id?: number | string | null;
  name: string;
  location: string | null;
  country: string | null;
  latitude: number;
  longitude: number;
  timezone: string | null;
}

export interface WeatherLocationSearchResponse {
  locations: WeatherLocation[];
}

export interface WeatherConditionsResponse {
  available: boolean;
  date: string;
  source_name: string;
  classification: string;
  prediction_safe: boolean;
  weather_code: number | null;
  temperature_2m_min_c: number | null;
  temperature_2m_max_c: number | null;
  relative_humidity_2m_mean_pct: number | null;
  precipitation_sum_mm: number | null;
  wind_speed_10m_max_kmh: number | null;
  location: {
    name: string | null;
    country: string | null;
    latitude: number;
    longitude: number;
    timezone: string | null;
  };
}

export interface OpenF1Session {
  session_key: number;
  year: number;
  meeting_name?: string;
  session_name: string;
  circuit_short_name?: string;
  country_name?: string;
  date_start?: string;
}

export interface FastF1Event {
  round: number;
  event_name: string;
  country: string;
  location: string;
  sessions: Array<{ name: string; identifier: string }>;
}

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = environment.apiBaseUrl;

  optimize(request: StrategyRequest): Observable<StrategyResponse> {
    return this.http.post<StrategyResponse>(this.baseUrl + '/strategy/optimize', request);
  }

  simulate(request: RaceSimulationRequest): Observable<RaceSimulationResponse> {
    return this.http.post<RaceSimulationResponse>(this.baseUrl + '/races/simulate', request);
  }

  history(): Observable<RaceSummary[]> {
    return this.http.get<RaceSummary[]>(this.baseUrl + '/races/history');
  }

  race(simulationId: number): Observable<RaceSimulationResponse> {
    return this.http.get<RaceSimulationResponse>(this.baseUrl + '/races/' + simulationId);
  }

  dataSources(): Observable<DataSourcesResponse> {
    return this.http.get<DataSourcesResponse>(this.baseUrl + '/data/sources');
  }

  importArchive(file: File): Observable<ArchiveImportResponse> {
    const filename = encodeURIComponent(file.name);
    return this.http.post<ArchiveImportResponse>(
      this.baseUrl + '/data/archive/import?filename=' + filename,
      file,
      { headers: { 'Content-Type': 'application/zip' } },
    );
  }

  historicalRaces(year?: number): Observable<{ classification: string; total: number; races: HistoricalRace[] }> {
    const query = year ? '?year=' + year : '';
    return this.http.get<{ classification: string; total: number; races: HistoricalRace[] }>(
      this.baseUrl + '/data/archive/races' + query,
    );
  }

  historicalRace(raceId: number): Observable<HistoricalRaceDetail> {
    return this.http.get<HistoricalRaceDetail>(this.baseUrl + '/data/archive/races/' + raceId);
  }

  providerSessions(): Observable<ProviderSession[]> {
    return this.http.get<ProviderSession[]>(this.baseUrl + '/data/sessions');
  }

  providerSession(sessionId: number): Observable<ProviderSessionDetail> {
    return this.http.get<ProviderSessionDetail>(this.baseUrl + '/data/sessions/' + sessionId);
  }

  lapTimeModelStatus(): Observable<LapTimeModelStatus> {
    return this.http.get<LapTimeModelStatus>(this.baseUrl + '/model/status');
  }

  trainLapTimeModel(): Observable<LapTimeModelStatus> {
    return this.http.post<LapTimeModelStatus>(this.baseUrl + '/model/train', {});
  }

  predictNextLap(request: LapTimePredictionRequest): Observable<LapTimePredictionResponse> {
    return this.http.post<LapTimePredictionResponse>(this.baseUrl + '/model/predict', request);
  }

  searchWeatherLocations(query: string): Observable<WeatherLocationSearchResponse> {
    return this.http.get<WeatherLocationSearchResponse>(
      this.baseUrl + '/weather/locations?q=' + encodeURIComponent(query),
    );
  }

  weatherConditions(location: WeatherLocation, date: string): Observable<WeatherConditionsResponse> {
    const query = new URLSearchParams({
      latitude: String(location.latitude),
      longitude: String(location.longitude),
      date,
      timezone: location.timezone || 'auto',
      location_name: location.name,
      country: location.country || '',
    });
    return this.http.get<WeatherConditionsResponse>(this.baseUrl + '/weather/conditions?' + query.toString());
  }

  openF1Sessions(year: number): Observable<OpenF1Session[]> {
    return this.http.get<OpenF1Session[]>(this.baseUrl + '/data/openf1/sessions?year=' + year);
  }

  importOpenF1(sessionKey: number): Observable<Record<string, unknown>> {
    return this.http.post<Record<string, unknown>>(
      this.baseUrl + '/data/openf1/sessions/' + sessionKey + '/import',
      {},
    );
  }

  fastF1Schedule(year: number): Observable<FastF1Event[]> {
    return this.http.get<FastF1Event[]>(this.baseUrl + '/data/fastf1/schedule?year=' + year);
  }

  importFastF1(request: { year: number; round: number; session: string }): Observable<Record<string, unknown>> {
    return this.http.post<Record<string, unknown>>(this.baseUrl + '/data/fastf1/import', request);
  }
}
