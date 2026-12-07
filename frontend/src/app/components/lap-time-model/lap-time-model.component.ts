import { ChangeDetectorRef, Component, OnInit, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpErrorResponse } from '@angular/common/http';
import { finalize } from 'rxjs';
import {
  ApiService,
  LapTimeModelStatus,
  LapTimePredictionRequest,
  LapTimePredictionResponse,
  WeatherConditionsResponse,
  WeatherLocation,
  PredictionCompound,
} from '../../api.service';

type WeatherLookupState = 'idle' | 'loading' | 'ready' | 'unavailable';

interface WeatherInput {
  weather_code: number | null;
  temperature_2m_min_c: number | null;
  temperature_2m_max_c: number | null;
  relative_humidity_2m_mean_pct: number | null;
  precipitation_sum_mm: number | null;
  wind_speed_10m_max_kmh: number | null;
}

function todayAsLocalDate(): string {
  const date = new Date();
  date.setMinutes(date.getMinutes() - date.getTimezoneOffset());
  return date.toISOString().slice(0, 10);
}

@Component({
  selector: 'f1-lap-time-model',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './lap-time-model.component.html',
  styleUrl: './lap-time-model.component.css',
})
export class LapTimeModelComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly changeDetector = inject(ChangeDetectorRef);

  status: LapTimeModelStatus | null = null;
  prediction: LapTimePredictionResponse | null = null;
  loadingStatus = false;
  training = false;
  predicting = false;
  message = '';
  messageIsError = false;

  locationQuery = '';
  locationResults: WeatherLocation[] = [];
  selectedLocation: WeatherLocation | null = null;
  searchingLocations = false;
  locationMessage = '';
  raceDate = todayAsLocalDate();

  weatherState: WeatherLookupState = 'idle';
  weatherConditions: WeatherConditionsResponse | null = null;
  weatherLookupMessage = '';
  manualWeather: WeatherInput = this.emptyManualWeather();

  compound: PredictionCompound = 'MEDIUM';
  tyreAgeLaps: number | null = null;
  lapNumber: number | null = null;
  totalLaps: number | null = null;
  previousLapTimeSeconds: number | null = null;
  recentLapAverageSeconds: number | null = null;
  position: number | null = null;

  ngOnInit(): void {
    this.refreshStatus();
  }

  refreshStatus(): void {
    this.loadingStatus = true;
    this.api.lapTimeModelStatus()
      .pipe(finalize(() => this.notifyChange()))
      .subscribe({
        next: (status) => {
          this.status = status;
          this.loadingStatus = false;
          this.notifyChange();
        },
        error: (error: unknown) => {
          this.loadingStatus = false;
          this.showError(error, 'Model status could not be loaded. Check that the API is running.');
        },
      });
  }

  searchLocations(): void {
    const query = this.locationQuery.trim();
    if (query.length < 2 || this.searchingLocations) return;
    this.searchingLocations = true;
    this.locationMessage = '';
    this.locationResults = [];
    this.api.searchWeatherLocations(query)
      .pipe(finalize(() => {
        this.searchingLocations = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (response) => {
          this.locationResults = response.locations;
          this.locationMessage = response.locations.length ? '' : 'No locations found. Try a circuit name, city, or country.';
          this.notifyChange();
        },
        error: (error: unknown) => {
          this.locationMessage = this.errorDetail(error, 'Location search is unavailable. Check that the API is running.');
          this.notifyChange();
        },
      });
  }

  chooseLocation(location: WeatherLocation): void {
    this.selectedLocation = location;
    this.locationQuery = [location.name, location.location, location.country].filter(Boolean).join(', ');
    this.locationResults = [];
    this.locationMessage = '';
    this.resetWeather();
    this.prediction = null;
  }

  onRaceDateChange(date: string): void {
    this.raceDate = date;
    this.resetWeather();
    this.prediction = null;
  }

  loadWeather(): void {
    if (!this.selectedLocation || !this.raceDate || this.weatherState === 'loading') return;
    this.weatherState = 'loading';
    this.weatherConditions = null;
    this.weatherLookupMessage = '';
    this.manualWeather = this.emptyManualWeather();
    this.prediction = null;
    this.api.weatherConditions(this.selectedLocation, this.raceDate)
      .pipe(finalize(() => this.notifyChange()))
      .subscribe({
        next: (weather) => {
          this.weatherConditions = weather;
          this.weatherState = 'ready';
          this.weatherLookupMessage = !weather.available
            ? 'No weather values were available for this date. Enter a pre-race forecast to continue.'
            : weather.prediction_safe
              ? 'Forecast-safe weather is ready for this date.'
              : 'Open-Meteo has observed weather for this past date. It is shown for context and cannot be used as a pre-race model input.';
          this.notifyChange();
        },
        error: (error: unknown) => {
          this.weatherState = 'unavailable';
          this.weatherLookupMessage = this.errorDetail(error, 'Weather could not be loaded for this location and date.');
          this.notifyChange();
        },
      });
  }

  get showManualWeather(): boolean {
    return this.weatherState === 'unavailable' || (this.weatherState === 'ready' && this.weatherConditions?.prediction_safe === false);
  }

  get manualWeatherComplete(): boolean {
    const weather = this.manualWeather;
    const valuesAreFinite = Object.values(weather).every((value) => value !== null && Number.isFinite(value));
    return valuesAreFinite
      && weather.weather_code !== null
      && weather.temperature_2m_min_c !== null
      && weather.temperature_2m_max_c !== null
      && weather.temperature_2m_min_c <= weather.temperature_2m_max_c
      && weather.temperature_2m_min_c >= -30
      && weather.temperature_2m_max_c <= 60
      && weather.relative_humidity_2m_mean_pct !== null
      && weather.relative_humidity_2m_mean_pct >= 0
      && weather.relative_humidity_2m_mean_pct <= 100
      && weather.precipitation_sum_mm !== null
      && weather.precipitation_sum_mm >= 0
      && weather.precipitation_sum_mm <= 500
      && weather.wind_speed_10m_max_kmh !== null
      && weather.wind_speed_10m_max_kmh >= 0
      && weather.wind_speed_10m_max_kmh <= 400;
  }

  get weatherForPrediction(): WeatherInput | null {
    if (this.weatherState === 'ready' && this.weatherConditions?.prediction_safe) {
      return {
        weather_code: this.weatherConditions.weather_code,
        temperature_2m_min_c: this.weatherConditions.temperature_2m_min_c,
        temperature_2m_max_c: this.weatherConditions.temperature_2m_max_c,
        relative_humidity_2m_mean_pct: this.weatherConditions.relative_humidity_2m_mean_pct,
        precipitation_sum_mm: this.weatherConditions.precipitation_sum_mm,
        wind_speed_10m_max_kmh: this.weatherConditions.wind_speed_10m_max_kmh,
      };
    }
    return this.showManualWeather && this.manualWeatherComplete ? { ...this.manualWeather } : null;
  }

  get weatherSourceName(): string {
    if (this.weatherState === 'ready' && this.weatherConditions?.prediction_safe) {
      return this.weatherConditions.source_name;
    }
    return this.weatherForPrediction ? 'User-supplied forecast' : '';
  }

  get canPredict(): boolean {
    return Boolean(
      this.status?.trained
      && this.selectedLocation
      && this.raceDate
      && this.weatherForPrediction
      && this.compound
      && this.isPositiveInteger(this.tyreAgeLaps)
      && (this.tyreAgeLaps ?? Infinity) <= 100
      && this.isPositiveInteger(this.lapNumber)
      && this.isPositiveInteger(this.totalLaps)
      && (this.totalLaps ?? 0) >= 5
      && (this.totalLaps ?? Infinity) <= 100
      && (this.lapNumber ?? Infinity) < (this.totalLaps ?? 0)
      && this.isLapTime(this.previousLapTimeSeconds)
      && (this.recentLapAverageSeconds === null || this.isLapTime(this.recentLapAverageSeconds))
      && (this.position === null || this.isPositiveInteger(this.position))
      && (this.position === null || this.position <= 30)
      && !this.predicting,
    );
  }

  get validationMaeLabel(): string {
    const value = this.status?.validation_mae_seconds;
    return value === null || value === undefined ? '—' : `${value.toFixed(3)}s`;
  }

  get baselineMaeLabel(): string {
    const value = this.status?.baseline_mae_seconds;
    if (value === null || value === undefined) return '—';
    const name = this.status?.baseline_name?.replaceAll('-', ' ') ?? 'baseline';
    return `${name}: ${value.toFixed(3)}s`;
  }

  get generalizationGapLabel(): string {
    const value = this.status?.generalization_gap_seconds;
    if (value === null || value === undefined) return '—';
    return `${value > 0 ? '+' : ''}${value.toFixed(3)}s`;
  }

  get rollingCvLabel(): string {
    const modelMae = this.status?.rolling_cv_mae_seconds;
    const baselineMae = this.status?.rolling_cv_baseline_mae_seconds;
    const years = this.status?.rolling_cv_years ?? [];
    if (modelMae === null || modelMae === undefined || baselineMae === null || baselineMae === undefined || !years.length) {
      return '—';
    }
    return `${years[0]}–${years[years.length - 1]} · ${modelMae.toFixed(3)}s / ${baselineMae.toFixed(3)}s`;
  }

  get weatherCoverageLabel(): string {
    const value = this.status?.weather_coverage_pct;
    if (value === null || value === undefined) return 'Not trained yet';
    return `${value.toFixed(1)}% · ${(this.status?.safe_weather_groups ?? 0).toLocaleString()} races/sessions`;
  }

  get weatherConditionName(): string {
    return this.describeWeatherCode(this.weatherConditions?.weather_code ?? null);
  }

  get weatherDateLabel(): string {
    return this.weatherConditions?.date ?? this.raceDate;
  }

  trainModel(): void {
    if (this.training) return;
    this.training = true;
    this.message = '';
    this.messageIsError = false;
    this.prediction = null;
    this.api.trainLapTimeModel()
      .pipe(finalize(() => {
        this.training = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (status) => {
          this.status = status;
          this.message = status.message || (status.trained ? 'Model training completed.' : 'The model is not ready yet.');
          this.messageIsError = !status.trained;
          this.notifyChange();
        },
        error: (error: unknown) => this.showError(error, 'Model training failed. Check the imported data and GPU setup.'),
      });
  }

  predict(): void {
    const weather = this.weatherForPrediction;
    if (!this.canPredict || !this.selectedLocation || !weather) return;
    this.predicting = true;
    this.message = '';
    this.messageIsError = false;
    this.prediction = null;

    const request: LapTimePredictionRequest = {
      circuit_name: this.selectedLocation.name,
      latitude: this.selectedLocation.latitude,
      longitude: this.selectedLocation.longitude,
      race_date: this.raceDate,
      session_name: 'Race',
      ...weather,
      weather_prediction_safe: true,
      weather_source_name: this.weatherSourceName,
      compound: this.compound,
      tyre_age_laps: this.tyreAgeLaps as number,
      lap_number: this.lapNumber as number,
      total_laps: this.totalLaps as number,
      previous_lap_time_seconds: this.previousLapTimeSeconds as number,
    };
    if (this.recentLapAverageSeconds !== null) request.previous_3_lap_mean_seconds = this.recentLapAverageSeconds;
    if (this.position !== null) request.position = this.position;

    this.api.predictNextLap(request)
      .pipe(finalize(() => {
        this.predicting = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (prediction) => {
          this.prediction = prediction;
          this.notifyChange();
        },
        error: (error: unknown) => this.showError(error, 'A lap-time estimate could not be generated. Check the model and input values.'),
      });
  }

  clearPrediction(): void {
    this.prediction = null;
  }

  private resetWeather(): void {
    this.weatherState = 'idle';
    this.weatherConditions = null;
    this.weatherLookupMessage = '';
    this.manualWeather = this.emptyManualWeather();
  }

  private emptyManualWeather(): WeatherInput {
    return {
      weather_code: null,
      temperature_2m_min_c: null,
      temperature_2m_max_c: null,
      relative_humidity_2m_mean_pct: null,
      precipitation_sum_mm: null,
      wind_speed_10m_max_kmh: null,
    };
  }

  private describeWeatherCode(code: number | null): string {
    if (code === null) return 'Weather conditions';
    if (code === 0) return 'Clear';
    if (code === 1) return 'Mostly clear';
    if (code === 2) return 'Partly cloudy';
    if (code === 3) return 'Overcast';
    if (code === 45 || code === 48) return 'Fog';
    if (code >= 51 && code <= 57) return 'Drizzle';
    if (code >= 61 && code <= 67) return 'Rain';
    if (code >= 71 && code <= 77) return 'Snow';
    if (code >= 80 && code <= 82) return 'Rain showers';
    if (code >= 85 && code <= 86) return 'Snow showers';
    if (code >= 95) return 'Thunderstorm';
    return 'Variable conditions';
  }

  private isPositiveInteger(value: number | null): boolean {
    return value !== null && Number.isInteger(value) && value > 0;
  }

  private isLapTime(value: number | null): boolean {
    return value !== null && Number.isFinite(value) && value >= 50 && value <= 200;
  }

  private errorDetail(error: unknown, fallback: string): string {
    const detail = error instanceof HttpErrorResponse ? error.error?.detail : null;
    return typeof detail === 'string' ? detail : fallback;
  }

  private showError(error: unknown, fallback: string): void {
    this.message = this.errorDetail(error, fallback);
    this.messageIsError = true;
    this.notifyChange();
  }

  private notifyChange(): void {
    this.changeDetector.markForCheck();
  }
}
