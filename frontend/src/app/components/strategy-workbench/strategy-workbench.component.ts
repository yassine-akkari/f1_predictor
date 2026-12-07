import { CommonModule } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectorRef, Component, EventEmitter, Output, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs';
import {
  ApiService,
  Compound,
  RaceSimulationResponse,
  StrategyPlan,
  StrategyRequest,
  StrategyResponse,
} from '../../api.service';

interface CompoundOption {
  value: Compound;
  label: string;
  color: string;
  selected: boolean;
}

@Component({
  selector: 'f1-strategy-workbench',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './strategy-workbench.component.html',
  styleUrl: './strategy-workbench.component.css',
})
export class StrategyWorkbenchComponent {
  private readonly api = inject(ApiService);
  private readonly changeDetector = inject(ChangeDetectorRef);

  @Output() raceCreated = new EventEmitter<RaceSimulationResponse>();
  @Output() raceCleared = new EventEmitter<void>();
  @Output() errorChanged = new EventEmitter<string>();

  scenarioName = 'Illustrative dry race';
  raceLaps = 57;
  baseLapSeconds = 92;
  pitLossSeconds = 22;
  maxStops = 2;
  minStintLaps = 5;
  riskAversion = 0.5;
  randomSeed = 42;
  safetyCarLap: number | null = null;
  rainLap: number | null = null;

  compoundOptions: CompoundOption[] = [
    { value: 'SOFT', label: 'Soft', color: '#ff5667', selected: true },
    { value: 'MEDIUM', label: 'Medium', color: '#f0bd55', selected: true },
    { value: 'HARD', label: 'Hard', color: '#e8edf2', selected: true },
  ];

  loadingStrategy = false;
  loadingRace = false;
  strategy: StrategyResponse | null = null;
  selectedPlan: StrategyPlan | null = null;
  private optimizedInputKey = '';

  get selectedCompounds(): Compound[] {
    return this.compoundOptions.filter((option) => option.selected).map((option) => option.value);
  }

  get planMatchesInputs(): boolean {
    return this.strategy !== null && this.optimizedInputKey === JSON.stringify(this.currentStrategyRequest());
  }

  optimize(): void {
    this.errorChanged.emit('');
    this.raceCleared.emit();
    this.strategy = null;
    this.selectedPlan = null;
    this.optimizedInputKey = '';
    this.loadingStrategy = true;
    const request = this.currentStrategyRequest();
    this.api.optimize(request)
      .pipe(finalize(() => {
        this.loadingStrategy = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (response) => {
          this.strategy = response;
          this.selectedPlan = response.best;
          this.optimizedInputKey = JSON.stringify(request);
          this.notifyChange();
        },
        error: (error: unknown) => this.emitError(error),
      });
  }

  private currentStrategyRequest(): StrategyRequest {
    return {
      scenario_name: this.scenarioName,
      race_laps: this.raceLaps,
      base_lap_seconds: this.baseLapSeconds,
      pit_loss_seconds: this.pitLossSeconds,
      max_stops: this.maxStops,
      min_stint_laps: this.minStintLaps,
      risk_aversion: this.riskAversion,
      available_compounds: this.selectedCompounds,
    };
  }

  choosePlan(plan: StrategyPlan): void {
    this.selectedPlan = plan;
    this.raceCleared.emit();
  }

  simulate(): void {
    if (!this.strategy || !this.selectedPlan || !this.planMatchesInputs) {
      if (this.strategy && !this.planMatchesInputs) {
        this.errorChanged.emit('Race assumptions changed. Re-optimize the strategy before simulating.');
      }
      return;
    }
    this.errorChanged.emit('');
    this.loadingRace = true;

    const candidates = [this.selectedPlan, ...this.strategy.alternatives];
    const plans = [
      candidates[0],
      candidates[1] ?? candidates[0],
      candidates[2] ?? candidates[1] ?? candidates[0],
    ];
    const paceDeltas = [0, 0.24, 0.48];
    const names = ['Example Car A', 'Example Car B', 'Example Car C'];
    const cars = plans.map((plan, index) => ({
      name: names[index],
      pace_delta_seconds: paceDeltas[index],
      pit_laps: plan.pit_laps,
      compounds: plan.compounds,
    }));

    this.api.simulate({
      scenario_name: this.scenarioName,
      race_laps: this.raceLaps,
      base_lap_seconds: this.baseLapSeconds,
      pit_loss_seconds: this.pitLossSeconds,
      random_seed: this.randomSeed,
      cars,
      safety_car_laps: this.eventLaps(this.safetyCarLap),
      rain_laps: this.eventLaps(this.rainLap),
    })
      .pipe(finalize(() => {
        this.loadingRace = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (response) => this.raceCreated.emit(response),
        error: (error: unknown) => this.emitError(error),
      });
  }

  compoundColor(compound: Compound): string {
    return this.compoundOptions.find((option) => option.value === compound)?.color ?? '#9aa2ac';
  }

  formatSeconds(seconds: number): string {
    const minutes = Math.floor(seconds / 60);
    const remainder = (seconds % 60).toFixed(2).padStart(5, '0');
    return String(minutes) + ':' + remainder;
  }

  private eventLaps(value: number | null): number[] {
    return value !== null && Number.isInteger(Number(value)) ? [Number(value)] : [];
  }

  private emitError(error: unknown): void {
    if (error instanceof HttpErrorResponse) {
      if (error.status === 0) {
        this.errorChanged.emit('The API could not be reached. Check that it is running at localhost:8000.');
        return;
      }
      const detail: unknown = error.error?.detail;
      if (typeof detail === 'string') {
        this.errorChanged.emit(detail);
      } else if (Array.isArray(detail)) {
        this.errorChanged.emit(detail.map((item: { msg?: string }) => item.msg ?? 'Invalid request value').join('; '));
      } else {
        this.errorChanged.emit('The API request failed with status ' + error.status + '.');
      }
      return;
    }
    this.errorChanged.emit('The request could not be completed.');
  }

  private notifyChange(): void {
    this.changeDetector.markForCheck();
  }
}
