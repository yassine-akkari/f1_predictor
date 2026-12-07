import { ChangeDetectorRef, Component, OnInit, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpErrorResponse } from '@angular/common/http';
import { finalize } from 'rxjs';
import {
  ApiService,
  LapTimeModelStatus,
  LapTimePredictionResponse,
  ProviderSession,
  ProviderSessionDetail,
} from '../../api.service';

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
  sessions: ProviderSession[] = [];
  sessionDetail: ProviderSessionDetail | null = null;
  selectedSessionId: number | null = null;
  selectedDriverCode = '';
  selectedBasedOnLap: number | null = null;
  prediction: LapTimePredictionResponse | null = null;
  loadingStatus = false;
  loadingSessions = false;
  training = false;
  predicting = false;
  message = '';
  messageIsError = false;

  ngOnInit(): void {
    this.refreshStatus();
    this.loadSessions();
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

  loadSessions(): void {
    this.loadingSessions = true;
    this.api.providerSessions()
      .pipe(finalize(() => this.notifyChange()))
      .subscribe({
        next: (sessions) => {
          this.sessions = sessions;
          this.loadingSessions = false;
          if (!this.selectedSessionId && sessions.length) {
            this.selectSession(sessions[0].id);
          }
          this.notifyChange();
        },
        error: () => {
          this.loadingSessions = false;
          this.notifyChange();
        },
      });
  }

  selectSession(sessionId: number | null): void {
    this.selectedSessionId = sessionId === null ? null : Number(sessionId);
    this.sessionDetail = null;
    this.selectedDriverCode = '';
    this.selectedBasedOnLap = null;
    this.prediction = null;
    this.message = '';
    if (this.selectedSessionId === null) {
      this.notifyChange();
      return;
    }

    this.api.providerSession(this.selectedSessionId).subscribe({
      next: (detail) => {
        this.sessionDetail = detail;
        this.selectedDriverCode = this.driverCodes[0] ?? '';
        this.selectLatestSourceLap();
        this.notifyChange();
      },
      error: (error: unknown) => this.showError(error, 'The selected session details could not be loaded.'),
    });
  }

  get driverCodes(): string[] {
    const codes = this.sessionDetail?.laps
      .map((lap) => lap.driver_code?.trim().toUpperCase())
      .filter((code): code is string => Boolean(code));
    return [...new Set(codes ?? [])].sort();
  }

  get sourceLapNumbers(): number[] {
    const driverCode = this.selectedDriverCode.trim().toUpperCase();
    if (!driverCode || !this.sessionDetail) return [];

    const measuredLaps = new Map<number, ProviderSessionDetail['laps'][number]>();
    for (const lap of this.sessionDetail.laps) {
      if (lap.driver_code?.trim().toUpperCase() !== driverCode) continue;
      if (!Number.isFinite(lap.lap_time_seconds) || lap.lap_time_seconds <= 0) continue;
      measuredLaps.set(lap.lap_number, lap);
    }

    return [...measuredLaps.values()]
      .filter((lap) => !lap.is_pit_out_lap && Boolean(lap.compound?.trim()))
      .map((lap) => lap.lap_number)
      .filter((lapNumber) => {
        const nextLap = measuredLaps.get(lapNumber + 1);
        return Boolean(nextLap && !nextLap.is_pit_out_lap);
      })
      .sort((left, right) => left - right);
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

  selectDriver(driverCode: string): void {
    this.selectedDriverCode = driverCode;
    this.prediction = null;
    this.selectLatestSourceLap();
  }

  private selectLatestSourceLap(): void {
    const choices = this.sourceLapNumbers;
    this.selectedBasedOnLap = choices.length ? choices[choices.length - 1] : null;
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
        error: (error: unknown) => this.showError(error, 'Model training failed. Check the imported sessions and GPU setup.'),
      });
  }

  predict(): void {
    if (this.selectedSessionId === null || !this.selectedDriverCode || this.selectedBasedOnLap === null || this.predicting) return;
    this.predicting = true;
    this.message = '';
    this.messageIsError = false;
    this.prediction = null;
    this.api.predictNextLap({
      session_id: this.selectedSessionId,
      driver_code: this.selectedDriverCode,
      based_on_lap: this.selectedBasedOnLap,
    })
      .pipe(finalize(() => {
        this.predicting = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (prediction) => {
          this.prediction = prediction;
          this.notifyChange();
        },
        error: (error: unknown) => this.showError(error, 'A next-lap prediction could not be generated.'),
      });
  }

  private showError(error: unknown, fallback: string): void {
    const detail = error instanceof HttpErrorResponse ? error.error?.detail : null;
    this.message = typeof detail === 'string' ? detail : fallback;
    this.messageIsError = true;
    this.notifyChange();
  }

  private notifyChange(): void {
    this.changeDetector.markForCheck();
  }
}
