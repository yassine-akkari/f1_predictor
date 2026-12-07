import { CommonModule } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectorRef, Component, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs';
import {
  ApiService,
  ArchiveImportResponse,
  DataSourcesResponse,
  FastF1Event,
  HistoricalRace,
  HistoricalRaceDetail,
  OpenF1Session,
  ProviderSession,
  ProviderSessionDetail,
} from '../../api.service';

@Component({
  selector: 'f1-historical-data',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './historical-data.component.html',
  styleUrl: './historical-data.component.css',
})
export class HistoricalDataComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly changeDetector = inject(ChangeDetectorRef);

  dataSources: DataSourcesResponse | null = null;
  historicalRaces: HistoricalRace[] = [];
  historicalYearFilter: number | null = null;
  historicalRaceDetail: HistoricalRaceDetail | null = null;
  providerSessions: ProviderSession[] = [];
  providerSessionDetail: ProviderSessionDetail | null = null;
  selectedArchiveFile: File | null = null;
  archiveImportResult: ArchiveImportResponse | null = null;
  importingArchive = false;
  loadingHistoricalRace = false;
  dataMessage = '';

  openF1Year = 2024;
  openF1Sessions: OpenF1Session[] = [];
  selectedOpenF1SessionKey: number | null = null;
  loadingOpenF1 = false;

  fastF1Year = 2024;
  fastF1Events: FastF1Event[] = [];
  fastF1Round = 1;
  fastF1Session = 'R';
  loadingFastF1 = false;

  ngOnInit(): void {
    this.loadDataSources();
    this.loadHistoricalRaces();
    this.loadProviderSessions();
  }

  loadDataSources(): void {
    this.api.dataSources().subscribe({
      next: (response) => {
        this.dataSources = response;
        this.notifyChange();
      },
      error: () => this.showDataMessage('Could not load the data-source catalog. Check that the API is running.'),
    });
  }

  loadHistoricalRaces(): void {
    this.api.historicalRaces(this.historicalYearFilter ?? undefined).subscribe({
      next: (response) => {
        this.historicalRaces = response.races;
        this.notifyChange();
      },
      error: (error: unknown) => this.showDataError(error),
    });
  }

  onArchiveFileChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    this.selectedArchiveFile = input.files?.[0] ?? null;
    this.archiveImportResult = null;
    this.dataMessage = '';
  }

  importArchive(): void {
    if (!this.selectedArchiveFile || this.importingArchive) return;
    this.importingArchive = true;
    this.dataMessage = '';
    this.archiveImportResult = null;
    this.api.importArchive(this.selectedArchiveFile)
      .pipe(finalize(() => {
        this.importingArchive = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (result) => {
          this.archiveImportResult = result;
          this.selectedArchiveFile = null;
          this.loadHistoricalRaces();
          this.loadDataSources();
          this.notifyChange();
        },
        error: (error: unknown) => this.showDataError(error),
      });
  }

  loadHistoricalRace(raceId: number): void {
    this.loadingHistoricalRace = true;
    this.api.historicalRace(raceId)
      .pipe(finalize(() => {
        this.loadingHistoricalRace = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (detail) => {
          this.historicalRaceDetail = detail;
          this.notifyChange();
        },
        error: (error: unknown) => this.showDataError(error),
      });
  }

  loadProviderSessions(): void {
    this.api.providerSessions().subscribe({
      next: (items) => {
        this.providerSessions = items;
        this.notifyChange();
      },
      error: () => this.notifyChange(),
    });
  }

  loadProviderSession(sessionId: number): void {
    this.api.providerSession(sessionId).subscribe({
      next: (detail) => {
        this.providerSessionDetail = detail;
        this.notifyChange();
      },
      error: (error: unknown) => this.showDataError(error),
    });
  }

  loadOpenF1Sessions(): void {
    this.loadingOpenF1 = true;
    this.dataMessage = '';
    this.api.openF1Sessions(this.openF1Year)
      .pipe(finalize(() => {
        this.loadingOpenF1 = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (sessions) => {
          this.openF1Sessions = sessions;
          const preferred = [...sessions].reverse().find((session) => session.session_name === 'Race');
          this.selectedOpenF1SessionKey = preferred?.session_key ?? sessions[0]?.session_key ?? null;
          this.dataMessage = sessions.length ? '' : 'OpenF1 returned no sessions for that year.';
          this.notifyChange();
        },
        error: (error: unknown) => this.showDataError(error),
      });
  }

  importOpenF1Session(): void {
    if (this.selectedOpenF1SessionKey === null || this.loadingOpenF1) return;
    this.loadingOpenF1 = true;
    this.api.importOpenF1(this.selectedOpenF1SessionKey)
      .pipe(finalize(() => {
        this.loadingOpenF1 = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (result) => this.onProviderImport(result),
        error: (error: unknown) => this.showDataError(error),
      });
  }

  loadFastF1Schedule(): void {
    this.loadingFastF1 = true;
    this.dataMessage = '';
    this.api.fastF1Schedule(this.fastF1Year)
      .pipe(finalize(() => {
        this.loadingFastF1 = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (events) => {
          this.fastF1Events = events;
          this.fastF1Round = events[0]?.round ?? 1;
          this.fastF1Session = events[0]?.sessions[0]?.identifier ?? 'R';
          this.notifyChange();
        },
        error: (error: unknown) => this.showDataError(error),
      });
  }

  get selectedFastF1Event(): FastF1Event | undefined {
    return this.fastF1Events.find((event) => event.round === Number(this.fastF1Round));
  }

  selectFastF1Round(round: number): void {
    this.fastF1Round = Number(round);
    this.fastF1Session = this.selectedFastF1Event?.sessions[0]?.identifier ?? 'R';
  }

  importFastF1Session(): void {
    if (!this.fastF1Round || !this.fastF1Session || this.loadingFastF1) return;
    this.loadingFastF1 = true;
    this.dataMessage = '';
    this.api.importFastF1({ year: this.fastF1Year, round: Number(this.fastF1Round), session: this.fastF1Session })
      .pipe(finalize(() => {
        this.loadingFastF1 = false;
        this.notifyChange();
      }))
      .subscribe({
        next: (result) => this.onProviderImport(result),
        error: (error: unknown) => this.showDataError(error),
      });
  }

  private onProviderImport(result: Record<string, unknown>): void {
    const name = String(result['meeting_name'] ?? 'session');
    const count = Number(result['lap_count'] ?? 0);
    this.dataMessage = `Imported ${count.toLocaleString()} historical laps from ${name}.`;
    this.loadProviderSessions();
    this.loadDataSources();
    this.notifyChange();
  }

  private showDataError(error: unknown): void {
    if (error instanceof HttpErrorResponse) {
      const detail = error.error?.detail;
      this.showDataMessage(typeof detail === 'string' ? detail : `Historical data request failed (${error.status}).`);
      return;
    }
    this.showDataMessage('The historical data request could not be completed.');
  }

  private showDataMessage(message: string): void {
    this.dataMessage = message;
    this.notifyChange();
  }

  private notifyChange(): void {
    this.changeDetector.markForCheck();
  }
}
