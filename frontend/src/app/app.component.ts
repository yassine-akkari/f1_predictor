import { ChangeDetectorRef, Component, OnInit, ViewEncapsulation, inject } from '@angular/core';
import { ApiService, RaceSimulationResponse, RaceSummary } from './api.service';
import { HistoricalDataComponent } from './components/historical-data/historical-data.component';
import { LapTimeModelComponent } from './components/lap-time-model/lap-time-model.component';
import { PageFooterComponent } from './components/page-footer/page-footer.component';
import { PageIntroComponent } from './components/page-intro/page-intro.component';
import { RaceReplayComponent } from './components/race-replay/race-replay.component';
import { SavedSimulationsComponent } from './components/saved-simulations/saved-simulations.component';
import { SidebarComponent } from './components/sidebar/sidebar.component';
import { StrategyWorkbenchComponent } from './components/strategy-workbench/strategy-workbench.component';
import { TopbarComponent } from './components/topbar/topbar.component';

@Component({
  selector: 'f1-root',
  standalone: true,
  imports: [
    HistoricalDataComponent,
    LapTimeModelComponent,
    PageFooterComponent,
    PageIntroComponent,
    RaceReplayComponent,
    SavedSimulationsComponent,
    SidebarComponent,
    StrategyWorkbenchComponent,
    TopbarComponent,
  ],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
  encapsulation: ViewEncapsulation.None,
})
export class AppComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly changeDetector = inject(ChangeDetectorRef);

  errorMessage = '';
  race: RaceSimulationResponse | null = null;
  history: RaceSummary[] = [];

  ngOnInit(): void {
    this.loadHistory();
  }

  loadHistory(): void {
    this.api.history().subscribe({
      next: (items) => {
        this.history = items;
        this.changeDetector.markForCheck();
      },
    });
  }

  loadRace(simulationId: number): void {
    this.errorMessage = '';
    this.api.race(simulationId).subscribe({
      next: (response) => {
        this.race = response;
        this.changeDetector.markForCheck();
      },
      error: (error: unknown) => this.showError(error),
    });
  }

  onRaceCreated(response: RaceSimulationResponse): void {
    this.race = response;
    this.loadHistory();
    this.changeDetector.markForCheck();
  }

  onErrorChanged(message: string): void {
    this.errorMessage = message;
    this.changeDetector.markForCheck();
  }

  private showError(error: unknown): void {
    const response = error as { status?: number; error?: { detail?: unknown } };
    if (response?.status === 0) {
      this.errorMessage = 'The API could not be reached. Check that it is running at localhost:8000.';
    } else if (typeof response?.error?.detail === 'string') {
      this.errorMessage = response.error.detail;
    } else {
      this.errorMessage = 'The saved race could not be loaded.';
    }
    this.changeDetector.markForCheck();
  }
}
