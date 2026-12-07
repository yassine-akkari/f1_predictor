import { CommonModule } from '@angular/common';
import { ChangeDetectorRef, Component, Input, OnChanges, OnDestroy, SimpleChanges, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { CarResult, RaceSimulationResponse } from '../../api.service';

@Component({
  selector: 'f1-race-replay',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './race-replay.component.html',
  styleUrl: './race-replay.component.css',
})
export class RaceReplayComponent implements OnChanges, OnDestroy {
  private readonly changeDetector = inject(ChangeDetectorRef);
  private replayTimer: number | null = null;

  @Input() race: RaceSimulationResponse | null = null;

  replayLap = 1;
  isPlaying = false;

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['race']) {
      this.pauseReplay();
      this.replayLap = 1;
    }
  }

  ngOnDestroy(): void {
    this.pauseReplay();
  }

  playReplay(): void {
    if (!this.race || this.isPlaying) return;
    if (this.replayLap >= this.race.race_laps) this.replayLap = 1;
    this.isPlaying = true;
    this.replayTimer = window.setInterval(() => {
      if (!this.race || this.replayLap >= this.race.race_laps) {
        this.pauseReplay();
      } else {
        this.replayLap += 1;
      }
      this.changeDetector.markForCheck();
    }, 700);
  }

  pauseReplay(): void {
    if (this.replayTimer !== null) {
      window.clearInterval(this.replayTimer);
      this.replayTimer = null;
    }
    this.isPlaying = false;
  }

  seekReplay(lap: string | number): void {
    this.replayLap = Number(lap);
  }

  currentLap(car: CarResult) {
    return car.laps[this.replayLap - 1];
  }

  currentChartPath(car: CarResult): string {
    if (!this.race || car.laps.length === 0) return '';
    const allTimes = this.race.cars.flatMap((entry) =>
      entry.laps.slice(0, this.replayLap).map((lap) => lap.lap_time_seconds),
    );
    const min = Math.min(...allTimes) - 0.8;
    const max = Math.max(...allTimes) + 0.8;
    const width = 840;
    const height = 220;
    const span = Math.max(max - min, 1);
    return car.laps
      .slice(0, this.replayLap)
      .map((lap, index) => {
        const x = 44 + (index / Math.max(this.race!.race_laps - 1, 1)) * (width - 62);
        const y = 18 + ((max - lap.lap_time_seconds) / span) * (height - 44);
        return (index === 0 ? 'M' : 'L') + ' ' + x.toFixed(1) + ' ' + y.toFixed(1);
      })
      .join(' ');
  }

  carColor(index: number): string {
    return ['#ff4d5a', '#61d7d0', '#f1c46d', '#a78bfa', '#8dc66b'][index % 5];
  }

  formatSeconds(seconds: number): string {
    const minutes = Math.floor(seconds / 60);
    const remainder = (seconds % 60).toFixed(2).padStart(5, '0');
    return String(minutes) + ':' + remainder;
  }

  trackPosition(car: CarResult): number {
    return this.currentLap(car)?.position ?? car.finishing_position;
  }
}
