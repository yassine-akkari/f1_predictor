import { CommonModule } from '@angular/common';
import { Component, EventEmitter, Input, Output } from '@angular/core';
import { RaceSummary } from '../../api.service';

@Component({
  selector: 'f1-saved-simulations',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './saved-simulations.component.html',
  styleUrl: './saved-simulations.component.css',
})
export class SavedSimulationsComponent {
  @Input() history: RaceSummary[] = [];
  @Output() refresh = new EventEmitter<void>();
  @Output() raceSelected = new EventEmitter<number>();

  formatSeconds(seconds: number): string {
    const minutes = Math.floor(seconds / 60);
    const remainder = (seconds % 60).toFixed(2).padStart(5, '0');
    return String(minutes) + ':' + remainder;
  }
}
