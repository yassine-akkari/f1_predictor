import { CommonModule } from '@angular/common';
import { Component, EventEmitter, Input, Output } from '@angular/core';

@Component({
  selector: 'f1-page-intro',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './page-intro.component.html',
  styleUrl: './page-intro.component.css',
})
export class PageIntroComponent {
  @Input() errorMessage = '';
  @Output() dismissError = new EventEmitter<void>();
}
