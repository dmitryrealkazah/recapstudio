import { Component, computed, inject, input, resource, signal } from '@angular/core';
import { BRIDGE, Problem, Project } from '../../bridge';

@Component({
  selector: 'app-phrases',
  styleUrls: ['../shell/controls.css', './phrases.css'],
  template: `
    <h2>Субтитры · предварительный расчёт до подбора видео</h2>
    @if (preview.isLoading()) {
      <p role="status">Рассчитываем время чтения…</p>
    } @else if (preview.error(); as error) {
      <p role="alert">{{ error.message }}</p>
    } @else if (preview.value(); as data) {
      <p>Частота: {{ data.fps }} кадр/с. Кадры считаются с нуля, конечный кадр не включён.</p>
      <div class="columns">
        <section aria-label="Реплики пересказа">
          @for (phrase of data.phrases; track phrase.phraseId) {
            <button class="phrase" [attr.aria-pressed]="selected() === phrase"
              (click)="choice.set(phrase.phraseId)">
              <strong class="accent">{{ phrase.phraseId }}</strong>
              <span>{{ phrase.text }}</span>
            </button>
          } @empty { <p>Нет реплик для расчёта</p> }
        </section>
        @if (selected(); as phrase) {
          <section aria-label="Части реплики">
            <h2>Реплика {{ phrase.phraseId }} · {{ duration(phrase) }}</h2>
            <p>Ориентир в фильме: {{ phrase.anchorMs / 1000 }} с</p>
            @for (cue of phrase.cues; track $index) {
              <article>
                <small>Часть {{ $index + 1 }} · {{ duration(cue) }} · кадры {{ cue.startFrame }}–{{ cue.endFrame }}</small>
                <div class="cue">{{ cue.text }}</div>
                @for (warning of cue.warnings; track $index) {
                  <p role="alert">{{ warning }}</p>
                }
              </article>
            }
          </section>
        }
      </div>
    }
  `,
})
export class Phrases {
  private readonly bridge = inject(BRIDGE);
  readonly project = input.required<Project | null>();
  readonly choice = signal('');

  // @requirement REQ-UI-006
  readonly preview = resource({
    params: () => this.project() ?? undefined,
    loader: async ({ params: { inputRevision } }) => {
      try {
        const data = await this.bridge.call('subtitlePreview', { inputRevision });
        if (data.inputRevision !== inputRevision) throw new Error('Расчёт устарел. Перечитайте материалы.');
        return data;
      } catch (problem) {
        const { phraseId, message } = problem as Problem;
        throw new Error(phraseId ? `Реплика ${phraseId}: ${message}` : message);
      }
    },
  });
  readonly selected = computed(() => {
    const phrases = this.preview.value()?.phrases;
    return phrases?.find(p => p.phraseId === this.choice()) ?? phrases?.[0];
  });

  duration({ startFrame, endFrame }: { startFrame: number; endFrame: number }) {
    const [numerator, denominator = 1] = this.preview.value()!.fps.split('/').map(Number);
    const seconds = (endFrame - startFrame) * denominator / numerator;
    return `${seconds.toLocaleString('ru-RU', { maximumFractionDigits: 3 })} с`;
  }
}
