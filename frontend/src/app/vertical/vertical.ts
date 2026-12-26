import { Component, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Problem, RunEvent } from '../../bridge';

const stages: Record<string, string> = {
  build: 'Запуск', materials: 'Подготовка материалов', voice: 'Подготовка озвучки',
  edit: 'Монтаж', export: 'Экспорт', ipc: 'Связь с Python',
};

@Component({
  selector: 'app-vertical',
  template: `
    <section>
      <h2>Тестовый режим</h2>
      <p>Четыре реплики и цветные кадры. Без Qwen и ваших материалов.</p>
      <p>Пример сохраняется в папке RecapStudio-Test-T27 вашего профиля.
        Повторная сборка использует те же исходники и создаёт отдельную версию.</p>
      <button (click)="start()" [disabled]="busy() || disconnected()">Собрать контрольный пример</button>
      @if (busy()) {
        <button (click)="stop()" [disabled]="!runId() || stopping()">Остановить</button>
      }
      <div role="status">
        {{ stopping() ? 'Останавливаем после текущего этапа…' : status() }}
        @if (path()) { <code>{{ path() }}</code> }
      </div>
      @if (error()) { <p role="alert">{{ error() }}</p> }
      @if (disconnected()) { <p>Связь потеряна. Перезапустите нативное окно Tauri.</p> }
    </section>
  `,
  styles: `
    section { padding: 1.5rem; border: 1px solid #364253; border-radius: 1rem;
      background: #1a212b; overflow-wrap: anywhere; }
    h2 { margin: 0; }
    p { color: #c3cedb; }
    button { font: inherit; font-weight: 600; background: #93dcff; color: #0c202a;
      border: none; border-radius: .5rem; padding: .65rem 1rem; margin: .5rem .5rem 0 0; }
    button:enabled { cursor: pointer; }
    button:enabled:hover { background: #c4eeff; }
    button:disabled { opacity: .6; }
    [role=status] { margin-top: 1rem; }
    [role=alert] { color: #ffb1ab; }
    code { display: block; padding: .75rem; background: #101419; user-select: all; }
  `,
})
export class Vertical {
  private readonly bridge = inject(BRIDGE);
  readonly busy = signal(false);
  readonly stopping = signal(false);
  readonly runId = signal('');
  readonly status = signal('');
  readonly path = signal('');
  readonly error = signal('');
  readonly disconnected = signal(false);

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: problem => {
        this.disconnected.set(true);
        if (this.busy()) this.fail(problem);
      },
    });
  }

  async start() {
    if (this.busy() || this.disconnected()) return;
    this.path.set('');
    this.error.set('');
    this.status.set('Запуск…');
    this.busy.set(true);
    try {
      const { runId } = await this.bridge.call('build', { inputRevision: 'recapstudio:test:t27:v1' });
      if (!this.disconnected()) this.runId.set(runId);
    } catch (problem) {
      this.fail(problem as Problem);
    }
  }

  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    try {
      await this.bridge.call('stop', { runId });
    } catch (problem) {
      if (runId === this.runId()) {
        this.stopping.set(false);
        this.error.set(`Не удалось остановить: ${(problem as Problem).message}`);
      }
    }
  }

  private finish() {
    this.runId.set('');
    this.busy.set(false);
    this.stopping.set(false);
    this.error.set('');
  }

  // @requirement REQ-RUN-003
  private fail(problem: Problem) {
    this.finish();
    this.status.set('');
    const id = problem.phraseId ? ` · ID ${problem.phraseId}` : '';
    this.error.set(`${stages[problem.stage] ?? problem.stage}${id}: ${problem.message}`);
  }

  private receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() ||
      event.event === 'downloaded' || event.event === 'transcribed' ||
      event.event === 'dialogueGenerated' || event.event === 'castReady' ||
      event.event === 'scenesReady' || event.event === 'narrativeReady' ||
      event.event === 'insightReady' || event.stage === 'insight' ||
      event.event === 'auditReady' || event.event === 'continuityReady' || event.event === 'recheckReady') return;
    if (event.event === 'progress') {
      this.status.set(`${stages[event.stage] ?? event.stage}…`);
      return;
    }
    if (event.event === 'failed') return this.fail(event.error);
    this.finish();
    if (event.event === 'stopped') {
      this.status.set('Тестовая сборка остановлена.');
    } else if (event.timelineFile?.trim() && event.buildId) {
      this.status.set('Тестовая версия готова. XML для импорта в Resolve:');
      this.path.set(event.timelineFile);
    } else {
      this.fail({ stage: 'export', code: 'missingResult', message: 'Не получен путь к версии XML.' });
    }
  }
}
