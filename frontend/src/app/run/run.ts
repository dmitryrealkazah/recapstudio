import { inject, Injectable, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Problem, Project, RunEvent } from '../../bridge';

const stages: Record<string, string> = {
  build: 'Запуск', ipc: 'Связь с Python',
  validate: 'Проверка', audio: 'Озвучка', windows: 'Поиск планов',
  selection: 'Подбор Qwen', edit: 'Раскладка', export: 'Экспорт',
};

export function stageName(stage: string, subtitles: boolean) {
  return stage === 'audio' && subtitles ? 'Расчёт времени чтения' : stages[stage] ?? stage;
}

@Injectable()
export class BuildRun {
  private readonly bridge = inject(BRIDGE);
  private subtitles = false;
  readonly active = signal(false);
  readonly runId = signal('');
  readonly stopping = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  readonly published = signal('');

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => { if (this.active()) this.fail(problem); },
    });
  }

  reset() {
    this.status.set('');
    this.error.set('');
    this.published.set('');
  }

  // @requirement REQ-RUN-006
  async start({ inputRevision, mode }: Project) {
    if (this.active()) return;
    this.error.set('');
    this.active.set(true);
    this.subtitles = mode === 'subtitles';
    this.status.set('Запуск…');
    try {
      const { runId } = await this.bridge.call('build', { inputRevision });
      if (this.active()) this.runId.set(runId);
    } catch (problem) {
      this.fail(problem as Problem);
    }
  }

  // @requirement REQ-RUN-005
  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    this.error.set('');
    try {
      const result = await this.bridge.call('stop', { runId });
      if (!result.accepted) throw new Error('Запрос отклонён. Ожидается результат сборки.');
    } catch (problem) {
      if (this.runId() !== runId) return;
      this.stopping.set(false);
      this.error.set(`Не удалось остановить: ${(problem as Problem).message}`);
    }
  }

  private finish() {
    this.active.set(false);
    this.runId.set('');
    this.stopping.set(false);
    this.status.set('');
    this.error.set('');
  }

  // @requirement REQ-RUN-003
  private fail(problem: Problem) {
    this.finish();
    const id = problem.phraseId ? ` · ID ${problem.phraseId}` : '';
    const message = `${stageName(problem.stage, this.subtitles)}${id}: ${problem.message}`;
    // @requirement REQ-MDL-008
    const memory = /vram|out of memory|\boom\b|видеопамят/i.test(`${problem.code} ${problem.message}`)
      && !/уменьшите/i.test(problem.message);
    this.error.set(memory ? `${message} Уменьшите контекст, число кадров или разрешение либо выберите 4B в параметрах.` : message);
  }

  // @requirement REQ-RUN-002
  private receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() ||
      event.event === 'insightReady' || event.stage === 'insight' ||
      event.event === 'downloaded' || event.event === 'transcribed' ||
      event.event === 'dialogueGenerated' || event.event === 'castReady' ||
      event.event === 'scenesReady' || event.event === 'narrativeReady' ||
      event.event === 'auditReady' || event.event === 'continuityReady' || event.event === 'recheckReady') return;
    if (event.event === 'failed') return this.fail(event.error);
    if (event.event === 'progress') {
      const count = event.stage === 'selection' && event.current != null && event.total != null
        ? ` · Реплика ${event.current} из ${event.total}` : '';
      this.status.set(stageName(event.stage, this.subtitles) + count +
        (event.phraseId ? ` · ID ${event.phraseId}` : ''));
      return;
    }
    this.finish();
    if (event.event === 'stopped') {
      this.status.set('Сборка остановлена');
    } else {
      this.published.set(event.buildId);
      this.status.set(`Готово · ${event.buildId}`);
    }
  }
}
