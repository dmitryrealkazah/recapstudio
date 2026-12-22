import { Component, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, ModelEntry, Operations, Problem, RunEvent } from '../../bridge';

type Selection = Operations['download'][0];
type Progress = Extract<RunEvent, { event: 'progress' }>;
type Attempt = Selection & {
  runId?: string;
  progress?: Progress;
  stopping?: boolean;
  stopError?: string;
};

function key(model: Selection) {
  return `${model.bundleId}@${model.revision}`;
}

function describe(model: ModelEntry) {
  const parts = model.language.filename.match(/^Qwen3VL-(\w+)-Instruct-(\w+)\.gguf$/);
  const vision = model.mmproj.filename.match(/-(\w+)\.gguf$/);
  return {
    ...model, key: key(model),
    title: parts ? `Qwen3-VL Instruct ${parts[1]} ${parts[2]}` : model.language.filename,
    vision: vision ? `mmproj ${vision[1]}` : model.mmproj.filename,
  };
}

const number = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });

@Component({
  selector: 'app-models',
  templateUrl: './models.html',
  styleUrl: './models.css',
})
export class Models {
  private readonly bridge = inject(BRIDGE);
  private request = 0;
  readonly catalog = signal<ReturnType<typeof describe>[]>([]);
  readonly loading = signal(false);
  readonly catalogError = signal('');
  readonly disconnected = signal('');
  readonly attempt = signal<Attempt | undefined>(undefined);
  readonly failures = signal<Record<string, string>>({});
  readonly cancelled = signal('');

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => {
        this.disconnected.set(problem.message || 'Канал закрыт.');
        this.attempt.set(undefined);
        this.loading.set(false);
      },
    });
    this.refresh();
  }

  size(bytes: number) {
    const unit = Math.min(3, Math.floor(Math.log2(Math.max(1, bytes)) / 10));
    return `${number.format(bytes / 1024 ** unit)} ${['Б', 'КиБ', 'МиБ', 'ГиБ'][unit]}`;
  }

  percent(current: number, total: number) {
    return Math.floor(current * 100 / total);
  }

  active(model: ModelEntry) {
    const attempt = this.attempt();
    return attempt && key(attempt) === key(model) ? attempt : undefined;
  }

  // @requirement REQ-MDL-003
  async refresh() {
    const active = this.attempt();
    if (this.disconnected() || (active && !active.runId)) return;
    const request = ++this.request;
    this.loading.set(true);
    try {
      const { models, activeDownload } = await this.bridge.call('models', {});
      if (request !== this.request || this.disconnected()) return;
      const failures = { ...this.failures() };
      for (const model of models) {
        if (model.state !== 'downloaded') continue;
        const id = key(model);
        delete failures[id];
        if (this.cancelled() === id) this.cancelled.set('');
      }
      this.failures.set(failures);
      this.catalog.set(models.map(describe));
      this.catalogError.set('');
      if (activeDownload?.runId !== this.attempt()?.runId) {
        this.attempt.set(activeDownload);
      }
    } catch (error) {
      if (request === this.request && !this.disconnected()) {
        this.catalogError.set((error as Problem).message);
      }
    } finally {
      if (request === this.request) this.loading.set(false);
    }
  }

  // @requirement REQ-MDL-001
  async download(model: ModelEntry) {
    if (this.attempt() || this.loading() || this.disconnected() || this.catalogError()
        || model.state === 'downloaded') return;
    const { bundleId, revision } = model;
    this.attempt.set({ bundleId, revision });
    this.cancelled.set('');
    this.failures.update(errors => ({ ...errors, [key(model)]: '' }));
    try {
      const { runId } = await this.bridge.call('download', { bundleId, revision });
      if (!this.disconnected()) this.attempt.set({ bundleId, revision, runId });
    } catch (error) {
      if (this.disconnected()) return;
      const problem = error as Problem;
      this.attempt.set(undefined);
      this.failures.update(errors => ({ ...errors, [key(model)]: problem.message }));
      if (problem.code === 'busy') this.refresh();
    }
  }

  async stop() {
    const active = this.attempt();
    if (!active?.runId || active.stopping) return;
    const runId = active.runId;
    this.attempt.set({ ...active, stopping: true, stopError: '' });
    try {
      const result = await this.bridge.call('stop', { runId });
      if (!result.accepted) throw new Error('Запрос отклонён.');
    } catch (error) {
      const current = this.attempt();
      if (current?.runId === runId) {
        this.attempt.set({ ...current, stopping: false, stopError: (error as Problem).message });
      }
    }
  }

  private receive(event: RunEvent) {
    const active = this.attempt();
    if (!active || active.runId !== event.runId || event.event === 'completed') return;
    if (event.event === 'progress') {
      this.attempt.set({ ...active, progress: event });
      return;
    }
    this.attempt.set(undefined);
    if (event.event === 'stopped') this.cancelled.set(key(active));
    this.failures.update(errors => ({
      ...errors, [key(active)]: event.event === 'failed' ? event.error.message : '',
    }));
    this.refresh();
  }
}
