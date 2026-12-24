import { Component, inject, signal } from '@angular/core';
import { LocalServer } from './local-server';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, ModelEntry, Operations, Problem, RunEvent, SpeechModelEntry } from '../../bridge';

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

function qwen(model: ModelEntry) {
  const parts = model.language.filename.match(/^Qwen3VL-(\w+)-Instruct-(\w+)\.gguf$/);
  const vision = model.mmproj.filename.match(/-(\w+)\.gguf$/);
  return {
    ...model, files: [model.language, model.mmproj],
    title: parts ? `Qwen3-VL Instruct ${parts[1]} ${parts[2]}` : model.language.filename,
    vision: vision ? `mmproj ${vision[1]}` : model.mmproj.filename,
  };
}

// @requirement REQ-ASR-001
function describe(entry: ModelEntry | SpeechModelEntry) {
  const model = 'files' in entry ? { ...entry, vision: undefined } : qwen(entry);
  return {
    ...model, key: key(model),
    sizeBytes: model.files.reduce((sum, file) => sum + file.sizeBytes, 0),
  };
}

// @requirement REQ-CAST-001
function groups(models: ModelEntry[], speech: SpeechModelEntry[], faces: SpeechModelEntry[] = []) {
  const result = [{
    title: 'Комплекты GGUF',
    hint: 'Оба комплекта проверены с llama.cpp b13604. Выберите модель в параметрах проекта.',
    cards: models.map(describe),
  }];
  if (faces.length) result.unshift({
    title: 'Персонажи',
    hint: 'YuNet находит лица в кадре, SFace сравнивает их. Распознавание работает локально на процессоре.',
    cards: faces.map(describe),
  });
  if (speech.length) result.unshift({
    title: 'Распознавание речи',
    hint: 'Каждый комплект можно скачать отдельно. Скачивание не запускает распознавание.',
    cards: speech.map(describe),
  });
  return result;
}

const number = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });

@Component({
  selector: 'app-models',
  imports: [LocalServer],
  templateUrl: './models.html',
  styleUrl: './models.css',
})
export class Models {
  private readonly bridge = inject(BRIDGE);
  private request = 0;
  readonly catalog = signal(groups([], []));
  readonly loading = signal(false);
  readonly catalogError = signal('');
  readonly disconnected = signal('');
  readonly attempt = signal<Attempt | undefined>(undefined);
  readonly outcomes = signal<Record<string, { error: string } | 'cancelled' | undefined>>({});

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

  active(model: Selection) {
    const attempt = this.attempt();
    return attempt && key(attempt) === key(model) ? attempt : undefined;
  }

  // @requirement REQ-MDL-003
  // @requirement REQ-ASR-005
  async refresh() {
    const active = this.attempt();
    if (this.disconnected() || (active && !active.runId)) return;
    const request = ++this.request;
    this.loading.set(true);
    try {
      const { models, speechModels = [], faceModels = [], activeDownload } = await this.bridge.call('models', {});
      if (request !== this.request || this.disconnected()) return;
      const outcomes = { ...this.outcomes() };
      for (const model of [...models, ...speechModels, ...faceModels]) {
        if (model.state === 'downloaded') delete outcomes[key(model)];
      }
      if (activeDownload) delete outcomes[key(activeDownload)];
      this.outcomes.set(outcomes);
      this.catalog.set(groups(models, speechModels, faceModels));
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
  // @requirement REQ-ASR-002
  async download(model: ReturnType<typeof describe>) {
    if (this.attempt() || this.loading() || this.disconnected() || this.catalogError()
        || model.state === 'downloaded') return;
    const { bundleId, revision } = model;
    this.attempt.set({ bundleId, revision });
    this.outcomes.update(results => ({ ...results, [key(model)]: undefined }));
    try {
      const { runId } = await this.bridge.call('download', { bundleId, revision });
      if (!this.disconnected()) this.attempt.set({ bundleId, revision, runId });
    } catch (error) {
      if (this.disconnected()) return;
      const problem = error as Problem;
      this.attempt.set(undefined);
      this.outcomes.update(results => ({ ...results, [key(model)]: { error: problem.message } }));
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

  // @requirement REQ-ASR-003
  private receive(event: RunEvent) {
    const active = this.attempt();
    if (!active || active.runId !== event.runId ||
      event.event === 'completed' || event.event === 'transcribed' || event.event === 'dialogueGenerated' ||
      event.event === 'castReady') return;
    if (event.event === 'progress') {
      this.attempt.set({ ...active, progress: event });
      return;
    }
    this.attempt.set(undefined);
    // @requirement REQ-ASR-004
    const outcome = event.event === 'failed' ? { error: event.error.message }
      : event.event === 'stopped' ? 'cancelled' : undefined;
    this.outcomes.update(results => ({ ...results, [key(active)]: outcome }));
    this.refresh();
  }
}
