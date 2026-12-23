import { Component, computed, inject, input, model, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { AudioTrack, BRIDGE, Problem, Project, RunEvent, SpeechModelEntry, Transcript } from '../../bridge';
import { Draft } from '../materials/draft';

export type SpeechChoice = { streamIndex?: number; modelKey?: string };

const stages: Record<string, string> = {
  verify: 'Проверка модели', audio: 'Подготовка звука', transcribe: 'Распознавание',
};

function key(entry: SpeechModelEntry) {
  return `${entry.bundleId}@${entry.revision}`;
}

@Component({
  selector: 'app-recognition',
  templateUrl: './recognition.html',
  styleUrls: ['../shell/controls.css', './recognition.css'],
})
export class Recognition {
  private readonly bridge = inject(BRIDGE);
  private readonly draft = inject(Draft);
  readonly project = input.required<Project>();
  readonly choice = model<SpeechChoice>({});
  readonly models = output();
  readonly transcribed = output();
  readonly tracks = signal<AudioTrack[]>([]);
  readonly catalog = signal<SpeechModelEntry[]>([]);
  readonly installed = computed(() => this.catalog().filter(m => m.state === 'downloaded'));
  readonly selected = computed(() => this.installed().find(m => key(m) === this.choice().modelKey));
  readonly key = key;
  readonly loading = signal(false);
  readonly active = signal(false);
  readonly stopping = signal(false);
  readonly runId = signal('');
  readonly status = signal('');
  readonly error = signal('');
  readonly result = signal<Transcript | null>(null);
  readonly exporting = signal(false);
  private request = 0;

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => this.finish('', problem.message),
    });
  }

  ngOnChanges(changes: SimpleChanges) {
    if (!changes['project']) return;
    const previous: Project | undefined = changes['project'].previousValue;
    const current = this.project();
    if (!previous || previous.path !== current.path || previous.film !== current.film ||
      previous.inputRevision !== current.inputRevision) this.refresh();
  }

  ngOnDestroy() {
    ++this.request;
  }

  // @requirement REQ-ASR-007
  async refresh() {
    if (this.active()) return;
    const request = ++this.request;
    this.loading.set(true);
    this.finish('');
    this.tracks.set([]);
    this.catalog.set([]);
    this.result.set(null);
    try {
      const [tracks, catalog] = await Promise.all([
        this.draft.recognitionTracks(this.project()),
        this.bridge.call('models', {}),
      ]);
      if (request !== this.request) return;
      this.tracks.set(tracks);
      this.catalog.set(catalog.speechModels ?? []);
      const previous = this.choice();
      const track = tracks.find(t => t.index === previous.streamIndex)
        ?? tracks.find(t => t.isDefault) ?? tracks[0];
      const only = this.installed().length === 1 ? this.installed()[0] : undefined;
      this.loading.set(false);
      this.select({
        streamIndex: track?.index,
        modelKey: previous.modelKey ?? (only && key(only)),
      });
    } catch (problem) {
      if (request !== this.request) return;
      this.loading.set(false);
      this.error.set((problem as Problem).message);
    }
  }

  // @requirement REQ-ASR-006
  readonly params = computed(() => {
    const entry = this.selected();
    const { streamIndex } = this.choice();
    if (!entry || streamIndex === undefined || !this.tracks().some(t => t.index === streamIndex)) return;
    const { bundleId, revision } = entry;
    return { inputRevision: this.project().inputRevision, streamIndex, bundleId, revision };
  });

  select(change: SpeechChoice) {
    if (this.active()) return;
    this.choice.update(previous => ({ ...previous, ...change }));
    this.finish('');
    this.read();
  }

  // @requirement REQ-ASR-009
  private async read(transcriptId?: string) {
    const request = ++this.request;
    this.result.set(null);
    const params = this.params();
    if (!params) return;
    this.status.set('Чтение расшифровки…');
    try {
      const { transcript } = await this.bridge.call('transcript', transcriptId ? { ...params, transcriptId } : params);
      if (request !== this.request) return;
      if ((transcriptId && transcript?.transcriptId !== transcriptId) ||
        (transcript && (transcript.streamIndex !== params.streamIndex ||
          transcript.bundleId !== params.bundleId || transcript.revision !== params.revision))) {
        throw new Error('Не найдена расшифровка для выбранной дорожки и модели.');
      }
      this.result.set(transcript);
      this.finish(transcript ? 'Расшифровка готова' : '');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-ASR-010
  async exportCsv() {
    const transcript = this.result();
    if (!transcript?.segments.length || this.exporting()) return;
    const request = ++this.request;
    this.exporting.set(true);
    this.error.set('');
    this.status.set('Выгрузка CSV…');
    try {
      const { path, count } = await this.bridge.call('exportTranscript', {
        inputRevision: this.project().inputRevision, transcriptId: transcript.transcriptId,
      });
      if (request === this.request) this.finish(`CSV: ${path} · Записей: ${count}`);
    } catch (problem) {
      if (request === this.request) this.finish('', `Не удалось выгрузить CSV: ${(problem as Problem).message}`);
    }
  }

  // @requirement REQ-GEN-001
  // @requirement REQ-RUN-004
  async start() {
    const params = this.params();
    if (!params || this.active() || this.loading() || this.exporting()) return;
    ++this.request;
    this.active.set(true);
    this.status.set('Запуск распознавания…');
    this.error.set('');
    this.result.set(null);
    try {
      const { runId } = await this.bridge.call('transcribe', params);
      if (this.active()) this.runId.set(runId);
    } catch (problem) {
      this.finish('', (problem as Problem).message);
    }
  }

  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    this.error.set('');
    try {
      const { accepted } = await this.bridge.call('stop', { runId });
      if (!accepted) throw new Error('Запрос отклонён. Ожидается результат распознавания.');
    } catch (problem) {
      if (runId !== this.runId()) return;
      this.stopping.set(false);
      this.error.set(`Не удалось остановить: ${(problem as Problem).message}`);
    }
  }

  private finish(status: string, error = '') {
    this.exporting.set(false);
    this.runId.set('');
    this.active.set(false);
    this.stopping.set(false);
    this.status.set(status);
    this.error.set(error);
  }

  // @requirement REQ-ASR-008
  private receive(event: RunEvent) {
    if (!this.runId() || this.runId() !== event.runId) return;
    switch (event.event) {
      case 'failed': return this.finish('', `${stages[event.stage] ?? event.stage}: ${event.error.message}`);
      case 'stopped': return this.finish('Распознавание остановлено');
      case 'progress': {
        const stage = stages[event.stage] ?? event.stage;
        const unit = event.stage === 'transcribe' ? ' мс' : '';
        const count = event.current != null && event.total != null ? ` · ${event.current} из ${event.total}${unit}` : '';
        this.status.set(stage + count);
        return;
      }
      case 'transcribed':
        this.runId.set('');
        this.error.set('');
        this.read(event.transcriptId);
        this.transcribed.emit();
    }
  }
}
