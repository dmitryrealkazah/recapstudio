import { Component, computed, inject, input, model, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { AudioTrack, BRIDGE, Dialogue, DialogueMode, matchesTranscript, Problem, Project, RunEvent, SpeechModelEntry, Transcript } from '../../bridge';
import { Draft } from '../materials/draft';
import { DialogueView } from './dialogue';
import { speechSources } from './speech-source';
import { Profiles, profile } from '../models/profiles';

export type SpeechChoice = { streamIndex?: number; modelKey?: string; alignmentKey?: string; savedOnly?: boolean };

const stages: Record<string, string> = {
  verify: 'Проверка модели', audio: 'Подготовка звука', transcribe: 'Распознавание',
  dialogue: 'Восстановление сюжета',
};

function key(entry: SpeechModelEntry) {
  return `${entry.bundleId}@${entry.revision}`;
}

@Component({
  selector: 'app-recognition',
  imports: [DialogueView],
  templateUrl: './recognition.html',
  styleUrls: ['../shell/controls.css', './recognition.css'],
})
export class Recognition {
  private readonly bridge = inject(BRIDGE);
  private readonly draft = inject(Draft);
  readonly project = input.required<Project>();
  readonly choice = model<SpeechChoice>({});
  readonly models = output();
  readonly characters = output();
  readonly transcribed = output();
  readonly tracks = signal<AudioTrack[]>([]);
  readonly catalog = signal<SpeechModelEntry[]>([]);
  readonly aligners = signal<SpeechModelEntry[]>([]);
  readonly aligner = computed(() => this.aligners().find(m => key(m) === this.choice().alignmentKey));
  readonly sourceId = signal('');
  readonly alignment = computed(() => {
    const model = this.aligner();
    const sourceTranscriptId = this.sourceId();
    if (!model || !sourceTranscriptId) return;
    return { sourceTranscriptId, bundleId: model.bundleId, revision: model.revision };
  });
  readonly skips: Record<string, string> = {
    empty: 'Нет слов', 'unsupported-word': 'Неподдерживаемое слово', outside: 'Вне дорожки',
    short: 'Слишком короткая фраза', 'too-fast': 'Недостаточно времени для слов',
    'no-ctc-path': 'Не удалось сопоставить все слова',
  };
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
  readonly modes = [
    { id: 'dialogue', label: 'Только диалоги' },
    { id: 'multimodal', label: 'Диалоги и видеоряд' },
    { id: 'characters', label: 'Диалоги, видеоряд и персонажи' },
  ] as const;
  readonly mode = signal<DialogueMode>('dialogue');
  readonly stories = signal<Partial<Record<DialogueMode, Dialogue | null>>>({});
  readonly readingStory = signal(false);
  // @requirement REQ-LLM-002
  readonly profiles = inject(Profiles);
  private readonly targets = this.profiles.pick('events', 'draft');
  readonly modelLabel = Object.keys(this.targets).length
    ? profile('dialogue', this.targets) : 'Локальная Qwen3-VL-8B-Instruct · Q4_K_M';
  private readonly modeParams = computed(() => ({
    ...(this.mode() === 'dialogue' ? {} : { mode: this.mode() }),
    ...(Object.keys(this.targets).length ? { models: this.targets } : {}),
  }));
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
      previous.inputRevision !== current.inputRevision) {
      this.finish('');
      this.refresh();
    }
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
    this.aligners.set([]);
    this.sourceId.set('');
    this.result.set(null);
    this.stories.set({});
    try {
      const [tracks, catalog] = await Promise.all([
        this.draft.recognitionTracks(this.project()),
        this.bridge.call('models', { locations: true }),
      ]);
      if (request !== this.request) return;
      this.tracks.set(tracks);
      this.catalog.set(catalog.speechModels ?? []);
      this.aligners.set(catalog.alignmentModels ?? []);
      const previous = this.choice();
      const track = tracks.find(t => t.index === previous.streamIndex)
        ?? tracks.find(t => t.isDefault) ?? tracks[0];
      const only = this.installed().length === 1 ? this.installed()[0] : undefined;
      this.loading.set(false);
      this.choice.set({
        ...previous,
        streamIndex: track?.index,
        modelKey: previous.modelKey ?? (only && key(only)),
      });
      this.read();
    } catch (problem) {
      if (request !== this.request) return;
      this.loading.set(false);
      this.error.set((problem as Problem).message);
    }
  }

  // @requirement REQ-ASR-006
  readonly params = computed(() => {
    const entry = this.selected() ?? ((this.choice().savedOnly || this.choice().alignmentKey) &&
      this.catalog().find(m => key(m) === this.choice().modelKey));
    const { streamIndex } = this.choice();
    if (!entry || streamIndex === undefined || !this.tracks().some(t => t.index === streamIndex)) return;
    const { bundleId, revision } = entry;
    return { inputRevision: this.project().inputRevision, streamIndex, bundleId, revision };
  });

  select(change: SpeechChoice) {
    if (this.loading() || this.active()) return;
    this.sourceId.set('');
    this.choice.update(previous => ({ ...previous, alignmentKey: undefined,
      savedOnly: change.modelKey ? false : previous.savedOnly, ...change }));
    this.finish('');
    this.read();
  }

  // @requirement REQ-ASR-006
  selectVariant(alignmentKey: string) {
    if (this.loading() || this.active() || this.exporting() || (alignmentKey && !this.sourceId())) return;
    this.choice.update(previous => ({ ...previous, alignmentKey, savedOnly: !this.selected() }));
    this.finish('');
    this.read();
  }

  // @requirement REQ-ASR-009
  private async read(transcriptId?: string) {
    const request = ++this.request;
    this.result.set(null);
    this.stories.set({});
    this.readingStory.set(false);
    const params = this.params();
    if (!params) return;
    this.status.set('Чтение расшифровки…');
    try {
      // @requirement REQ-ASR-012
      if (this.choice().alignmentKey && !this.sourceId()) {
        const { transcript: original } = await this.bridge.call('transcript', params);
        if (request !== this.request) return;
        if (!original?.segments.length || !matchesTranscript(original, params)) {
          throw new Error('Исходная расшифровка недоступна. Проверьте дорожку и модель.');
        }
        this.sourceId.set(original.transcriptId);
      }
      const alignment = this.alignment();
      if (this.choice().alignmentKey && !alignment) throw new Error('Выбранного комплекта выравнивания нет в каталоге.');
      const query = alignment ? { ...params, alignment } : params;
      const { transcript } = await this.bridge.call('transcript', transcriptId ? { ...query, transcriptId } : query);
      if (request !== this.request) return;
      if ((transcriptId && transcript?.transcriptId !== transcriptId) ||
        (transcript && !matchesTranscript(transcript, query))) {
        throw new Error('Не найдена расшифровка для выбранной дорожки и модели.');
      }
      if (!alignment) this.sourceId.set(transcript?.segments.length ? transcript.transcriptId : '');
      this.result.set(transcript);
      this.finish(transcript ? 'Расшифровка готова' : alignment ? 'Нет готового варианта со временем слов.' :
        this.choice().savedOnly ? 'Нет сохранённой расшифровки.' : '');
      if (transcript?.segments.length) this.readDialogue(transcript, request);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-GEN-016
  selectMode(mode: DialogueMode) {
    const transcript = this.result();
    if (!transcript?.segments.length || this.active() || this.exporting()) return;
    this.mode.set(mode);
    this.finish('');
    this.readDialogue(transcript, ++this.request);
  }

  // @requirement REQ-GEN-013
  private async readDialogue(transcript: Transcript, request: number, dialogueId?: string) {
    const { transcriptId } = transcript;
    const mode = this.mode();
    this.readingStory.set(true);
    try {
      const { dialogue } = await this.bridge.call('dialogue', {
        inputRevision: this.project().inputRevision, transcriptId, dialogueId, ...this.modeParams(),
      });
      if (request !== this.request) return;
      if ((dialogueId && dialogueId !== dialogue?.dialogueId) ||
        (dialogue && (!dialogue.dialogueId?.trim() || dialogue.transcriptId !== transcriptId ||
          (dialogue.mode ?? 'dialogue') !== mode))) {
        throw new Error('Не найден сюжет для этой версии расшифровки и способа анализа. Восстановите сюжет заново.');
      }
      if (dialogue) {
        speechSources(dialogue, transcript);
        const events = new Set(dialogue.events.map(e => e.eventId));
        if ((mode === 'characters' && !dialogue.castId?.trim()) ||
          dialogue.events.some(e => (!e.segmentIds.length && !e.frames?.length) ||
          (e.characters?.length && (mode !== 'characters' || !e.frames?.length ||
            e.characters.some(c => !c.id.trim() || typeof c.name !== 'string'))) ||
          (mode === 'dialogue' && e.frames?.length) ||
          e.frames?.some(frame => typeof frame?.frameId !== 'string' || !frame.frameId.trim() ||
            !Number.isSafeInteger(frame.timeMs) || frame.timeMs < 0)) ||
          dialogue.lines.some(line => line.eventIds.some(id => !events.has(id)))) {
          throw new Error('Некорректные ссылки на события или источники.');
        }
      }
      this.stories.update(previous => ({ ...previous, [mode]: dialogue }));
      if (dialogueId) this.finish('Сюжет восстановлен');
    } catch (problem) {
      if (request !== this.request) return;
      if (mode === 'characters') this.stories.update(previous => ({ ...previous, characters: undefined }));
      const message = `Не удалось прочитать сюжет: ${(problem as Problem).message}`;
      if (dialogueId) this.finish('', message);
      else this.error.set(message);
    } finally {
      if (request === this.request) this.readingStory.set(false);
    }
  }

  // @requirement REQ-GEN-007
  async generate() {
    const transcript = this.result();
    if (!transcript?.segments.length || this.readingStory() || this.active() || this.exporting()) return;
    // @requirement REQ-SCN-004
    if (this.stories()[this.mode()] !== null &&
      !window.confirm('Восстановить сюжет заново? При замене этой хронологии будет потерян её разбор сцен со всеми правками. Также будут потеряны решения проверки и исправленные варианты с их разборами.')) return;
    const request = ++this.request;
    this.active.set(true);
    this.status.set(this.mode() !== 'dialogue' ? 'Подготовка кадров и анализ…' : 'Восстановление сюжета…');
    this.error.set('');
    try {
      const { runId } = await this.bridge.call('generateDialogue', {
        inputRevision: this.project().inputRevision, transcriptId: transcript.transcriptId, ...this.modeParams(),
      });
      if (request === this.request && this.active()) this.runId.set(runId);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-ASR-010
  async exportCsv() {
    const transcript = this.result();
    if (!transcript?.segments.length || this.active() || this.exporting()) return;
    const request = this.request;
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
  async start(align = false) {
    const params = this.params();
    if (!params || this.active() || this.loading() || this.exporting()) return;
    const alignment = this.alignment();
    if (align) {
      if (!alignment || this.aligner()?.state !== 'downloaded') return;
    } else {
      if (!this.selected() || this.choice().alignmentKey) return;
      this.sourceId.set('');
    }
    const request = ++this.request;
    this.active.set(true);
    this.status.set(align ? 'Выравнивание слов…' : 'Запуск распознавания…');
    this.error.set('');
    this.result.set(null);
    this.stories.set({});
    try {
      const { runId } = await this.bridge.call('transcribe', align ? { ...params, alignment } : params);
      if (request === this.request && this.active()) this.runId.set(runId);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    this.error.set('');
    try {
      const { accepted } = await this.bridge.call('stop', { runId });
      if (!accepted) throw new Error('Запрос отклонён. Ожидается результат операции.');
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
    const stage = event.stage === 'transcribe' && this.alignment() ? 'Выравнивание слов'
      : event.stage === 'dialogue' && this.mode() !== 'dialogue' ? 'Подготовка кадров и анализ'
      : stages[event.stage] ?? event.stage;
    switch (event.event) {
      case 'failed':
        if (event.error.code === 'transcriptUnavailable') {
          this.stories.set({});
          this.result.set(null);
        }
        return this.finish('', `${stage}: ${event.error.message}`);
      case 'stopped': return this.finish(event.stage === 'dialogue'
        ? 'Восстановление сюжета остановлено' : this.alignment() ? 'Выравнивание остановлено' : 'Распознавание остановлено');
      case 'progress': {
        const unit = event.stage === 'transcribe' ? ' мс' : '';
        const count = event.current != null && event.total != null ? ` · ${event.current} из ${event.total}${unit}` : '';
        this.status.set(stage + count);
        return;
      }
      case 'dialogueGenerated': {
        const transcript = this.result();
        if (!transcript) return;
        this.runId.set('');
        this.status.set('Чтение сюжета…');
        // @requirement REQ-SCN-004
        const mode = this.mode();
        if (this.stories()[mode] === null) {
          this.stories.update(previous => ({ ...previous, [mode]: undefined }));
        }
        this.readDialogue(transcript, this.request, event.dialogueId);
        this.transcribed.emit();
        return;
      }
      case 'transcribed':
        if (this.result()) return;
        this.runId.set('');
        this.error.set('');
        this.read(event.transcriptId);
        this.transcribed.emit();
    }
  }
}
