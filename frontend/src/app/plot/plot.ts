import { Component, computed, Directive, HostListener, inject, input, model, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Dialogue, Problem, RunEvent, Scene, SceneAnalysis, SceneSource, Transcript } from '../../bridge';
import { timecode } from '../generation/dialogue';

// @requirement REQ-SCN-003
function evidence(dialogue: Dialogue, transcript: Transcript) {
  const segments = new Map(transcript.segments.map(s => [s.segmentId, s]));
  return new Map(dialogue.events.map(event => {
    const phrases = event.segmentIds.map(id => segments.get(id)!);
    const times = phrases.flatMap(p => [p.startMs, p.endMs]).concat((event.frames ?? []).map(f => f.timeMs));
    if (!times.length) throw new Error('В событии нет ссылок на фразы или кадры.');
    return [event.eventId, { ...event, phrases, start: Math.min(...times), end: Math.max(...times) }];
  }));
}

// Не создаём редакторы и длинные списки источников для свёрнутых карточек.
@Directive({
  selector: 'details[lazy]',
  exportAs: 'lazy',
  host: { '(toggle)': 'open.set($any($event.target).open)' },
})
export class LazyDetails {
  readonly open = signal(false);
}

@Component({
  selector: 'app-plot',
  imports: [LazyDetails],
  templateUrl: './plot.html',
  styleUrls: ['../shell/controls.css', './plot.css'],
})
export class Plot {
  private readonly bridge = inject(BRIDGE);
  readonly revision = input.required<string>();
  readonly choice = model('');
  readonly saved = output();
  readonly recognition = output();
  readonly sources = signal<SceneSource[]>([]);
  readonly selected = computed(() => this.sources().find(s => s.dialogueId === this.choice()));
  readonly modes = {
    characters: 'Диалоги, видеоряд и персонажи', multimodal: 'Диалоги и видеоряд', dialogue: 'Только диалоги',
  };
  readonly importance = { high: 'Высокая', medium: 'Средняя', low: 'Низкая' };
  readonly time = timecode;
  readonly events = signal<ReturnType<typeof evidence>>(new Map());
  readonly analysis = signal<SceneAnalysis | null>(null);
  readonly scenes = signal<Scene[]>([]);
  readonly dirty = computed(() => !!this.analysis() && this.scenes() !== this.analysis()?.scenes);
  readonly invalid = computed(() => this.scenes().some(s =>
    !s.title.trim() || !s.summary.trim() || s.blocks.some(b => !b.text.trim())));
  readonly active = signal(false);
  readonly loading = signal(false);
  readonly runId = signal('');
  readonly stopping = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  private request = 0;

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => this.finish('', problem.message),
    });
  }

  ngOnChanges(changes: SimpleChanges) {
    if (changes['revision']) this.refresh();
  }
  ngOnDestroy() { ++this.request; }

  @HostListener('window:beforeunload', ['$event'])
  leaving(event: BeforeUnloadEvent) {
    if (this.dirty()) event.preventDefault();
  }

  // @requirement REQ-SCN-001
  async refresh() {
    if (this.active() || this.dirty()) return;
    const request = ++this.request;
    this.sources.set([]);
    this.reset();
    try {
      const { sources } = await this.bridge.call('sceneSources', { inputRevision: this.revision() });
      if (request !== this.request) return;
      this.sources.set(sources);
      const source = this.selected() ?? sources.find(s => s.mode === 'characters') ?? sources[0];
      if (source) this.select(source);
      else this.loading.set(false);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  private reset() {
    this.loading.set(true);
    this.status.set('');
    this.error.set('');
    this.events.set(new Map());
    this.analysis.set(null);
    this.scenes.set([]);
  }

  private key() {
    const { transcriptId, dialogueId, mode } = this.selected()!;
    return { inputRevision: this.revision(), transcriptId, dialogueId, mode };
  }

  async select(source: SceneSource) {
    if (this.active() || this.dirty()) return;
    const request = ++this.request;
    this.choice.set(source.dialogueId);
    this.reset();
    const { streamIndex, bundleId, revision, transcriptId, dialogueId, mode } = source;
    const key = this.key();
    try {
      const [{ transcript }, { dialogue }, { analysis }] = await Promise.all([
        this.bridge.call('transcript', { inputRevision: this.revision(), streamIndex, bundleId, revision, transcriptId }),
        this.bridge.call('dialogue', key),
        this.bridge.call('scenes', key),
      ]);
      if (request !== this.request) return;
      if (transcript?.transcriptId !== transcriptId || transcript.bundleId !== bundleId ||
        transcript.revision !== revision || transcript.streamIndex !== streamIndex ||
        dialogue?.dialogueId !== dialogueId || dialogue.transcriptId !== transcriptId ||
        (dialogue.mode ?? 'dialogue') !== mode || dialogue.events.length !== source.eventCount) {
        throw new Error('Хронология изменилась. Обновите список.');
      }
      const events = evidence(dialogue, transcript);
      if (analysis) this.accept(analysis, events);
      this.events.set(events);
      this.loading.set(false);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-SCN-002
  private accept(analysis: SceneAnalysis, events = this.events()) {
    const ids = analysis.scenes.flatMap(s => s.blocks.flatMap(b => b.eventIds));
    if (!analysis.analysisId || analysis.analysisId === this.analysis()?.analysisId || analysis.dialogueId !== this.choice() ||
      analysis.scenes.some(s => !s.blocks.length || s.blocks.some(b => !b.eventIds.length)) ||
      ids.length !== events.size || [...events.keys()].some((id, i) => ids[i] !== id)) {
      throw new Error('Разбор не соответствует хронологии. Обновите список.');
    }
    this.analysis.set(analysis);
    this.scenes.set(analysis.scenes);
  }

  readonly cards = computed(() => this.scenes().map(scene => {
    const people = new Map<string, string>();
    let start = Infinity, end = 0;
    for (const block of scene.blocks) {
      for (const id of block.eventIds) {
        const event = this.events().get(id)!;
        start = Math.min(start, event.start);
        end = Math.max(end, event.end);
        for (const p of event.characters ?? []) people.set(p.id, p.name ? `${p.name} · ${p.id}` : p.id);
      }
    }
    return { scene, start, end, people: [...people.values()].join(', ') };
  }));

  // @requirement REQ-SCN-004
  edit(i: number, patch: Partial<Scene>) {
    if (this.active()) return;
    this.scenes.update(list => list.map((scene, index) => index === i ? { ...scene, ...patch } : scene));
    this.status.set('');
  }

  editBlock(i: number, j: number, text: string) {
    this.edit(i, { blocks: this.scenes()[i].blocks.map((b, n) => n === j ? { ...b, text } : b) });
  }

  merge(i: number) {
    const list = [...this.scenes()];
    const a = list[i], b = list[i + 1];
    if (!b || this.active()) return;
    const levels = ['low', 'medium', 'high'];
    list.splice(i, 2, {
      title: `${a.title} / ${b.title}`, summary: `${a.summary}\n${b.summary}`,
      importance: levels.indexOf(a.importance) >= levels.indexOf(b.importance) ? a.importance : b.importance,
      blocks: [...a.blocks, ...b.blocks],
    });
    this.scenes.set(list);
    this.status.set('');
  }

  split(i: number, j: number, offset: number) {
    if (this.active() || (!j && !offset)) return;
    const list = [...this.scenes()];
    const scene = list[i];
    const left = scene.blocks.slice(0, j);
    const right = scene.blocks.slice(j);
    if (offset) {
      if (!window.confirm('Разделить внутри блока? Общий текст блока, включая ваши правки, будет заменён текстами исходных событий каждой части.')) return;
      const ids = right.shift()!.eventIds;
      const part = (eventIds: string[]) => ({
        eventIds, text: eventIds.map(id => this.events().get(id)!.text).join(' '),
      });
      left.push(part(ids.slice(0, offset)));
      right.unshift(part(ids.slice(offset)));
    }
    list.splice(i, 1, { ...scene, blocks: left }, {
      ...scene, title: `${scene.title} · продолжение`, summary: right.map(b => b.text).join(' '), blocks: right,
    });
    this.scenes.set(list);
    this.status.set('Прежнее описание осталось в первой сцене. Проверьте описания обеих частей.');
  }

  discard() {
    if (this.active() || !window.confirm('Отменить все несохранённые правки сцен?')) return;
    this.scenes.set(this.analysis()!.scenes);
    this.finish('');
  }

  async save() {
    if (!this.dirty() || this.active() || this.invalid()) return;
    const request = ++this.request;
    this.active.set(true);
    this.error.set('');
    this.status.set('Сохранение…');
    try {
      const { analysis } = await this.bridge.call('saveScenes', {
        ...this.key(), analysisId: this.analysis()!.analysisId, scenes: this.scenes(),
      });
      if (request !== this.request) return;
      this.accept(analysis);
      this.finish('Правки сохранены');
      this.saved.emit();
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-SCN-001
  async generate() {
    if (this.active() || this.dirty() || !this.events().size) return;
    if (this.analysis() && !window.confirm('Заменить разбор сцен? При успешной замене ваши правки будут потеряны.')) return;
    const request = ++this.request;
    this.active.set(true);
    this.status.set('Разбор сцен…');
    this.error.set('');
    try {
      const { runId } = await this.bridge.call('generateScenes', {
        ...this.key(), analysisId: this.analysis()?.analysisId ?? null,
      });
      if (request === this.request) this.runId.set(runId);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    try {
      const { accepted } = await this.bridge.call('stop', { runId });
      if (!accepted) throw new Error('Остановка отклонена. Ожидается результат разбора.');
    } catch (problem) {
      if (runId !== this.runId()) return;
      this.error.set((problem as Problem).message);
      this.stopping.set(false);
    }
  }

  private finish(status: string, error = '') {
    this.status.set(status);
    this.error.set(error);
    this.loading.set(false);
    this.active.set(false);
    this.runId.set('');
    this.stopping.set(false);
  }

  private async receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() || event.stage !== 'scenes') return;
    switch (event.event) {
      case 'progress':
        this.status.set(event.current != null && event.total != null
          ? `Разбор сцен · ${event.current} из ${event.total}` : 'Разбор сцен…');
        break;
      case 'stopped': return this.finish('Разбор остановлен');
      case 'failed': return this.finish('', event.error.message);
      case 'scenesReady': {
        this.runId.set('');
        this.status.set('Чтение разбора…');
        const request = this.request;
        try {
          const { analysis } = await this.bridge.call('scenes', this.key());
          if (request !== this.request) return;
          if (!analysis || analysis.analysisId !== event.analysisId) throw new Error('Версия разбора изменилась. Обновите список.');
          this.accept(analysis);
          this.finish('Разбор готов');
          this.saved.emit();
        } catch (problem) {
          if (request === this.request) this.finish('', (problem as Problem).message);
        }
      }
    }
  }
}
