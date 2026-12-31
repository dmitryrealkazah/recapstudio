import { Component, computed, Directive, HostListener, inject, input, model, output, signal, SimpleChanges, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Dialogue, Narrative, Problem, RecheckKey, RunEvent, Scene, SceneAnalysis, SceneModels, SceneSource,
  SceneVariant, StoryModels, StoryVariant, Transcript } from '../../bridge';
import { Profiles, describe, profile, same } from '../models/profiles';
import { Audit } from './audit';
import { Continuity } from './continuity';
import { Recheck } from './recheck';
import { Insights } from './insights';
import { timecode } from '../generation/dialogue';
import { speechSources, SpeechSourceView } from '../generation/speech-source';
import { EventRolesView } from '../generation/event-roles';

// После публикации ID уже известен, но метрики появятся только после чтения.
type StoryCard = StoryVariant | Pick<StoryVariant, 'storyModels' | 'narrativeId' | 'checks'>;
type AnalysisCard = (Omit<SceneVariant, 'narratives'> | Pick<SceneVariant, 'sceneModels' | 'analysisId'>) &
  { narratives: StoryCard[] };
type SourceCard = Omit<SceneSource, 'variants'> & { variants?: AnalysisCard[] };

// @requirement REQ-SCN-003
// @requirement REQ-REV-001
export function evidence(dialogue: Dialogue, transcript: Transcript) {
  return new Map(speechSources(dialogue, transcript).map(event => {
    const phrases = event.phrases;
    const times = phrases.flatMap(p => [p.startMs, p.endMs]).concat((event.frames ?? []).map(f => f.timeMs));
    if (!times.length) throw new Error('В событии нет ссылок на фразы или кадры.');
    return [event.eventId, { ...event, start: Math.min(...times), end: Math.max(...times) }];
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
  imports: [LazyDetails, Audit, Continuity, Recheck, Insights, SpeechSourceView, EventRolesView],
  templateUrl: './plot.html',
  styleUrls: ['../shell/controls.css', './plot.css'],
})
export class Plot {
  private readonly bridge = inject(BRIDGE);
  readonly revision = input.required<string>();
  readonly choice = model('');
  readonly saved = output();
  readonly recognition = output();
  readonly sources = signal<SourceCard[]>([]);
  readonly selected = computed(() => this.sources().find(s => s.dialogueId === this.choice()));
  // @requirement REQ-LLM-003
  readonly profiles = inject(Profiles);
  readonly configuredScenes = this.profiles.pick('blocks', 'scenes');
  readonly configuredStory = this.profiles.pick('threads', 'plan', 'recap');
  readonly sceneModels = signal<SceneModels>(this.configuredScenes);
  readonly storyModels = signal<StoryModels>(this.configuredStory);
  readonly variants = computed(() => this.selected()?.variants ?? []);
  readonly variant = computed(() => this.variants().find(v => same(v.sceneModels, this.sceneModels())));
  readonly narratives = computed(() => this.variant()?.narratives ?? []);
  readonly storyVariant = computed(() => this.narratives().find(v => same(v.storyModels, this.storyModels())));
  readonly hasConfiguredScenes = computed(() => this.variants().some(v => same(v.sceneModels, this.configuredScenes)));
  readonly hasConfiguredStory = computed(() => this.narratives().some(v => same(v.storyModels, this.configuredStory)));
  readonly story = signal<Narrative | null>(null);
  readonly readingStory = signal(false);
  readonly profile = profile;
  readonly describe = describe;
  readonly same = same;
  readonly continuity = viewChild(Continuity);
  readonly recheck = viewChild(Recheck);
  readonly insights = viewChild(Insights);
  private readonly labels = { scenes: 'Разбор сцен', narrative: 'Создание пересказа', continuity: 'Проверка персонажей и линий' };
  private stage: keyof typeof this.labels = 'scenes';
  private checkNotice = false;
  private storyRequest = 0;
  readonly modes = {
    characters: 'Диалоги, видеоряд и персонажи', multimodal: 'Диалоги и видеоряд', dialogue: 'Только диалоги',
  };
  readonly importance = { high: 'Высокая', medium: 'Средняя', low: 'Низкая' };
  readonly time = timecode;
  readonly dialogueElapsed = signal<number | undefined>(undefined);
  readonly events = signal<ReturnType<typeof evidence>>(new Map());
  readonly analysis = signal<SceneAnalysis | null>(null);
  readonly scenes = signal<Scene[]>([]);
  readonly transcript = signal<Transcript | null>(null);
  readonly audit = viewChild(Audit);
  readonly sceneDirty = computed(() => !!this.analysis() && this.scenes() !== this.analysis()?.scenes);
  readonly dirty = computed(() => this.sceneDirty() || !!this.audit()?.dirty());
  readonly invalid = computed(() => this.scenes().some(s =>
    !s.title.trim() || !s.summary.trim() || s.blocks.some(b => !b.text.trim())));
  readonly sceneActive = signal(false);
  readonly active = computed(() => this.sceneActive() || !!this.audit()?.active() ||
    !!this.recheck()?.active() || !!this.insights()?.active());
  readonly editingBlocked = computed(() => this.active() || !!this.audit()?.dirty());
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
  ngOnDestroy() { ++this.request; ++this.storyRequest; }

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
      const source = this.selected() ?? sources.find(s => !s.originalId && s.mode === 'characters') ??
        sources.find(s => !s.originalId) ?? sources[0];
      if (source) this.select(source, source === this.selected() ? this.sceneModels() : this.configuredScenes);
      else this.loading.set(false);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  private reset() {
    this.clearStory();
    this.loading.set(true);
    this.status.set('');
    this.error.set('');
    this.events.set(new Map());
    this.transcript.set(null);
    this.dialogueElapsed.set(undefined);
    this.analysis.set(null);
    this.scenes.set([]);
  }

  private sourceKey() {
    const { transcriptId, dialogueId, mode, models } = this.selected()!;
    return { inputRevision: this.revision(), transcriptId, dialogueId, mode,
      ...(models && Object.keys(models).length ? { models } : {}) };
  }

  private key() {
    const sceneModels = this.sceneModels();
    return { ...this.sourceKey(), ...(Object.keys(sceneModels).length ? { sceneModels } : {}) };
  }

  private storyKey() {
    const storyModels = this.storyModels();
    return { ...this.key(), analysisId: this.analysis()!.analysisId,
      ...(Object.keys(storyModels).length ? { storyModels } : {}) };
  }

  readonly continuityKey = computed(() => ({ ...this.storyKey(), narrativeId: this.story()!.narrativeId }));

  // @requirement REQ-REV-004
  readonly recheckSources = computed(() => {
    const sources: { title: string; key: RecheckKey }[] = [{ title: 'Только хронология', key: this.sourceKey() }];
    const analysis = this.analysis();
    if (!analysis) return sources;
    const scenes = { ...this.key(), analysisId: analysis.analysisId };
    sources.push({ title: 'Хронология и разбор сцен', key: scenes });
    if (!this.story()) return sources;
    sources.push({ title: 'Хронология, разбор и пересказ', key: this.continuityKey() });
    const check = this.continuity();
    if (check?.expanded() && check.report()) {
      const key = { ...check.key(), continuityId: check.report()!.continuityId };
      sources.push({ title: 'Хронология, разбор, пересказ и проверка персонажей и линий', key });
    }
    return sources;
  });
  readonly insightSource = computed(() => this.story() ? this.continuityKey() : this.analysis()
    ? { ...this.key(), analysisId: this.analysis()!.analysisId } : this.sourceKey());
  readonly recheckBlocked = computed(() => this.sceneActive() || !!this.audit()?.active() || !!this.insights()?.active() ||
    !!this.insights()?.reading() || this.readingStory() || !!this.continuity()?.reading());

  // Пока автор принимал решения, другой экземпляр мог заменить разбор или пересказ.
  afterAudit(sources: SceneSource[]) {
    this.sources.set(sources);
    if (this.analysis()?.analysisId !== this.variant()?.analysisId) {
      this.select(this.selected()!, this.sceneModels(), this.storyModels());
    } else if (this.story()?.narrativeId !== this.storyVariant()?.narrativeId) {
      this.selectStory(this.storyModels());
    }
  }

  async select(source: SourceCard, models: SceneModels = this.configuredScenes, storyModels: StoryModels = this.configuredStory) {
    if (this.active() || this.dirty()) return;
    const request = ++this.request;
    this.choice.set(source.dialogueId);
    this.sceneModels.set(models);
    this.storyModels.set(storyModels);
    this.reset();
    const { streamIndex, bundleId, revision, transcriptId, dialogueId, mode } = source;
    const key = this.key();
    try {
      const [{ transcript }, { dialogue }, { analysis }] = await Promise.all([
        this.bridge.call('transcript', { inputRevision: this.revision(), streamIndex, bundleId, revision, transcriptId }),
        this.bridge.call('dialogue', this.sourceKey()),
        this.bridge.call('scenes', key),
      ]);
      if (request !== this.request) return;
      if (transcript?.transcriptId !== transcriptId || transcript.bundleId !== bundleId ||
        transcript.revision !== revision || transcript.streamIndex !== streamIndex ||
        dialogue?.dialogueId !== dialogueId || dialogue.transcriptId !== transcriptId ||
        (dialogue.mode ?? 'dialogue') !== mode || dialogue.events.length !== source.eventCount) {
        throw new Error('Хронология изменилась. Обновите список и проверьте версию расшифровки и дорожку.');
      }
      const events = evidence(dialogue, transcript);
      if (this.variant() && analysis?.analysisId !== this.variant()?.analysisId) {
        throw new Error('Версия разбора изменилась. Обновите список.');
      }
      if (analysis) this.accept(analysis, events);
      this.events.set(events);
      this.transcript.set(transcript);
      this.dialogueElapsed.set(dialogue.elapsedMs);
      this.loading.set(false);
      if (this.storyVariant()) this.selectStory(this.storyModels());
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
    this.clearStory();
    const current = this.variant();
    if (current?.analysisId !== analysis.analysisId || !('elapsedMs' in current)) {
      this.updateVariant({
        sceneModels: this.sceneModels(), analysisId: analysis.analysisId, edited: analysis.edited,
        elapsedMs: analysis.elapsedMs, sceneCount: analysis.scenes.length, narratives: [],
        blockCount: analysis.scenes.reduce((n, s) => n + s.blocks.length, 0),
      });
      this.storyModels.set(this.configuredStory);
    }
  }

  private updateVariant(next: AnalysisCard) {
    const current = this.variant();
    const variants = current ? this.variants().map(v => v === current ? next : v) : [...this.variants(), next];
    const source = this.selected();
    this.sources.update(list => list.map(s => s === source ? { ...s, variants } : s));
  }

  private clearStory() {
    ++this.storyRequest;
    this.story.set(null);
    this.readingStory.set(false);
  }

  // @requirement REQ-PLT-001
  // @requirement REQ-PLT-002
  async selectStory(models: StoryModels) {
    if (!this.analysis() || this.active() || this.dirty()) return;
    this.clearStory();
    this.storyModels.set(models);
    this.finish('');
    const variant = this.storyVariant();
    if (!variant) return;
    const request = this.storyRequest;
    this.readingStory.set(true);
    try {
      const { result } = await this.bridge.call('narrative', this.storyKey());
      if (request === this.storyRequest) this.acceptStory(result, variant.narrativeId);
    } catch (problem) {
      if (request === this.storyRequest) this.error.set((problem as Problem).message);
    } finally {
      if (request === this.storyRequest) this.readingStory.set(false);
    }
  }

  private acceptStory(result: Narrative | null, expected: string) {
    const invalid = (id: number) => !Number.isInteger(id) || id < 1 || id > this.scenes().length;
    if (!result || !expected || result.analysisId !== this.analysis()?.analysisId ||
      result.narrativeId !== expected || !result.threads.length || !result.plan.length || !result.recap.length ||
      [...result.threads, ...result.plan, ...result.recap].some(p => !p.sceneIds.length || p.sceneIds.some(invalid)) ||
      result.links.some(link => invalid(link.fromScene) || invalid(link.toScene))) {
      throw new Error('Пересказ не соответствует выбранному разбору. Обновите список.');
    }
    this.story.set(result);
    this.updateStory({
      checks: this.storyVariant()?.checks,
      narrativeId: expected, storyModels: this.storyModels(), elapsedMs: result.elapsedMs,
      threadCount: result.threads.length, recapCount: result.recap.length,
    });
  }

  private updateStory(next: StoryCard) {
    const previous = this.storyVariant();
    const narratives = previous ? this.narratives().map(n => n === previous ? next : n) : [...this.narratives(), next];
    this.updateVariant({ ...this.variant()!, narratives });
  }

  focusScene(id: number) {
    document.getElementById(`scene-${id}`)?.focus();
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
    if (this.editingBlocked()) return;
    this.scenes.update(list => list.map((scene, index) => index === i ? { ...scene, ...patch } : scene));
    this.status.set('');
  }

  editBlock(i: number, j: number, text: string) {
    this.edit(i, { blocks: this.scenes()[i].blocks.map((b, n) => n === j ? { ...b, text } : b) });
  }

  merge(i: number) {
    const list = [...this.scenes()];
    const a = list[i], b = list[i + 1];
    if (!b || this.editingBlocked()) return;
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
    if (this.editingBlocked() || (!j && !offset)) return;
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
    if (!this.sceneDirty() || this.active() || this.invalid()) return;
    this.stage = 'scenes';
    const request = ++this.request;
    ++this.storyRequest;
    this.readingStory.set(false);
    this.sceneActive.set(true);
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
  async generate(stage: keyof typeof this.labels = 'scenes') {
    if (this.active() || this.dirty() || this.readingStory() || !this.events().size) return;
    if (stage === 'continuity') {
      if (!this.story() || !this.continuity()?.canGenerate()) return;
    } else if (stage === 'narrative') {
      if (!this.analysis() || (this.storyVariant() && !window.confirm('Заменить пересказ с этими настройками?'))) return;
    } else if (this.analysis() && !window.confirm('Заменить разбор сцен? Будут потеряны правки и пересказы этого варианта.')) return;
    this.stage = stage;
    const request = ++this.request;
    this.sceneActive.set(true);
    this.status.set(`${this.labels[stage]}…`);
    this.error.set('');
    try {
      const { runId } = await this.start(stage);
      if (request === this.request) this.runId.set(runId);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  private start(stage: keyof typeof this.labels) {
    switch (stage) {
      case 'continuity': return this.bridge.call('generateContinuity', this.continuity()!.key());
      case 'narrative': return this.bridge.call('generateNarrative', this.storyKey());
      case 'scenes': return this.bridge.call('generateScenes', {
        ...this.key(), analysisId: this.analysis()?.analysisId ?? null,
      });
    }
  }

  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    try {
      const { accepted } = await this.bridge.call('stop', { runId });
      if (!accepted) throw new Error('Остановка отклонена. Ожидается результат.');
    } catch (problem) {
      if (runId !== this.runId()) return;
      this.error.set((problem as Problem).message);
      this.stopping.set(false);
    }
  }

  clearCheckNotice() {
    if (!this.checkNotice || this.active()) return;
    this.checkNotice = false;
    this.status.set('');
    this.error.set('');
  }

  private finish(status: string, error = '') {
    this.checkNotice = this.sceneActive() && this.stage === 'continuity';
    this.status.set(status);
    this.error.set(error);
    this.loading.set(false);
    this.sceneActive.set(false);
    this.runId.set('');
    this.stopping.set(false);
  }

  private async receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() || event.stage !== this.stage) return;
    const label = this.labels[this.stage];
    switch (event.event) {
      case 'progress':
        this.status.set(event.current != null && event.total != null
          ? `${label} · ${event.current} из ${event.total}` : `${label}…`);
        break;
      case 'stopped': return this.finish(this.stage === 'continuity' ? 'Проверка остановлена' :
        this.stage === 'scenes' ? 'Разбор остановлен' : 'Создание пересказа остановлено');
      case 'failed': return this.finish('', event.error.message);
      // @requirement REQ-PLT-005
      case 'continuityReady': {
        this.runId.set('');
        this.status.set('Чтение проверки…');
        const request = this.request;
        try {
          const check = await this.continuity()!.read(event.continuityId);
          if (request !== this.request) return;
          if (!check) return this.finish('', 'Проверка изменилась. Обновите список.');
          const story = this.storyVariant()!;
          this.updateStory({ ...story, checks: [...(story.checks ?? []), check] });
          this.finish('Проверка готова');
          this.saved.emit();
        } catch (problem) {
          if (request === this.request) this.finish('', (problem as Problem).message);
        }
        break;
      }
      case 'narrativeReady':
      case 'scenesReady': {
        this.runId.set('');
        this.status.set('Чтение результата…');
        this.clearStory();
        const request = this.request;
        try {
          if (event.event === 'narrativeReady') {
            this.updateStory({ narrativeId: event.narrativeId, storyModels: this.storyModels() });
            const { result } = await this.bridge.call('narrative', this.storyKey());
            if (request !== this.request) return;
            this.acceptStory(result, event.narrativeId);
            this.finish('Пересказ готов');
          } else {
            this.analysis.set(null);
            this.scenes.set([]);
            this.updateVariant({ analysisId: event.analysisId, sceneModels: this.sceneModels(), narratives: [] });
            const { analysis } = await this.bridge.call('scenes', this.key());
            if (request !== this.request) return;
            if (!analysis || analysis.analysisId !== event.analysisId) throw new Error('Версия разбора изменилась. Обновите список.');
            this.accept(analysis);
            this.finish('Разбор готов');
          }
          this.saved.emit();
        } catch (problem) {
          if (request !== this.request) return;
          if (event.event === 'scenesReady') this.events.set(new Map());
          const message = (problem as Problem).message;
          this.finish('', message.includes('Обновите список') ? message : `${message} Обновите список.`);
        }
      }
    }
  }
}
