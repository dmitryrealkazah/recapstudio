import { Component, computed, inject, input, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Cast, CastEdit, CastGroup, DialogueModel, Face, hasTalkNet, hasWeSpeaker, matchesTranscript, Operations, Problem, Project, RunEvent, SpeechModelEntry } from '../../bridge';
import { dialogueLabels, SpeakerRows } from '../plot/insights';
import { timecode } from '../generation/dialogue';
import { Draft } from '../materials/draft';
import { Profiles } from '../models/profiles';

@Component({
  selector: 'app-cast',
  imports: [SpeakerRows],
  templateUrl: './cast.html',
  styleUrls: ['../shell/controls.css', './cast.css'],
})
export class CastView {
  private readonly bridge = inject(BRIDGE);
  private readonly draft = inject(Draft);
  private readonly profiles = inject(Profiles);
  readonly eventsModel = computed(() => this.profiles.assignments().events);
  private speechModels: SpeechModelEntry[] = [];
  private alignmentModels: SpeechModelEntry[] = [];
  readonly transcripts = signal<{ id: string; label: string }[]>([]);
  readonly transcriptId = signal('');
  private task = '';
  readonly project = input.required<Project>();
  readonly models = output();
  readonly recognized = output();
  readonly time = timecode;
  readonly catalog = signal<Cast | null>(null);
  readonly hasAnalysis = computed(() => this.catalog()?.groups.some(g => g.autoName || g.evidence?.length));
  readonly installed = signal(false);
  readonly method = signal<'sface' | 'mobilefacenet' | 'ensemble'>('sface');
  // @requirement REQ-CAST-010
  readonly voiceModel = signal<DialogueModel | 'profiles' | ''>('community');
  readonly dialogueLabels = dialogueLabels;
  readonly fullTrack = computed(() => this.voiceModel() === 'tracks' || this.voiceModel() === 'community');
  readonly talkNet = signal(false);
  readonly voiceInstalled = signal(false);
  readonly missing = computed(() => (this.fullTrack() && !this.talkNet()) ||
    (this.voiceModel() === 'profiles' || this.voiceModel() === 'tracks') && !this.voiceInstalled());
  readonly mobileInstalled = signal(false);
  readonly canRegroup = computed(() => this.catalog()?.canRegroup &&
    (this.method() === 'mobilefacenet' || this.installed()) &&
    (this.method() === 'sface' || this.mobileInstalled()));
  readonly loading = signal(false);
  readonly active = signal(false);
  readonly runId = signal('');
  readonly stopping = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  readonly filter = signal('');
  readonly first = signal(0);
  readonly limit = 24;
  readonly filtered = computed(() => {
    const query = this.filter().trim().toLowerCase();
    return this.catalog()?.groups.filter(g => this.label(g).toLowerCase().includes(query)) ?? [];
  });
  readonly group = signal<CastGroup | null>(null);
  readonly target = signal<CastGroup | null>(null);
  readonly confirming = signal(false);
  readonly name = signal('');
  readonly offset = signal(0);
  readonly faces = signal<Face[]>([]);
  readonly reading = signal(false);
  readonly emptySelection = new Set<string>();
  readonly selected = signal(this.emptySelection);
  readonly faceIds = computed(() => Array.from(this.selected()));
  // @requirement REQ-CAST-002
  readonly pairs = computed(() => {
    const cast = this.catalog();
    if (!cast?.suggestions?.length) return [];
    const groups = new Map(cast.groups.map(g => [g.id, g]));
    // @requirement REQ-CAST-011
    return cast.suggestions.flatMap(({ id, targetId, score, reason, voiceSupport }) => {
      const source = groups.get(id);
      const target = groups.get(targetId);
      return source && target && source !== target ? [{ source, target, score, reason, voiceSupport }] : [];
    });
  });
  readonly pairLocked = computed(() => this.active() || this.loading() || this.reading() ||
    this.confirming() || !!this.selected().size || this.name() !== (this.group()?.name ?? ''));
  private request = 0;
  private readonly revision = computed(() => ({ inputRevision: this.project().inputRevision }));

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => this.finish('', problem.message),
    });
  }

  ngOnChanges(changes: SimpleChanges) {
    const previous: Project | undefined = changes['project']?.previousValue;
    const current = this.project();
    if (!previous || previous.path !== current.path || previous.inputRevision !== current.inputRevision ||
        previous.film !== current.film) {
      this.catalog.set(null);
      this.voiceModel.set('community');
      this.installed.set(false);
      this.finish('');
      this.open(null);
      this.refresh();
    }
  }

  ngOnDestroy() {
    ++this.request;
  }

  label(group: CastGroup) {
    return group.name ? `${group.name} · ${group.id}` : group.id;
  }

  chooseMethod(value: string) {
    if (value === 'sface' || value === 'mobilefacenet' || value === 'ensemble') this.method.set(value);
  }

  chooseVoice(value: string) {
    if (value === '' || value === 'profiles' || value === 'tracks' || value === 'community') this.voiceModel.set(value);
  }

  // @requirement REQ-CAST-004
  compare(source: CastGroup, target: CastGroup, list: HTMLDetailsElement) {
    if (this.pairLocked() || !this.pairs().some(p => p.source === source && p.target === target)) return;
    this.open(source);
    this.target.set(target);
    this.confirming.set(true);
    list.open = false;
  }

  // @requirement REQ-CAST-003
  async refresh() {
    if (this.active() || this.reading()) return;
    const request = ++this.request;
    this.loading.set(true);
    this.transcripts.set([]);
    this.transcriptId.set('');
    this.error.set('');
    this.status.set('Чтение каталога…');
    const [models, catalog] = await Promise.allSettled([
      this.bridge.call('models', { locations: true }),
      this.bridge.call('cast', this.revision()),
    ]);
    if (request !== this.request) return;
    this.finish('');
    this.speechModels = models.status === 'fulfilled' ? models.value.speechModels ?? [] : [];
    this.alignmentModels = models.status === 'fulfilled' ? models.value.alignmentModels ?? [] : [];
    this.voiceInstalled.set(models.status === 'fulfilled' && hasWeSpeaker(models.value.comparisonModels));
    this.talkNet.set(models.status === 'fulfilled' && hasTalkNet(models.value.comparisonModels));
    this.installed.set(models.status === 'fulfilled' &&
      !!models.value.faceModels?.some(m => m.state === 'downloaded'));
    this.mobileInstalled.set(models.status === 'fulfilled' && !!models.value.comparisonModels?.some(
      m => m.bundleId.toLowerCase() === 'sangwan001/findly-mobilefacenet' && m.state === 'downloaded'));
    if (catalog.status === 'fulfilled') this.accept(catalog.value.cast);
    else this.error.set(catalog.reason.message);
    if (models.status === 'rejected' && !this.error()) this.error.set(models.reason.message);
  }

  private accept(cast: Cast | null) {
    if (!cast || cast.castId !== this.catalog()?.castId) return this.reset(cast);
    // Версия фиксирует состав групп и правки, но не качество и миниатюры.
    this.catalog.set(cast);
    const source = this.group();
    if (!source) return;
    const updated = cast.groups.find(g => g.id === source.id);
    if (!updated) return this.open(null);
    this.group.set(updated);
    const target = this.target();
    if (target) this.target.set(cast.groups.find(g => g.id === target.id) ?? null);
    this.confirming.set(false);
    this.faces.set([]);
    this.page(this.offset());
  }

  private reset(cast: Cast | null) {
    this.catalog.set(cast);
    this.first.set(0);
    this.filter.set('');
    this.open(null);
  }

  // @requirement REQ-CAST-007
  async findTranscripts() {
    if (this.active() || this.loading() || this.reading()) return;
    const request = ++this.request;
    this.loading.set(true);
    this.error.set('');
    this.status.set('Поиск сохранённых расшифровок…');
    this.transcripts.set([]);
    this.transcriptId.set('');
    try {
      const tracks = await this.draft.recognitionTracks(this.project());
      const found = [];
      for (const track of tracks) {
        for (const { bundleId, revision, title } of this.speechModels) {
          if (request !== this.request) return;
          const params = { ...this.revision(), streamIndex: track.index, bundleId, revision };
          const { transcript } = await this.bridge.call('transcript', params);
          if (!transcript?.segments.length || !matchesTranscript(transcript, params)) continue;
          const label = [`Дорожка ${track.index}`, track.language, track.title, title].filter(Boolean).join(' · ');
          found.push({ id: transcript.transcriptId, label: `${label} · Исходная` });
          // @requirement REQ-CAST-010
          for (const model of this.alignmentModels) {
            if (request !== this.request) return;
            const alignment = { sourceTranscriptId: transcript.transcriptId,
              bundleId: model.bundleId, revision: model.revision };
            const query = { ...params, alignment };
            const { transcript: variant } = await this.bridge.call('transcript', query);
            if (variant?.segments.length && matchesTranscript(variant, query)) {
              found.push({ id: variant.transcriptId, label: `${label} · Время слов · ${model.title} · ${model.revision.slice(0, 8)}` });
            }
          }
        }
      }
      if (request !== this.request) return;
      this.transcripts.set(found);
      this.finish(found.length ? '' : 'Нет непустых расшифровок. Подготовьте речь на вкладке «Распознавание».');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-CAST-002
  // @requirement REQ-CAST-007
  async start(operation?: 'names' | 'regroup') {
    if (this.active() || this.loading() || this.reading()) return;
    const cast = this.catalog();
    let params: Operations['recognizeCast'][0] = this.revision();
    if (operation === 'names') {
      const target = this.eventsModel();
      const transcriptId = this.transcriptId();
      // @requirement REQ-FACT-010
      // @requirement REQ-CAST-010
      const voiceModel = this.voiceModel();
      if (!cast || !target || !this.transcripts().some(t => t.id === transcriptId) || this.missing()) return;
      params = { ...this.revision(), operation, castId: cast.castId, transcriptId, target,
        ...(voiceModel ? { voiceModel } : {}) };
    } else if (operation === 'regroup') {
      // @requirement REQ-CAST-002
      if (!cast || !this.canRegroup()) return;
      const faceModel = this.method();
      params = { ...this.revision(), operation, castId: cast.castId,
        ...(faceModel === 'sface' ? {} : { faceModel }) };
    } else if (!this.installed()) return;
    const request = ++this.request;
    this.active.set(true);
    this.task = operation === 'names' ? (this.fullTrack() ? 'Распознавание персонажей и диалогов' : 'Определение имён') :
      operation === 'regroup' ? 'Повторное сопоставление лиц' : 'Поиск и сравнение лиц';
    this.status.set(`${this.task}…`);
    this.error.set('');
    try {
      const { runId } = await this.bridge.call('recognizeCast', params);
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
      if (!accepted) throw new Error('Запрос отклонён.');
    } catch (problem) {
      if (this.runId() !== runId) return;
      this.stopping.set(false);
      this.error.set(`Не удалось остановить: ${(problem as Problem).message}`);
    }
  }

  private finish(status: string, error = '') {
    this.status.set(status);
    this.error.set(error);
    this.runId.set('');
    this.stopping.set(false);
    this.active.set(false);
    this.loading.set(false);
  }

  private async receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() || event.stage !== 'cast') return;
    switch (event.event) {
      case 'progress':
        this.status.set(event.current != null && event.total != null
          ? `${this.task} · ${event.current} из ${event.total}` : `${this.task}…`);
        return;
      case 'failed': return this.finish('', event.error.message);
      case 'stopped': return this.finish(`${this.task}: остановлено`);
      case 'castReady': {
        const request = ++this.request;
        this.runId.set('');
        this.status.set('Чтение каталога…');
        try {
          const { cast } = await this.bridge.call('cast', this.revision());
          if (request !== this.request) return;
          this.recognized.emit();
          if (!cast) {
            this.reset(null);
            return this.finish('', 'Готовый каталог не найден. Обновите список.');
          }
          this.finish(`${this.task}: готово`);
          this.accept(cast);
        } catch (problem) {
          if (request === this.request) this.finish('', (problem as Problem).message);
        }
      }
    }
  }

  open(group: CastGroup | null) {
    if (this.reading()) ++this.request;
    this.group.set(group);
    this.name.set(group?.name ?? '');
    this.target.set(null);
    this.confirming.set(false);
    this.selected.set(this.emptySelection);
    this.faces.set([]);
    this.offset.set(0);
    this.reading.set(false);
    if (group) this.page(0);
  }

  async page(offset: number) {
    const group = this.group();
    const cast = this.catalog();
    if (!group || !cast || this.active() || this.loading()) return;
    const request = ++this.request;
    this.reading.set(true);
    this.error.set('');
    try {
      const { faces, total } = await this.bridge.call('castFaces', {
        ...this.revision(), castId: cast.castId, id: group.id, offset,
      });
      if (request !== this.request) return;
      if (total !== group.count || !faces.length) throw new Error('Обновите каталог персонажей.');
      this.faces.set(faces);
      this.offset.set(offset);
    } catch (problem) {
      if (request === this.request) this.error.set((problem as Problem).message);
    } finally {
      if (request === this.request) this.reading.set(false);
    }
  }

  toggle(id: string) {
    const ids = new Set(this.selected());
    if (ids.has(id)) ids.delete(id);
    else ids.add(id);
    this.selected.set(ids);
  }

  // @requirement REQ-CAST-004
  // @requirement REQ-CAST-008
  async edit(change: CastEdit) {
    const group = this.group();
    const current = this.catalog();
    if (!group || !current || this.active() || this.loading() || this.reading()) return;
    if (change.action === 'merge' && (!this.confirming() || this.selected().size ||
      change.targetId !== this.target()?.id)) return;
    const request = ++this.request;
    this.active.set(true);
    this.confirming.set(false);
    this.status.set('Сохранение правки…');
    this.error.set('');
    try {
      const { cast } = await this.bridge.call('editCast', {
        ...this.revision(), castId: current.castId, id: group.id, ...change,
      });
      if (request !== this.request) return;
      if (!cast) throw new Error('Каталог недоступен. Обновите список.');
      this.catalog.set(cast);
      if (this.first() >= this.filtered().length) this.first.set(0);
      this.finish('Правка сохранена');
      const id = change.action === 'merge' ? change.targetId : group.id;
      const updated = cast.groups.find(g => g.id === id) ?? null;
      if (updated && (change.action === 'rename' || change.action === 'exclude')) {
        this.group.set(updated);
        const target = this.target();
        if (target) this.target.set(cast.groups.find(g => g.id === target.id) ?? null);
        if (change.action === 'rename' || this.name().trim() === group.name) this.name.set(updated.name);
      } else {
        this.open(updated);
      }
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }
}
