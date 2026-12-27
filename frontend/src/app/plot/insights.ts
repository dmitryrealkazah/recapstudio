import { Component, computed, inject, input, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Dialogue, Fact, hasWeSpeaker, Insight, InsightInputs, InsightSummary, Problem, RecheckKey, ReviewRow,
  RunEvent, Scene, Transcript } from '../../bridge';
import { timecode } from '../generation/dialogue';
import { describe, profile, Profiles, same } from '../models/profiles';

type Kind = InsightSummary['kind'];
type Expected = Omit<InsightSummary, 'elapsedMs'>;
export const roleNames = {
  speaker: 'Говорит', addressee: 'Адресат', actor: 'Действует', subject: 'Предмет речи',
  action: 'Действие', state: 'Состояние',
};

@Component({
  selector: 'app-insights',
  templateUrl: './insights.html',
  styleUrls: ['../shell/controls.css', './recheck.css'],
})
export class Insights {
  private readonly bridge = inject(BRIDGE);
  readonly profiles = inject(Profiles);
  readonly source = input.required<RecheckKey>();
  readonly speech = input.required<Transcript>();
  readonly events = input.required<Map<string, Dialogue['events'][number]>>();
  readonly scenes = input.required<Scene[]>();
  readonly blocked = input.required<boolean>();
  readonly ask = output<{ id: string; claim: string }>();
  readonly scene = output<number>();
  readonly saved = output();
  readonly expanded = signal(false);
  readonly active = signal(false);
  readonly reading = signal(false);
  readonly locked = computed(() => this.blocked() || this.active() || this.reading());
  readonly runId = signal('');
  readonly stopping = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  readonly items = signal<InsightSummary[]>([]);
  readonly result = signal<Insight | null>(null);
  readonly memory = signal('');
  readonly voices = signal('');
  readonly method = signal<InsightSummary['voiceModel']>(undefined);
  readonly voiceInstalled = signal(false);
  readonly modelError = signal('');
  private modelRequest = 0;
  readonly voiceLabels = { builtin: 'Встроенный способ', wespeaker: 'WeSpeaker',
    profiles: 'Голосовые профили · Silero VAD + WeSpeaker' };
  readonly inputs = computed<InsightInputs>(() => ({
    ...(this.memory() ? { memoryId: this.memory() } : {}),
    ...(this.voices() ? { speakersId: this.voices() } : {}),
  }));
  readonly segments = computed(() => new Map(this.speech().segments.map(s => [s.segmentId, s])));
  readonly time = timecode;
  readonly describe = describe;
  readonly profile = profile;
  readonly labels = { speakers: 'Голоса', facts: 'Память', review: 'Проверка предложений', draft: 'Вариант по фактам' };
  readonly kinds = { fact: 'Факт', belief: 'Убеждение', suspicion: 'Подозрение', knowledge: 'Знание',
    motive: 'Мотив', plan: 'Намерение', uncertain: 'Не подтверждено' };
  readonly speaker = { candidate: 'Возможный говорящий', narrator: 'Возможный рассказчик', unknown: 'Не установлен' };
  readonly verdict = { confirmed: 'Подтверждено', conflict: 'Противоречие', uncertain: 'Недостаточно данных',
    missing: 'Возможный пропуск' };
  readonly roles = roleNames;
  readonly roleKeys = Object.keys(roleNames) as (keyof typeof roleNames)[];
  readonly models = computed(() => this.profiles.pick('blocks', 'scenes', 'threads', 'plan', 'recap'));
  private request = 0;
  private pending?: Omit<Expected, 'insightId'>;

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => this.finish('', problem.message),
    });
  }

  ngOnDestroy() { ++this.request; ++this.modelRequest; }

  ngOnChanges(changes: SimpleChanges) {
    if (!changes['source']) return;
    ++this.request;
    this.finish('');
    this.items.set([]);
    this.result.set(null);
    this.memory.set('');
    this.voices.set('');
    if (this.expanded()) this.list();
  }

  toggle() {
    if (this.locked()) return;
    this.expanded.update(open => !open);
    if (this.expanded()) {
      this.list();
      this.checkModels();
    }
  }

  chooseMethod(value: string) {
    if (value === '') this.method.set(undefined);
    if (value === 'wespeaker' || value === 'profiles') this.method.set(value);
  }

  private async checkModels() {
    const request = ++this.modelRequest;
    this.voiceInstalled.set(false);
    this.modelError.set('');
    try {
      const { comparisonModels } = await this.bridge.call('models', { locations: true });
      if (request === this.modelRequest) this.voiceInstalled.set(hasWeSpeaker(comparisonModels));
    } catch (problem) {
      if (request === this.modelRequest) this.modelError.set((problem as Problem).message);
    }
  }

  private async list() {
    const request = ++this.request;
    this.reading.set(true);
    try {
      const { items } = await this.bridge.call('insights', this.source());
      if (request !== this.request) return;
      this.items.set(items);
      if (!items.some(i => i.insightId === this.memory() && i.kind === 'facts')) this.memory.set('');
      if (!items.some(i => i.insightId === this.voices() && i.kind === 'speakers')) this.voices.set('');
      if (!items.some(i => i.insightId === this.result()?.insightId)) this.result.set(null);
      this.finish('');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  private key(kind: Kind) {
    if (kind === 'review') return this.source();
    const { inputRevision, dialogueId, transcriptId, mode, models } = this.source();
    return { inputRevision, dialogueId, transcriptId, mode, ...(models ? { models } : {}) };
  }

  // @requirement REQ-FACT-006
  // @requirement REQ-FACT-008
  async generate(kind: Kind) {
    // @requirement REQ-FACT-010
    const voiceModel = kind === 'speakers' ? this.method() : undefined;
    if (voiceModel && !this.voiceInstalled()) return;
    if (this.locked() || (kind === 'review' && !this.source().narrativeId) ||
      ((kind === 'review' || kind === 'draft') && !this.memory())) return;
    const request = ++this.request;
    const target = kind === 'facts' || kind === 'review' ? this.profiles.assignments().audit : undefined;
    const options = {
      kind,
      ...(voiceModel ? { voiceModel } : {}),
      ...(kind === 'facts' && this.voices() ? { speakersId: this.voices() } : {}),
      ...(kind === 'draft' || kind === 'review' ? { memoryId: this.memory() } : {}),
      ...(kind === 'draft' ? { modelsForDraft: this.models() } : {}),
    };
    this.pending = { ...options, target: target ?? null };
    this.active.set(true);
    this.status.set(`${this.labels[kind]}…`);
    this.error.set('');
    try {
      const { runId } = await this.bridge.call('generateInsight', {
        ...this.key(kind), ...options, ...(target ? { target } : {}),
      });
      if (request === this.request) this.runId.set(runId);
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-FACT-001
  async open(expected: Expected, published = false) {
    if (!published && this.locked()) return;
    const request = ++this.request;
    this.reading.set(true);
    this.status.set('Чтение анализа…');
    this.error.set('');
    try {
      const { result } = await this.bridge.call('insight', {
        ...this.key(expected.kind), insightId: expected.insightId,
      });
      if (request !== this.request) return;
      if (!result || result.insightId !== expected.insightId || result.kind !== expected.kind ||
        result.voiceModel !== expected.voiceModel ||
        (result.memoryId ?? '') !== (expected.memoryId ?? '') || (result.speakersId ?? '') !== (expected.speakersId ?? '') ||
        !same(result.modelsForDraft ?? {}, expected.modelsForDraft ?? {}) ||
        !same({ audit: result.target ?? undefined }, { audit: expected.target ?? undefined }) ||
        !this.validSources(result)) throw new Error('Анализ не соответствует источникам. Обновите список.');
      this.result.set(result);
      if (result.kind === 'speakers') this.voices.set(result.insightId);
      if (result.kind === 'facts') this.memory.set(result.insightId);
      if (result.memoryId) this.memory.set(result.memoryId);
      if (published) {
        this.items.update(items => [{ ...expected, elapsedMs: result.elapsedMs },
          ...items.filter(i => i.insightId !== result.insightId)]);
        this.saved.emit();
      }
      this.finish('');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  private validSources(result: Insight) {
    const valid = (row: Fact | ReviewRow) => row.segmentIds.every(id => this.segments().has(id)) &&
      row.eventIds.every(id => this.events().has(id));
    switch (result.kind) {
      case 'speakers': return result.speakers.every(s => this.segments().has(s.segmentId));
      case 'facts': return result.facts.every(valid);
      case 'review': return !!this.source().narrativeId && result.rows.every(r =>
        valid(r) && r.sceneIds.every(id => !!this.scenes()[id - 1]));
      case 'draft': return result.scenes.every(s => s.blocks.every(b => b.eventIds.every(id => this.events().has(id))));
    }
  }

  // @requirement REQ-FACT-007
  readonly groups = computed(() => {
    const result = this.result();
    if (result?.kind !== 'review') return [];
    return ['Проверка утверждений', 'Возможные пропуски'].map((title, i) => ({
      title, rows: result.rows.filter(row => (row.status === 'missing') === !!i).map(row => {
        const ids = new Set(row.eventIds);
        if (!ids.size) {
          for (const [id, event] of this.events()) {
            if (event.segmentIds.some(s => row.segmentIds.includes(s))) ids.add(id);
          }
        }
        if (!ids.size) for (const id of row.sceneIds) {
          for (const block of this.scenes()[id - 1].blocks) block.eventIds.forEach(e => ids.add(e));
        }
        return { row, ids: [...ids] };
      }),
    }));
  });

  async stop() {
    const runId = this.runId();
    if (!runId || this.stopping()) return;
    this.stopping.set(true);
    try {
      const { accepted } = await this.bridge.call('stop', { runId });
      if (!accepted) throw new Error('Остановка отклонена. Ожидается результат.');
    } catch (problem) {
      if (runId === this.runId()) {
        this.error.set((problem as Problem).message);
        this.stopping.set(false);
      }
    }
  }

  private receive(event: RunEvent) {
    if (!this.pending || !this.runId() || event.runId !== this.runId() || event.stage !== 'insight') return;
    switch (event.event) {
      case 'progress':
        if (event.current != null && event.total != null)
          this.status.set(`${this.labels[this.pending.kind]} · ${event.current} из ${event.total}`);
        break;
      case 'failed': this.finish('', event.error.message); break;
      case 'stopped': this.finish('Анализ остановлен'); break;
      case 'insightReady':
        this.runId.set('');
        this.open({ ...this.pending, insightId: event.insightId }, true);
    }
  }

  private finish(status: string, error = '') {
    this.pending = undefined;
    this.active.set(false);
    this.reading.set(false);
    this.runId.set('');
    this.stopping.set(false);
    this.error.set(error);
    this.status.set(status);
  }
}
