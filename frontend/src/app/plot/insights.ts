import { Component, computed, inject, input, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, ClaimFrame, Dialogue, DialogueRow, Fact, FactRole, hasTalkNet, hasWeSpeaker, Insight, InsightInputs, InsightSummary, Problem, RecheckKey, ReviewRow,
  RunEvent, Scene, Target, Transcript } from '../../bridge';
import { timecode } from '../generation/dialogue';
import { describe, profile, Profiles, same } from '../models/profiles';
import { questionIndex, Questions, validClaims } from './draft-claims';

type Kind = InsightSummary['kind'];
type Expected = Omit<InsightSummary, 'elapsedMs'>;
const goalKey = (goal: InsightSummary['draftGoal']) => JSON.stringify(Object.entries(goal ?? {}).sort());
export const roleNames = {
  speaker: 'Говорит', addressee: 'Адресат', actor: 'Действует', subject: 'Предмет речи',
  action: 'Действие', state: 'Состояние',
};

export const dialogueLabels = {
  tracks: 'Вся дорожка · Silero VAD + WeSpeaker + TalkNet',
  community: 'Вся дорожка · pyannote Community-1 + TalkNet',
};

// @requirement REQ-FACT-012
// @requirement REQ-FACT-013
@Component({
  selector: 'app-speaker-rows',
  styleUrls: ['../shell/controls.css', './insights.css'],
  template: `
    <label>Фильтр диалогов
      <input #query type="search" placeholder="Голос, имя, ID, фраза или основание"
        [value]="filter()" (input)="filter.set(query.value)" />
    </label>
    <small>Фраз: {{ visible().length }} из {{ rows().length }}</small>
    <div class="phrases">
      @for (s of visible(); track s.segmentId) {
        <article>
          <small>{{ s.segmentId }} · {{ time(s.startMs) }} — {{ time(s.endMs) }}</small>
          <p>{{ s.text }}</p>
          @if (s.words?.length) {
            <small>Голоса по словам · время MKV в мс. Метка голоса не устанавливает личность.</small>
            <ol>
              @for (word of s.words; track word.index) {
                <li>{{ word.raw }} ·
                  @if (word.startMs != null && word.endMs != null) {
                    {{ word.startMs }}–{{ word.endMs }} ·
                  }
                  @if (word.voice && $index && s.words![$index - 1].voice && s.words![$index - 1].voice !== word.voice) {
                    Смена голоса:
                  }
                  {{ word.voice || 'Неизвестно: ' + word.reason }}
                </li>
              }
            </ol>
          }
          <strong>{{ basis[s.basis] }} {{ s.faceId }} {{ s.name }}</strong>
          · Голос: {{ s.voice || 'не определён' }}
          @if (s.mentionedName) {
            <p>О ком говорят: {{ s.mentionedName }}. Упоминание не связывает имя с лицом в кадре.</p>
          }
          <p>{{ s.reason }}</p>
          @if (s.frameIds.length) { <small>Кадры: {{ s.frameIds.join(', ') }}</small> }
        </article>
      } @empty { <p>Нет фраз для показа.</p> }
    </div>`,
})
export class SpeakerRows {
  readonly rows = input.required<DialogueRow[]>();
  readonly filter = signal('');
  readonly time = timecode;
  readonly basis = {
    direct: 'Совпала артикуляция:', profile: 'По голосовому профилю:',
    unknown: 'Говорящий не установлен', narrator: 'Возможный рассказчик',
  };
  readonly visible = computed(() => {
    const query = this.filter().trim().toLowerCase();
    return query ? this.rows().filter(s => [s.segmentId, s.voice, s.faceId, s.name, s.mentionedName, s.text, s.reason, this.basis[s.basis],
      ...s.words?.map(w => w.voice || w.reason) ?? []]
      .join(' ').toLowerCase().includes(query)) : this.rows();
  });

  ngOnChanges() { this.filter.set(''); }
}

@Component({
  selector: 'app-insights',
  imports: [SpeakerRows],
  templateUrl: './insights.html',
  styleUrls: ['../shell/controls.css', './insights.css', './recheck.css'],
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
  readonly theme = signal('');
  readonly minutes = signal('');
  readonly speed = signal('');
  readonly include = signal('');
  readonly exclude = signal('');
  readonly outcome = { shown: 'Показан исход', open: 'Вопрос открыт', unknown: 'Недостаточно данных' };

  chooseMemory(id: string) {
    if (this.memory() !== id) {
      this.include.set('');
      this.exclude.set('');
    }
    this.memory.set(id);
  }

  // @requirement REQ-GEN-008
  private draftOptions() {
    const ids = (value: string) => value.split(/[,\s]+/).filter(Boolean);
    const includeIds = ids(this.include()), excludeIds = ids(this.exclude());
    const theme = this.theme().trim(), minutes = Number(this.minutes()), wordsPerMinute = Number(this.speed());
    const timed = !!(this.minutes() || this.speed());
    if (timed && (!Number.isInteger(minutes) || minutes < 1 || minutes > 10 ||
      !Number.isSafeInteger(wordsPerMinute) || wordsPerMinute < 1)) {
      this.error.set('Укажите 1–10 минут и положительный целый темп в словах в минуту.');
      return null;
    }
    if (new Set([...includeIds, ...excludeIds]).size !== includeIds.length + excludeIds.length) {
      this.error.set('Повторяющиеся или противоречивые ID отбора.');
      return null;
    }
    const draftGoal = { ...(theme ? { theme } : {}), ...(timed ? { minutes, wordsPerMinute } : {}),
      ...(includeIds.length ? { includeIds } : {}), ...(excludeIds.length ? { excludeIds } : {}) };
    return Object.keys(draftGoal).length ? { draftGoal } : {};
  }
  readonly voices = signal('');
  // @requirement REQ-FACT-006
  readonly method = signal<InsightSummary['voiceModel']>('community');
  readonly voiceInstalled = signal(false);
  readonly talkNet = signal(false);
  readonly fullTrack = computed(() => this.method() === 'tracks' || this.method() === 'community');
  readonly needsVoice = computed(() => !!this.method() && this.method() !== 'community');
  readonly missing = computed(() => (this.fullTrack() && !this.talkNet()) || (this.needsVoice() && !this.voiceInstalled()));
  readonly modelError = signal('');
  private modelRequest = 0;
  readonly voiceLabels = { builtin: 'Встроенный способ', wespeaker: 'WeSpeaker',
    profiles: 'Голосовые профили · Silero VAD + WeSpeaker', ...dialogueLabels };
  readonly inputs = computed<InsightInputs>(() => ({
    ...(this.memory() ? { memoryId: this.memory() } : {}),
    ...(this.voices() ? { speakersId: this.voices() } : {}),
  }));
  readonly segments = computed(() => new Map(this.speech().segments.map(s => [s.segmentId, s])));
  readonly time = timecode;
  readonly describe = describe;
  readonly profile = profile;
  readonly labels = { speakers: 'Голоса', facts: 'Память', review: 'Проверка предложений', draft: 'Вариант по фактам',
    draftReview: 'Проверка варианта', draftVerification: 'Независимая перепроверка варианта',
    draftProposal: 'Предложение правки варианта',
    verification: 'Независимая перепроверка', correction: 'Исправленный пересказ' };
  readonly visual = signal(false);
  readonly reasoning = signal<Target['reasoning'] | undefined>(undefined);
  readonly assigned = computed(() => this.profiles.assignments()[this.visual() ? 'events' : 'audit']);
  readonly verificationTarget = computed(() => {
    const target = this.assigned();
    return target && { ...target, reasoning: this.reasoning() ?? target.reasoning };
  });
  readonly kinds = { fact: 'Факт', belief: 'Убеждение', suspicion: 'Подозрение', knowledge: 'Знание',
    motive: 'Мотив', plan: 'Намерение', uncertain: 'Не подтверждено' };
  readonly speaker = { candidate: 'Возможный говорящий', narrator: 'Возможный рассказчик', unknown: 'Не установлен' };
  readonly verdict = { confirmed: 'Подтверждено', conflict: 'Противоречие', uncertain: 'Недостаточно данных',
    missing: 'Возможный пропуск' };
  readonly roles = roleNames;
  readonly participants: FactRole[] = ['speaker', 'addressee', 'subject', 'actor'];
  readonly relationStatus = { suspicion: 'Подозрение', knowledge: 'Узнавание', belief: 'Убеждение',
    admission: 'Признание', denial: 'Отрицание', report: 'Сообщение' };

  // @requirement REQ-FACT-001
  relationText(f: Fact) {
    const r = f.relation!;
    return `${r.fromId} → ${r.toId} · ${r.negated ? 'не ' : ''}${r.predicate} · ${this.relationStatus[r.status]}: ` +
      `${r.holderId || 'говорящий не установлен'} · с ${this.time(f.knowledgeEvidenceMs ?? f.revealedMs!)} · ${f.segmentIds[0]}`;
  }

  // @requirement REQ-FACT-008
  private factAt(f: Fact, through: number, eventTimes: Map<string, number>, indexed: boolean): Fact {
    const eventIds = f.eventIds.filter(id => (eventTimes.get(id) ?? Infinity) <= through);
    if (!indexed) return f.relation ? { ...f, eventIds } : f;
    const frames = f.frames?.filter(frame => frame.timeMs !== null && frame.timeMs <= through &&
      (frame.segmentIds.length || frame.eventIds.some(id => eventIds.includes(id))));
    const shown = new Set(frames?.map(frame => frame.frameId));
    const roles = { ...f.roles };
    const participants = f.participants && { ...f.participants };
    const hidden = new Set<string>();
    let attributed = (f.knowledgeEvidenceMs ?? 0) <= through;
    if (participants) for (const key of this.participants) {
      const person = participants[key];
      if (!person.frameIds?.some(id => !shown.has(id))) continue;
      if (key === 'speaker') attributed = false;
      hidden.add(person.characterId);
      participants[key] = { characterId: '', basis: 'unknown', segmentId: person.segmentId };
      roles[key] = '';
    }
    const knowledge = (f.knowledge ?? []).map(k => ({ ...k, sinceMs: Math.max(k.sinceMs, f.knowledgeEvidenceMs ?? 0) }))
      .filter(k => k.sinceMs <= through && !hidden.has(k.characterId));
    return { ...f, eventIds, frames, participants, roles, knowledge, knownBy: knowledge.map(k => k.person),
      kind: f.knowledge?.length && !knowledge.length ? 'uncertain' : f.kind,
      relation: attributed ? f.relation : undefined, relationTarget: attributed ? f.relationTarget : undefined };
  }
  readonly basis = { direct: 'Совпадение речи и движения губ', profile: 'Гипотеза по голосовому профилю',
    narrator: 'Возможный рассказчик', unknown: 'Личность не установлена', phrase: 'По словам в реплике',
    reply: 'По ответу собеседника', introduction: 'По представлению в реплике' };
  readonly certainty = { reported: 'Со слов', confirmed: 'Подтверждено', admission: 'Признание', uncertain: 'Не подтверждено' };
  readonly roleKeys = Object.keys(roleNames) as (keyof typeof roleNames)[];
  readonly models = computed(() => this.profiles.pick('blocks', 'scenes', 'threads', 'plan', 'recap'));
  private request = 0;
  private frameRequest = 0;
  readonly image = signal<ClaimFrame | null>(null);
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
    this.image.set(null);
    this.chooseMemory('');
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
    if (value === 'wespeaker' || value === 'profiles' || value === 'tracks' || value === 'community') this.method.set(value);
  }

  private async checkModels() {
    const request = ++this.modelRequest;
    this.voiceInstalled.set(false);
    this.talkNet.set(false);
    this.modelError.set('');
    try {
      const { comparisonModels } = await this.bridge.call('models', { locations: true });
      if (request !== this.modelRequest) return;
      this.voiceInstalled.set(hasWeSpeaker(comparisonModels));
      this.talkNet.set(hasTalkNet(comparisonModels));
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
      if (!items.some(i => i.insightId === this.memory() && i.kind === 'facts')) this.chooseMemory('');
      if (!items.some(i => i.insightId === this.voices() && i.kind === 'speakers')) this.voices.set('');
      if (!items.some(i => i.insightId === this.result()?.insightId)) this.result.set(null);
      this.finish('');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  private key(kind: Kind) {
    if (kind === 'review' || kind === 'verification' || kind === 'correction') return this.source();
    const { inputRevision, dialogueId, transcriptId, mode, models, analysisId, sceneModels } = this.source();
    return { inputRevision, dialogueId, transcriptId, mode, ...(models ? { models } : {}),
      ...(kind.startsWith('draft') && analysisId ? { analysisId, ...(sceneModels ? { sceneModels } : {}) } : {}) };
  }

  // @requirement REQ-FACT-006
  // @requirement REQ-FACT-008
  generate(kind: 'draft' | 'facts' | 'speakers' | 'review') {
    // @requirement REQ-FACT-010
    const voiceModel = kind === 'speakers' ? this.method() : undefined;
    // @requirement REQ-FACT-011
    if (voiceModel && this.missing()) return;
    if (this.locked() || (kind === 'review' && !this.source().narrativeId) ||
      ((kind === 'review' || kind === 'draft') && !this.memory())) return;
    const target = kind === 'facts' || kind === 'review' ? this.profiles.assignments().audit : undefined;
    const draft = kind === 'draft' ? this.draftOptions() : {};
    if (!draft) return;
    const options = {
      kind,
      ...draft,
      ...(voiceModel ? { voiceModel } : {}),
      ...(kind === 'facts' && this.voices() ? { speakersId: this.voices() } : {}),
      ...(kind === 'draft' || kind === 'review' ? { memoryId: this.memory() } : {}),
      ...(kind === 'draft' ? { modelsForDraft: this.models() } : {}),
    };
    return this.start({ ...options, target: target ?? null });
  }

  // @requirement REQ-FACT-008
  reviewDraft() {
    const draft = this.result();
    if (this.locked() || draft?.kind !== 'draft' || draft.claimsVersion !== 1 ||
        !draft.memoryId || this.memory() !== draft.memoryId) return;
    return this.start({kind: 'draftReview', draftId: draft.insightId, draftAnalysisId: draft.draftAnalysisId,
      memoryId: draft.memoryId, target: this.profiles.assignments().audit ?? null});
  }

  // @requirement REQ-FACT-004
  verify(row: ReviewRow) {
    const report = this.result();
    if (this.locked() || (report?.kind !== 'review' && report?.kind !== 'draftReview') || !row.claimId || !report.rows.includes(row) ||
      !report.memoryId || report.memoryId !== this.memory()) return;
    return this.start({ ...(report.kind === 'draftReview' ?
      {kind: 'draftVerification', draftId: report.draftId, draftAnalysisId: report.draftAnalysisId} : {kind: 'verification'}),
      reportId: report.insightId, claimId: row.claimId,
      memoryId: report.memoryId, visual: this.visual(), target: this.verificationTarget() ?? null });
  }

  // @requirement REQ-FACT-004
  canRetry(check: Extract<Insight, {kind: 'draftVerification' | 'draftProposal'}>) {
    const {row, primary, judgement} = check;
    return (row.status === 'conflict' || row.status === 'uncertain') && !row.ambiguous && !row.fragmentProblem && !row.addition &&
      row.factIds.length === 1 && row.paragraph > 0 && primary.certainty === 'clear' && judgement.verdict === 'conflict' &&
      (row.segmentIds.length ? row.segmentIds.some(id => primary.segmentIds.includes(id) && judgement.segmentIds.includes(id) &&
        (check.kind === 'draftProposal' || check.targetSegmentIds?.includes(id))) :
        !!row.actionFrames?.some(f => primary.frameIds.includes(f.frameId) && judgement.frameIds.includes(f.frameId)));
  }

  retryDraft() {
    const check = this.result();
    if (this.locked() || check?.kind !== 'draftVerification' || !this.canRetry(check) || this.memory() !== check.memoryId) return;
    return this.start({kind: 'draftProposal', draftId: check.draftId, draftAnalysisId: check.draftAnalysisId,
      reportId: check.reportId, claimId: check.claimId, memoryId: check.memoryId, verificationId: check.insightId,
      target: this.profiles.assignments().audit ?? null});
  }

  // @requirement REQ-GEN-015
  accept() {
    const check = this.result();
    if (check?.kind === 'draftProposal') {
      const source = this.items().find(i => i.insightId === check.draftId && i.kind === 'draft');
      if (this.locked() || !source || this.memory() !== check.memoryId) return;
      return this.start({kind: 'draft', draftId: check.draftId, draftAnalysisId: check.draftAnalysisId,
        reportId: check.reportId, claimId: check.claimId, memoryId: check.memoryId, verificationId: check.verificationId,
        proposalId: check.insightId, target: null, modelsForDraft: source.modelsForDraft, draftGoal: source.draftGoal});
    }
    if (this.locked() || check?.kind !== 'verification' || !check.proposal || this.memory() !== check.memoryId) return;
    return this.start({ kind: 'correction', reportId: check.reportId, claimId: check.claimId,
      memoryId: check.memoryId, verificationId: check.insightId, target: null });
  }

  private async start(pending: Omit<Expected, 'insightId'>) {
    const request = ++this.request;
    const { target, draftAnalysisId, ...options } = pending;
    if (options.proposalId) {
      delete options.modelsForDraft;
      delete options.draftGoal;
    }
    const kind = options.kind;
    this.pending = pending;
    this.active.set(true);
    this.status.set(`${this.labels[kind]}…`);
    this.error.set('');
    try {
      const { runId } = await this.bridge.call('generateInsight', {
        ...this.key(kind), ...options, ...(target ? { target } : {}),
        ...(kind === 'correction' || options.proposalId ? { accept: true as const } : {}),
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
        result.draftId !== expected.draftId || result.proposalId !== expected.proposalId ||
        (result.draftId && result.draftAnalysisId !== expected.draftAnalysisId) ||
        goalKey(result.draftGoal) !== goalKey(expected.draftGoal) ||
        (!published && result.selectionVersion !== expected.selectionVersion) ||
        (!published && result.claimsVersion !== expected.claimsVersion) ||
        (published && result.selectionVersion === 1 && result.claimsVersion !== 1) ||
        (published && !expected.proposalId && result.selectionVersion === 1 && result.draftAnalysisId !== this.source().analysisId) ||
        (!published && result.draftAnalysisId !== expected.draftAnalysisId) ||
        result.reportId !== expected.reportId || result.claimId !== expected.claimId ||
        result.verificationId !== expected.verificationId || result.visual !== expected.visual ||
        (result.memoryId ?? '') !== (expected.memoryId ?? '') || (result.speakersId ?? '') !== (expected.speakersId ?? '') ||
        !same(result.modelsForDraft ?? {}, expected.modelsForDraft ?? {}) ||
        !same({ audit: result.target ?? undefined }, { audit: expected.target ?? undefined }))
        throw new Error('Анализ не соответствует источникам. Обновите список.');
      let questions: Questions | undefined;
      if (result.kind === 'draft' && result.claimsVersion === 1 && result.memoryId &&
        result.recap.some(p => p.selectedQuestionIds?.length)) {
        const {result: memory} = await this.bridge.call('insight', {...this.key('facts'), insightId: result.memoryId});
        if (request !== this.request) return;
        if (memory?.kind !== 'facts' || memory.insightId !== result.memoryId || !memory.story ||
          memory.storyDigest !== result.storyDigest || memory.story.dialogueId !== this.source().dialogueId ||
          memory.story.transcriptId !== this.source().transcriptId)
          throw new Error('Память не соответствует варианту.');
        questions = questionIndex(memory.story, this.speech());
      }
      if (!this.validSources(result, questions)) throw new Error('Анализ не соответствует источникам. Обновите список.');
      const proposal = this.result();
      if (published && expected.proposalId && (proposal?.kind !== 'draftProposal' ||
        proposal.insightId !== expected.proposalId || result.kind !== 'draft' ||
        result.recap[proposal.edit.paragraph - 1]?.text !== proposal.edit.after))
        throw new Error('Вариант не соответствует принятому предложению.');
      this.image.set(null);
      this.result.set(result);
      if (result.kind === 'speakers') this.voices.set(result.insightId);
      if (result.kind === 'facts') this.chooseMemory(result.insightId);
      if (result.memoryId) this.chooseMemory(result.memoryId);
      if (published) {
        this.items.update(items => [{ ...expected, elapsedMs: result.elapsedMs, draftAnalysisId: result.draftAnalysisId,
          selectionVersion: result.selectionVersion, claimsVersion: result.claimsVersion },
          ...items.filter(i => i.insightId !== result.insightId)]);
        this.saved.emit();
      }
      this.finish('');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-PLT-002
  async showFrame(paragraph: number, claim: number, frameId: string) {
    const r = this.result();
    if (this.locked() || r?.kind !== 'draft' || r.claimsVersion !== 1) return;
    const part = r.recap[paragraph - 1]?.claims?.[claim - 1];
    const ref = part?.frames.find(f => f.frameId === frameId);
    if (!part || !ref) return;
    const request = this.request;
    const ticket = ++this.frameRequest;
    const current = () => request === this.request && ticket === this.frameRequest && this.result() === r;
    this.image.set(null);
    this.error.set('');
    try {
      const {claimFrame: frame} = await this.bridge.call('insight', {
        ...this.key('draft'), insightId: r.insightId, claimFrame: {paragraph, claim, frameId, sourceId: part.sourceId},
      });
      if (!current()) return;
      if (!frame || frame.insightId !== r.insightId || frame.paragraph !== paragraph || frame.claim !== claim ||
        frame.sourceId !== part.sourceId || frame.frameId !== frameId || frame.timeMs !== ref.timeMs || !frame.png)
        throw new Error('Кадр не соответствует утверждению.');
      this.image.set(frame);
    } catch (problem) {
      if (current()) this.error.set((problem as Problem).message);
    }
  }

  private validSources(result: Insight, questions?: Questions) {
    const valid = (row: Fact | ReviewRow) => row.segmentIds.every(id => this.segments().has(id)) &&
      row.eventIds.every(id => this.events().has(id));
    if (result.kind === 'draftReview' || result.kind === 'draftVerification' || result.kind === 'draftProposal' || result.proposalId) {
      if (!result.draftId || !result.memoryId || !this.items().some(i => i.kind === 'draft' &&
        i.insightId === result.draftId && i.memoryId === result.memoryId && i.claimsVersion === 1 &&
        i.draftAnalysisId === result.draftAnalysisId)) return false;
    }
    if (result.kind === 'draftProposal' || result.proposalId) {
      if (!this.items().some(i => i.kind === 'draftVerification' && i.insightId === result.verificationId &&
        i.reportId === result.reportId && i.claimId === result.claimId && i.draftId === result.draftId &&
        i.memoryId === result.memoryId && i.draftAnalysisId === result.draftAnalysisId)) return false;
    }
    switch (result.kind) {
      case 'speakers': return result.speakers.every(s => this.segments().has(s.segmentId));
      case 'facts': return result.facts.every(f => valid(f) && this.validFact(f));
      case 'review': return !!this.source().narrativeId && result.rows.every(r =>
        valid(r) && r.sceneIds.every(id => !!this.scenes()[id - 1]));
      case 'draftReview': return !!result.storyDigest && !!result.rows.length && result.rows.every(r =>
        !!r.claimId && valid(r) && r.sceneIds.every(id => !!result.scenes[id - 1]?.title));
      case 'draftProposal': {
        const {edit, row, review, confirmation} = result;
        if (!confirmation || confirmation.primary.certainty !== 'clear' ||
          confirmation.judgement.verdict !== 'confirmed' || confirmation.proposal ||
          !confirmation.shownIds.every(id => this.segments().has(id))) return false;
        const citations = [result.primary, result.judgement, confirmation.primary, confirmation.judgement];
        const shared = row.segmentIds.length ?
          row.segmentIds.some(id => confirmation.targetSegmentIds?.includes(id) && confirmation.shownIds.includes(id) &&
            citations.every(c => c.segmentIds.includes(id))) :
          row.actionFrames?.some(f => confirmation.frames.some(g => g.frameId === f.frameId && g.timeMs === f.timeMs && g.png) &&
            citations.every(c => c.frameIds.includes(f.frameId)));
        if (!shared) return false;
        const before = Array.from(edit.before);
        const source = row.factIds[0];
        const fragment = (value: string) => value.toLowerCase().replace(/^(?:а|и|но)\s+/u, '').replace(/[.,!]+$/, '');
        return this.canRetry(result) && row.claimId === result.claimId && valid(row) &&
          edit.paragraph === row.paragraph && edit.before.includes(row.text) && edit.before !== edit.after &&
          Number.isInteger(edit.start) && Number.isInteger(edit.end) && edit.start >= 0 && edit.start < edit.end &&
          edit.end <= before.length && !!edit.replacement.trim() &&
          fragment(row.claim) === before.slice(edit.start, edit.end).join('').toLowerCase() &&
          before.slice(0, edit.start).join('') + edit.replacement + before.slice(edit.end).join('') === edit.after &&
          !!review.storyDigest && review.rows.every(r => !!r.claimId && valid(r) &&
            !(r.status === 'missing' && r.factIds.includes(source))) &&
          review.rows.some(r => r.claimId === confirmation.row.claimId && r.claim === confirmation.row.claim &&
            r.text === confirmation.row.text && r.paragraph === row.paragraph && r.sentence === row.sentence &&
            r.status === 'confirmed' && !r.addition && !r.ambiguous && !r.fragmentProblem &&
            r.coveredIds?.length === 1 && r.coveredIds[0] === source &&
            fragment(r.claim) === edit.replacement.toLowerCase() && edit.after.includes(r.text));
      }
      case 'draftVerification':
      case 'verification':
      case 'correction': {
        const frames = new Set(result.frames.map(f => f.frameId));
        const quote = result.judgement.quoteId;
        const targets = result.targetSegmentIds;
        if (targets && (!targets.every(id => result.row.segmentIds.includes(id) && result.shownIds.includes(id)) ||
          (!targets.length && !(result.kind === 'draftVerification' && frames.size && result.row.actionFrames?.length &&
            result.row.actionFrames.every(f => frames.has(f.frameId))) &&
            (frames.size || result.judgement.verdict !== 'uncertain' || result.proposal)) ||
          (result.proposal && !targets.includes(quote)))) return false;
        if (result.proposal && (result.row.status === 'missing' || result.row.ambiguous || !result.row.segmentIds.includes(quote) ||
          result.primary.certainty !== 'clear' ||
          result.judgement.verdict !== 'conflict' || !result.primary.segmentIds.includes(quote) ||
          !result.judgement.segmentIds.includes(quote) || result.proposal.paragraph !== result.row.paragraph ||
          !result.proposal.before.includes(result.row.text) || result.proposal.before === result.proposal.after)) return false;
        return (result.kind === 'draftVerification' ? !result.proposal : !!this.source().narrativeId) &&
          !!result.memoryId && !!result.reportId && !!result.claimId &&
          result.row.claimId === result.claimId && valid(result.row) &&
          (result.kind === 'draftVerification' || result.row.sceneIds.every(id => !!this.scenes()[id - 1])) &&
          result.shownIds.every(id => this.segments().has(id)) &&
          [result.primary, result.judgement].every(c => c.segmentIds.every(id => result.shownIds.includes(id)) &&
            c.frameIds.every(id => frames.has(id))) &&
          (result.kind !== 'correction' ? result.visual === !!frames.size :
            !!result.verificationId && result.originalId === this.source().narrativeId && !!result.proposal &&
            result.recap[result.proposal.paragraph - 1]?.text === result.proposal.after);
      }
      case 'draft': {
        if (result.proposalId && (result.claimsVersion !== 1 || result.draftId === result.insightId ||
          !this.items().some(i => i.kind === 'draftProposal' && i.insightId === result.proposalId &&
            i.draftId === result.draftId && i.verificationId === result.verificationId &&
            i.claimId === result.claimId && i.reportId === result.reportId && i.memoryId === result.memoryId))) return false;
        if ((result.claimsVersion !== undefined && (result.claimsVersion !== 1 || !result.selection)) ||
          result.recap.some(p => ('claims' in p) !== (result.claimsVersion === 1)) ||
          result.plan.some(p => 'claims' in p)) return false;
        if (!!result.selection !== (result.selectionVersion === 1) ||
          (result.draftGoal && !result.selection) ||
          (result.draftAnalysisId && result.draftAnalysisId !== this.source().analysisId) ||
          (result.selection && (!result.facts || result.analysisId !== result.draftAnalysisId))) return false;
        const ids = result.scenes.flatMap(s => s.blocks.flatMap(b => b.eventIds));
        if (JSON.stringify(ids) !== JSON.stringify([...this.events().keys()]) ||
          !result.links.every(l => Number.isInteger(l.fromScene) && Number.isInteger(l.toScene) &&
            l.fromScene >= 1 && l.fromScene < l.toScene && l.toScene <= result.scenes.length)) return false;
        if (!result.facts) return result.recap.every(p => !p.factIds && !p.memoryId); // До сохранения ссылок.
        return result.facts.every(f => valid(f) && this.validFact(f)) && this.validDraft(result, questions);
      }
    }
  }

  // @requirement REQ-FACT-008
  private validDraft(r: Extract<Insight, { kind: 'draft' }>, questions?: Questions) {
    const equal = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
    const facts = r.facts!;
    const choice = r.selection;
    if (choice && (!r.storyDigest || choice.storyDigest !== r.storyDigest || choice.memoryId !== r.memoryId ||
      !choice.selectedIds.length || goalKey(choice.options) !== goalKey(r.draftGoal) ||
      !choice.mandatoryIds.every(id => choice.selectedIds.includes(id)) ||
      choice.options.excludeIds?.some(id => choice.selectedIds.includes(id)))) return false;
    const blocks = r.scenes.flatMap((s, i) => s.blocks.map(b => ({ ...b, scene: i + 1 })));
    if (!r.memoryId || !blocks.length || !r.threads.length || r.plan.length !== r.recap.length) return false;
    const embargo = new Map<string, number>();
    for (const f of facts) if (f.revealedMs && f.revealedMs > f.endMs) {
      for (const id of f.segmentIds) embargo.set(id, Math.max(embargo.get(id) ?? 0, f.revealedMs));
    }
    const before = new Set<number>();
    const after = new Set<number>();
    for (const t of Object.values(choice?.questions ?? {})) {
      before.add(t);
      after.add(t);
    }
    for (const f of facts) if (f.knowledgeEvidenceMs !== undefined) {
      const refs = f.participants?.speaker.frameIds ?? [];
      const frames = f.frames?.filter(frame => refs.includes(frame.frameId)) ?? [];
      if (!f.relation?.holderId || f.knowledgeEvidenceMs <= f.endMs ||
        !Number.isInteger(f.knowledgeEvidenceMs) || frames.some(frame => frame.timeMs === null) ||
        f.knowledgeEvidenceMs !== Math.max(...frames.map(frame => frame.timeMs!))) return false;
    }
    const times = new Map(facts.map(f => {
      const at = Math.max(f.endMs, ...f.segmentIds.map(id => embargo.get(id) ?? 0));
      if (f.relation) { before.add(at); after.add(at); }
      if (at > f.endMs || f.kind === 'knowledge' || f.certainty === 'admission' || f.certainty === 'confirmed') before.add(at);
      if (f.kind === 'suspicion') after.add(at);
      const disclosures = (f.knowledge ?? []).map(k => Math.max(at, k.sinceMs));
      if (choice?.later[f.id]) disclosures.push(choice.later[f.id]);
      if (f.knowledgeEvidenceMs !== undefined) disclosures.push(Math.max(at, f.knowledgeEvidenceMs));
      for (const time of disclosures) if (time > at) {
        before.add(time);
        after.add(time);
      }
      return [f.id, [...new Set([at, ...disclosures])].sort((a, b) => a - b)];
    }));
    if (times.size !== facts.length) return false;
    let prefix = 0;
    let last = 0;
    const starts: number[] = [];
    const positions = new Map(blocks.flatMap(b => b.eventIds.map(id => [id, b.scene] as const)));
    const owners = new Map(facts.map(f => [f.id, new Set(f.eventIds.map(e => positions.get(e)!))]));
    const overview = r.scenes.map(() => ({factIds: new Set<string>(), released: new Set<string>(), throughMs: 0}));
    for (const b of blocks) {
      if (!b.factIds || b.memoryId !== r.memoryId || !(b.factIds.length || b.eventIds.length || (choice && b.questionIds?.length))) return false;
      const shown = b.factIds.map(id => times.get(id)?.shift() ?? -1);
      if (choice && r.analysisId) b.factIds.forEach((id, i) => {
        const scenes = owners.get(id);
        for (const n of scenes?.size ? scenes : [b.scene]) {
          const scope = overview[n - 1];
          scope.factIds.add(id);
          if ((choice.later[id] ?? 0) <= shown[i]) scope.released.add(id);
          scope.throughMs = Math.max(scope.throughMs, shown[i]);
        }
      });
      if (choice) {
        const selected = (ids: string[]) => ids.filter(id => choice.selectedIds.includes(id) && (choice.later[id] ?? 0) <= b.throughMs!);
        if (!b.actionIds || !b.questionIds || !b.actionIds.every(id => b.eventIds.some(e => id === `action:${e}`)) ||
          !equal(selected(b.factIds), b.selectedFactIds) || !equal(selected(b.actionIds), b.selectedActionIds) ||
          !equal(b.questionIds, b.selectedQuestionIds)) return false;
        for (const id of b.questionIds) {
          if (!this.segments().has(id) || !choice.selectedIds.includes(id)) return false;
          shown.push(choice.questions[id]);
        }
      }
      for (const id of b.eventIds) {
        const event = this.events().get(id)!;
        prefix = Math.max(prefix, ...event.segmentIds.map(i =>
          Math.max(this.segments().get(i)?.endMs ?? -1, embargo.get(i) ?? 0)),
          ...(event.frames ?? []).map(f => f.timeMs));
        shown.push(prefix);
      }
      if (Math.min(...shown) < last || Math.max(...shown) !== b.throughMs) return false;
      starts.push(Math.min(...shown));
      last = b.throughMs!;
    }
    if ([...times.values()].some(t => t.length)) return false;
    const matches = (row: typeof r.scenes[number] | typeof r.plan[number],
      selected: (typeof blocks[number] | typeof r.scenes[number])[], scope?: typeof overview[number]) =>
      selected.length && row.memoryId === r.memoryId &&
      row.throughMs === Math.max(scope?.throughMs ?? 0, ...selected.map(s => s.throughMs!)) &&
      equal(row.factIds, [...(scope?.factIds ?? new Set(selected.flatMap(b => b.factIds)))]) &&
      (!choice || (equal(row.selectedFactIds, scope ? [...scope.factIds].filter(id =>
        choice.selectedIds.includes(id) && scope.released.has(id)) :
        [...new Set(selected.flatMap(b => b.selectedFactIds))]) &&
        (['actionIds', 'questionIds', 'selectedActionIds', 'selectedQuestionIds'] as const)
        .every(k => equal(row[k], [...new Set(selected.flatMap(b => b[k]))]))));
    if (!r.scenes.every((s, i) => matches(s, blocks.filter(b => b.scene === i + 1),
      choice && r.analysisId ? overview[i] : undefined)) ||
      !r.threads.every(t => t.sceneIds.every((n, i) => Number.isInteger(n) && n > (t.sceneIds[i - 1] ?? 0) &&
        n <= r.scenes.length) && matches(t, t.sceneIds.map(n => r.scenes[n - 1])))) return false;
    const planned = blocks.flatMap((b, i) => !choice || b.selectedFactIds!.length || b.selectedActionIds!.length ||
      b.selectedQuestionIds!.length ? [i + 1] : []);
    if (choice && !equal([...new Set(blocks.flatMap(b => [...b.selectedFactIds!, ...b.selectedActionIds!,
      ...b.selectedQuestionIds!]))].sort(), [...choice.selectedIds].sort())) return false;
    if (!equal(r.plan.flatMap(p => p.blockIds), planned)) return false;
    const indexedFacts = new Map(facts.map(f => [f.id, f]));
    const eventTimes = new Map<string, number>();
    let cursor = 0;
    return r.plan.every((p, i) => {
      const selected = p.blockIds!.map(id => blocks[id - 1]);
      const scenes = new Set<number>();
      for (const b of selected) {
        if (!choice || !r.analysisId || b.selectedActionIds!.length || b.selectedQuestionIds!.length) scenes.add(b.scene);
        if (choice && r.analysisId) for (const id of b.selectedFactIds!) {
          const sources = owners.get(id)!;
          if (!sources.size) scenes.add(b.scene);
          for (const n of sources) scenes.add(n);
        }
      }
      const start = starts[p.blockIds![0] - 1];
      if ([...before].some(at => start < at && at <= p.throughMs!) ||
        [...after].some(at => start <= at && at < p.throughMs!)) return false;
      if (![p, r.recap[i]].every(row => equal(row.blockIds, p.blockIds) &&
        equal(row.sceneIds, [...scenes].sort((a, b) => a - b)) && matches(row, selected))) return false;
      while (cursor < p.blockIds!.at(-1)!) {
        const b = blocks[cursor++];
        for (const id of b.eventIds) eventTimes.set(id, b.throughMs!);
      }
      return !r.claimsVersion || validClaims(r.recap[i], new Map(p.selectedFactIds!.map(id =>
        [id, this.factAt(indexedFacts.get(id)!, p.throughMs!, eventTimes, true)])), this.events(), eventTimes, questions);
    });
  }

  // @requirement REQ-FACT-008
  private validFact(f: Fact) {
    const ids = new Set(f.segmentIds);
    if (!ids.size || ids.size !== f.segmentIds.length || new Set(f.eventIds).size !== f.eventIds.length ||
      f.eventIds.some(id => !this.events().get(id)?.segmentIds.some(s => ids.has(s)))) return false;
    if (!f.participants) return !f.relation; // Память до появления привязок.
    const sources = f.segmentIds.map(id => this.segments().get(id)!);
    const frames = new Set(f.frames?.map(ref => ref.frameId));
    if (f.startMs !== Math.min(...sources.map(s => s.startMs)) || f.endMs !== Math.max(...sources.map(s => s.endMs)) ||
      !Number.isInteger(f.revealedMs) || f.revealedMs! < f.endMs || !f.certainty || frames.size !== f.frames?.length ||
      !f.frames?.every(ref => (ref.segmentIds.length || ref.eventIds.length) &&
        ref.segmentIds.every(id => ids.has(id)) && ref.eventIds.every(id => f.eventIds.includes(id) &&
          this.events().get(id)?.frames?.some(source => source.frameId === ref.frameId && source.timeMs === ref.timeMs))) ||
      !f.knowledge?.every(k => f.knownBy.includes(k.person) && Number.isInteger(k.sinceMs) && k.sinceMs >= f.endMs && k.kind === f.kind) ||
      (f.eventTime && (!ids.has(f.eventTime.segmentId) ||
        !this.segments().get(f.eventTime.segmentId)?.text.includes(f.eventTime.text)))) return false;
    const people = f.participants;
    const r = f.relation;
    const target = f.relationTarget;
    if (r && (ids.size !== 1 || f.text !== sources[0].text || f.revealedMs !== f.endMs ||
      !r.fromId || !r.toId || r.fromId === r.toId ||
      target?.characterId !== r.toId || target.basis !== 'phrase' || !ids.has(target.segmentId) ||
      !target.quote || f.text.match(/([а-яё]+)[.!]?\s*$/i)?.[1] !== target.quote ||
      r.fromId !== people.subject?.characterId || !this.relationStatus[r.status] ||
      r.holderId !== (people.speaker?.basis === 'direct' ? people.speaker.characterId : '') ||
      f.knowledge?.some(k => k.characterId !== r.holderId || k.kind !== r.status || k.sinceMs !== f.endMs))) return false;
    return this.participants.every(key => {
      const p = people[key];
      return p && ids.has(p.segmentId) && (!p.replyId || ids.has(p.replyId)) && (!p.identityId || ids.has(p.identityId)) &&
        (!p.frameIds || p.frameIds.every(id => f.frames?.some(ref =>
          ref.frameId === id && ref.segmentIds.includes(p.replyId ?? p.identityId ?? p.segmentId))));
    });
  }

  readonly draftEvidence = computed(() => {
    const r = this.result();
    if (r?.kind !== 'draft' || !r.facts) return [];
    const facts = new Map(r.facts.map(f => [f.id, f]));
    const indexed = !!r.storyDigest || r.facts.some(f => f.knowledgeEvidenceMs !== undefined);
    const times = new Map<string, number>();
    for (const block of this.draftBlocks()) for (const id of block.eventIds) times.set(id, block.throughMs!);
    return r.recap.map(p => (p.selectedFactIds ?? p.factIds)!.map(id => this.factAt(facts.get(id)!, p.throughMs!, times, indexed)));
  });

  selectionLabel(row: Extract<Insight, { kind: 'draft' }>['plan'][number] | Extract<Insight, { kind: 'draft' }>['scenes'][number]) {
    if (!row.selectedFactIds) return row.factIds?.join(', ');
    const ids = [...row.selectedFactIds, ...row.selectedActionIds!, ...row.selectedQuestionIds!];
    const all = [...row.factIds!, ...row.actionIds!, ...row.questionIds!];
    return `Выбрано: ${ids.join(', ') || 'ничего'} · Доступно: ${all.join(', ') || 'нет'}`;
  }

  readonly draftBlocks = computed(() => {
    const r = this.result();
    return r?.kind === 'draft' ? r.scenes.flatMap(s => s.blocks) : [];
  });

  // @requirement REQ-FACT-007
  readonly groups = computed(() => {
    const result = this.result();
    if (result?.kind !== 'review' && result?.kind !== 'draftReview') return [];
    return ['Проверка утверждений', 'Возможные пропуски'].map((title, i) => ({
      title, rows: result.rows.filter(row => (row.status === 'missing') === !!i).map(row => {
        const ids = new Set(row.eventIds);
        // В проверяемых по claimId строках пустой список — тоже результат
        // среза. Достраиваем ссылки только для прежних отчётов без ID.
        if (!row.claimId && !ids.size) {
          for (const [id, event] of this.events()) {
            if (event.segmentIds.some(s => row.segmentIds.includes(s))) ids.add(id);
          }
          if (!ids.size) for (const id of row.sceneIds) {
            for (const block of this.scenes()[id - 1].blocks) block.eventIds.forEach(e => ids.add(e));
          }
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
