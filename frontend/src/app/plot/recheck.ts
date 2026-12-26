import { Component, computed, ElementRef, inject, input, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Dialogue, InsightInputs, Problem, RecheckAnswer, RecheckKey, RecheckSummary, Region, RunEvent, Scene, Target, Transcript } from '../../bridge';
import { roleNames } from './insights';
import { timecode } from '../generation/dialogue';
import { describe, Profiles, same } from '../models/profiles';

type Evidence = Dialogue['events'][number] & { start: number; end: number };
type Notice = { text: string; sceneIds: number[] };
type Expected = Omit<RecheckSummary, 'elapsedMs'>;

// @requirement REQ-FACT-003
// @requirement REQ-FACT-004
export function matchesQuestion(result: RecheckSummary, expected: Expected) {
  return result.recheckId === expected.recheckId && result.eventId === expected.eventId &&
    result.question === expected.question && result.visual === expected.visual &&
    same({ audit: result.target ?? undefined }, { audit: expected.target ?? undefined }) &&
    result.memoryId === expected.memoryId && result.speakersId === expected.speakersId &&
    !!result.independent === !!expected.independent && !!result.withDetail === !!expected.withDetail &&
    result.region?.x === expected.region?.x && result.region?.y === expected.region?.y &&
    result.region?.width === expected.region?.width && result.region?.height === expected.region?.height;
}

@Component({
  selector: 'app-recheck',
  templateUrl: './recheck.html',
  styleUrls: ['../shell/controls.css', './recheck.css'],
})
export class Recheck {
  private readonly bridge = inject(BRIDGE);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly profiles = inject(Profiles);
  readonly sources = input.required<{ title: string; key: RecheckKey }[]>();
  readonly level = signal(0);
  readonly source = computed(() => this.sources()[this.level()].key);
  readonly events = input.required<Map<string, Evidence>>();
  readonly scenes = input.required<Scene[]>();
  readonly speech = input.required<Transcript>();
  readonly blocked = input.required<boolean>();
  readonly scene = output<number>();
  readonly saved = output();
  readonly time = timecode;
  readonly describe = describe;
  readonly labels = { confirmed: 'Подтверждено', conflict: 'Противоречие', uncertain: 'Вопрос открыт' };
  readonly expanded = signal(false);
  readonly notice = signal<Notice | null>(null);
  readonly sceneId = signal(0);
  readonly eventId = signal('');
  readonly current = computed(() => this.events().get(this.eventId()));
  readonly question = signal('');
  readonly visual = signal(false);
  readonly inputs = input<InsightInputs>({});
  readonly roles = roleNames;
  readonly independent = signal(false);
  readonly reasoning = signal<Target['reasoning'] | undefined>(undefined);
  readonly detail = signal(false);
  readonly manual = signal(false);
  readonly coordinates = [
    { key: 'x', title: 'От левого края' }, { key: 'y', title: 'От верха' },
    { key: 'width', title: 'Ширина' }, { key: 'height', title: 'Высота' },
  ] as const;
  readonly region = signal<Region>({ x: 0, y: 0, width: 1, height: 1 });
  readonly ocr = { read: 'Распознано', uncertain: 'Чтение ненадёжно', unavailable: 'Распознавание недоступно' };
  // @requirement REQ-FACT-005
  readonly custom = computed(() => this.visual() && this.detail() && this.manual());
  readonly invalid = computed(() => {
    const { x, y, width, height } = this.region();
    return this.custom() && !(x >= 0 && y >= 0 && width > 0 && height > 0 && x + width <= 1 && y + height <= 1);
  });
  // @requirement REQ-FACT-004
  readonly assigned = computed(() => this.profiles.assignments()[this.visual() ? 'events' : 'audit']);
  readonly target = computed(() => {
    const target = this.assigned();
    const reasoning = this.reasoning();
    return target && this.independent() && reasoning ? { ...target, reasoning } : target;
  });
  private pending?: Omit<Expected, 'recheckId'>;
  private claim = '';
  readonly segments = computed(() => new Map(this.speech().segments.map(s => [s.segmentId, s])));
  readonly items = signal<RecheckSummary[]>([]);
  readonly answer = signal<RecheckAnswer | null>(null);
  readonly active = signal(false);
  readonly reading = signal(false);
  readonly listing = signal(false);
  readonly runId = signal('');
  readonly stopping = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  readonly locked = computed(() => this.blocked() || this.active());
  private request = 0;
  private listRequest = 0;

  // @requirement REQ-REV-001
  readonly choices = computed(() => {
    const notice = this.notice();
    return this.scenes().map((scene, i) => ({
      id: i + 1, title: scene.title, events: scene.blocks.flatMap(b => b.eventIds),
    })).filter(s => notice?.sceneIds.includes(s.id));
  });
  readonly options = computed(() => {
    if (!this.notice()?.sceneIds.length) return [...this.events().values()];
    const scene = this.choices().find(s => s.id === this.sceneId());
    return scene?.events.map(id => this.events().get(id)!) ?? [];
  });

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => this.finish('', problem.message),
    });
  }

  ngOnDestroy() { ++this.request; ++this.listRequest; }

  ngOnChanges(changes: SimpleChanges) {
    if (changes['sources']) this.selectLevel(this.sources().length - 1);
  }

  selectLevel(level: number) {
    this.claim = '';
    ++this.listRequest;
    this.listing.set(false);
    this.level.set(level);
    this.finish('');
    this.items.set([]);
    this.notice.set(null);
    this.choose('');
    if (this.expanded()) this.list();
  }

  toggle() {
    if (this.locked()) return;
    this.expanded.update(open => !open);
    if (this.expanded()) this.list();
  }

  fromNotice(notice: Notice) {
    if (this.locked()) return;
    this.claim = '';
    const full = this.sources().length - 1;
    if (this.level() !== full) this.selectLevel(full);
    this.notice.set(notice);
    const choices = this.choices();
    this.selectScene(choices.length === 1 ? choices[0].id : 0);
    this.focus();
  }

  direct(id: string) {
    if (this.locked()) return;
    this.claim = '';
    this.notice.set(null);
    this.choose(id);
    this.focus();
  }

  fromClaim({ id, claim }: { id: string; claim: string }) {
    if (this.locked()) return;
    const level = Math.min(2, this.sources().length - 1);
    if (this.level() !== level) this.selectLevel(level);
    this.direct(id);
    const question = `Подтверждается ли утверждение: «${claim}»?`;
    if (!id) this.claim = question;
    this.question.set(question);
    this.visual.set(true);
  }

  coordinate(key: keyof Region, value: number) {
    this.region.update(region => ({ ...region, [key]: value / 100 }));
  }

  private focus() {
    if (!this.expanded()) this.toggle();
    this.host.nativeElement.querySelector<HTMLButtonElement>('.toggle')!.focus();
  }

  selectScene(id: number) {
    this.sceneId.set(id);
    this.choose('');
  }

  choose(id: string) {
    ++this.request;
    this.reading.set(false);
    this.eventId.set(id);
    this.answer.set(null);
    this.question.set(this.claim);
    this.visual.set(!!this.claim);
    this.claim = '';
    this.independent.set(false);
    this.reasoning.set(undefined);
    this.detail.set(false);
    this.manual.set(false);
    this.region.set({ x: 0, y: 0, width: 1, height: 1 });
    this.status.set('');
    this.error.set('');
  }

  // @requirement REQ-REV-004
  private async list() {
    const listing = ++this.listRequest;
    this.listing.set(true);
    try {
      const { items } = await this.bridge.call('rechecks', this.source());
      if (listing !== this.listRequest) return;
      if (items.some(item => !this.events().has(item.eventId))) throw new Error('Список вопросов устарел.');
      this.items.set(items);
    } catch (problem) {
      if (listing === this.listRequest) this.error.set((problem as Problem).message);
    } finally {
      if (listing === this.listRequest) this.listing.set(false);
    }
  }

  open(item: RecheckSummary) {
    if (this.locked() || this.listing()) return;
    this.direct(item.eventId);
    this.question.set(item.question);
    this.visual.set(item.visual);
    this.independent.set(!!item.independent);
    this.reasoning.set(item.independent ? item.target?.reasoning : undefined);
    this.detail.set(!!item.withDetail);
    this.manual.set(!!item.region);
    if (item.region) this.region.set(item.region);
    this.read(item);
  }

  private async read(expected: Expected) {
    const request = ++this.request;
    this.reading.set(true);
    try {
      const { result } = await this.bridge.call('recheck', { ...this.source(), recheckId: expected.recheckId });
      if (request !== this.request) return;
      if (!result || !matchesQuestion(result, expected) ||
        result.segmentIds.some(id => !this.segments().has(id)) || result.eventIds.some(id => !this.events().has(id)) ||
        result.sceneIds.some(id => !this.scenes()[id - 1]) ||
        result.frameIds.some(id => !result.frames.some(f => f.frameId === id))) {
        throw new Error('Ответ не соответствует вопросу или источникам. Обновите список.');
      }
      this.answer.set(result);
      if (this.active()) {
        this.items.update(items => [{ ...expected, elapsedMs: result.elapsedMs },
          ...items.filter(item => item.recheckId !== result.recheckId)]);
        this.saved.emit();
      }
      this.finish('');
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }

  // @requirement REQ-FACT-003
  private checks() {
    return {
      ...this.inputs(),
      ...(this.independent() ? { independent: true } : {}),
      ...(this.custom() ? { region: this.region() } : {}),
    };
  }

  // @requirement REQ-REV-002
  // @requirement REQ-REV-003
  async generate() {
    const question = this.question().trim();
    if (!question || !this.current() || this.locked() || this.reading() || this.listing() || this.invalid()) return;
    const request = ++this.request;
    const target = this.target();
    const detail = this.visual() && this.detail();
    const options = { ...this.checks(), eventId: this.eventId(), question, visual: this.visual() };
    this.pending = { ...options, target: target ?? null, ...(detail ? { withDetail: true } : {}) };
    this.question.set(question);
    this.active.set(true);
    this.error.set('');
    this.status.set('Проверка…');
    try {
      const { runId } = await this.bridge.call('generateRecheck', {
        ...this.source(), ...options, ...(detail ? { detail } : {}), ...(target ? { target } : {}),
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
      if (!accepted) throw new Error('Остановка отклонена. Ожидается результат.');
    } catch (problem) {
      if (runId !== this.runId()) return;
      this.error.set((problem as Problem).message);
      this.stopping.set(false);
    }
  }

  private receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() || event.stage !== 'recheck') return;
    switch (event.event) {
      case 'progress':
        if (event.current != null && event.total != null) this.status.set(`Проверка · ${event.current} из ${event.total}`);
        break;
      case 'stopped': this.finish('Проверка остановлена'); break;
      case 'failed': this.finish('', event.error.message); break;
      case 'recheckReady':
        this.runId.set('');
        this.status.set('Чтение ответа…');
        this.read({ ...this.pending!, recheckId: event.recheckId });
    }
  }

  private finish(status: string, error = '') {
    this.pending = undefined;
    this.active.set(false);
    this.reading.set(false);
    this.runId.set('');
    this.stopping.set(false);
    this.status.set(status);
    this.error.set(error);
  }
}
