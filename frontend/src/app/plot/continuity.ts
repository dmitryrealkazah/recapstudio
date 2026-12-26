import { Component, computed, inject, input, output, signal, SimpleChanges } from '@angular/core';
import { BRIDGE, Check, ContinuityKey, ContinuityModels, ContinuityReport, Narrative, Problem, Transcript } from '../../bridge';
import { timecode } from '../generation/dialogue';
import { profile, Profiles, same } from '../models/profiles';

@Component({
  selector: 'app-continuity',
  templateUrl: './continuity.html',
  styleUrls: ['../shell/controls.css', './continuity.css'],
})
export class Continuity {
  private readonly bridge = inject(BRIDGE);
  readonly source = input.required<ContinuityKey>();
  readonly story = input.required<Narrative>();
  readonly speech = input.required<Transcript>();
  readonly sceneCount = input.required<number>();
  readonly checks = input<Check[]>();
  readonly blocked = input.required<boolean>();
  readonly scene = output<number>();
  readonly question = output<{ text: string; sceneIds: number[] }>();
  readonly generate = output();
  readonly variantChanged = output();
  readonly expanded = signal(false);
  readonly reading = signal(false);
  readonly error = signal('');
  readonly report = signal<ContinuityReport | null>(null);
  readonly time = timecode;
  readonly profile = profile;
  readonly same = same;
  // @requirement REQ-LLM-003
  readonly configured = inject(Profiles).pick('states', 'arcs');
  readonly models = signal<ContinuityModels>(this.configured);
  readonly selected = computed(() => this.checks()?.find(c => same(c.continuityModels, this.models())));
  readonly hasConfigured = computed(() => this.checks()?.some(c => same(c.continuityModels, this.configured)));
  readonly canGenerate = computed(() => !this.blocked() && !this.reading() && !this.selected());
  readonly key = computed(() => {
    const continuityModels = this.models();
    return Object.keys(continuityModels).length ? { ...this.source(), continuityModels } : this.source();
  });
  // @requirement REQ-PLT-003
  readonly kinds = { fact: 'Факт', plan: 'План', belief: 'Предположение', knowledge: 'Знание', motive: 'Мотив' };
  readonly warnings = computed(() => this.report()?.histories.reduce((n, h) => n + h.warnings.length, 0) ?? 0);
  // @requirement REQ-PLT-004
  readonly phases = [
    { key: 'setup', title: 'Завязка' }, { key: 'development', title: 'Развитие' }, { key: 'outcome', title: 'Развязка' },
  ] as const;
  readonly statuses = { present: 'Есть в сценах', gap: 'Возможный пропуск', uncertain: 'Неясно', open: 'Открытый финал' };
  readonly gaps = computed(() => this.report()?.arcs.reduce((n, arc) =>
    n + this.phases.filter(p => arc[p.key].status === 'gap').length, 0) ?? 0);
  readonly segments = computed(() => new Map(this.speech().segments.map(s => [s.segmentId, s])));
  private request = 0;

  ngOnDestroy() { ++this.request; }

  ngOnChanges(changes: SimpleChanges) {
    if (changes['checks'] && this.report() && this.selected()?.continuityId !== this.report()?.continuityId) {
      this.report.set(null);
      this.error.set('Проверка изменилась. Выберите вариант заново.');
    }
  }

  toggle() {
    this.expanded.update(value => !value);
    if (this.expanded() && !this.report() && !this.reading() && this.selected()) this.select(this.models());
  }

  async select(models: ContinuityModels) {
    if (this.blocked()) return;
    if (!same(models, this.models())) this.variantChanged.emit();
    ++this.request;
    this.reading.set(false);
    this.models.set(models);
    this.report.set(null);
    this.error.set('');
    const check = this.selected();
    if (!check) return;
    try {
      await this.read(check.continuityId);
    } catch (problem) {
      this.error.set((problem as Problem).message);
    }
  }

  // @requirement REQ-PLT-005
  async read(expected: string): Promise<Check | undefined> {
    const request = ++this.request;
    const previous = this.selected()?.continuityId;
    this.reading.set(true);
    try {
      const { result } = await this.bridge.call('continuity', this.key());
      if (request !== this.request) return;
      const invalid = (id: number) => !Number.isInteger(id) || id < 1 || id > this.sceneCount();
      if (!expected || result?.continuityId !== expected || this.selected()?.continuityId !== previous ||
        result.analysisId !== this.source().analysisId || result.narrativeId !== this.source().narrativeId ||
        result.histories.some(h => h.changes.some(c => invalid(c.scene)) ||
          h.warnings.some(w => !w.sceneIds.length || w.sceneIds.some(invalid))) ||
        result.arcs.length !== this.story().threads.length ||
        result.arcs.some((arc, i) => arc.thread !== i + 1 || this.phases.some(({ key }) => {
          const { status, sceneIds, segmentIds } = arc[key];
          return sceneIds.some(invalid) || segmentIds.some(id => !this.segments().has(id)) ||
            (status === 'present' && !sceneIds.length) || (status === 'open' && key !== 'outcome') ||
            ((status === 'gap' || status === 'open') && !sceneIds.length && !segmentIds.length);
        }))) throw new Error('Проверка не соответствует пересказу. Обновите список.');
      this.report.set(result);
      return { continuityId: expected, continuityModels: this.models(), elapsedMs: result.elapsedMs };
    } catch (problem) {
      if (request === this.request) throw problem;
      return;
    } finally {
      if (request === this.request) this.reading.set(false);
    }
  }
}
