import { Component, computed, inject, input, output, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { AuditModels, AuditReport, AuditVariant, BRIDGE, Decision, Dialogue, Finding, Problem, RunEvent, SceneSource, Transcript } from '../../bridge';
import { timecode } from '../generation/dialogue';
import { describe, Profiles, same } from '../models/profiles';

type Source = Omit<SceneSource, 'variants'>;
type Evidence = Dialogue['events'][number] & { start: number; end: number };
const proposal = (row: Finding) => row.status === 'missing' || row.status === 'conflict';

@Component({
  selector: 'app-audit',
  templateUrl: './audit.html',
  styleUrls: ['../shell/controls.css', './audit.css'],
})
export class Audit {
  private readonly bridge = inject(BRIDGE);
  readonly source = input.required<Source>();
  readonly speech = input.required<Transcript>();
  readonly events = input.required<Map<string, Evidence>>();
  readonly revision = input.required<string>();
  readonly blocked = input.required<boolean>();
  readonly updated = output<SceneSource[]>();
  readonly saved = output();
  readonly time = timecode;
  readonly describe = describe;
  readonly same = same;
  readonly labels = {
    covered: 'Учтено', merged: 'Объединено', repeat: 'Повтор', minor: 'Несущественно',
    uncertain: 'Требует проверки', missing: 'Пропущено', conflict: 'Противоречие',
  };
  private readonly profiles = inject(Profiles);
  readonly visual = signal(false);
  get configured(): AuditModels { return this.visual() ? this.profiles.pick('audit', 'events') : this.profiles.pick('audit'); }
  readonly models = signal<AuditModels>(this.configured);
  private readonly published = signal<AuditVariant[]>([]);
  readonly variants = computed(() => {
    const saved = (this.source().audits ?? []).filter(v => !!v.auditKind === this.visual());
    const published = this.published().filter(v => !!v.auditKind === this.visual());
    return [...saved.filter(v => !published.some(p => same(v.auditModels, p.auditModels))), ...published];
  });
  readonly hasConfigured = computed(() => this.variants().some(v => same(v.auditModels, this.configured)));
  readonly expanded = signal(false);
  readonly showGaps = signal(false);
  readonly active = signal(false);
  readonly reading = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  readonly runId = signal('');
  readonly stopping = signal(false);
  private request = 0;

  // @requirement REQ-AUDIT-001
  readonly segments = computed(() => new Map(this.speech().segments.map(s => [s.segmentId, s])));
  readonly gaps = signal<string[][] | null>(null);
  readonly uncovered = computed(() => this.gaps()?.flat().length ?? 0);
  readonly report = signal<AuditReport | null>(null);
  readonly decisions = signal<Map<number, Decision>>(new Map());
  readonly dirty = computed(() => {
    const report = this.report();
    if (!report) return false;
    const current = this.decisions();
    return current.size !== report.decisions.length || report.decisions.some(saved => {
      const decision = current.get(saved.index);
      const original = report.rows[saved.index].text;
      return decision?.action !== saved.action || (decision.text ?? original) !== (saved.text ?? original);
    });
  });
  readonly proposalsOnly = signal(true);
  readonly facts = computed(() => this.report()?.rows.map((row, index) => ({ row, index, actionable: proposal(row) })) ?? []);
  readonly proposals = computed(() => this.facts().filter(f => f.actionable));
  readonly findings = computed(() => this.visual()
    ? this.facts().filter(f => f.actionable || f.row.status === 'uncertain') : this.proposals());
  readonly invalid = computed(() => {
    const replacements = new Set<string>();
    for (const decision of this.decisions().values()) {
      if (decision.action === 'reject') continue;
      const row = this.facts()[decision.index].row;
      if (!(decision.text ?? row.text).trim()) return 'Заполните текст принятого предложения.';
      if (row.status === 'conflict') {
        if (replacements.has(row.eventIds[0])) return 'Выберите только одну замену для события ' + row.eventIds[0];
        replacements.add(row.eventIds[0]);
      }
    }
    return '';
  });

  constructor() {
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({
      next: event => this.receive(event),
      error: (problem: Problem) => this.finish('', problem.message),
    });
  }

  ngOnDestroy() { ++this.request; }

  // @requirement REQ-AUDIT-005
  choose(visual: boolean) {
    if (this.dirty() || this.active() || this.blocked() || (visual && this.source().mode === 'dialogue')) return;
    this.visual.set(visual);
    this.select(this.configured);
  }

  private publish(auditId: string) {
    const auditModels = this.models();
    this.published.update(list => [
      ...list.filter(v => !!v.auditKind !== this.visual() || !same(v.auditModels, auditModels)),
      { auditId, auditModels, auditKind: this.visual() ? 'contradictions' : undefined },
    ]);
  }

  private key() {
    const { transcriptId, dialogueId, mode, models } = this.source();
    const auditModels = this.models();
    return { inputRevision: this.revision(), transcriptId, dialogueId, mode,
      ...(models && Object.keys(models).length ? { models } : {}),
      ...(this.visual() ? { auditKind: 'contradictions' as const } : {}),
      ...(auditModels.audit || auditModels.events ? { auditModels } : {}) };
  }

  toggle() {
    this.expanded.update(value => !value);
    if (this.expanded() && !this.gaps() && !this.reading() && !this.active()) this.select(this.models());
  }

  // @requirement REQ-AUDIT-004
  async select(models: AuditModels) {
    if (this.dirty() || this.active() || this.blocked()) return;
    const request = ++this.request;
    this.models.set(models);
    this.report.set(null);
    this.gaps.set(null);
    this.error.set('');
    this.status.set('');
    this.reading.set(true);
    const expected = this.variants().find(v => same(v.auditModels, models));
    try {
      const result = await this.bridge.call('audit', this.key());
      if (request !== this.request) return;
      this.load(result, expected?.auditId);
    } catch (problem) {
      if (request === this.request) this.error.set((problem as Problem).message);
    } finally {
      if (request === this.request) this.reading.set(false);
    }
  }

  private load(result: { gaps: string[][]; report: AuditReport | null }, expected?: string) {
    const { gaps, report } = result;
    if ((expected && report?.auditId !== expected) || gaps.flat().some(id => !this.segments().has(id))) {
      throw new Error('Проверка изменилась. Обновите список.');
    }
    if (report) this.accept(report);
    this.gaps.set(gaps);
    this.proposalsOnly.set(true);
  }

  private accept(report: AuditReport) {
    // У одной группы фраз может быть несколько соседних фактов.
    const phrases = report.rows.flatMap((row, i, rows) => {
      const previous = rows[i - 1]?.segmentIds;
      return previous?.length === row.segmentIds.length && previous.every((id, j) => id === row.segmentIds[j])
        ? [] : row.segmentIds;
    });
    if (!report.auditId || report.dialogueId !== this.source().dialogueId ||
      phrases.length !== this.segments().size || this.speech().segments.some((s, i) => phrases[i] !== s.segmentId) ||
      report.rows.some(r => (this.visual()
        ? !r.reason?.trim() || !!r.frames?.length === !!r.segmentIds.length ||
          !r.checkedIds || r.checkedIds.some(id => !this.events().has(id)) || r.eventIds.some(id => !r.checkedIds!.includes(id))
        : !r.segmentIds.length || !!r.frames) || !Object.hasOwn(this.labels, r.status) ||
        r.eventIds.some(id => !this.events().has(id))) ||
      report.decisions.some(d => !report.rows[d.index] || !proposal(report.rows[d.index]))) {
      throw new Error('Отчёт не соответствует хронологии. Обновите список.');
    }
    this.report.set(report);
    this.restore();
  }

  // @requirement REQ-AUDIT-003
  decide(index: number, action?: Decision['action'], text?: string | null) {
    if (this.blocked() || this.active() || !this.facts()[index].actionable) return;
    const next = new Map(this.decisions());
    if (action) next.set(index, { index, action, ...(text != null ? { text } : {}) });
    else next.delete(index);
    this.decisions.set(next);
    this.status.set('');
  }

  restore() {
    this.decisions.set(new Map(this.report()!.decisions.map(d => [d.index, d])));
  }

  async save() {
    if (!this.dirty() || this.invalid() || this.active() || this.blocked()) return;
    const request = ++this.request;
    this.active.set(true);
    this.error.set('');
    this.status.set('Сохранение решений…');
    const auditId = this.report()!.auditId;
    const decisions = [...this.decisions().values()].sort((a, b) => a.index - b.index);
    try {
      const { report } = await this.bridge.call('saveAudit', { ...this.key(), auditId, decisions });
      if (request !== this.request) return;
      if (report.auditId === auditId) throw new Error('Не получена новая версия отчёта. Обновите список.');
      this.accept(report);
      this.publish(report.auditId);
      this.saved.emit();
      const { sources } = await this.bridge.call('sceneSources', { inputRevision: this.revision() });
      if (request !== this.request) return;
      const source = sources.find(s => s.dialogueId === report.dialogueId);
      if (!source?.audits?.some(v => !!v.auditKind === this.visual() && v.auditId === report.auditId && same(v.auditModels, this.models()))) {
        this.report.set(null);
        this.gaps.set(null);
        throw new Error('Хронология изменилась. Обновите список.');
      }
      this.published.set([]);
      this.finish('Решения сохранены');
      this.updated.emit(sources);
    } catch (problem) {
      if (request === this.request) this.finish(this.dirty() ? '' : 'Решения сохранены. Обновите список.', (problem as Problem).message);
    }
  }

  // @requirement REQ-AUDIT-002
  async generate() {
    if (!this.gaps() || this.report() || this.active() || this.blocked()) return;
    const request = ++this.request;
    this.active.set(true);
    this.error.set('');
    this.status.set('Проверка хронологии…');
    try {
      const { runId } = await this.bridge.call('generateAudit', this.key());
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

  private finish(status: string, error = '') {
    this.status.set(status);
    this.error.set(error);
    this.active.set(false);
    this.runId.set('');
    this.stopping.set(false);
  }

  private async receive(event: RunEvent) {
    if (!this.runId() || event.runId !== this.runId() || event.stage !== 'audit') return;
    switch (event.event) {
      case 'progress':
        if (event.current != null && event.total != null) this.status.set(`Проверка · ${event.current} из ${event.total}`);
        break;
      case 'stopped': return this.finish('Проверка остановлена');
      case 'failed': return this.finish('', event.error.message);
      case 'auditReady': {
        this.runId.set('');
        this.status.set('Чтение отчёта…');
        this.publish(event.auditId);
        const request = this.request;
        try {
          const result = await this.bridge.call('audit', this.key());
          if (request !== this.request) return;
          this.load(result, event.auditId);
          this.finish('Проверка завершена');
          this.saved.emit();
        } catch (problem) {
          if (request === this.request) {
            this.gaps.set(null);
            this.finish('', (problem as Problem).message);
          }
        }
      }
    }
  }
}
