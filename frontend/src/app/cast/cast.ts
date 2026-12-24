import { Component, computed, inject, input, output, signal, SimpleChanges } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BRIDGE, Cast, CastEdit, CastGroup, Face, Problem, Project, RunEvent } from '../../bridge';
import { timecode } from '../generation/dialogue';

@Component({
  selector: 'app-cast',
  templateUrl: './cast.html',
  styleUrls: ['../shell/controls.css', './cast.css'],
})
export class CastView {
  private readonly bridge = inject(BRIDGE);
  readonly project = input.required<Project>();
  readonly models = output();
  readonly recognized = output();
  readonly time = timecode;
  readonly catalog = signal<Cast | null>(null);
  readonly installed = signal(false);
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

  // @requirement REQ-CAST-003
  async refresh() {
    if (this.active() || this.reading()) return;
    const request = ++this.request;
    this.loading.set(true);
    this.error.set('');
    this.status.set('Чтение каталога…');
    const [models, catalog] = await Promise.allSettled([
      this.bridge.call('models', {}),
      this.bridge.call('cast', this.revision()),
    ]);
    if (request !== this.request) return;
    this.finish('');
    this.installed.set(models.status === 'fulfilled' &&
      !!models.value.faceModels?.some(m => m.state === 'downloaded'));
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

  // @requirement REQ-CAST-002
  async start() {
    if (this.active() || this.loading() || this.reading() || !this.installed()) return;
    const request = ++this.request;
    this.active.set(true);
    this.status.set('Поиск и сравнение лиц…');
    this.error.set('');
    try {
      const { runId } = await this.bridge.call('recognizeCast', this.revision());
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
          ? `Поиск лиц · ${event.current} из ${event.total}` : 'Поиск и сравнение лиц…');
        return;
      case 'failed': return this.finish('', event.error.message);
      case 'stopped': return this.finish('Распознавание остановлено');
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
          this.finish('Распознавание завершено');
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
  async edit(change: CastEdit) {
    const group = this.group();
    const current = this.catalog();
    if (!group || !current || this.active() || this.loading() || this.reading()) return;
    if (change.action === 'merge' && !this.confirming()) return;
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
        if (change.action === 'rename') this.name.set(updated.name);
      } else {
        this.open(updated);
      }
    } catch (problem) {
      if (request === this.request) this.finish('', (problem as Problem).message);
    }
  }
}
