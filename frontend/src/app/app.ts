import { Component, computed, inject, signal, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { Tag } from 'primeng/tag';
import { BRIDGE, connectNative, Problem, Project, Recent, Sources } from '../bridge';
import { Materials } from './materials/materials';
import { Models } from './models/models';
import { Vertical } from './vertical/vertical';

type Screen = 'projects' | 'models' | 'testing';
type Picker = keyof Sources | 'directory';

@Component({
  selector: 'app-root',
  imports: [Tag, Materials, Models, Vertical],
  templateUrl: './shell/app.html',
  styleUrls: ['./shell/controls.css', './shell/app.css'],
})
export class App {
  private readonly bridge = inject(BRIDGE);
  private readonly models = viewChild(Models);
  private readonly vertical = viewChild(Vertical);
  readonly native = isTauri();
  readonly picker = this.native && navigator.userAgent.includes('Windows');
  readonly ready = signal(false);
  readonly connectionError = signal('');
  readonly error = signal('');
  readonly pending = signal(false);
  readonly downloading = computed(() => !!this.models()?.attempt());
  readonly building = computed(() => !!this.vertical()?.busy());
  readonly locked = computed(() => !this.ready() || !!this.connectionError() ||
    this.pending() || this.downloading() || this.building());

  readonly screen = signal<Screen>('projects');
  readonly visitedModels = signal(false);
  readonly recent = signal<Recent[]>([]);
  readonly start = signal<'create' | 'open' | null>(null);
  readonly directory = signal('');
  readonly name = signal('');
  readonly initialRadius = signal('');
  readonly project = signal<Project | null>(null);
  readonly sources = signal<Sources>({ film: '', csv: '', voiceDir: '' });
  readonly radius = signal('');
  readonly dirty = computed(() => {
    const p = this.project();
    const { film, csv, voiceDir } = this.sources();
    return !!p && (p.film !== film || p.csv !== csv || p.voiceDir !== voiceDir ||
      String(p.radiusSeconds) !== this.radius());
  });

  // @requirement REQ-UI-002
  readonly tabs = ['Материалы', 'Реплики', 'Параметры', 'Сборки'] as const;
  readonly tab = signal<typeof this.tabs[number]>('Материалы');

  constructor() {
    if (!this.native) return;
    const disconnected = (problem: Problem) => this.connectionError.set(problem.message);
    this.bridge.events$.pipe(takeUntilDestroyed()).subscribe({ error: disconnected });
    connectNative(this.bridge).then(() => {
      this.ready.set(true);
      this.home();
    }, disconnected);
  }

  navigate(screen: Screen) {
    if (screen === 'models') {
      this.visitedModels.set(true);
      this.models()?.refresh();
    }
    this.screen.set(screen);
  }

  // Запросы проекта последовательны: до ответа нельзя сменить проект или изменить ввод.
  private async run(action: () => Promise<void>) {
    if (this.locked()) return;
    this.pending.set(true);
    this.error.set('');
    try {
      await action();
    } catch (problem) {
      this.error.set((problem as Problem)?.message || String(problem));
    } finally {
      this.pending.set(false);
    }
  }

  // @requirement REQ-UI-001
  home() {
    if (this.dirty()) return;
    this.run(async () => {
      this.project.set(null);
      this.start.set(null);
      this.recent.set([]);
      this.recent.set((await this.bridge.call('recent', {})).projects);
    });
  }

  begin(mode: 'create' | 'open' | null) {
    this.error.set('');
    this.directory.set('');
    this.name.set('');
    this.initialRadius.set('');
    this.start.set(mode);
  }

  date(iso: string) {
    return new Date(iso).toLocaleString('ru-RU', { dateStyle: 'medium', timeStyle: 'short' });
  }

  async pick(kind: Picker) {
    await this.run(async () => {
      const path = await invoke<string | null>('pick_path', { kind });
      if (!path) return;
      if (kind === 'directory') this.directory.set(path);
      else this.sources.update(s => ({ ...s, [kind]: path }));
    });
  }

  // @requirement REQ-SEL-004
  seconds(text: string) {
    const value = Number(text.replace(',', '.'));
    return Number.isFinite(value) && value > 0 && /^\d*([.,]\d+)?(e[+-]?\d+)?$/i.test(text)
      ? value : 0;
  }

  open(path: string, create = false) {
    this.run(async () => {
      const project = create
        ? await this.bridge.call('create', {
            path, name: this.name(), radiusSeconds: this.seconds(this.initialRadius()),
          })
        : await this.bridge.call('open', { path });
      this.restore(project);
      this.start.set(null);
      this.tab.set('Материалы');
    });
  }

  // @requirement REQ-PRJ-002
  restore(project: Project) {
    const { film, csv, voiceDir, radiusSeconds } = project;
    this.project.set(project);
    this.sources.set({ film, csv, voiceDir });
    this.radius.set(String(radiusSeconds));
    this.error.set('');
  }

  // @requirement REQ-PRJ-001
  save() {
    const current = this.project();
    if (!current) return;
    this.run(async () => {
      const { inputRevision } = current;
      const result = this.dirty()
        ? await this.bridge.call('materials', {
            inputRevision, ...this.sources(), radiusSeconds: this.seconds(this.radius()),
          })
        : await this.bridge.call('refresh', { inputRevision });
      this.restore({ ...result, warning: current.warning });
    });
  }

  // @requirement REQ-CACHE-009
  clearCache() {
    const current = this.project();
    if (!current || this.dirty()) return;
    this.run(async () => {
      const cache = await this.bridge.call('clearCache', { inputRevision: current.inputRevision });
      this.project.set({ ...current, cache });
    });
  }
}
