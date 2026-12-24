import { Component, computed, inject, signal, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { Tag } from 'primeng/tag';
import { BRIDGE, connectNative, Problem, Project, Recent, Sources } from '../bridge';
import { Materials } from './materials/materials';
import { CastView } from './cast/cast';
import { Plot } from './plot/plot';
import { Recognition, SpeechChoice } from './generation/recognition';
import { Draft, positive } from './materials/draft';
import { Phrases } from './phrases/phrases';
import { Models } from './models/models';
import { Vertical } from './vertical/vertical';
import { AnalysisDraft, AnalysisSettings } from './models/settings';
import { BuildRun } from './run/run';
import { Builds, Transfer } from './builds/builds';

type Screen = 'projects' | 'models' | 'testing';
type Picker = keyof Sources | 'directory';

@Component({
  selector: 'app-root',
  imports: [Tag, Materials, Models, Vertical, Phrases, AnalysisSettings, Builds, Recognition, CastView, Plot],
  providers: [Draft, AnalysisDraft, BuildRun, Transfer],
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
  readonly analysis = inject(AnalysisDraft);
  readonly build = inject(BuildRun);
  readonly transfer = inject(Transfer);
  private readonly recognition = viewChild(Recognition);
  private readonly cast = viewChild(CastView);
  readonly choice = signal<SpeechChoice>({});
  private readonly plot = viewChild(Plot);
  readonly plotChoice = signal('');
  readonly recognizing = computed(() => !!this.recognition()?.active() || !!this.cast()?.active() ||
    !!this.plot()?.active() || !!this.plot()?.dirty());
  readonly projectBusy = computed(() => this.pending() || this.build.active() || this.transfer.pending());
  readonly occupied = computed(() => this.projectBusy() || this.recognizing());
  readonly downloading = computed(() => !!this.models()?.attempt());
  readonly building = computed(() => !!this.vertical()?.busy());
  // @requirement REQ-UI-007
  readonly locked = computed(() => !this.ready() || !!this.connectionError() ||
    this.occupied() || this.downloading() || this.building());

  readonly screen = signal<Screen>('projects');
  readonly visitedModels = signal(false);
  readonly recent = signal<Recent[]>([]);
  readonly start = signal<'create' | 'open' | null>(null);
  readonly directory = signal('');
  readonly name = signal('');
  readonly initialRadius = signal('');
  readonly initialAdaptive = signal(false);
  readonly project = signal<Project | null>(null);
  readonly draft = inject(Draft);
  readonly radius = signal('');
  // @requirement REQ-SEL-004
  readonly adaptive = signal(false);
  readonly adaptiveHint = 'Расширяем поиск только для реплик, которым не хватило кадров: ±15 → ±30 → ±60 → ±120 с. Для полностью покрытых реплик сохраняем подбор.';
  readonly searchRadius = computed(() => this.adaptive() ? 15 : positive(this.radius()));
  readonly dirty = computed(() => {
    const p = this.project();
    return !!p && (this.draft.dirty() || this.analysis.dirty() || !!p.adaptiveSearch !== this.adaptive() ||
      (!this.adaptive() && String(p.radiusSeconds) !== this.radius()));
  });
  readonly blocked = computed(() => {
    const p = this.project();
    if (!p) return '';
    if (this.dirty()) return 'Есть изменения';
    if (this.analysis.error()) return this.analysis.error();
    if (!p.film || !p.csv || (p.mode === 'narration' && !p.voiceDir)) return 'Для сборки укажите пути в материалах';
    if (p.mode === 'subtitles') {
      if (this.draft.loading()) return 'Проверка дорожек…';
      if (this.draft.audioChanged()) return 'Подтвердите звук в материалах';
      if (!this.draft.tracks()?.length && !p.allowSilent) return 'Проверьте звук в материалах';
    }
    return '';
  });

  startBuild() {
    const project = this.project();
    if (!project || this.locked() || this.blocked()) return;
    this.error.set('');
    this.build.start(project);
  }

  // @requirement REQ-UI-002
  readonly tabs = ['Материалы', 'Реплики', 'Параметры', 'Сборки', 'Распознавание', 'Персонажи', 'Сюжет'] as const;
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
    if (this.recognizing()) return;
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
      this.build.reset();
      this.transfer.reset();
      this.draft.invalidate();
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
    this.initialAdaptive.set(false);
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
      else {
        this.draft.change(kind, path);
        if (kind === 'film') this.draft.probe();
      }
    });
  }

  readonly seconds = positive;

  open(path: string, create = false) {
    this.run(async () => {
      const project = create
        ? await this.bridge.call('create', {
            path, name: this.name(), adaptiveSearch: this.initialAdaptive(),
            radiusSeconds: this.initialAdaptive() ? 15 : this.seconds(this.initialRadius()),
          })
        : await this.bridge.call('open', { path });
      this.restore(project);
      this.start.set(null);
      this.tab.set('Материалы');
    });
  }

  // @requirement REQ-PRJ-002
  restore(project: Project) {
    const previous = this.project();
    if (previous?.path !== project.path || previous.film !== project.film ||
      previous.inputRevision !== project.inputRevision) {
      this.choice.set({});
      this.plotChoice.set('');
    }
    this.project.set(project);
    this.analysis.restore(project.analysis);
    this.build.reset();
    this.draft.restore(project);
    this.radius.set(String(project.radiusSeconds));
    this.adaptive.set(project.adaptiveSearch ?? false);
    this.error.set('');
  }

  // @requirement REQ-PRJ-001
  save() {
    const current = this.project();
    if (!current || this.draft.invalid() || this.analysis.error() || !this.searchRadius()) return;
    this.run(async () => {
      const { inputRevision } = current;
      // Сохранение других параметров не подтверждает невидимое автопредложение A1.
      const confirmSuggestion = this.tab() === 'Материалы' && !this.draft.loading();
      if (this.dirty() && !this.draft.audioError()) await this.draft.probe();
      const result = this.dirty()
        ? await this.bridge.call('materials', {
            inputRevision, ...this.draft.sources(), ...this.draft.settings(confirmSuggestion),
            ...(this.analysis.value() && { analysis: this.analysis.value() }),
            radiusSeconds: this.searchRadius(), adaptiveSearch: this.adaptive(),
          })
        : await this.bridge.call('refresh', { inputRevision });
      this.restore({ ...result, warning: current.warning });
    });
  }

  private cacheRequest = 0;

  // @requirement REQ-CACHE-008
  async refreshCache() {
    const current = this.project();
    if (!current) return;
    const request = ++this.cacheRequest;
    const cache = await this.bridge.call('cache', { inputRevision: current.inputRevision })
      .catch((problem: Problem) => ({ bytes: null, errors: [problem.message] }));
    // После очистки, сохранения или смены проекта снимок уже другой.
    if (request === this.cacheRequest && this.project() === current) {
      this.project.set({ ...current, cache });
    }
  }

  // @requirement REQ-CACHE-009
  clearCache() {
    const current = this.project();
    if (!current || this.dirty() || this.locked()) return;
    // @requirement REQ-SCN-004
    if (!window.confirm('Очистить кэш проекта? Расшифровки, хронологии и все разборы сцен с вашими правками будут удалены. Также будут удалены решения проверки и исправленные варианты хронологии.')) return;
    this.run(async () => {
      const cache = await this.bridge.call('clearCache', { inputRevision: current.inputRevision });
      this.project.set({ ...current, cache });
    });
  }
}
