import { Component, computed, effect, inject, Injectable, input, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { invoke } from '@tauri-apps/api/core';
import { Subject } from 'rxjs';
import { BRIDGE, Problem, Version } from '../../bridge';
import { BuildRun, stageName } from '../run/run';

const kinds = {
  gap: 'Пробел', identity: 'Личность персонажа', shortened: 'Сокращено чтение', subtitle: 'Субтитр',
};

function message(error: unknown) {
  return (error as Problem)?.message || String(error);
}

@Injectable()
export class Transfer {
  private readonly bridge = inject(BRIDGE);
  private readonly completed = new Subject<{ buildId: string; timelineFile: string }>();
  readonly completed$ = this.completed.asObservable();
  readonly pending = signal(false);
  readonly result = signal('');
  readonly error = signal('');

  reset() {
    this.error.set('');
    this.result.set('');
  }

  // @requirement REQ-OUT-011
  // @requirement REQ-OUT-012
  async send(inputRevision: string, buildId: string) {
    if (this.pending()) return;
    this.reset();
    this.pending.set(true);
    try {
      const { timelineFile } = await this.bridge.call('transfer', { inputRevision, buildId });
      this.completed.next({ buildId, timelineFile });
      this.result.set(`${buildId} · Таймлайн создан: ${timelineFile}. Медиа остаются внешними.`);
    } catch (problem) {
      this.error.set(`${buildId} · Передача в Resolve: ${message(problem)}`);
    } finally {
      this.pending.set(false);
    }
  }
}

@Component({
  selector: 'app-builds',
  templateUrl: './builds.html',
  styleUrl: '../shell/controls.css',
  styles: `
    :host { display: grid; grid-template-columns: minmax(17rem, 1fr) minmax(0, 3fr);
      align-items: start; gap: 1.2rem; overflow-wrap: anywhere; }
    @media (max-width: 850px) { :host { grid-template-columns: 1fr; } }
    section { padding: 1.35rem; }
    .version { display: grid; width: 100%; text-align: left; margin-top: .75rem; }
    button[aria-pressed=true] { border-color: #65e5c4; color: #65e5c4; background: #203632; }
    .row { flex-wrap: wrap; margin-top: .75rem; }
    article { padding: .8rem 0; border-top: 1px solid #414b59; }
    .time { font-variant-numeric: tabular-nums; }
  `,
})
export class Builds {
  private readonly bridge = inject(BRIDGE);
  private readonly run = inject(BuildRun);
  readonly transfer = inject(Transfer);
  readonly revision = input.required<string>();
  readonly locked = input.required<boolean>();
  readonly versions = signal<Version[]>([]);
  private readonly selectedId = signal<string | undefined>(undefined);
  readonly selected = computed(() => this.versions().find(v => v.buildId === this.selectedId()));
  readonly loading = signal(false);
  readonly error = signal('');
  readonly copied = signal('');
  readonly filter = signal('');
  readonly kinds = kinds;
  readonly filters = Object.entries(kinds);
  readonly issues = computed(() => this.selected()?.issues.filter(i => !this.filter() || i.kind === this.filter()));
  private action = 0;

  // @requirement REQ-HIST-001
  constructor() {
    this.transfer.completed$.pipe(takeUntilDestroyed()).subscribe(({ buildId, timelineFile }) => {
      this.versions.update(versions => versions.map(v =>
        v.buildId === buildId ? { ...v, timelineFile } : v));
    });
    effect(onCleanup => {
      const inputRevision = this.revision();
      const published = this.run.published();
      let stale = false;
      onCleanup(() => { stale = true; });
      this.loading.set(true);
      this.select(undefined);
      this.versions.set([]);
      this.bridge.call('versions', { inputRevision }).then(({ versions }) => {
        if (stale) return;
        this.versions.set(versions);
        this.select(versions.find(v => v.buildId === published) ?? versions[0]);
        this.loading.set(false);
      }, error => {
        if (stale) return;
        this.error.set(message(error));
        this.loading.set(false);
      });
    });
  }

  select(version?: Version) {
    this.action++;
    this.selectedId.set(version?.buildId);
    this.filter.set('');
    this.error.set('');
    this.copied.set('');
  }

  date(iso: string) {
    return new Date(iso).toLocaleString('ru-RU');
  }

  duration(seconds: number) {
    return seconds.toLocaleString('ru-RU', { maximumFractionDigits: 3 });
  }

  // @requirement REQ-HIST-004
  gaps(version: Version) {
    const [n, d = 1] = version.fps.split('/').map(Number);
    return this.duration(version.gapFrames * d / n);
  }

  stages(version: Version) {
    return Object.entries(version.stageMs).map(([stage, ms]) =>
      `${stageName(stage, version.mode === 'subtitles')}: ${ms} мс`).join(' · ');
  }

  async open(version: Version) {
    const id = ++this.action;
    this.error.set('');
    this.copied.set('');
    try {
      await invoke('open_build_folder', { path: version.folder });
    } catch (problem) {
      if (id === this.action) this.error.set(`Не удалось открыть папку: ${message(problem)}`);
    }
  }

  // @requirement REQ-HIST-003
  async copy(timecode: string) {
    const id = ++this.action;
    this.error.set('');
    this.copied.set('');
    try {
      await navigator.clipboard.writeText(timecode);
      if (id === this.action) this.copied.set(timecode);
    } catch (problem) {
      if (id === this.action) this.error.set(`Не удалось скопировать таймкод: ${message(problem)}`);
    }
  }
}
