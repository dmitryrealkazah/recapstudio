import { Component, computed, inject, signal } from '@angular/core';
import { BRIDGE, Problem, Target } from '../../bridge';
import { describe, labels, Profiles, stages, validUrl } from './profiles';

@Component({
  selector: 'app-local-server',
  templateUrl: './local-server.html',
  styleUrl: '../shell/controls.css',
  styles: `
    details { padding: 1rem; margin-bottom: 1.5rem; }
    summary { cursor: pointer; color: #8ce2d1; font-weight: 600; font-size: 1.05rem; }
    .row { flex-wrap: wrap; margin: .7rem 0; }
    label { display: grid; gap: .35rem; flex: 1 1 10rem; }
    select { font: inherit; background: #11161c; color: inherit; border: 1px solid #414b59;
      border-radius: .45rem; padding: .5rem; width: 100%; }
    .stage { border-top: 1px solid #35404b; padding-top: .65rem; }
    .stage div { flex: 1 1 14rem; }
    small { display: block; overflow-wrap: anywhere; }
    button { max-width: 100%; }
  `,
})
export class LocalServer {
  private readonly bridge = inject(BRIDGE);
  readonly profiles = inject(Profiles);
  readonly editor = this.profiles.editor;
  readonly labels = labels;
  readonly stages = stages;
  readonly describe = describe;
  readonly validUrl = computed(() => validUrl(this.editor().baseUrl));
  readonly ready = computed(() => this.validUrl() && !!this.editor().model.trim() &&
    this.editor().model.trim() === this.editor().model);
  readonly models = signal<string[]>([]);
  readonly pending = signal(false);
  readonly status = signal('');
  readonly error = signal('');
  private request = 0;

  edit(change: Partial<Target>) {
    ++this.request;
    this.pending.set(false);
    this.status.set('');
    this.error.set('');
    if (change.baseUrl !== undefined && change.baseUrl !== this.editor().baseUrl) this.models.set([]);
    this.profiles.update({ ...this.editor(), ...change });
  }

  // @requirement REQ-LLM-001
  async check(vision?: boolean) {
    if (this.pending() || !this.validUrl() || (vision !== undefined && !this.ready())) return;
    const request = ++this.request;
    const target = this.editor();
    this.pending.set(true);
    this.status.set('Запрос к локальному серверу…');
    this.error.set('');
    try {
      if (vision === undefined) {
        this.models.set([]);
        const { models } = await this.bridge.call('localModels', { baseUrl: target.baseUrl });
        if (request !== this.request) return;
        this.models.set([...new Set(models)]);
        this.status.set(`Доступно моделей: ${models.length}`);
      } else {
        await this.bridge.call('probeModel', { target, vision });
        if (request !== this.request) return;
        this.status.set(vision ? 'Изображение принято' : 'Структурированный ответ получен');
      }
    } catch (problem) {
      if (request !== this.request) return;
      this.status.set('');
      this.error.set((problem as Problem).message);
    } finally {
      if (request === this.request) this.pending.set(false);
    }
  }
}
