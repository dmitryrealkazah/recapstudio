import { Component, inject, signal, viewChild } from '@angular/core';
import { isTauri } from '@tauri-apps/api/core';
import { Tag } from 'primeng/tag';
import { BRIDGE, connectNative, Problem } from '../bridge';
import { Models } from './models/models';
import { Vertical } from './vertical/vertical';

@Component({
  selector: 'app-root',
  imports: [Tag, Models, Vertical],
  template: `
    <main>
      <header><h1>RecapStudio</h1><p-tag value="Среда разработки" /></header>
      <nav aria-label="Разделы">
        <button [attr.aria-pressed]="!testing()" (click)="showModels()">Модели</button>
        <button [attr.aria-pressed]="testing()" (click)="testing.set(true)">Тестовый режим</button>
      </nav>
      @if (connectionError()) {
        <p role="alert">Связь с Python: {{ connectionError() }} Перезапустите приложение.</p>
      }
      <div [hidden]="testing()">
        @if (!native) {
          <p>Чтобы скачать модели, откройте RecapStudio в окне приложения Tauri, а не в браузере.</p>
        } @else if (ready()) {
          <app-models />
        } @else if (!connectionError()) {
          <p role="status">Подключение к Python…</p>
        }
      </div>
      <app-vertical [hidden]="!testing()" />
    </main>
  `,
  styles: `
    :host { display: block; min-height: 100vh; background: #101419; color: #eef3fa;
      font: 16px/1.5 system-ui, sans-serif; }
    main { max-width: 62rem; margin: auto; padding: clamp(1rem, 3vw, 3rem); }
    header, nav { display: flex; align-items: center; flex-wrap: wrap; gap: .75rem; }
    h1 { font-size: 1.4rem; letter-spacing: -.04em; margin: 0; }
    p-tag { background: #232e39; color: #b6cadd; padding: .2rem .6rem; border-radius: .4rem; font-size: .78rem; }
    nav { margin: 1rem 0 1.25rem; border-bottom: 1px solid #35404b; }
    button { font: inherit; font-size: .94rem; font-weight: 600; background: none; color: #acbbcd;
      border: none; padding: .55rem .65rem; border-bottom: 2px solid transparent; cursor: pointer; }
    button:hover { color: white; background: #1a212b; }
    button[aria-pressed=true] { border-color: currentColor; color: #93dcff; }
    button:focus-visible { outline: 2px solid #93dcff; }
    [role=alert] { color: #ffb1ab; }
  `,
})
export class App {
  readonly testing = signal(false);
  readonly native = isTauri();
  readonly ready = signal(false);
  readonly connectionError = signal('');
  private readonly models = viewChild(Models);

  constructor() {
    if (this.native) {
      connectNative(inject(BRIDGE)).then(
        () => this.ready.set(true),
        (error: Problem) => this.connectionError.set(error.message),
      );
    }
  }

  showModels() {
    if (this.testing()) this.models()?.refresh();
    this.testing.set(false);
  }
}
