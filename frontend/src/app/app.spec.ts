import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Project } from '../bridge';
import { testBridge } from '../bridge/testing';
import { App } from './app';

afterEach(() => vi.unstubAllGlobals());

async function firstLaunch() {
  vi.stubGlobal('isTauri', true);
  const methods: string[] = [];
  const project: Project = {
    mode: 'narration', readingSpeed: 15, lineLimit: 42, audioStream: null, allowSilent: false,
    name: 'Эпизод', path: 'D:\\Проект', inputRevision: 'v1', radiusSeconds: 4,
    film: '', csv: '', voiceDir: '', unavailable: [], cache: { bytes: 0, errors: [] }, warning: '',
  };
  const responses = { hello: { protocolVersion: 1 }, recent: { projects: [] }, models: { models: [] },
    versions: { versions: [] }, open: project };
  const bridge = testBridge(({ method, requestId }, emit) => {
    methods.push(method);
    if (!Object.hasOwn(responses, method)) throw new Error(method);
    emit({ type: 'response', requestId, result: responses[method as keyof typeof responses] });
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const root: HTMLElement = fixture.nativeElement;
  const click = (name: string) => {
    const button = Array.from(root.querySelectorAll('button')).find(b => b.textContent.trim() === name)!;
    expect(button.disabled).toBe(false);
    button.click();
    fixture.detectChanges();
  };
  fixture.detectChanges();
  await vi.waitFor(() => expect(fixture.componentInstance.locked()).toBe(false));
  fixture.detectChanges();
  return { root, click, methods, fixture, project };
}

// @verifies REQ-UI-009
// @verifies REQ-UI-010
it('оставляет общие поля при смене режима и блокирует переключение вместе с вводом', async () => {
  const { root, click, fixture, project } = await firstLaunch();
  const app = fixture.componentInstance;
  app.restore({ ...project, csv: 'план.csv', voiceDir: 'голос' });
  fixture.detectChanges();
  const fields = () => Array.from(root.querySelectorAll('app-materials input'), field => field.id);
  expect(fields()).toEqual(['film', 'csv', 'voiceDir']);
  click('С субтитрами');
  expect(fields()).toEqual(['film', 'csv', 'readingSpeed', 'lineLimit']);
  app.pending.set(true);
  fixture.detectChanges();
  expect(root.querySelector('app-materials input:enabled, .modes button:enabled')).toBeNull();
  app.pending.set(false);
  fixture.detectChanges();
  click('С диктором');
  expect(root.querySelector<HTMLInputElement>('#voiceDir')!.value).toBe('голос');
  expect(root.querySelector<HTMLInputElement>('#csv')!.value).toBe('план.csv');
  expect(app.dirty()).toBe(false);
});

// @verifies REQ-UI-008
it('показывает остановку и последний этап при смене вкладки до подтверждения', async () => {
  const { root, click, fixture, project } = await firstLaunch();
  const app = fixture.componentInstance;
  app.restore({ ...project, film: 'film.mkv', csv: 'план.csv', voiceDir: 'голос' });
  app.build.active.set(true);
  app.build.runId.set('r1');
  app.build.stopping.set(true);
  app.build.status.set('Раскладка');
  fixture.detectChanges();
  for (const tab of ['Параметры', 'Реплики', 'Сборки']) {
    click(tab);
    expect(root.querySelector('.title [role=status]')?.textContent).toContain('Раскладка');
    expect(root.querySelector('.title button:last-child:disabled')?.textContent).toContain('Остановка…');
  }
});

// @verifies REQ-UI-011
// @verifies REQ-AUD-004
it('показывает первую дорожку без основной, единственную нельзя переключать', async () => {
  const { root, fixture, project } = await firstLaunch();
  const app = fixture.componentInstance;
  app.restore({ ...project, mode: 'subtitles', voiceDir: 'нет', unavailable: ['нет'] });
  app.draft.change('film', 'фильм.mkv');
  const track = { language: '', title: '', index: 0, isDefault: false };
  app.draft.tracks.set([track, { ...track, index: 5 }]);
  fixture.detectChanges();
  const select = root.querySelector<HTMLSelectElement>('#audioStream')!;
  expect(select.disabled).toBe(false);
  expect(select.value).toBe('0');
  expect(app.draft.settings().audioStream).toBe(0);
  expect(root.textContent).not.toContain('Путь недоступен');
  expect(root.querySelector('#allowSilent')).toBeNull();
  app.draft.tracks.set([{ ...track, index: 5 }]);
  fixture.detectChanges();
  expect(select.disabled).toBe(true);
  expect(select.value).toBe('5');
  expect(app.draft.settings().audioStream).toBe(5);
});

// @verifies REQ-UI-001
it('при пустой истории предлагает создать проект, выбрать папку или установить модели', async () => {
  const { root, click, methods } = await firstLaunch();
  expect(root.textContent).toContain('Недавние проекты');
  expect(root.textContent).toContain('Здесь появятся проекты');
  expect(root.querySelector('.recent')).toBeNull();
  click('＋ Создать проект');
  expect(root.querySelector('#name')).not.toBeNull();
  expect(root.querySelector<HTMLInputElement>('#initial')!.value).toBe('');
  click('Отмена');
  click('Открыть с диска');
  expect(root.querySelector('#directory')).not.toBeNull();
  expect(root.textContent).toContain('папку с project.json');
  click('Отмена');
  click('Модели');
  expect(root.querySelector('app-models')?.textContent).toContain('Комплекты GGUF');
  await vi.waitFor(() => expect(methods).toEqual(['hello', 'recent', 'models']));
});

// @verifies REQ-UI-002
it('показывает вкладки в произвольном порядке без повторного открытия проекта', async () => {
  const { root, click, methods, fixture } = await firstLaunch();
  click('Открыть с диска');
  const directory = root.querySelector<HTMLInputElement>('#directory')!;
  directory.value = 'D:\\Проект';
  directory.dispatchEvent(new Event('input'));
  fixture.detectChanges();
  click('Открыть');
  await vi.waitFor(() => expect(root.querySelector('app-materials')).not.toBeNull());
  expect(Array.from(root.querySelectorAll('.tabs button'), b => b.textContent.trim()))
    .toEqual(['Материалы', 'Реплики', 'Параметры', 'Сборки', 'Распознавание', 'Персонажи', 'Сюжет']);
  for (const [tab, content] of [
    ['Распознавание', 'Укажите доступный MKV'],
    ['Персонажи', 'Укажите доступный MKV'],
    ['Сюжет', 'Укажите доступный MKV'],
    ['Сборки', 'История сборок'], ['Параметры', 'Радиус поиска'],
    ['Реплики', 'Реплики пересказа'], ['Материалы', 'Исходные материалы'],
  ]) {
    click(tab);
    expect(root.querySelector('.tabs [aria-pressed=true]')?.textContent?.trim()).toBe(tab);
    expect(root.textContent).toContain(content);
    expect(root.querySelector('h1')?.textContent).toBe('Эпизод');
  }
  await vi.waitFor(() => expect(methods).toEqual(['hello', 'recent', 'open', 'versions']));
});

it('выводит метку PrimeNG в корневом компоненте', () => {
  const fixture = TestBed.createComponent(App);
  fixture.detectChanges();
  expect(fixture.nativeElement.querySelector('p-tag').textContent).toContain('Среда разработки');
  const el: HTMLElement = fixture.nativeElement;
  expect(el.textContent).toContain('а не в браузере');
  expect(el.querySelector('app-models')).toBeNull();
  const vertical = el.querySelector('app-vertical')!;
  expect(el.textContent).toContain('Недавние проекты');
  const [, models, testing] = Array.from(el.querySelectorAll('nav button')) as HTMLButtonElement[];
  expect(vertical.hasAttribute('hidden')).toBe(true);
  testing.click();
  fixture.detectChanges();
  expect(vertical.hasAttribute('hidden')).toBe(false);
  models.click();
  fixture.detectChanges();
  expect(el.querySelector('app-vertical')).toBe(vertical);
  expect(vertical.hasAttribute('hidden')).toBe(true);
});
