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
    name: 'Эпизод', path: 'D:\\Проект', inputRevision: 'v1', radiusSeconds: 4,
    film: '', csv: '', voiceDir: '', unavailable: [], cache: { bytes: 0, errors: [] }, warning: '',
  };
  const responses = { hello: { protocolVersion: 1 }, recent: { projects: [] }, models: { models: [] }, open: project };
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
  return { root, click, methods, fixture };
}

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
it('показывает четыре вкладки в произвольном порядке без повторного открытия проекта', async () => {
  const { root, click, methods, fixture } = await firstLaunch();
  click('Открыть с диска');
  const directory = root.querySelector<HTMLInputElement>('#directory')!;
  directory.value = 'D:\\Проект';
  directory.dispatchEvent(new Event('input'));
  fixture.detectChanges();
  click('Открыть');
  await vi.waitFor(() => expect(root.querySelector('app-materials')).not.toBeNull());
  for (const [tab, content] of [
    ['Сборки', 'История сборок'], ['Параметры', 'Радиус поиска'],
    ['Реплики', 'Реплики пересказа'], ['Материалы', 'Исходные материалы'],
  ]) {
    click(tab);
    expect(root.querySelector('.tabs [aria-pressed=true]')?.textContent?.trim()).toBe(tab);
    expect(root.textContent).toContain(content);
    expect(root.querySelector('h1')?.textContent).toBe('Эпизод');
  }
  expect(methods).toEqual(['hello', 'recent', 'open']);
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
