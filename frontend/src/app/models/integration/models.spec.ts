import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Problem } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

declare const process: {
  getBuiltinModule(name: 'fs'): { readFileSync(path: string, encoding: string): string };
};

const [hello, ready, , catalog, download, receipt, progress, verify, downloaded] =
  process.getBuiltinModule('fs').readFileSync('tests/fixtures/models.jsonl', 'utf8')
    .trim().split('\n').map(line => JSON.parse(line));
const model = catalog.result.models[0];
const title = 'Qwen3-VL Instruct 8B Q4_K_M';
const failure = { code: 'downloadFailed', stage: 'verify', message: 'Не совпадает SHA-256' };

afterEach(() => vi.unstubAllGlobals());

async function open() {
  vi.stubGlobal('isTauri', true);
  const commands: Command[] = [];
  let emit!: (message: Message) => void;
  const bridge = testBridge((command, send) => {
    commands.push(command);
    emit = send;
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const el: HTMLElement = fixture.nativeElement;
  const settle = async () => {
    fixture.detectChanges();
    await new Promise(resolve => setTimeout(resolve, 0));
    fixture.detectChanges();
  };
  await settle();
  expect(commands.map(c => c.method)).toEqual(['hello']);
  expect(commands[0].params).toEqual(hello.params);
  const reply = (result: object, command = commands.at(-1)!) =>
    emit({ type: 'response', requestId: command.requestId, result });
  const reject = (error: Problem, command = commands.at(-1)!) =>
    emit({ type: 'response', requestId: command.requestId, error });
  reply(ready.result);
  await settle();
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent']);
  reply({ projects: [] });
  await settle();
  const tab = (name: 'Модели' | 'Тестовый режим') =>
    Array.from(el.querySelectorAll<HTMLButtonElement>('header nav button'))
      .find(button => button.textContent.trim().startsWith(name))!.click();
  tab('Модели');
  await settle();
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent', 'models']);
  return {
    commands, emit, reply, reject, settle, el,
    text: () => el.querySelector('app-models')!.textContent!,
    action: (name: string) => el.querySelector<HTMLButtonElement>(`button[aria-label="${name} ${title}"]`)!,
    tab,
  };
}

// @verifies REQ-MDL-001
// @verifies REQ-MDL-003
it('только по команде запрашивает пару, различает этапы свыше 4 ГиБ и перечитывает общий каталог', async () => {
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.commands).toHaveLength(3);
  expect(ui.text()).toContain('%LOCALAPPDATA%\\RecapStudio\\models');
  expect(ui.text()).toContain(model.language.filename);
  expect(ui.text()).toContain(model.mmproj.filename);
  expect(ui.text()).toContain('5,76 ГиБ');
  expect(ui.text()).toContain(model.revision.slice(0, 8));
  ui.action('Скачать').click();
  ui.action('Скачать').click();
  await ui.settle();
  expect(ui.commands).toHaveLength(4);
  expect(ui.commands[3]).toMatchObject({ method: 'download', params: download.params });
  ui.reply(receipt.result);
  ui.emit(progress);
  await ui.settle();
  expect(ui.text()).toContain('Загрузка');
  expect(ui.text()).toContain('4,68 ГиБ из 5,76 ГиБ · 81%');
  expect(ui.el.querySelector('.progress')!.textContent).toContain(progress.filename);
  ui.emit(verify);
  await ui.settle();
  expect(ui.text()).toContain('Проверка');
  expect(ui.text()).toContain('100%');
  expect(ui.text()).not.toContain('Файлы проверены');
  ui.emit(downloaded);
  await ui.settle();
  expect(ui.commands[4].method).toBe('models');
  ui.reply({ models: [{ ...model, state: 'downloaded' }] });
  await ui.settle();
  expect(ui.text()).toContain('Файлы проверены');
  expect(ui.text()).toContain('Оба комплекта проверены с llama.cpp b13604. Выберите модель в параметрах проекта.');
  expect(ui.action('Скачать')).toBeNull();
});

it('учитывает отказ busy, мгновенный сбой проверки и повтор для повреждённых файлов', async () => {
  const ui = await open();
  const damaged = { models: [{ ...model, state: 'damaged' }] };
  ui.reply(damaged);
  await ui.settle();
  ui.action('Скачать заново').click();
  await ui.settle();
  ui.reject({ code: 'busy', stage: 'download', message: 'Уже выполняется сборка' });
  await ui.settle();
  expect(ui.commands.at(-1)!.method).toBe('models');
  ui.reply(damaged);
  await ui.settle();
  expect(ui.text()).toContain('Уже выполняется сборка');
  ui.action('Повторить').click();
  await ui.settle();
  ui.reply(receipt.result);
  ui.emit({ ...downloaded, event: 'failed', error: failure });
  await ui.settle();
  expect(ui.commands.at(-1)!.method).toBe('models');
  ui.reply(damaged);
  await ui.settle();
  expect(ui.text()).toContain(failure.message);
  expect(ui.action('Повторить').disabled).toBe(false);
  expect(ui.text()).not.toContain('Уже выполняется сборка');
});

it.each([
  { terminal: { ...downloaded, event: 'failed', error: failure }, notice: failure.message },
  { terminal: { ...downloaded, event: 'stopped' }, notice: 'Загрузка отменена' },
])('после установки в другом окне снимает сообщение «$notice»', async ({ terminal, notice }) => {
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  ui.action('Скачать').click();
  await ui.settle();
  ui.reply(receipt.result);
  ui.emit(terminal);
  await ui.settle();
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.text()).toContain(notice);

  for (const state of ['downloaded', 'available']) {
    ui.tab('Тестовый режим');
    await ui.settle();
    ui.tab('Модели');
    await ui.settle();
    ui.reply({ models: [{ ...model, state }] });
    await ui.settle();
    expect(ui.text()).toContain(state === 'downloaded' ? 'Файлы проверены' : 'Не скачано');
    expect(ui.text()).not.toContain(notice);
  }
});

it('восстанавливает активную пару, ждёт итог отмены и отбрасывает запоздалые ответы', async () => {
  const ui = await open();
  const active = {
    models: [model, { ...model, revision: 'other' }],
    activeDownload: { ...download.params, ...receipt.result },
  };
  ui.reply(active);
  ui.emit(progress);
  await ui.settle();
  expect(ui.action('Скачать').disabled).toBe(true);
  ui.tab('Тестовый режим');
  await ui.settle();
  ui.tab('Модели');
  await ui.settle();
  const stale = ui.commands.at(-1)!;
  expect(stale.method).toBe('models');
  ui.action('Отменить').click();
  await ui.settle();
  const stop = ui.commands.at(-1)!;
  expect(stop).toMatchObject({ method: 'stop', params: receipt.result });
  expect(ui.action('Отменить').disabled).toBe(true);
  ui.emit({ ...progress, event: 'stopped' });
  await ui.settle();
  ui.reply(catalog.result);
  ui.reply(active, stale);
  await ui.settle();
  expect(ui.text()).toContain('Загрузка отменена');
  ui.action('Скачать').click();
  await ui.settle();
  ui.reply({ runId: 'd2' });
  ui.reject({ code: 'notRunning', message: 'Нет такой операции', stage: 'stop' }, stop);
  ui.emit(downloaded);
  ui.emit({ ...verify, runId: 'd2' });
  await ui.settle();
  expect(ui.text()).not.toContain('Нет такой операции');
  expect(ui.text()).toContain('Проверка');
  ui.emit({ type: 'disconnected', message: 'EOF' });
  await ui.settle();
  expect(ui.text()).toContain('Связь с Python потеряна: EOF');
  expect(ui.action('Отменить')).toBeNull();
});

it('после ошибки каталога повторяет чтение без скачивания', async () => {
  const ui = await open();
  ui.reject({ code: 'modelsUnavailable', stage: 'models', message: 'Нет доступа' });
  await ui.settle();
  expect(ui.text()).toContain('Нет доступа');
  ui.el.querySelector<HTMLButtonElement>('app-models button')!.click();
  await ui.settle();
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'models']);
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.action('Скачать').disabled).toBe(false);
});

it('при возврате находит активную загрузку и не завершает отмену по одной квитанции', async () => {
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  ui.tab('Тестовый режим');
  await ui.settle();
  ui.tab('Модели');
  await ui.settle();
  ui.reply({ ...catalog.result, activeDownload: { ...download.params, ...receipt.result } });
  await ui.settle();
  ui.action('Отменить').click();
  await ui.settle();
  ui.reply({ ...receipt.result, accepted: true });
  ui.emit(progress);
  await ui.settle();
  expect(ui.action('Отменить').disabled).toBe(true);
  expect(ui.text()).toContain('Отмена…');
  ui.emit({ type: 'event', event: 'stopped', runId: receipt.result.runId, stage: 'download' });
  await ui.settle();
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.text()).toContain('Загрузка отменена');
  expect(ui.action('Скачать').disabled).toBe(false);
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'models', 'stop', 'models']);
});
