import { TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';
import { expect, it } from 'vitest';
import { BRIDGE, Cast, Command, Message, Project } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';
import { CastView } from '../cast';

const faces = Array.from({ length: 49 }, (_, i) => ({ faceId: `f${i}`, timeMs: i * 500, jpeg: 'AA==' }));
const groups = Array.from({ length: 25 }, (_, i) => ({
  id: `p${i}`, name: i === 1 ? 'Аня' : '', firstMs: 1250, excluded: false,
  count: faces.length, samples: faces.slice(0, 3),
}));
const saved = { castId: 'v1', groups };
const project: Project = {
  path: 'D:\\Проект', name: 'Серия', film: 'film.mkv', inputRevision: 'input', csv: '', voiceDir: '',
  mode: 'narration', radiusSeconds: 15, readingSpeed: 15, lineLimit: 42, audioStream: null,
  allowSilent: false, unavailable: [], cache: { bytes: 0, errors: [] }, warning: '',
};

async function setup(cast: Cast | null = saved, installed = true) {
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const calls = (method: Command['method']) => commands.filter(c => c.method === method);
  const reply = (command: Command, result: object) =>
    send({ type: 'response', requestId: command.requestId, result });
  const bridge = testBridge((cmd, emit) => {
    send = emit;
    commands.push(cmd);
    if (cmd.method === 'models') reply(cmd, { models: [], faceModels: installed ? [{ state: 'downloaded' }] : [] });
    if (cmd.method === 'cast' && calls('cast').length === 1) reply(cmd, { cast });
    if (cmd.method === 'recognizeCast') reply(cmd, { runId: `run${calls('recognizeCast').length}` });
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const app = fixture.componentInstance;
  app.ready.set(true);
  app.restore(project);
  app.tab.set('Персонажи');
  const root: HTMLElement = fixture.nativeElement;
  const settle = async () => {
    fixture.detectChanges();
    await new Promise(resolve => setTimeout(resolve, 0));
    fixture.detectChanges();
  };
  const button = (text: string) => Array.from(root.querySelectorAll('button'))
    .find(b => b.textContent.trim() === text)!;
  const click = async (target: string | HTMLButtonElement) => {
    const b = typeof target === 'string' ? button(target) : target;
    expect(b.disabled).toBe(false);
    b.click();
    await settle();
  };
  const buttons = (selector: string) => root.querySelectorAll<HTMLButtonElement>(selector);
  const page = async (offset = 0) => {
    reply(calls('castFaces').at(-1)!, { faces: faces.slice(offset, offset + 48), total: faces.length });
    await settle();
  };
  await settle();
  const view: CastView = fixture.debugElement.query(By.directive(CastView)).componentInstance;
  return { app, view, root, calls, click, buttons, button, page, reply, settle, emit: (m: Message) => send(m) };
}

// @verifies REQ-CAST-003
it('отличает отсутствие каталога от проверки без лиц и ведёт к комплекту моделей', async () => {
  const { root, click, app } = await setup(null, false);
  expect(root.textContent).toContain('Каталога пока нет');
  expect(root.textContent).not.toContain('Лица не обнаружены');
  await click('Перейти к моделям');
  expect(app.screen()).toBe('models');
});

// @verifies REQ-CAST-002
// @verifies REQ-CAST-003
it('блокирует проект, сохраняет каталог при отмене и сбое, после castReady читает даже пустой результат', async () => {
  const { root, calls, click, button, emit, reply, settle, app } = await setup();
  expect(calls('recognizeCast')).toHaveLength(0);
  const run = { type: 'event', stage: 'cast', runId: 'run1' } as const;
  await click('Распознать персонажей');
  expect(calls('recognizeCast')[0].params).toEqual({ inputRevision: 'input' });
  expect(app.locked()).toBe(true);
  expect(button('Материалы').disabled).toBe(true);
  expect(button('Модели').disabled).toBe(true);
  emit({ ...run, event: 'progress', current: 25, total: 100 });
  await settle();
  expect(root.textContent).toContain('25 из 100');
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: 'run1' });
  emit({ ...run, event: 'stopped' });
  await settle();
  expect(root.textContent).toContain('Аня');
  await click('Распознать персонажей');
  reply(calls('stop')[0], { runId: 'run1', accepted: false });
  emit({ ...run, event: 'castReady' });
  emit({ ...run, event: 'failed', runId: 'run2', error: { code: 'fail', stage: 'cast', message: 'Сбой' } });
  await settle();
  expect(root.textContent).toContain('Сбой');
  expect(root.textContent).toContain('Аня');
  await click('Распознать персонажей');
  emit({ ...run, event: 'castReady', runId: 'run3' });
  await settle();
  expect(app.locked()).toBe(true);
  expect(calls('cast')).toHaveLength(2);
  reply(calls('cast')[1], { cast: { castId: 'new', groups: [] } });
  await settle();
  expect(app.locked()).toBe(false);
  expect(root.textContent).toContain('Лица не обнаружены');
  expect(root.textContent).not.toContain('Аня');
});

// @verifies REQ-CAST-003
it.each(['выбор', 'подтверждение'])('если после castReady каталог исчез, сбрасывает группу, цель и %s', async state => {
  const { view, root, calls, click, buttons, page, emit, reply, settle } = await setup();
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.target')[0]);
  if (state === 'выбор') await click(buttons('.faces button')[0]);
  else await click('Объединить группы…');
  await click('Распознать персонажей');
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'castReady' });
  await settle();
  reply(calls('cast')[1], { cast: null });
  await settle();
  expect(root.textContent).toContain('Готовый каталог не найден');
  expect(buttons('.group')).toHaveLength(0);
  expect(view.group()).toBeNull();
  expect(view.target()).toBeNull();
  expect(view.selected().size).toBe(0);
  expect(view.confirming()).toBe(false);
  expect(view.faces()).toHaveLength(0);
});

// @verifies REQ-CAST-003
// @verifies REQ-CAST-004
it.each(['Распознать персонажей', 'Обновить список'])('%s: тот же castId обновляет образцы и открытую страницу без потери выбора', async action => {
  const { calls, click, buttons, page, emit, reply, settle, root } = await setup();
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.target')[0]);
  await click(buttons('.faces button')[0]);
  await click('Следующие');
  await page(48);
  await click(buttons('.faces button')[0]);
  await click(action);
  if (action === 'Распознать персонажей') {
    emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'castReady' });
    await settle();
  }
  const fresh = groups.slice(0, 2).reverse().map(g => ({
    ...g, samples: [{ ...faces[1], jpeg: 'AQ==' }],
  }));
  reply(calls('cast')[1], { cast: { castId: saved.castId, groups: fresh } });
  await settle();
  expect(calls('castFaces')).toHaveLength(3);
  expect(calls('castFaces')[2].params).toEqual({ inputRevision: 'input', castId: 'v1', id: 'p0', offset: 48 });
  reply(calls('castFaces')[2], { faces: [{ ...faces[48], jpeg: 'Ag==' }], total: faces.length });
  await settle();
  expect(buttons('.group')[1].getAttribute('aria-expanded')).toBe('true');
  expect(buttons('.target')[0].getAttribute('aria-pressed')).toBe('true');
  expect(root.querySelector('.current img')?.getAttribute('src')).toContain('AQ==');
  expect(root.querySelector('.faces [aria-pressed=true] img')?.getAttribute('src')).toContain('Ag==');
  await click('Перенести выбранные');
  expect(calls('editCast')[0].params).toMatchObject({ id: 'p0', targetId: 'p1', faceIds: ['f0', 'f48'] });
});

// @verifies REQ-CAST-003
it('ограничивает список, фильтрует и отбрасывает запоздалую страницу другой группы без моделей', async () => {
  const { root, calls, click, button, buttons, page, reply, settle } = await setup(saved, false);
  expect(button('Распознать персонажей').disabled).toBe(true);
  expect(button('Перейти к моделям').disabled).toBe(false);
  expect(buttons('.group')).toHaveLength(24);
  expect(buttons('.group')[0].textContent).toContain('Лиц: 49 · с 00:00:01.250');
  expect(buttons('.group')[0].querySelectorAll('img')).toHaveLength(3);
  await click(buttons('.group')[0]);
  const search = root.querySelector<HTMLInputElement>('input[type=search]')!;
  search.value = 'аня';
  search.dispatchEvent(new Event('input'));
  await settle();
  expect(buttons('.group')).toHaveLength(1);
  await click(buttons('.group')[0]);
  expect(calls('castFaces')[1].params).toEqual({ inputRevision: 'input', castId: 'v1', id: 'p1', offset: 0 });
  await page();
  reply(calls('castFaces')[0], { faces: [], total: 0 });
  await settle();
  expect(buttons('.faces button')).toHaveLength(48);
  expect(root.textContent).not.toContain('Обновите каталог');
});

// @verifies REQ-CAST-004
it('не теряет выбор между страницами, при исключении и при отказе устаревшей правки', async () => {
  const { calls, click, buttons, page, reply, emit, settle, root } = await setup();
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.faces button')[0]);
  await click('Следующие');
  expect(calls('castFaces')[1].params).toMatchObject({ offset: 48 });
  await page(48);
  await click(buttons('.faces button')[0]);
  await click('Исключить из разметки');
  expect(calls('editCast')[0].params).toMatchObject({ action: 'exclude', excluded: true, castId: 'v1' });
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: [{ ...groups[0], excluded: true }, groups[1]] } });
  await settle();
  expect(root.textContent).toContain('Вернуть в разметку');
  await click(buttons('.target')[0]);
  await click('Перенести выбранные');
  const source = { inputRevision: 'input', castId: 'v2', id: 'p0', faceIds: ['f0', 'f48'] };
  expect(calls('editCast')[1].params).toEqual({ ...source, action: 'move', targetId: 'p1' });
  emit({ type: 'response', requestId: calls('editCast')[1].requestId,
    error: { stage: 'cast', code: 'stale', message: 'Устаревшая версия' } });
  await settle();
  expect(root.textContent).toContain('Устаревшая версия');
  expect(root.textContent).toContain('Выбрано: 2');
  await click('В новую группу');
  expect(calls('editCast')[2].params).toEqual({ ...source, action: 'split' });
});

// @verifies REQ-CAST-004
it('после переименования требует проверить оба имени перед объединением', async () => {
  const { root, calls, click, buttons, page, reply, settle } = await setup();
  await click(buttons('.group')[0]);
  await page();
  const input = root.querySelector<HTMLInputElement>('input[aria-label="Имя персонажа"]')!;
  input.value = 'Нина';
  input.dispatchEvent(new Event('input'));
  await settle();
  await click('Сохранить имя');
  expect(calls('editCast')[0].params).toMatchObject({ action: 'rename', name: 'Нина' });
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: [{ ...groups[0], name: 'Нина' }, groups[1]] } });
  await settle();
  await click(buttons('.target')[0]);
  await click('Объединить группы…');
  expect(root.textContent).toContain('«Нина · p0» с «Аня · p1»');
  expect(calls('editCast')).toHaveLength(1);
  await click('Подтвердить объединение');
  expect(calls('editCast')[1].params).toEqual({
    inputRevision: 'input', castId: 'v2', id: 'p0', action: 'merge', targetId: 'p1',
  });
  reply(calls('editCast')[1], { cast: { castId: 'v3', groups: [groups[1]] } });
  await settle();
  expect(buttons('.group')).toHaveLength(1);
  expect(root.textContent).not.toContain('Нина');
  expect(calls('castFaces').at(-1)?.params).toMatchObject({ castId: 'v3', id: 'p1', offset: 0 });
});
