import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Project, SceneAnalysis, SceneSource } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

afterEach(() => vi.unstubAllGlobals());

const project: Project = {
  path: 'D:\\Проект', name: 'Серия', film: 'film.mkv', inputRevision: 'input', csv: '', voiceDir: '',
  mode: 'narration', radiusSeconds: 15, readingSpeed: 15, lineLimit: 42, audioStream: null,
  allowSilent: false, unavailable: [], cache: { bytes: 42, errors: [] }, warning: '',
};
const model = { bundleId: 'asr', revision: 'r1', streamIndex: 7, transcriptId: 'speech' };
const source: SceneSource = {
  ...model, title: 'Речь', dialogueId: 'cast', mode: 'characters', eventCount: 3,
};
const plain: SceneSource = { ...source, dialogueId: 'plain', mode: 'dialogue', eventCount: 1 };
const key = { inputRevision: 'input', transcriptId: 'speech', dialogueId: 'cast', mode: 'characters' };
const events = [
  { eventId: 'e1', segmentIds: ['s'], text: 'Приветствие.' },
  { eventId: 'e2', segmentIds: [], text: 'Взмах.', frames: [{ frameId: 'f', timeMs: 1200 }],
    characters: [{ name: 'Маша', id: 'p' }] },
  { eventId: 'e3', segmentIds: [], text: 'Уход.', frames: [{ frameId: 'g', timeMs: 2300 }] },
];
const analysis: SceneAnalysis = {
  dialogueId: 'cast', analysisId: 'v1', edited: true, elapsedMs: 500,
  scenes: [{ title: 'Встреча', summary: 'Общий пересказ', importance: 'medium',
    blocks: [{ text: 'Начало', eventIds: ['e1', 'e2'] }, { text: 'Финал', eventIds: ['e3'] }] }],
};

async function setup(sources = [plain, source], chronology = events) {
  const confirm = vi.fn(() => true);
  vi.stubGlobal('confirm', confirm);
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const calls = (method: Command['method']) => commands.filter(c => c.method === method);
  const reply = (command: Command, result: object) =>
    send({ type: 'response', requestId: command.requestId, result });
  const bridge = testBridge((cmd, emit) => {
    send = emit;
    commands.push(cmd);
    if (cmd.method === 'sceneSources') reply(cmd, { sources });
    if (cmd.method === 'transcript') reply(cmd, { transcript: { ...model, title: 'Речь',
      segments: [{ segmentId: 's', text: 'Добрый день!', startMs: 25, endMs: 330 }] } });
    if (cmd.method === 'dialogue') reply(cmd, { dialogue: { ...cmd.params, lines: [], castId: 'c',
      events: cmd.params.mode === 'characters' ? chronology : events.slice(0, 1) } });
    if (cmd.method === 'generateScenes') reply(cmd, { runId: `r${calls('generateScenes').length}` });
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const app = fixture.componentInstance;
  app.ready.set(true);
  app.restore(project);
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
  const expand = async (label: string) => {
    Array.from(root.querySelectorAll('summary')).find(el => el.textContent.includes(label))!.click();
    await settle();
  };
  const change = (selector: string, value: string) => {
    const field = root.querySelector<HTMLInputElement>(selector)!;
    field.value = value;
    field.dispatchEvent(new Event(field.tagName === 'SELECT' ? 'change' : 'input'));
    fixture.detectChanges();
  };
  await settle();
  await click('Сюжет');
  return { root, calls, click, expand, change, button, reply, confirm, settle, emit: (m: Message) => send(m) };
}

// @verifies REQ-UI-002
// @verifies REQ-SCN-001
it('выбирает персонажей, игнорирует запоздалый разбор и при возврате помнит выбранный вариант', async () => {
  const { root, calls, reply, settle, click } = await setup();
  expect(calls('sceneSources')[0].params).toEqual({ inputRevision: 'input' });
  expect(calls('transcript')[0].params).toEqual({ inputRevision: 'input', ...model });
  expect(calls('dialogue')[0].params).toEqual(key);
  expect(calls('scenes')[0].params).toEqual(key);
  expect(root.querySelector('.sources [aria-pressed=true]')?.textContent).toContain('Событий: 3');
  expect(root.textContent).toContain('Дорожка №7 · Речь · Диалоги, видеоряд и персонажи');
  await click(root.querySelector<HTMLButtonElement>('.sources button')!);
  reply(calls('scenes')[1], { analysis: null });
  reply(calls('scenes')[0], { analysis });
  await settle();
  expect(root.textContent).not.toContain('Встреча');
  expect(root.textContent).toContain('Разобрать на сцены');
  await click('Материалы');
  await click('Сюжет');
  expect(calls('scenes')[2].params).toEqual({ ...key, dialogueId: 'plain', mode: 'dialogue' });
  expect(calls('generateScenes')).toHaveLength(0);
});

// @verifies REQ-SCN-001
it('изолирует запуск, остановку и чтение конкретной версии, не заменяет результат после сбоя', async () => {
  const { root, calls, button, click, reply, emit, settle, confirm } = await setup();
  reply(calls('scenes')[0], { analysis: null });
  await settle();
  await click('Разобрать на сцены');
  expect(calls('generateScenes')[0].params).toEqual({ ...key, analysisId: null });
  expect(confirm).not.toHaveBeenCalled();
  for (const label of ['Распознавание', 'Модели', '← Недавние', 'Материалы']) expect(button(label).disabled).toBe(true);
  const run = { type: 'event', runId: 'r1', stage: 'scenes' } as const;
  emit({ ...run, event: 'progress', current: 1, total: 3 });
  await settle();
  expect(root.textContent).toContain('1 из 3');
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: 'r1' });
  emit({ ...run, event: 'stopped' });
  await settle();
  await click('Разобрать на сцены');
  reply(calls('stop')[0], { accepted: false });
  emit({ ...run, event: 'scenesReady', analysisId: 'late' });
  emit({ ...run, runId: 'r2', event: 'scenesReady', analysisId: 'v1' });
  await settle();
  expect(calls('scenes')).toHaveLength(2);
  expect(button('Материалы').disabled).toBe(true);
  reply(calls('scenes')[1], { analysis });
  await settle();
  expect(root.textContent).toContain('Встреча');
  confirm.mockReturnValueOnce(false);
  await click('Разобрать заново');
  expect(calls('generateScenes')).toHaveLength(2);
  await click('Разобрать заново');
  expect(calls('generateScenes')[2].params).toEqual({ ...key, analysisId: 'v1' });
  emit({ ...run, runId: 'r3', event: 'failed', error: { code: 'failed', stage: 'scenes', message: 'Сбой Qwen' } });
  await settle();
  expect(root.textContent).toContain('Сбой Qwen');
  expect(root.textContent).toContain('Общий пересказ');
});

// @verifies REQ-SCN-002
// @verifies REQ-SCN-003
it('раскрывает фразы, немое действие и кадры, отклоняет повтор события вместо пропущенного', async () => {
  const { root, calls, expand, reply, settle, click } = await setup();
  reply(calls('scenes')[0], { analysis });
  await settle();
  const card = root.querySelector('.card')!;
  expect(card.textContent).toContain('00:00:00.025 — 00:00:02.300');
  expect(card.textContent).toContain('Маша · p');
  expect(card.textContent).toContain('Значимость: Средняя');
  expect(card.textContent).not.toContain('Добрый день!');
  await expand('Смысловые блоки');
  await expand('Исходные события');
  for (const text of ['Добрый день!', 'Взмах.', 'Кадр f · 00:00:01.200']) expect(card.textContent).toContain(text);
  await click('Обновить список');
  const blocks = [{ text: 'Ошибка', eventIds: ['e1', 'e1', 'e3'] }];
  reply(calls('scenes')[1], { analysis: { ...analysis, scenes: [{ ...analysis.scenes[0], blocks }] } });
  await settle();
  expect(root.textContent).toContain('не соответствует хронологии');
  expect(root.querySelector('.card')).toBeNull();
});

// @verifies REQ-SCN-004
it('защищает правки, разделяет изменённый блок по событиям и сохраняет порядок при объединении после конфликта', async () => {
  const { root, calls, button, click, expand, change, reply, settle, emit, confirm } = await setup();
  reply(calls('scenes')[0], { analysis });
  await settle();
  await expand('Изменить сцену');
  change('.card input', 'В зале');
  change('.card select', 'high');
  change('.card textarea', 'Своё описание');
  await expand('Смысловые блоки');
  change('article textarea', 'Моя правка');
  for (const label of ['Материалы', 'Обновить список', 'Разобрать заново', '← Недавние']) {
    expect(button(label).disabled).toBe(true);
  }
  await expand('Исходные события');
  confirm.mockReturnValueOnce(false);
  await click('Разделить перед событием');
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining('текстами исходных событий'));
  expect(root.querySelector<HTMLTextAreaElement>('article textarea')?.value).toBe('Моя правка');
  await click('Разделить перед событием');
  expect(root.querySelectorAll('.card')).toHaveLength(2);
  await click('Сохранить сцены');
  const left = { title: 'В зале', importance: 'high', summary: 'Своё описание',
    blocks: [{ text: 'Приветствие.', eventIds: ['e1'] }] };
  const right = { title: 'В зале · продолжение', importance: 'high', summary: 'Взмах. Финал',
    blocks: [{ text: 'Взмах.', eventIds: ['e2'] }, analysis.scenes[0].blocks[1]] };
  const save = calls('saveScenes')[0];
  expect(save.params).toEqual({ ...key, analysisId: 'v1', scenes: [left, right] });
  expect(button('Объединить со следующей').disabled).toBe(true);
  emit({ type: 'response', requestId: save.requestId,
    error: { code: 'conflict', stage: 'scenes', message: 'Версия устарела' } });
  await settle();
  expect(root.textContent).toContain('Версия устарела');
  expect(button('Материалы').disabled).toBe(true);
  await click('Объединить со следующей');
  await click('Сохранить сцены');
  const merged = { ...left, title: left.title + ' / ' + right.title,
    summary: left.summary + '\n' + right.summary, blocks: [...left.blocks, ...right.blocks] };
  expect(calls('saveScenes')[1].params).toEqual({ ...key, analysisId: 'v1', scenes: [merged] });
  reply(calls('saveScenes')[1], { analysis: { ...analysis, analysisId: 'v2', scenes: [merged] } });
  await settle();
  expect(button('Материалы').disabled).toBe(false);
  await click('Разобрать заново');
  expect(calls('generateScenes')[0].params).toEqual({ ...key, analysisId: 'v2' });
});

// @verifies REQ-SCN-004
it('в длинном списке открывает только нужные источники, делит по границе без замены текстов и отменяет правки', async () => {
  const chronology = Array.from({ length: 250 }, (_, i) => ({ ...events[0], eventId: `e${i}` }));
  const { root, calls, click, expand, change, reply, settle, confirm } =
    await setup([{ ...source, eventCount: chronology.length }], chronology);
  const scenes = Array.from({ length: 125 }, (_, i) => ({
    ...analysis.scenes[0], blocks: [0, 1].map(n => ({ text: `Текст ${n}`, eventIds: [`e${2 * i + n}`] })),
  }));
  reply(calls('scenes')[0], { analysis: { ...analysis, scenes } });
  await settle();
  expect(root.querySelectorAll('.card')).toHaveLength(125);
  expect(root.querySelectorAll('article')).toHaveLength(0);
  await expand('Смысловые блоки');
  expect(root.querySelectorAll('article')).toHaveLength(2);
  root.querySelectorAll<HTMLElement>('article summary')[1].click();
  await settle();
  change('article textarea', 'Оставить');
  await click('Разделить перед событием');
  expect(confirm).not.toHaveBeenCalled();
  expect(root.querySelectorAll('.card')).toHaveLength(126);
  expect(root.querySelector<HTMLTextAreaElement>('article textarea')?.value).toBe('Оставить');
  expect(root.querySelectorAll('.card')[1].textContent).toContain('Текст 1');
  confirm.mockReturnValueOnce(false);
  await click('Отменить правки');
  expect(root.querySelectorAll('.card')).toHaveLength(126);
  await click('Отменить правки');
  expect(root.querySelectorAll('.card')).toHaveLength(125);
  expect(calls('saveScenes')).toHaveLength(0);
});
