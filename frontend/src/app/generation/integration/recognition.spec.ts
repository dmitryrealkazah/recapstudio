import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Project, SpeechModelEntry } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

afterEach(() => vi.unstubAllGlobals());

const first: SpeechModelEntry = {
  bundleId: 'whisper', revision: 'v1', title: 'Whisper', files: [], state: 'downloaded',
};
const second: SpeechModelEntry = {
  bundleId: 'giga', revision: 'v2', title: 'GigaAM', files: [], state: 'downloaded',
};
const params = { inputRevision: 'input', streamIndex: 7, bundleId: 'giga', revision: 'v2' };
const transcript = {
  transcriptId: 'result', streamIndex: 7, bundleId: 'giga', revision: 'v2', title: 'Фактическое имя',
  segments: [{ segmentId: 's1', startMs: 1205, endMs: 3000, text: 'Привет!' }],
};

async function setup(speechModels: SpeechModelEntry[], mode: Project['mode'] = 'narration', replaced = false,
  manualDialogue = false, alignmentModels: SpeechModelEntry[] = []) {
  vi.stubGlobal('isTauri', true);
  vi.stubGlobal('confirm', vi.fn(() => true));
  const project: Project = {
    name: 'Фильм', path: 'D:\\Проект', film: 'D:\\видео.mkv', inputRevision: 'input',
    radiusSeconds: 4, csv: '', voiceDir: '', mode, lineLimit: 42, readingSpeed: 15,
    audioStream: 0, allowSilent: false, unavailable: [], cache: { bytes: 0, errors: [] }, warning: '',
  };
  const commands: Command[] = [];
  const calls = (method: Command['method']) => commands.filter(c => c.method === method);
  let send!: (message: Message) => void;
  const reply = (command: Command, result: object) =>
    send({ type: 'response', requestId: command.requestId, result });
  const bridge = testBridge((command, emit) => {
    send = emit;
    commands.push(command);
    switch (command.method) {
      case 'hello': return reply(command, { protocolVersion: 1 });
      case 'recent': return reply(command, { projects: [] });
      case 'open': return reply(command, project);
      case 'models': return reply(command, { models: [], speechModels, alignmentModels });
      case 'materials': return reply(command, { ...project, ...command.params, inputRevision: 'next' });
      case 'audioTracks': return reply(command, { ...command.params,
        audioChanged: replaced && calls('audioTracks').length === 2, tracks: [0, 7].map(index => ({
        index, title: 'Дорожка', language: 'rus', isDefault: index === 0,
      })) });
      case 'transcribe': return reply(command, { runId: `r${calls('transcribe').length}` });
      case 'dialogue': return manualDialogue ? undefined : reply(command, { dialogue: null });
      case 'generateDialogue': return reply(command, { runId: `d${calls('generateDialogue').length}` });
      case 'clearCache': return reply(command, { bytes: 0, errors: [] });
      case 'cache':
      case 'exportTranscript':
      case 'transcript':
      case 'stop': return;
      default: throw new Error(command.method);
    }
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const app = fixture.componentInstance;
  const root: HTMLElement = fixture.nativeElement;
  const button = (label: string) => Array.from(root.querySelectorAll('button'))
    .find(b => b.textContent.trim() === label)!;
  const click = (label: string) => {
    expect(button(label).disabled).toBe(false);
    button(label).click();
    fixture.detectChanges();
  };
  const fields = () => root.querySelectorAll<HTMLSelectElement>('app-recognition select');
  const choose = (index: number, value: string) => {
    const field = fields()[index];
    field.value = value;
    field.dispatchEvent(new Event('change'));
    fixture.detectChanges();
  };
  fixture.detectChanges();
  await vi.waitFor(() => expect(app.locked()).toBe(false));
  app.open(project.path);
  await vi.waitFor(() => expect(button('Распознавание')).toBeDefined());
  expect(calls('transcribe')).toHaveLength(0);
  click('Распознавание');
  await vi.waitFor(() => expect(fields()[0]?.value).toBe('0'));
  return { app, project, root, calls, click, choose, fields, button, reply, emit: (m: Message) => send(m) };
}

const aligner = { ...first, bundleId: 'ctc', title: 'Выравнивание' };
const alignment = { bundleId: 'ctc', revision: 'v1', sourceTranscriptId: 'result' };
const variant = { ...transcript, transcriptId: 'words', alignment: {
  ...alignment, settings: 'ctc', segments: [{ segmentId: 's1', words: [
    { index: 0, raw: 'Привет!', normalized: 'привет', startMs: 1250, endMs: 2430 },
  ] }],
} };

// @verifies REQ-ASR-006
// @verifies REQ-ASR-012
it('выравнивает готовую версию по отдельной команде, анализирует именно новый ID', async () => {
  const { root, choose, click, calls, reply, emit, button } =
    await setup([second], 'narration', false, false, [aligner]);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual(params));
  reply(calls('transcript').at(-1)!, { transcript });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(1));
  choose(2, 'ctc@v1');
  const query = { ...params, alignment };
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual(query));
  reply(calls('transcript').at(-1)!, { transcript: null });
  await vi.waitFor(() => expect(root.textContent).toContain('Нет готового варианта'));
  expect(calls('transcribe')).toHaveLength(0);
  expect(button('Восстановить сюжет')).toBeUndefined();
  click('Выровнять слова');
  await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
  expect(calls('transcribe')[0].params).toEqual(query);
  emit({ type: 'event', runId: 'r1', event: 'transcribed', stage: 'transcribe', transcriptId: 'words' });
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual({ ...query, transcriptId: 'words' }));
  reply(calls('transcript').at(-1)!, { transcript: variant });
  await vi.waitFor(() => expect(root.textContent).toContain('1250–2430 мс'));
  expect(calls('dialogue').at(-1)?.params).toEqual({ inputRevision: 'input', transcriptId: 'words' });
  click('Восстановить сюжет');
  await vi.waitFor(() => expect(calls('generateDialogue')[0]?.params).toEqual({ inputRevision: 'input', transcriptId: 'words' }));
});

// @verifies REQ-ASR-008
// @verifies REQ-ASR-013
it('читает пропуски без весов, не переносит запоздалый вариант на исходную расшифровку', async () => {
  const { root, choose, calls, reply, button } =
    await setup([second], 'narration', false, false, [{ ...aligner, state: 'damaged' }]);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual(params));
  reply(calls('transcript').at(-1)!, { transcript });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(1));
  choose(2, 'ctc@v1');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual({ ...params, alignment }));
  const late = calls('transcript').at(-1)!;
  expect(button('Выровнять слова').disabled).toBe(true);
  expect(root.textContent).toContain('Комплект выравнивания повреждён');
  choose(2, '');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual(params));
  reply(calls('transcript').at(-1)!, { transcript });
  reply(late, { transcript: variant });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(2));
  expect(calls('dialogue')[1].params).toMatchObject({ transcriptId: 'result' });
  choose(2, 'ctc@v1');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual({ ...params, alignment }));
  reply(calls('transcript').at(-1)!, { transcript: { ...variant, alignment: { ...variant.alignment, segments: [
    { segmentId: 's1', reason: 'short', words: [{ index: 0, raw: 'Привет!', normalized: 'привет' }] },
  ] } } });
  await vi.waitFor(() => expect(root.textContent).toMatch(/Пропуск: Слишком короткая фраза.*нет времени/s));
  expect(calls('transcribe')).toHaveLength(0);
});

const legacy = {
  transcriptId: 'result', dialogueId: 'old',
  events: [{ eventId: 'e1', segmentIds: ['s1'], text: 'Приветствие.' }],
  lines: [{ eventIds: ['e1'], text: 'Друг поздоровался.' }],
};
const visual = {
  transcriptId: 'result', dialogueId: 'visual', mode: 'multimodal', elapsedMs: 12500,
  events: [{ eventId: 'e2', segmentIds: [], frames: [{ frameId: 'f1', timeMs: 201 }], text: 'Взмах.' }],
  lines: [{ eventIds: ['e2'], text: 'Друг помахал рукой.' }],
};
const visualParams = { inputRevision: 'input', transcriptId: 'result', mode: 'multimodal' };

// @verifies REQ-LLM-002
it('передаёт только события и черновик при чтении и новом анализе кадров на той же расшифровке', async () => {
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: vi.fn() });
  const { root, choose, click, calls, reply } = await setup([second]);
  const target = { baseUrl: 'http://127.0.0.1:8080/v1', model: 'vision', context: 12288, reasoning: 'default' };
  click('Модели');
  root.querySelector<HTMLElement>('app-local-server summary')!.click();
  const id = root.querySelectorAll('app-local-server input')[1] as HTMLInputElement;
  id.value = target.model;
  id.dispatchEvent(new Event('input'));
  await vi.waitFor(() => expect(root.querySelector<HTMLButtonElement>('app-local-server .primary')?.disabled).toBe(false));
  click('Применить ко всем');
  click('Проект');
  await vi.waitFor(() => expect(root.querySelector('app-recognition select option[value="7"]')).not.toBeNull());
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual(params));
  reply(calls('transcript').at(-1)!, { transcript });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(1));
  expect(root.querySelector('app-recognition')?.textContent).toContain('События: vision');
  expect(root.querySelector('app-recognition')?.textContent).not.toContain('Локальная Qwen');
  click('Диалоги, видеоряд и персонажи');
  const expected = { ...visualParams, mode: 'characters', models: { events: target, draft: target } };
  await vi.waitFor(() => expect(calls('dialogue')[1]?.params).toEqual(expected));
  click('Восстановить сюжет');
  await vi.waitFor(() => expect(calls('generateDialogue')[0]?.params).toEqual(expected));
  expect(calls('transcribe')).toHaveLength(0);
});

// @verifies REQ-CAST-006
// @verifies REQ-GEN-016
it('читает третий сюжет отдельно, показывает персонажей рядом с кадрами и запускает тот же способ', async () => {
  const { root, choose, click, calls, reply, emit } = await setup([second], 'narration', false, true);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript').at(-1)?.params).toEqual(params));
  reply(calls('transcript').at(-1)!, { transcript });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(1));
  reply(calls('dialogue')[0], { dialogue: legacy });
  await vi.waitFor(() => expect(root.textContent).toContain('Друг поздоровался.'));
  click('Диалоги, видеоряд и персонажи');
  expect(root.textContent).toContain('Сначала распознайте лица');
  const source = { ...visualParams, mode: 'characters' };
  await vi.waitFor(() => expect(calls('dialogue')[1]?.params).toEqual(source));
  expect(calls('generateDialogue')).toHaveLength(0);
  const characters = [{ id: 'p1', name: 'Лена' }, { id: 'p2', name: '' }];
  reply(calls('dialogue')[1], { dialogue: {
    ...visual, mode: 'characters', castId: 'c1', events: [{ ...visual.events[0], characters }],
  } });
  await vi.waitFor(() => expect(root.querySelector('.chronology')?.textContent).toContain('Лена · p1'));
  const line = root.querySelector('.script details')!;
  expect(line.textContent).toContain('p2');
  expect(line.textContent).toContain('00:00:00.201');
  expect(root.querySelector('.modes')?.textContent).toContain('Время неизвестно');
  // @verifies REQ-SCN-004
  vi.mocked(window.confirm).mockReturnValueOnce(false);
  click('Восстановить сюжет');
  expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('правками'));
  expect(calls('generateDialogue')).toHaveLength(0);
  expect(root.querySelector('.script')?.textContent).toContain('Лена · p1');
  click('Восстановить сюжет');
  await vi.waitFor(() => expect(calls('generateDialogue')[0]?.params).toEqual(source));
  emit({ type: 'event', event: 'stopped', runId: 'd1', stage: 'dialogue' });
  await vi.waitFor(() => expect(root.textContent).toContain('остановлено'));
  expect(root.querySelector('.script')?.textContent).toContain('Лена · p1');
});

// @verifies REQ-GEN-016
// @verifies REQ-GEN-007
it('без расчёта сравнивает старый сюжет без замера с видеорядом, изолирует способы и модели', async () => {
  const { root, choose, click, calls, reply, button } = await setup([first, second], 'narration', false, true);
  choose(0, '7');
  choose(1, 'giga@v2');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(1));
  reply(calls('transcript')[0], { transcript });
  const read = async (index: number) => {
    await vi.waitFor(() => expect(calls('dialogue')[index]).toBeDefined());
    return calls('dialogue')[index];
  };
  reply(await read(0), { dialogue: legacy });
  await vi.waitFor(() => expect(root.textContent).toContain('Друг поздоровался.'));
  expect(button('Только диалоги').getAttribute('aria-pressed')).toBe('true');
  expect(root.textContent).toContain('По диалогам');
  expect(root.textContent).toContain('Время неизвестно');
  click('Диалоги и видеоряд');
  expect(root.textContent).not.toContain('Друг поздоровался.');
  const wrong = await read(1);
  expect(wrong.params).toEqual(visualParams);
  reply(wrong, { dialogue: legacy });
  await vi.waitFor(() => expect(root.textContent).toContain('Не удалось прочитать сюжет'));
  expect(root.querySelector('app-dialogue')).toBeNull();
  click('Только диалоги');
  const late = await read(2);
  expect(root.querySelector('app-dialogue')).toBeNull();
  click('Диалоги и видеоряд');
  reply(await read(3), { dialogue: { ...visual, events: [{ ...visual.events[0], frames: [] }] } });
  await vi.waitFor(() => expect(root.textContent).toContain('Некорректные ссылки'));
  expect(root.querySelector('app-dialogue')).toBeNull();
  click('Диалоги и видеоряд');
  reply(await read(4), { dialogue: visual });
  reply(late, { dialogue: { ...legacy, elapsedMs: 99000 } });
  await vi.waitFor(() => expect(root.textContent).toContain('Друг помахал рукой.'));
  expect(root.querySelector('.modes')?.textContent).toContain('Событий: 1 · 12.5 с');
  expect(root.textContent).toContain('Время неизвестно');
  click('Только диалоги');
  const otherModel = await read(5);
  choose(1, 'whisper@v1');
  reply(otherModel, { dialogue: legacy });
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[1], { transcript: { ...transcript, ...first, transcriptId: 'empty', segments: [] } });
  await vi.waitFor(() => expect(root.textContent).toContain('Речь не обнаружена'));
  expect(root.querySelector('.modes')).toBeNull();
  expect(root.querySelector('app-dialogue')).toBeNull();
  expect(calls('dialogue')).toHaveLength(6);
  expect(calls('generateDialogue')).toHaveLength(0);
  expect(calls('transcribe')).toHaveLength(0);
});

// @verifies REQ-GEN-016
it('запускает видеоряд, сохраняет результат при остановке и ошибке, выгружает исходную речь', async () => {
  const { root, choose, click, calls, emit, reply, button } = await setup([second], 'narration', false, true);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[1], { transcript });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(1));
  reply(calls('dialogue')[0], { dialogue: null });
  click('Диалоги и видеоряд');
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(2));
  reply(calls('dialogue')[1], { dialogue: null });
  await vi.waitFor(() => expect(root.querySelectorAll('.modes small')[1].textContent).toContain('Нет сохранённого'));
  const run = async () => {
    click('Восстановить сюжет');
    await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
    expect(button('Только диалоги').disabled).toBe(true);
    expect(calls('generateDialogue').at(-1)?.params).toEqual(visualParams);
    return { type: 'event', stage: 'dialogue', runId: `d${calls('generateDialogue').length}` } as const;
  };
  const event = await run();
  emit({ ...event, event: 'progress', current: 2, total: 5 });
  await vi.waitFor(() => expect(root.textContent).toContain('Подготовка кадров и анализ · 2 из 5'));
  emit({ ...event, event: 'dialogueGenerated', dialogueId: 'visual' });
  await vi.waitFor(() => expect(calls('dialogue')[2]?.params).toEqual({ ...visualParams, dialogueId: 'visual' }));
  reply(calls('dialogue')[2], { dialogue: visual });
  await vi.waitFor(() => expect(root.textContent).toContain('Друг помахал рукой.'));
  expect(root.querySelector('.chronology article p')?.textContent).toBe('e2 · 0.201 с · Взмах.');
  const stopped = await run();
  click('Остановить');
  await vi.waitFor(() => expect(calls('stop')[0]?.params).toEqual({ runId: stopped.runId }));
  emit({ ...stopped, event: 'stopped' });
  await vi.waitFor(() => expect(root.textContent).toContain('Восстановление сюжета остановлено'));
  expect(root.textContent).toContain('Друг помахал рукой.');
  emit({ ...await run(), event: 'failed', error: { code: 'dialogueFailed', stage: 'dialogue', message: 'Сбой кадров' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Сбой кадров'));
  expect(root.textContent).toContain('Друг помахал рукой.');
  click('Выгрузить CSV');
  await vi.waitFor(() => expect(calls('exportTranscript')[0]?.params)
    .toEqual({ inputRevision: 'input', transcriptId: 'result' }));
});

// @verifies REQ-SCN-004
it('после ошибки чтения первой созданной хронологии спрашивает о замене и принимает отказ', async () => {
  const { root, choose, click, calls, emit, reply, button } = await setup([second], 'narration', false, true);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[1], { transcript });
  await vi.waitFor(() => expect(calls('dialogue')).toHaveLength(1));
  reply(calls('dialogue')[0], { dialogue: null });
  await vi.waitFor(() => expect(root.textContent).toContain('Нет сохранённого сюжета'));
  click('Восстановить сюжет');
  await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
  expect(window.confirm).not.toHaveBeenCalled();
  emit({ type: 'event', stage: 'dialogue', runId: 'd1', event: 'dialogueGenerated', dialogueId: 'new' });
  await vi.waitFor(() => expect(calls('dialogue')[1]?.params).toMatchObject({ dialogueId: 'new' }));
  emit({ type: 'response', requestId: calls('dialogue')[1].requestId,
    error: { code: 'dialogueFailed', stage: 'dialogue', message: 'Ошибка чтения' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Ошибка чтения'));
  expect(root.textContent).not.toContain('Нет сохранённого сюжета');
  vi.mocked(window.confirm).mockReturnValueOnce(false);
  click('Восстановить сюжет');
  expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('правками'));
  expect(button('Восстановить сюжет').disabled).toBe(false);
  expect(calls('generateDialogue')).toHaveLength(1);
});

// @verifies REQ-GEN-007
// @verifies REQ-GEN-013
it('восстанавливает выбранный сюжет, при возврате только читает и отбрасывает поздний ответ', async () => {
  const { root, choose, click, calls, emit, reply, fields, button } = await setup([second], 'narration', false, true);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[1], { transcript });
  const source = { inputRevision: 'input', transcriptId: 'result' };
  await vi.waitFor(() => expect(calls('dialogue')[0]?.params).toEqual(source));
  // @verifies REQ-GEN-016
  expect(button('Восстановить сюжет').disabled).toBe(true);
  button('Восстановить сюжет').click();
  expect(calls('generateDialogue')).toHaveLength(0);
  reply(calls('dialogue')[0], { dialogue: legacy });
  await vi.waitFor(() => expect(root.textContent).toContain('Друг поздоровался.'));
  const dialogue = {
    transcriptId: 'result', dialogueId: 'new',
    events: [{ eventId: 'e1', segmentIds: ['s1'], text: 'Звучит приветствие.' }],
    lines: [{ eventIds: ['e1'], text: 'Герои здороваются.' }],
  };
  click('Восстановить сюжет');
  await vi.waitFor(() => expect(calls('generateDialogue')[0]?.params).toEqual(source));
  expect(fields()[0].disabled).toBe(true);
  expect(button('Материалы').disabled).toBe(true);
  expect(button('Выгрузить CSV').disabled).toBe(true);
  const event = { type: 'event', stage: 'dialogue', runId: 'd1' } as const;
  emit({ ...event, event: 'progress', current: 1, total: 2 });
  await vi.waitFor(() => expect(root.textContent).toContain('Восстановление сюжета · 1 из 2'));
  click('Остановить');
  await vi.waitFor(() => expect(calls('stop')[0]?.params).toEqual({ runId: 'd1' }));
  emit({ ...event, event: 'stopped' });
  await vi.waitFor(() => expect(root.textContent).toContain('Восстановление сюжета остановлено'));
  expect(root.textContent).toContain('Друг поздоровался.');
  click('Восстановить сюжет');
  await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
  emit({ ...event, event: 'dialogueGenerated', dialogueId: 'late' });
  reply(calls('stop')[0], { accepted: false });
  emit({ ...event, runId: 'd2', event: 'dialogueGenerated', dialogueId: 'new' });
  await vi.waitFor(() => expect(calls('dialogue')[1]?.params).toEqual({ ...source, dialogueId: 'new' }));
  reply(calls('dialogue')[1], { dialogue });
  await vi.waitFor(() => expect(root.textContent).toContain('Герои здороваются.'));
  expect(root.textContent).not.toContain('Друг поздоровался.');
  expect(root.textContent).not.toContain('отклонён');
  expect(calls('cache')).toHaveLength(1);
  click('Материалы');
  click('Распознавание');
  await vi.waitFor(() => expect(calls('transcript')[2]?.params).toEqual(params));
  reply(calls('transcript')[2], { transcript });
  await vi.waitFor(() => expect(calls('dialogue')[2]?.params).toEqual(source));
  reply(calls('dialogue')[2], { dialogue });
  await vi.waitFor(() => expect(root.textContent).toContain('Герои здороваются.'));
  choose(0, '0');
  expect(root.textContent).not.toContain('Герои здороваются.');
  expect(calls('generateDialogue')).toHaveLength(2);
  expect(calls('transcribe')).toHaveLength(0);
  expect(calls('materials')).toHaveLength(0);
});

// @verifies REQ-GEN-002
it('без Qwen сохраняет речь и выгрузку, при утрате расшифровки снимает результат', async () => {
  const { root, choose, click, calls, emit, reply, button } = await setup([second]);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[1], { transcript });
  await vi.waitFor(() => expect(button('Восстановить сюжет')).toBeDefined());
  const fail = async (runId: string, code: string, message: string) => {
    click('Восстановить сюжет');
    await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
    emit({ type: 'event', stage: 'dialogue', runId, event: 'failed', error: { code, stage: 'dialogue', message } });
    await vi.waitFor(() => expect(root.textContent).toContain(message));
  };
  await fail('d1', 'dialogueFailed', 'Нет весов Qwen');
  expect(root.textContent).toContain('Привет!');
  expect(button('Выгрузить CSV').disabled).toBe(false);
  expect(calls('download')).toHaveLength(0);
  await fail('d2', 'transcriptUnavailable', 'Расшифровка удалена');
  expect(root.textContent).not.toContain('Привет!');
  expect(button('Выгрузить CSV')).toBeUndefined();
});

// @verifies REQ-ASR-006
// @verifies REQ-GEN-001
it.each(['narration', 'subtitles'] as const)('запускает только по команде с одним MKV: %s', async mode => {
  const { app, root, calls, choose, button, click, emit, reply } = await setup([first, second], mode);
  expect(button('Распознать речь').disabled).toBe(true);
  choose(0, '7');
  choose(1, 'giga@v2');
  await vi.waitFor(() => expect(calls('transcript')[0]?.params).toEqual(params));
  // @verifies REQ-RUN-004
  expect(calls('transcribe')).toHaveLength(0);
  expect(calls('build')).toHaveLength(0);
  click('Распознать речь');
  await vi.waitFor(() => expect(calls('transcribe')[0]?.params).toEqual(params));
  expect(button('Модели').disabled).toBe(true);
  expect(button('Материалы').disabled).toBe(true);
  expect(button('← Недавние').disabled).toBe(true);
  emit({ type: 'event', stage: 'transcribe', runId: 'r1', event: 'progress', current: 2, total: 3 });
  await vi.waitFor(() => expect(root.textContent).toContain('2 из 3'));
  emit({ type: 'event', stage: 'transcribe', runId: 'r1', event: 'transcribed', transcriptId: 'result' });
  await vi.waitFor(() => expect(calls('transcript')[1]?.params).toEqual({ ...params, transcriptId: 'result' }));
  reply(calls('cache')[0], { bytes: 1024, errors: [] });
  reply(calls('transcript')[1], { transcript });
  // @verifies REQ-GEN-003
  // @verifies REQ-GEN-007
  await vi.waitFor(() => expect(root.querySelector('.segment')?.textContent).toContain('1.205 — 3 с'));
  expect(root.textContent).toContain('Привет!');
  expect(root.querySelector('summary')?.textContent).toContain('Фактическое имя · версия v2');
  expect(app.draft.settings().audioStream).toBe(0);
  expect(app.analysis.value()).toBeUndefined();
  expect(button('Собрать').disabled).toBe(true);
  click('Материалы');
  click('Распознавание');
  // @verifies REQ-ASR-009
  await vi.waitFor(() => expect(calls('transcript')[2]?.params).toEqual(params));
  reply(calls('transcript')[2], { transcript });
  await vi.waitFor(() => expect(root.textContent).toContain('Привет!'));
  choose(1, 'whisper@v1');
  expect(root.textContent).not.toContain('Привет!');
  await vi.waitFor(() => expect(calls('transcript')[3]?.params)
    .toEqual({ ...params, bundleId: 'whisper', revision: 'v1' }));
  reply(calls('transcript')[3], { transcript: { ...transcript, bundleId: 'whisper', revision: 'v1', segments: [] } });
  await vi.waitFor(() => expect(root.textContent).toContain('Речь не обнаружена'));
  expect(button('Выгрузить CSV')).toBeUndefined();
  expect(button('Восстановить сюжет')).toBeUndefined();
  expect(calls('transcribe')).toHaveLength(1);
});

// @verifies REQ-ASR-010
it('выгружает открытый результат, сохраняет его при ошибке и игнорирует поздний ответ', async () => {
  const { root, click, calls, fields, choose, reply, emit, button } = await setup([second]);
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[1], { transcript });
  await vi.waitFor(() => expect(button('Выгрузить CSV')).toBeDefined());
  click('Выгрузить CSV');
  expect(button('Выгрузить CSV').disabled).toBe(true);
  await vi.waitFor(() => expect(calls('exportTranscript')[0]?.params)
    .toEqual({ inputRevision: 'input', transcriptId: 'result' }));
  reply(calls('exportTranscript')[0], { path: 'D:\\Проект\\речь.csv', count: 1 });
  await vi.waitFor(() => expect(root.textContent).toContain('D:\\Проект\\речь.csv · Записей: 1'));
  click('Выгрузить CSV');
  await vi.waitFor(() => expect(calls('exportTranscript')).toHaveLength(2));
  emit({ type: 'response', requestId: calls('exportTranscript')[1].requestId,
    error: { code: 'exportTranscriptFailed', stage: 'exportTranscript', message: 'Нет места' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Нет места'));
  expect(root.textContent).toContain('Привет!');
  expect(fields()[0].value).toBe('7');
  expect(fields()[1].value).toBe('giga@v2');
  expect(calls('materials')).toHaveLength(0);
  click('Выгрузить CSV');
  await vi.waitFor(() => expect(calls('exportTranscript')).toHaveLength(3));
  choose(0, '0');
  reply(calls('exportTranscript')[2], { path: 'старый.csv', count: 1 });
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(3));
  reply(calls('transcript')[2], { transcript: null });
  await vi.waitFor(() => expect(root.textContent).not.toContain('Чтение расшифровки'));
  expect(root.textContent).not.toContain('старый.csv');
});

// @verifies REQ-CACHE-008
// @verifies REQ-CACHE-009
it('обновляет размер без сброса расшифровки и не возвращает её после очистки', async () => {
  const revision = '1234567890abcdef';
  const { root, app, calls, fields, choose, click, button, emit, reply } = await setup([{ ...second, revision }]);
  expect(root.textContent).toContain('Для сборки укажите пути в материалах');
  expect(fields()[1].selectedOptions[0].textContent.trim()).toBe('GigaAM · 12345678');
  choose(0, '7');
  await vi.waitFor(() => expect(calls('transcript')).toHaveLength(2));
  reply(calls('transcript')[0], { transcript: null });
  reply(calls('transcript')[1], { transcript: null });
  const run = async (n: number) => {
    click('Распознать речь');
    await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
    expect(calls('transcribe')[n - 1].params).toEqual({ ...params, revision });
    emit({ type: 'event', stage: 'transcribe', runId: `r${n}`, event: 'transcribed', transcriptId: 'result' });
    await vi.waitFor(() => expect(calls('cache')[n - 1]?.params).toEqual({ inputRevision: 'input' }));
    reply(calls('transcript')[n + 1], { transcript: { ...transcript, revision } });
    await vi.waitFor(() => expect(root.querySelector('summary')?.textContent).toContain(revision));
  };
  await run(1);
  reply(calls('cache')[0], { bytes: 2048, errors: [] });
  await vi.waitFor(() => expect(app.project()?.cache.bytes).toBe(2048));
  expect(root.textContent).toContain('Привет!');
  expect(fields()[0].value).toBe('7');
  expect(calls('audioTracks')).toHaveLength(1);
  expect(calls('transcript')).toHaveLength(3);
  await run(2);
  click('Материалы');
  expect(root.textContent).toContain('2 КиБ');
  expect(root.textContent).toContain('удалит анализ, расшифровки и восстановленные сюжеты');
  click('Очистить кэш');
  await vi.waitFor(() => expect(root.textContent).toContain('0 Б'));
  expect(calls('clearCache')[0].params).toEqual({ inputRevision: 'input' });
  reply(calls('cache')[1], { bytes: 4096, errors: [] });
  click('Распознавание');
  await vi.waitFor(() => expect(calls('transcript')[4]?.params).toEqual({ ...params, revision }));
  reply(calls('transcript')[4], { transcript: null });
  await vi.waitFor(() => expect(root.textContent).not.toContain('Чтение расшифровки'));
  expect(root.textContent).not.toContain('Привет!');
  expect(root.querySelector('app-recognition details')).toBeNull();
  click('Материалы');
  expect(button('Очистить кэш').disabled).toBe(true);
  expect(app.project()?.cache.bytes).toBe(0);
});

// @verifies REQ-PRJ-005
it('после замены MKV с прежним индексом сохранение радиуса не подтверждает дорожку A1', async () => {
  const { app, root, calls, click, fields } = await setup([first], 'subtitles', true);
  expect(calls('audioTracks')).toHaveLength(2);
  expect(fields()[0].value).toBe('0');
  expect(app.draft.audioChanged()).toBe(true);
  expect(app.draft.stream()).toBeNull();
  expect(app.dirty()).toBe(false);
  click('Параметры');
  const radius = root.querySelector<HTMLInputElement>('#radius')!;
  radius.value = '8';
  radius.dispatchEvent(new Event('input'));
  await vi.waitFor(() => expect(root.textContent).toContain('Несохранённые пути и параметры'));
  click('Сохранить');
  await vi.waitFor(() => expect(calls('materials')[0]?.params).toMatchObject({
    radiusSeconds: 8, audioStream: null, allowSilent: false, mode: 'subtitles',
  }));
  expect(calls('materials')[0].params).not.toHaveProperty('audioReconfirmed');
});

// @verifies REQ-ASR-007
it('после установки обновляет каталог, сохраняет дорожку, исключает повреждённый комплект', async () => {
  const entries = [{ ...first, state: 'damaged' as const }, { ...second, state: 'available' as const }];
  const { root, click, fields, button, choose, calls } = await setup(entries);
  expect(root.textContent).toContain('Нет исправной установленной модели');
  expect(button('Распознать речь').disabled).toBe(true);
  choose(0, '7');
  click('Перейти к моделям');
  await vi.waitFor(() => expect(root.querySelector('app-models article')).not.toBeNull());
  Object.assign(entries[1], second);
  click('← Вернуться в проект');
  await vi.waitFor(() => expect(fields()[1]?.value).toBe('giga@v2'));
  expect(fields()[0].value).toBe('7');
  expect(fields()[1].options[1].disabled).toBe(true);
  expect(button('Распознать речь').disabled).toBe(false);
  expect(calls('transcribe')).toHaveLength(0);
});

// @verifies REQ-ASR-008
it('не меняет модель при сбое, не принимает поздние события и ответы остановки', async () => {
  const { app, root, choose, click, emit, reply, calls, project, button } = await setup([first, second]);
  choose(1, 'whisper@v1');
  click('Распознать речь');
  await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
  emit({ type: 'event', event: 'failed', stage: 'transcribe', runId: 'r1',
    error: { code: 'missing', stage: 'transcribe', message: 'Файл модели исчез' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Файл модели исчез'));
  expect(calls('download')).toHaveLength(0);
  expect(calls('transcribe')).toHaveLength(1);
  choose(1, 'giga@v2');
  click('Распознать речь');
  await vi.waitFor(() => expect(button('Остановить')?.disabled).toBe(false));
  expect(calls('transcribe')[1].params).toEqual({ ...params, streamIndex: 0 });
  click('Остановить');
  await vi.waitFor(() => expect(calls('stop')[0]?.params).toEqual({ runId: 'r2' }));
  emit({ type: 'event', stage: 'transcribe', runId: 'r1', event: 'transcribed', transcriptId: 'old' });
  emit({ type: 'event', stage: 'transcribe', runId: 'r2', event: 'stopped' });
  reply(calls('stop')[0], { runId: 'r2', accepted: false });
  await vi.waitFor(() => expect(root.textContent).toContain('Распознавание остановлено'));
  expect(root.textContent).not.toContain('отклонён');
  expect(calls('transcript')).toHaveLength(2);
  // @verifies REQ-GEN-015
  expect(app.project()).toEqual(project);
  expect(calls('materials')).toHaveLength(0);
  expect(app.dirty()).toBe(false);
});

// @verifies REQ-GEN-015
it('не запускает опыт с несохранёнными материалами', async () => {
  const { root, click, calls, app } = await setup([first]);
  click('Материалы');
  app.draft.change('csv', 'правки.csv');
  click('Распознавание');
  expect(root.textContent).toContain('сохраните или отмените правки');
  expect(root.querySelector('app-recognition')).toBeNull();
  expect(app.draft.sources().csv).toBe('правки.csv');
  expect(calls('transcribe')).toHaveLength(0);
  expect(calls('materials')).toHaveLength(0);
});
