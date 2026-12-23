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

async function setup(speechModels: SpeechModelEntry[], mode: Project['mode'] = 'narration', replaced = false) {
  vi.stubGlobal('isTauri', true);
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
      case 'models': return reply(command, { models: [], speechModels });
      case 'materials': return reply(command, { ...project, ...command.params, inputRevision: 'next' });
      case 'audioTracks': return reply(command, { ...command.params,
        audioChanged: replaced && calls('audioTracks').length === 2, tracks: [0, 7].map(index => ({
        index, title: 'Дорожка', language: 'rus', isDefault: index === 0,
      })) });
      case 'transcribe': return reply(command, { runId: `r${calls('transcribe').length}` });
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
  expect(calls('transcribe')).toHaveLength(1);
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
