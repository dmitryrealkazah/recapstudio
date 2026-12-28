import { TestBed } from '@angular/core/testing';
import { expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, SpeechModelEntry } from '../../bridge';
import { testBridge } from '../../bridge/testing';
import { Draft } from '../materials/draft';
import { Recognition } from './recognition';
import { Subject } from 'rxjs';

// @verifies REQ-GEN-013
// @verifies REQ-CAST-006
it('отклоняет чужую дорожку, способ и подмену фразы при совпадающем ID события', async () => {
  const call = vi.fn();
  TestBed.configureTestingModule({ providers: [Draft, { provide: BRIDGE, useValue: { events$: new Subject(), call } }] });
  const fixture = TestBed.createComponent(Recognition);
  fixture.componentRef.setInput('project', { inputRevision: 'input' });
  const view = fixture.componentInstance;
  const segment = { segmentId: 's', startMs: 100, endMs: 200, text: 'Да.' };
  view.result.set({ transcriptId: 't', streamIndex: 4, title: 'Речь', bundleId: 'asr', revision: 'v1', segments: [segment] });
  const row = { ...segment, faceId: 'p', name: '', basis: 'direct', reason: 'Артикуляция.', frameIds: ['f'] };
  const event = { eventId: 'e', text: 'Ответ.', segmentIds: ['s'], speakers: [row] };
  const story = { dialogueId: 'd', transcriptId: 't', streamIndex: 4, voiceModel: 'tracks',
    mode: 'characters', castId: 'c', events: [event], lines: [] };
  call.mockResolvedValueOnce({ dialogue: story });
  view.selectMode('characters');
  await Promise.resolve();
  expect(view.stories().characters).toBe(story);
  for (const change of [{ streamIndex: 2 }, { voiceModel: 'other' }, { voiceModel: undefined },
    ...[{ text: 'Нет.' }, { startMs: 99 }, { endMs: 201 }, { segmentId: 'other' }, { basis: 'unknown' }]
      .map(patch => ({ events: [{ ...event, speakers: [{ ...row, ...patch }] }] }))]) {
    call.mockResolvedValueOnce({ dialogue: { ...story, ...change } });
    view.selectMode('characters');
    await Promise.resolve();
    expect(view.stories().characters).toBeUndefined();
    expect(view.error()).toContain('Источники речи не совпадают');
  }
  expect(call.mock.calls.every(([method]) => method === 'dialogue')).toBe(true);
});

const model: SpeechModelEntry = {
  bundleId: 'asr', revision: 'v1', title: 'Модель', files: [], state: 'downloaded',
};

// @verifies REQ-ASR-008
// @verifies REQ-ASR-012
it('без обеих моделей открывает только сохранённый вариант той же исходной версии', async () => {
  const call = vi.fn(async (method: string, params: object): Promise<object> => {
    if (method === 'models') return {
      speechModels: [{ ...model, state: 'available' }],
      alignmentModels: [{ ...model, bundleId: 'ctc', state: 'available' }],
    };
    if (method === 'audioTracks') return { ...params, tracks: [{ index: 4 }] };
    throw new Error(method);
  });
  TestBed.configureTestingModule({ providers: [Draft, { provide: BRIDGE, useValue: { events$: new Subject(), call } }] });
  const fixture = TestBed.createComponent(Recognition);
  fixture.componentRef.setInput('project', { film: 'test.mkv', inputRevision: 'input' });
  const view = fixture.componentInstance;
  fixture.detectChanges();
  await vi.waitFor(() => expect(view.loading()).toBe(false));
  call.mockClear();
  const source = { ...model, streamIndex: 4, transcriptId: 'source',
    segments: [{ segmentId: 's', text: 'Да.', startMs: 0, endMs: 500 }] };
  call.mockResolvedValueOnce({ transcript: source }).mockResolvedValueOnce({ dialogue: null });
  view.select({ streamIndex: 4, modelKey: 'asr@v1', savedOnly: true });
  await vi.waitFor(() => expect(view.result()).toBe(source));
  await view.start();
  for (const sourceTranscriptId of ['foreign', 'source']) {
    const transcript = { ...source, transcriptId: 'words', alignment: {
      bundleId: 'ctc', revision: 'v1', sourceTranscriptId, settings: 'ctc', segments: [{ segmentId: 's', words: [] }],
    } };
    call.mockResolvedValueOnce({ transcript });
    if (sourceTranscriptId === 'source') call.mockResolvedValueOnce({ dialogue: null });
    view.selectVariant('ctc@v1');
    await view.start(true);
    if (sourceTranscriptId === 'foreign') {
      expect(view.result()).toBeNull();
      expect(view.error()).toContain('Не найдена расшифровка');
    } else {
      expect(view.result()).toBe(transcript);
    }
  }
  expect(call.mock.calls.map(([method]) => method)).toEqual(['transcript', 'dialogue', 'transcript', 'transcript', 'dialogue']);
});

// @verifies REQ-ASR-007
// @verifies REQ-ASR-012
it('блокирует смену варианта до ответа каталога и открывает исходную после удаления весов ASR', async () => {
  const aligner = { ...model, bundleId: 'ctc' };
  const catalog = { speechModels: [model], alignmentModels: [aligner] };
  const source = { ...model, streamIndex: 4, transcriptId: 'source',
    segments: [{ segmentId: 's', text: 'Да.', startMs: 0, endMs: 500 }] };
  const variant = { ...source, transcriptId: 'words', alignment: {
    ...aligner, sourceTranscriptId: 'source', settings: 'ctc', segments: [{ segmentId: 's', words: [] }],
  } };
  let models = Promise.resolve(catalog);
  const call = vi.fn(async (method: string, params: object) => {
    if (method === 'models') return models;
    if (method === 'audioTracks') return { ...params, tracks: [{ index: 4 }] };
    if (method === 'transcript') return { transcript: 'alignment' in params ? variant : source };
    if (method === 'dialogue') return { dialogue: null };
    throw new Error(method);
  });
  TestBed.configureTestingModule({ providers: [Draft, { provide: BRIDGE, useValue: { events$: new Subject(), call } }] });
  const fixture = TestBed.createComponent(Recognition);
  fixture.componentRef.setInput('project', { film: 'test.mkv', inputRevision: 'input' });
  const view = fixture.componentInstance;
  const root: HTMLElement = fixture.nativeElement;
  fixture.detectChanges();
  await vi.waitFor(() => expect(view.result()).toBe(source));
  view.selectVariant('ctc@v1');
  await vi.waitFor(() => expect(view.result()).toBe(variant));

  let resolve!: (value: typeof catalog) => void;
  models = new Promise(done => resolve = done);
  const refresh = view.refresh();
  fixture.detectChanges();
  expect(root.querySelectorAll('select')[2].disabled).toBe(true);
  view.selectVariant('');
  expect(view.choice().alignmentKey).toBe('ctc@v1');
  resolve({ ...catalog, speechModels: [{ ...model, state: 'available' }] });
  await refresh;
  expect(view.loading()).toBe(false);
  await vi.waitFor(() => expect(view.result()).toBe(variant));
  fixture.detectChanges();
  expect(root.querySelectorAll('select')[2].disabled).toBe(false);
  view.selectVariant('');
  await vi.waitFor(() => expect(view.result()).toBe(source));
  fixture.detectChanges();
  expect(root.querySelector<HTMLButtonElement>('.primary')!.disabled).toBe(true);
  await view.start();
  expect(call.mock.calls.some(([method]) => method === 'transcribe')).toBe(false);
  expect(call.mock.calls.at(-1)).toEqual(['dialogue', { inputRevision: 'input', transcriptId: 'source' }]);
});

async function setup(entries: SpeechModelEntry[]) {
  const reads: Command[] = [];
  let send!: (message: Message) => void;
  const bridge = testBridge((command, emit) => {
    send = emit;
    const reply = (result: object) => emit({ type: 'response', requestId: command.requestId, result });
    switch (command.method) {
      case 'audioTracks': return reply({ ...command.params, tracks: [{ index: 4, title: 'Русский' }] });
      case 'models': return reply({ models: [], speechModels: entries });
      case 'transcript': reads.push(command); return;
      default: throw new Error(command.method);
    }
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  TestBed.configureTestingModule({ providers: [Draft] });
  const fixture = TestBed.createComponent(Recognition);
  fixture.componentRef.setInput('project', { film: 'test.mkv', inputRevision: 'input' });
  fixture.detectChanges();
  const component = fixture.componentInstance;
  const root: HTMLElement = fixture.nativeElement;
  await vi.waitFor(() => expect(component.loading()).toBe(false));
  fixture.detectChanges();
  return { component, root, reads, reply: (index: number, title: string) => {
    const command = reads[index];
    send({ type: 'response', requestId: command.requestId, result: { transcript: {
      ...command.params, title, transcriptId: title, segments: [],
    } } });
  } };
}

// @verifies REQ-ASR-006
// @verifies REQ-ASR-007
it('не подменяет исчезнувшую версию единственной исправной', async () => {
  const entries = [model];
  const { component, root, reads } = await setup(entries);
  expect(component.params()).toEqual({ inputRevision: 'input', streamIndex: 4, bundleId: 'asr', revision: 'v1' });
  entries.splice(0, 1, { ...model, state: 'damaged' }, { ...model, revision: 'v2' });
  await component.refresh();
  await vi.waitFor(() => expect(root.textContent).toContain('Выбранная модель недоступна'));
  expect(root.querySelector<HTMLButtonElement>('.primary')?.disabled).toBe(true);
  expect(reads).toHaveLength(1);
  component.select({ modelKey: 'asr@v2' });
  expect(component.params()?.revision).toBe('v2');
});

// @verifies REQ-ASR-009
// @verifies REQ-GEN-007
it('показывает фактическую версию и отбрасывает запоздалый результат предыдущей', async () => {
  const { component, reads, reply, root } = await setup([model, { ...model, revision: 'v2' }]);
  component.select({ modelKey: 'asr@v1' });
  component.select({ modelKey: 'asr@v2' });
  await vi.waitFor(() => expect(reads).toHaveLength(2));
  reply(1, 'Новая');
  reply(0, 'Старая');
  await vi.waitFor(() => expect(root.querySelector('summary')?.textContent).toContain('Новая · версия v2'));
  expect(root.textContent).not.toContain('Старая');
  expect(root.textContent).toContain('Речь не обнаружена');
});
