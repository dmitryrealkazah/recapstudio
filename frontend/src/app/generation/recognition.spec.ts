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
