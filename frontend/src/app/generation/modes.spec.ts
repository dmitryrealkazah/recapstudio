import { TestBed } from '@angular/core/testing';
import { Subject } from 'rxjs';
import { expect, it, vi } from 'vitest';
import { BRIDGE, Dialogue, RunEvent } from '../../bridge';
import { Draft } from '../materials/draft';
import { Recognition } from './recognition';

// @verifies REQ-CAST-006
it('не выводит персонажей без версии каталога или без подтверждающего кадра', async () => {
  const call = vi.fn();
  const events$ = new Subject<RunEvent>();
  TestBed.configureTestingModule({ providers: [Draft, { provide: BRIDGE, useValue: { events$, call } }] });
  const fixture = TestBed.createComponent(Recognition);
  fixture.componentRef.setInput('project', { inputRevision: 'input' });
  const view = fixture.componentInstance;
  view.result.set({
    transcriptId: 't', title: 'Речь', streamIndex: 1, bundleId: 'asr', revision: 'r',
    segments: [{ segmentId: 's', startMs: 100, endMs: 500, text: 'Привет!' }],
  });
  for (const [castId, frames] of [['', [{ frameId: 'f', timeMs: 10 }]], ['v1', []]]) {
    call.mockResolvedValueOnce({ dialogue: {
      transcriptId: 't', dialogueId: 'd', mode: 'characters', castId, lines: [],
      events: [{ eventId: 'e', segmentIds: ['s'], frames, characters: [{ id: 'p1', name: '' }] }],
    } });
    view.selectMode('characters');
    await Promise.resolve();
    expect(view.error()).toContain('Некорректные ссылки');
    expect(view.stories().characters).toBeUndefined();
  }
});

// @verifies REQ-GEN-016
it('дожидается кэша и не заменяет готовый видеоряд ответом с чужими ID или повреждёнными кадрами', async () => {
  const events$ = new Subject<RunEvent>();
  const call = vi.fn();
  TestBed.configureTestingModule({ providers: [Draft, { provide: BRIDGE, useValue: { events$, call } }] });
  const fixture = TestBed.createComponent(Recognition);
  fixture.componentRef.setInput('project', { inputRevision: 'input' });
  const view = fixture.componentInstance;
  view.result.set({
    transcriptId: 't', title: 'Речь', streamIndex: 1, bundleId: 'asr', revision: 'r',
    segments: [{ segmentId: 's', startMs: 100, endMs: 500, text: 'Привет!' }],
  });
  const story: Dialogue = {
    transcriptId: 't', dialogueId: 'saved', mode: 'multimodal', elapsedMs: 800,
    events: [{ eventId: 'e', segmentIds: [], frames: [{ frameId: 'f', timeMs: 50 }], text: 'Вход.' }],
    lines: [{ eventIds: ['e'], text: 'Вошёл гость.' }],
  };
  call.mockResolvedValueOnce({ dialogue: story });
  view.selectMode('multimodal');
  await view.generate();
  expect(call).toHaveBeenCalledTimes(1);
  expect(view.stories().multimodal).toBe(story);
  vi.spyOn(window, 'confirm').mockReturnValue(true);
  for (const mismatch of [{ transcriptId: 'other', dialogueId: 'new' }, { dialogueId: 'wrong' }]) {
    call.mockResolvedValueOnce({ runId: 'r' }).mockResolvedValueOnce({ dialogue: { ...story, ...mismatch } });
    await view.generate();
    events$.next({ type: 'event', stage: 'dialogue', runId: 'r', event: 'dialogueGenerated', dialogueId: 'new' });
    await Promise.resolve();
    expect(view.active()).toBe(false);
    expect(view.error()).toContain('Не найден сюжет');
    expect(view.stories().multimodal).toBe(story);
  }
  vi.mocked(window.confirm).mockRestore();
  for (const frame of [{}, { frameId: ' ', timeMs: 0 }, { frameId: 'f2' },
    { frameId: 'f2', timeMs: -1 }, { frameId: 'f2', timeMs: 0.5 }, { frameId: 'f2', timeMs: '50' }]) {
    const events = [{ ...story.events[0], frames: [frame] }];
    call.mockResolvedValueOnce({ dialogue: { ...story, events } });
    view.selectMode('multimodal');
    await Promise.resolve();
    expect(view.error()).toContain('Некорректные ссылки');
    expect(view.stories().multimodal).toBe(story);
  }
});
