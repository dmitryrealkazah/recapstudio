import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { Dialogue, Transcript } from '../../../bridge';
import { DialogueView } from '../dialogue';

// @verifies REQ-GEN-005
// @verifies REQ-GEN-011
it('связывает реплику с исходными фразами, включая конец серии, но показывает и пропущенные события', () => {
  const transcript: Transcript = {
    title: 'Речь', transcriptId: 't', bundleId: 'model', revision: '1', streamIndex: 2,
    segments: [
      { segmentId: 'a', startMs: -50, endMs: 200, text: 'Стой!' },
      { segmentId: 'b', startMs: 5000, endMs: 6400, text: 'Где ключ?' },
      { segmentId: 'c', startMs: 9010, endMs: 10100, text: 'Вот он!' },
    ],
  };
  const story: Dialogue = {
    transcriptId: 't', dialogueId: 'd',
    events: [
      { eventId: 'e1', segmentIds: ['a'], text: 'Кто-то просит остановиться.' },
      { eventId: 'e2', segmentIds: ['b', 'c'], text: 'Ключ найден.' },
    ],
    lines: [{ eventIds: ['e2'], text: 'Поиски увенчались успехом.' }],
  };
  const fixture = TestBed.createComponent(DialogueView);
  fixture.componentRef.setInput('transcript', transcript);
  fixture.componentRef.setInput('story', story);
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  expect(root.textContent).toContain('По диалогам');
  const line = root.querySelector('details')!;
  expect(line.querySelector('summary')?.textContent).toContain(story.lines[0].text);
  line.querySelector('summary')!.click();
  expect(line.open).toBe(true);
  expect(line.textContent).toContain('e2 · 5 — 10.1 с · Ключ найден.');
  expect(line.textContent).not.toContain('Стой!');
  expect(Array.from(line.querySelectorAll('blockquote'), b => b.textContent.trim()))
    .toEqual(['5 — 6.4 с · Где ключ?', '9.01 — 10.1 с · Вот он!']);
  expect(Array.from(root.querySelectorAll('.chronology p'), p => p.textContent.trim()))
    .toEqual(['e1 · -0.05 — 0.2 с · Кто-то просит остановиться.', 'e2 · 5 — 10.1 с · Ключ найден.']);
});
