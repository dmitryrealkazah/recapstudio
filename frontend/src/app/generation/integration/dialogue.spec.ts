import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { Dialogue, Transcript } from '../../../bridge';
import { DialogueView } from '../dialogue';

// @verifies REQ-GEN-005
// @verifies REQ-GEN-016
it('длинная фраза не сдвигает действие на 19 с перед кадром на 15 с', () => {
  const fixture = TestBed.createComponent(DialogueView);
  fixture.componentRef.setInput('transcript', {
    segments: [{ segmentId: 's', startMs: 12000, endMs: 20000, text: 'Поговорим о поездке.' }],
  });
  fixture.componentRef.setInput('story', {
    mode: 'multimodal',
    events: [
      { eventId: 'b', segmentIds: ['s'], text: 'Прячет письмо.', frames: [{ frameId: 'f2', timeMs: 19000 }] },
      { eventId: 'a', segmentIds: [], text: 'Берёт письмо.', frames: [{ frameId: 'f1', timeMs: 15000 }] },
    ],
    lines: [{ eventIds: ['b', 'a'], text: 'Герой забирает и прячет письмо.' }],
  });
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  for (const section of ['.script', '.chronology']) {
    expect(Array.from(root.querySelectorAll(`${section} article p`), p => p.textContent.trim()))
      .toEqual(['a · 15 с · Берёт письмо.', 'b · 19 с · Прячет письмо.']);
    expect(root.querySelector(`${section} blockquote`)?.textContent).toContain('12 — 20 с · Поговорим о поездке.');
  }
});

// @verifies REQ-GEN-004
// @verifies REQ-GEN-016
it('показывает в реплике и хронологии немое действие и границы всех источников', () => {
  const fixture = TestBed.createComponent(DialogueView);
  fixture.componentRef.setInput('transcript', {
    segments: [{ segmentId: 's1', startMs: 2000, endMs: 4000, text: 'Уезжаем.' }],
  });
  fixture.componentRef.setInput('story', {
    mode: 'multimodal',
    events: [
      { eventId: 'e3', segmentIds: [], text: 'Подмена конвертов.',
        frames: [{ frameId: 'f3', timeMs: 3723004 }] },
      { eventId: 'e1', segmentIds: ['s1'], text: 'Герои выходят.',
        frames: [{ frameId: 'f2', timeMs: 5000 }, { frameId: 'f1', timeMs: 700 }] },
      { eventId: 'e2', segmentIds: ['s1'], text: 'Говорят об отъезде.' },
    ],
    lines: [{ eventIds: ['e1', 'e2', 'e3'], text: 'Перед отъездом меняют конверты.' }],
  });
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  expect(root.querySelector('h3')?.textContent).toBe('Диалоги и видеоряд');
  for (const section of ['.script', '.chronology']) {
    const articles = root.querySelectorAll(`${section} article`);
    expect(Array.from(articles, a => a.querySelector('strong')?.textContent))
      .toEqual(['Речь и кадры', 'Речь', 'Кадры']);
    expect(articles[0].textContent).toContain('0.7 — 5 с');
    expect(articles[0].textContent).toContain('2 — 4 с · Уезжаем.');
    expect(articles[0].textContent).toContain('f1 · 00:00:00.700');
    expect(articles[2].textContent).toContain('Подмена конвертов.');
    expect(articles[2].textContent).toContain('f3 · 01:02:03.004');
    expect(articles[2].querySelector('blockquote')).toBeNull();
  }
});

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
