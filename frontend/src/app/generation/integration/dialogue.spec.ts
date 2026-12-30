import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { Dialogue, Transcript } from '../../../bridge';
import { DialogueView } from '../dialogue';

// @verifies REQ-CAST-012
it('отделяет роли от присутствия в кадре и показывает цитату без догадки о личности', () => {
  const fixture = TestBed.createComponent(DialogueView);
  const base = { sourceId: 's9', faceId: '', name: '', quote: '', confirmed: false };
  const story: Dialogue = {
    dialogueId: 'd', transcriptId: 't', castId: 'c', mode: 'characters', lines: [],
    events: [{ eventId: 'e', text: 'Обсуждают отъезд.', segmentIds: ['s9'],
      frames: [{ frameId: 'f77', timeMs: 300 }], characters: [{ name: 'Ира', id: 'P002' }],
      roles: {
        speaker: [{ ...base, basis: 'unknown' }],
        addressee: [{ ...base, basis: 'phrase', quote: 'Петя', name: 'Петя', faceId: 'P001' }],
        subject: [{ ...base, basis: 'phrase', quote: 'он' }],
        actor: [{ ...base, sourceId: 'f77', basis: 'frame', name: 'Ира', faceId: 'P002' }],
      } }],
  };
  fixture.componentRef.setInput('transcript', { transcriptId: 't', segments: [
    { segmentId: 's9', startMs: 50, endMs: 400, text: 'Петя, он уехал.' },
  ] });
  fixture.componentRef.setInput('story', story);
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  root.querySelector('summary')!.click();
  const rows = root.querySelectorAll('app-event-roles div');
  expect(rows[0].textContent).toContain('s9 · неизвестен');
  expect(rows[1].textContent).toContain('Петя · P001');
  expect(rows[2].textContent).toContain('«он» · личность неизвестна');
  expect(rows[3].textContent).toContain('f77 · предположение по кадру · Ира · P002');
  expect(root.querySelector('.characters')?.textContent).not.toContain('Петя');
});

// @verifies REQ-CAST-006
// @verifies REQ-FACT-006
it('связывает четыре основания по ID в строке и хронологии, не переносит голос в кадр или старую версию', () => {
  const fixture = TestBed.createComponent(DialogueView);
  const segments = ['Стой!', 'Где ключ?', 'Утром он ушёл.', 'Кто там?'].map((text, i) => ({
    segmentId: `s${i}`, startMs: 1000 * i, endMs: 1000 * i + 500, text,
  }));
  const speakers = (['direct', 'profile', 'narrator', 'unknown'] as const).map((basis, i) => ({
    ...segments[i], basis, reason: `Причина ${i}`, faceId: i < 2 ? `p${i}` : '',
    name: ['Аня', 'Лена'][i] ?? '', frameIds: i ? [] : ['check'],
  }));
  const event = { eventId: 'e', segmentIds: segments.map(s => s.segmentId), text: 'Поиски.',
    characters: [{ name: 'Иван', id: 'p3' }], frames: [{ frameId: 'visible', timeMs: 400 }] };
  const old: Dialogue = { dialogueId: 'old', transcriptId: 't', castId: 'c', mode: 'characters',
    events: [event], lines: [{ eventIds: ['e'], text: 'Ищут ключ.' }] };
  fixture.componentRef.setInput('transcript', { transcriptId: 't', streamIndex: 2, segments });
  fixture.componentRef.setInput('story', { ...old, dialogueId: 'new', voiceModel: 'community', streamIndex: 2,
    events: [{ ...event, speakers: speakers.reverse() }] });
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  for (const section of ['.script', '.chronology']) {
    const container = root.querySelector(section)!;
    container.querySelector('summary')!.click();
    const phrases = container.querySelectorAll('.phrase');
    ['Прямое совпадение · Аня · p0', 'Предположение по профилю · Лена · p1',
      'Возможный рассказчик', 'Говорящий неизвестен'].forEach((label, i) => {
      for (const value of [label, `Причина ${i}`, 'Community-1 + TalkNet', segments[i].text, `s${i}`]) {
        expect(phrases[i].textContent).toContain(value);
      }
    });
    expect(phrases[0].textContent).toContain('Кадры проверки речи: check');
    expect(container.textContent).toContain('visible · 00:00:00.400');
    expect(container.querySelector('.characters')?.textContent.trim()).toBe('В кадре: Иван · p3');
  }
  fixture.componentRef.setInput('story', old);
  fixture.detectChanges();
  expect(root.querySelector('app-speech-source')).toBeNull();
  expect(root.textContent).not.toContain('Аня');
  expect(root.textContent).toContain('Где ключ?');
});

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
