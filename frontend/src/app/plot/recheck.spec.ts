import { expect, it } from 'vitest';
import { evidence } from './plot';
import { matchesQuestion } from './recheck';

// @verifies REQ-FACT-003
// @verifies REQ-FACT-004
it('не принимает ответ по другим источникам, без независимой проверки или при подмене режима', () => {
  const target = { baseUrl: 'http://localhost:9000/v1', model: 'model', context: 65536, reasoning: 'low' } as const;
  const question = { recheckId: 'q', question: 'Кто знал?', eventId: 'e', visual: false, elapsedMs: 1200,
    target, independent: true, memoryId: 'm', speakersId: 's' };
  expect(matchesQuestion(question, question)).toBe(true);
  expect(matchesQuestion({ ...question, memoryId: 'other' }, question)).toBe(false);
  expect(matchesQuestion({ ...question, speakersId: undefined }, question)).toBe(false);
  expect(matchesQuestion({ ...question, independent: false }, question)).toBe(false);
  expect(matchesQuestion({ ...question, target: { ...target, reasoning: 'off' } }, question)).toBe(false);
});

// @verifies REQ-REV-001
it('показывает границы выбранного события по фразам и кадрам, без соседних событий', () => {
  const events = evidence({
    dialogueId: 'd', transcriptId: 't', lines: [],
    events: [
      { eventId: 'silent', text: 'Открывает дверь.', segmentIds: [], frames: [{ frameId: 'f', timeMs: 180 }] },
      { eventId: 'speech', text: 'Спрашивает.', segmentIds: ['s'], frames: [
        { frameId: 'after', timeMs: 3400 }, { frameId: 'before', timeMs: 420 },
      ] },
      { eventId: 'answer', text: 'Отвечает.', segmentIds: ['s2'] },
    ],
  }, {
    transcriptId: 't', title: 'Речь', streamIndex: 1, bundleId: 'asr', revision: 'r',
    segments: [
      { segmentId: 's', text: 'Знаешь?', startMs: 900, endMs: 1300 },
      { segmentId: 's2', text: 'Нет.', startMs: 4800, endMs: 5100 },
    ],
  });
  expect(events.get('silent')).toMatchObject({ start: 180, end: 180, phrases: [] });
  expect(events.get('speech')).toMatchObject({ start: 420, end: 3400, text: 'Спрашивает.', phrases: [{ text: 'Знаешь?' }] });
  expect(events.get('answer')).toMatchObject({ start: 4800, end: 5100 });
});
