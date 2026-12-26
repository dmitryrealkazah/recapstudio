import { expect, it } from 'vitest';
import { evidence } from './plot';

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
