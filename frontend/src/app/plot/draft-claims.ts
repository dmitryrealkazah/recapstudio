import { Dialogue, Fact, Insight, MemoryStory, Transcript } from '../../bridge';

type Point = Extract<Insight, {kind: 'draft'}>['recap'][number];

// Порядок полей JSON не входит в контракт IPC.
function canonical(value: unknown): string {
  return JSON.stringify(value, (_, row) => row && typeof row === 'object' && !Array.isArray(row)
    ? Object.fromEntries(Object.keys(row).sort().map(key => [key, row[key]])) : row);
}

// Голоса выбранной памяти могут отличаться от исходной разметки хронологии.
// @requirement REQ-FACT-001
export function questionIndex(story: MemoryStory, speech: Transcript) {
  const segments = new Map(story.segments.map(s => [s.segmentId, s]));
  const times = new Map(story.frames.map(f => [f.frameId, f.timeMs]));
  if (times.size !== story.frames.length || segments.size !== story.segments.length ||
    segments.size !== speech.segments.length || speech.segments.some(s => {
      const source = segments.get(s.segmentId);
      return !source || source.text !== s.text || source.startMs !== s.startMs || source.endMs !== s.endMs;
    })) throw new Error('Память не соответствует расшифровке.');
  return {segments, times};
}

export type Questions = ReturnType<typeof questionIndex>;

// @requirement REQ-FACT-008
// @requirement REQ-PLT-006
export function validClaims(point: Point, facts: Map<string, Fact>, events: Map<string, Dialogue['events'][number]>,
  shown: Map<string, number>, questions?: Questions) {
  const claims = point.claims;
  if (!Array.isArray(claims) || !claims.length || point.text !== claims.map(c => c.text).join(' ')) return false;
  let start = 0;
  for (const c of claims) {
    const {sourceId, text} = c;
    if (!text || text !== text.trim() || !/[а-яё]/i.test(text)) return false;
    const end = start + Array.from(text).length;
    let expected;
    if (point.selectedFactIds!.includes(sourceId)) {
      const f = facts.get(sourceId)!;
      const {kind, certainty, report, relation, roles, participants, knowledge, segmentIds, eventIds} = f;
      if (!participants || !certainty) return false;
      const frameIds = [...new Set([participants.speaker, participants.addressee, participants.subject, participants.actor]
        .flatMap(p => p.frameIds ?? []))];
      const frames = frameIds.map(id => {
        const {frameId, timeMs} = f.frames!.find(ref => ref.frameId === id)!;
        return {frameId, timeMs};
      });
      expected = {segmentIds, eventIds, frameIds, frames, status: {kind, certainty, report, relation, roles, participants, knowledge}};
    } else if (point.selectedActionIds!.includes(sourceId)) {
      const e = events.get(sourceId.slice('action:'.length))!;
      const actors = (e.roles?.actor ?? []).filter(a => a.basis === 'frame').map(a =>
        ({frameId: a.sourceId, characterId: a.faceId, basis: 'frame', confirmed: false}));
      if (e.segmentIds.length && !actors.length) return false;
      const frameIds = actors.length ? [...new Set(actors.map(a => a.frameId))] : e.frames!.map(f => f.frameId);
      const frames = frameIds.map(id => e.frames!.find(f => f.frameId === id)!);
      if (!frames.length || frames.some(f => f.timeMs > point.throughMs!)) return false;
      expected = {segmentIds: [], eventIds: [e.eventId], frameIds, frames,
        status: {kind: e.segmentIds.length ? 'mixed' : 'visual', actors}};
    } else if (point.selectedQuestionIds!.includes(sourceId)) {
      const segment = questions?.segments.get(sourceId);
      if (!segment || !questions || segment.speaker.segmentId !== sourceId ||
        !Number.isInteger(segment.revealedMs) || segment.revealedMs < segment.endMs || segment.revealedMs > point.throughMs!) return false;
      const refs = segment.speaker.frameIds.map(frameId => ({frameId, timeMs: questions.times.get(frameId)}));
      if (refs.some(f => f.timeMs === undefined)) return false;
      const hidden = refs.some(f => f.timeMs === null || f.timeMs! > point.throughMs!);
      const speaker = hidden ? {basis: 'unknown', characterId: '', segmentId: sourceId} : segment.speaker;
      const eventIds = [...shown.keys()].filter(id => events.get(id)!.segmentIds.includes(sourceId));
      expected = {segmentIds: [sourceId], eventIds, frameIds: hidden ? [] : segment.speaker.frameIds,
        frames: hidden ? [] : refs, status: {kind: 'question', speaker}};
    } else return false;
    if (canonical(c) !== canonical({text, start, end, sourceId, ...expected})) return false;
    start = end + 1;
  }
  return true;
}
