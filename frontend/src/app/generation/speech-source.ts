import { Component, input } from '@angular/core';
import { Dialogue, DialogueModel, SpeechSource, Transcript } from '../../bridge';

const basis = {
  direct: 'Прямое совпадение', profile: 'Предположение по профилю',
  narrator: 'Возможный рассказчик', unknown: 'Говорящий неизвестен',
};

function incompatible(): never {
  throw new Error('Источники речи не совпадают с расшифровкой, дорожкой или способом сопоставления. Восстановите сюжет заново.');
}

// @requirement REQ-GEN-013
// @requirement REQ-CAST-006
export function speechSources(story: Dialogue, transcript: Transcript) {
  const { voiceModel, streamIndex } = story;
  if (story.transcriptId !== transcript.transcriptId) incompatible();
  if (voiceModel !== undefined || streamIndex !== undefined) {
    if (story.mode !== 'characters' || !story.castId?.trim() ||
      (voiceModel !== 'community' && voiceModel !== 'tracks') ||
      streamIndex !== transcript.streamIndex) incompatible();
  }
  const segments = new Map(transcript.segments.map(s => [s.segmentId, s]));
  if (segments.size !== transcript.segments.length) incompatible();
  return story.events.map(event => {
    const { speakers, segmentIds } = event;
    if (voiceModel ? !Array.isArray(speakers) || speakers.length !== segmentIds.length
      : speakers !== undefined) incompatible();
    const rows = new Map(speakers?.map(row => [row?.segmentId, row]));
    if (speakers && rows.size !== speakers.length) incompatible();
    const phrases = segmentIds.map(id => {
      const segment = segments.get(id);
      if (!segment) incompatible();
      const row = rows.get(id);
      if (voiceModel) {
        if (!row || row.text !== segment.text || row.startMs !== segment.startMs ||
          row.endMs !== segment.endMs || !Object.hasOwn(basis, row.basis) ||
          typeof row.name !== 'string' || typeof row.faceId !== 'string' ||
          (row.basis === 'direct' || row.basis === 'profile'
            ? !row.faceId.trim() : row.faceId || row.name) ||
          typeof row.reason !== 'string' || !row.reason.trim() || !Array.isArray(row.frameIds) ||
          row.frameIds.some(frame => typeof frame !== 'string' || !frame.trim())) incompatible();
        rows.delete(id);
      }
      return { ...segment, speaker: row && voiceModel ? { ...row, voiceModel } : undefined };
    });
    return { ...event, phrases };
  });
}

// @requirement REQ-CAST-010
// @requirement REQ-FACT-006
@Component({
  selector: 'app-speech-source',
  styles: ':host { display: block; font-size: .85rem; line-height: 1.5; overflow-wrap: anywhere; }',
  template: `
    @let row = source();
    <b>{{ labels[row.basis] }}</b>
    @if (row.faceId) { · {{ row.name ? row.name + ' · ' : '' }}{{ row.faceId }} }
    · {{ row.voiceModel === 'community' ? 'Community-1 + TalkNet' : 'Silero VAD + WeSpeaker + TalkNet' }}
    <div>{{ row.reason }}</div>
    @if (row.frameIds.length) { <div>Кадры проверки речи: {{ row.frameIds.join(', ') }}</div> }
  `,
})
export class SpeechSourceView {
  readonly source = input.required<SpeechSource & { voiceModel: DialogueModel }>();
  readonly labels = basis;
}
