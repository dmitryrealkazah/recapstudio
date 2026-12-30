import { Component, computed, input } from '@angular/core';
import { NgTemplateOutlet } from '@angular/common';
import { Dialogue, Transcript } from '../../bridge';
import { speechSources, SpeechSourceView } from './speech-source';
import { EventRolesView } from './event-roles';

export function timecode(ms: number) {
  const seconds = Math.floor(ms / 1000);
  const parts = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60];
  return parts.map(n => String(n).padStart(2, '0')).join(':') + '.' + String(ms % 1000).padStart(3, '0');
}

@Component({
  selector: 'app-dialogue',
  imports: [NgTemplateOutlet, SpeechSourceView, EventRolesView],
  templateUrl: './dialogue.html',
  styleUrl: './dialogue.css',
})
export class DialogueView {
  readonly story = input.required<Dialogue>();
  readonly transcript = input.required<Transcript>();

  // @requirement REQ-GEN-004
  // @requirement REQ-GEN-005
  readonly chronology = computed(() => {
    return speechSources(this.story(), this.transcript()).map(event => {
      const source = event.phrases;
      const frames = (event.frames ?? []).map(f => ({ ...f, timecode: timecode(f.timeMs) }));
      frames.sort((a, b) => a.timeMs - b.timeMs);
      const start = frames[0]?.timeMs ?? Math.min(...source.map(s => s.startMs));
      const end = frames.at(-1)?.timeMs ?? Math.max(...source.map(s => s.endMs));
      return {
        ...event, source, frames, start,
        origin: frames.length ? (source.length ? 'Речь и кадры' : 'Кадры') : 'Речь',
        timing: start === end ? `${start / 1000} с` : `${start / 1000} — ${end / 1000} с`,
      };
    }).sort((a, b) => a.start - b.start);
  });

  // @requirement REQ-GEN-011
  readonly script = computed(() => {
    const events = new Map(this.chronology().map(event => [event.eventId, event]));
    return this.story().lines.map(line => ({
      text: line.text, events: line.eventIds.map(id => events.get(id)!).sort((a, b) => a.start - b.start),
    }));
  });
}
