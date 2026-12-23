import { Component, computed, input } from '@angular/core';
import { Dialogue, Transcript } from '../../bridge';

@Component({
  selector: 'app-dialogue',
  templateUrl: './dialogue.html',
  styleUrl: './dialogue.css',
})
export class DialogueView {
  readonly story = input.required<Dialogue>();
  readonly transcript = input.required<Transcript>();

  // @requirement REQ-GEN-005
  readonly chronology = computed(() => {
    const segments = new Map(this.transcript().segments.map(s => [s.segmentId, s]));
    return this.story().events.map(event => {
      const source = event.segmentIds.map(id => segments.get(id)!);
      return { ...event, source, start: source[0].startMs, end: source[source.length - 1].endMs };
    });
  });

  // @requirement REQ-GEN-011
  readonly script = computed(() => {
    const events = new Map(this.chronology().map(event => [event.eventId, event]));
    return this.story().lines.map(line => ({
      text: line.text, events: line.eventIds.map(id => events.get(id)!),
    }));
  });
}
