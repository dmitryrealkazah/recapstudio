import { Component, input } from '@angular/core';
import { EventRoles } from '../../bridge';

// @requirement REQ-CAST-012
@Component({
  selector: 'app-event-roles',
  styles: ':host { display: block; font-size: .85rem; line-height: 1.5; overflow-wrap: anywhere; }',
  template: `
    @for (key of keys; track key) {
      <div>
        <b>{{ labels[key] }}:</b>
        @for (person of roles()[key]; track $index) {
          {{ $first ? '' : '; ' }}{{ person.sourceId }} · {{ basis[person.basis] }}
          @if (person.quote) {«{{ person.quote }}» }
          @if (person.faceId) {· {{ person.name ? person.name + ' · ' : '' }}{{ person.faceId }} }
          @else if (person.quote) {· личность неизвестна }
        } @empty { нет данных }
      </div>
    }
  `,
})
export class EventRolesView {
  readonly roles = input.required<EventRoles>();
  readonly keys = ['speaker', 'addressee', 'subject', 'actor'] as const;
  readonly labels = { speaker: 'Говорящий', addressee: 'Адресат', subject: 'О ком говорят', actor: 'Исполнитель' };
  readonly basis = {
    direct: 'речь подтверждена', profile: 'предположение по профилю', narrator: 'возможный рассказчик',
    unknown: 'неизвестен', phrase: 'предположение по фразе', frame: 'предположение по кадру',
  };
}
