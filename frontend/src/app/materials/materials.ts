import { Component, input, model, output } from '@angular/core';
import { Project, Sources } from '../../bridge';

@Component({
  selector: 'app-materials',
  styleUrls: ['../shell/controls.css', './materials.css'],
  template: `
    <div class="row heading">
      <h2>Исходные материалы</h2>
      <button [disabled]="locked() || dirty()" (click)="refresh.emit()">Перечитать материалы</button>
    </div>
    <section>
      @for (item of fields; track item.id) {
        @let path = sources()[item.id];
        @let missing = path && path === project()[item.id] && project().unavailable.includes(path);
        <div class="source">
          <label [for]="item.id">{{ item.title }} <small>{{ item.type }}</small></label>
          <div class="row">
            <input #field [id]="item.id" [value]="path" [title]="path" [placeholder]="item.hint"
              [attr.aria-invalid]="!!missing" [disabled]="locked()" (input)="change(item.id, field.value)" />
            @if (picker()) {
              <button [disabled]="locked()" (click)="pick.emit(item.id)">Выбрать…</button>
            }
          </div>
          @if (!path) { <small>Не выбрано</small> }
          @else if (path !== project()[item.id]) { <small>Не сохранено</small> }
          @else if (missing) { <small class="error">Путь недоступен</small> }
          @else { <small class="accent">Путь доступен</small> }
        </div>
      }
    </section>
    <p>Проверяется доступность путей. Анализ фильма и проверка реплик не запускаются.</p>
    <section class="cache">
      <div class="row heading">
        <h2>Кэш анализа <span class="accent">{{ size(project().cache.bytes) }}</span></h2>
        <button [disabled]="locked() || dirty() || project().cache.bytes === 0" (click)="clear.emit()">
          Очистить кэш
        </button>
      </div>
      Только для этого проекта. Исходники, настройки, модели и готовые сборки сохранятся.
      @if (project().cache.errors.length) {
        <p role="alert">Размер может быть неполным. {{ project().cache.errors.join(' · ') }}</p>
      }
    </section>
  `,
})
export class Materials {
  readonly project = input.required<Project>();
  readonly sources = model.required<Sources>();
  readonly locked = input.required<boolean>();
  readonly dirty = input.required<boolean>();
  readonly picker = input.required<boolean>();
  readonly pick = output<keyof Sources>();
  readonly clear = output();
  readonly refresh = output();
  readonly fields = [
    { id: 'film', title: 'Фильм', type: 'MKV', hint: 'Полный путь к фильму' },
    { id: 'csv', title: 'Пересказ', type: 'CSV', hint: 'Полный путь к файлу реплик' },
    { id: 'voiceDir', title: 'Озвучка', type: 'Папка', hint: 'Папка с записями диктора' },
  ] as const;

  change(id: keyof Sources, value: string) {
    this.sources.update(s => ({ ...s, [id]: value }));
  }

  // @requirement REQ-CACHE-008
  size(bytes: number | null) {
    if (bytes === null) return 'Нет данных';
    const unit = Math.min(3, Math.floor(Math.log2(Math.max(1, bytes)) / 10));
    return `${(bytes / 1024 ** unit).toLocaleString('ru-RU', { maximumFractionDigits: 2 })} ${
      ['Б', 'КиБ', 'МиБ', 'ГиБ'][unit]}`;
  }
}
