import { Component, computed, inject, input, output } from '@angular/core';
import { Project, Sources } from '../../bridge';
import { Draft } from './draft';

@Component({
  selector: 'app-materials',
  styleUrls: ['../shell/controls.css', './materials.css'],
  template: `
    <div class="row heading">
      <h2>Исходные материалы</h2>
      <button [disabled]="locked() || dirty()" (click)="refresh.emit()">Перечитать материалы</button>
    </div>
    <section>
      <!-- @requirement REQ-UI-009 -->
      <div class="source">
        <span>Режим</span>
        <div class="row modes" role="group" aria-label="Режим создания ролика">
          <button [disabled]="locked()" [attr.aria-pressed]="!draft.subtitles()"
            (click)="draft.switchMode('narration')">С диктором</button>
          <button [disabled]="locked()" [attr.aria-pressed]="draft.subtitles()"
            (click)="draft.switchMode('subtitles')">С субтитрами</button>
        </div>
      </div>
      @for (item of fields(); track item.id) {
        @let path = draft.sources()[item.id];
        @let unchecked = item.id === 'voiceDir' && project().mode === 'subtitles';
        @let missing = !unchecked && path && path === project()[item.id] && project().unavailable.includes(path);
        <div class="source">
          <label [for]="item.id">{{ item.title }} <small>{{ item.type }}</small></label>
          <div class="row">
            <input #field [id]="item.id" [value]="path" [title]="path" [placeholder]="item.hint"
              [attr.aria-invalid]="!!missing" [disabled]="locked()" (input)="draft.change(item.id, field.value)"
              (blur)="item.id === 'film' && draft.probe()" />
            @if (picker()) {
              <button [disabled]="locked()" (click)="pick.emit(item.id)">Выбрать…</button>
            }
          </div>
          @if (!path) { <small>Не выбрано</small> }
          @else if (path !== project()[item.id]) { <small>Не сохранено</small> }
          @else if (unchecked) { <small>Не проверено</small> }
          @else if (missing) { <small class="error">Путь недоступен</small> }
          @else { <small class="accent">Путь доступен</small> }
        </div>
      }
      <!-- @requirement REQ-UI-011 -->
      @if (draft.subtitles()) {
        <div class="source">
          <span id="audioLabel">Звуковая дорожка фильма</span>
          <div>
            @if (!draft.sources().film.trim()) { <small>Сначала выберите фильм</small> }
            @else if (draft.loading()) { <small role="status">Читаем дорожки…</small> }
            @else if (draft.audioError()) {
              <p role="alert">{{ draft.audioError() }}</p>
              <button [disabled]="locked()" (click)="draft.probe()">Повторить проверку</button>
            } @else if (draft.tracks(); as tracks) {
              @if (draft.audioChanged()) {
                <p role="status">Фильм изменился. Прежний выбор звука сброшен.</p>
              }
              @if (tracks.length) {
                <select #audio id="audioStream" aria-labelledby="audioLabel"
                  [disabled]="locked() || tracks.length === 1" (change)="draft.stream.set(+audio.value)">
                  @for (track of tracks; track track.index) {
                    <option [value]="track.index" [selected]="track.index === draft.selected()">
                      № {{ track.index }} · {{ track.language || 'Язык не указан' }} ·
                      {{ track.title || 'Без названия' }}{{ track.isDefault ? ' · Основная' : '' }}
                    </option>
                  }
                </select>
              } @else {
                <!-- @requirement REQ-AUD-005 -->
                <p role="alert">Нет доступных звуковых дорожек. Для сборки без звука нужно подтверждение.</p>
                <label class="row">
                  <input #silent type="checkbox" id="allowSilent" [disabled]="locked()"
                    [checked]="draft.silent()" (change)="draft.silent.set(silent.checked)" />
                  Разрешаю сборку без звука
                </label>
              }
            } @else { <small>Завершите ввод пути к фильму</small> }
          </div>
          @if (draft.tracks()) {
            <button [disabled]="locked()" title="Сбросить выбор звука и перечитать MKV"
              (click)="draft.refreshTracks()">Обновить дорожки</button>
          }
        </div>
        <div class="source">
          <label for="readingSpeed">Скорость чтения, знаков/с</label>
          <div class="row">
            <input id="readingSpeed" #speed inputmode="decimal" [disabled]="locked()" [value]="draft.speed()"
              [attr.aria-invalid]="!draft.readingSpeed()" (input)="draft.speed.set(speed.value)" />
            @if (!draft.readingSpeed()) { <small class="error">Введите число больше нуля</small> }
          </div>
        </div>
        <div class="source">
          <label for="lineLimit">Знаков в строке</label>
          <div class="row">
            <input id="lineLimit" #limit inputmode="numeric" [disabled]="locked()" [value]="draft.limit()"
              [attr.aria-invalid]="!draft.lineLimit()" (input)="draft.limit.set(limit.value)" />
            @if (!draft.lineLimit()) { <small class="error">Введите целое число больше нуля</small> }
          </div>
        </div>
      }
    </section>
    <p>{{ draft.subtitles() ? 'После сохранения откройте «Реплики» для расчёта субтитров.' :
      'Проверяется доступность путей. Анализ фильма и проверка реплик не запускаются.' }}</p>
    <section class="cache">
      <div class="row heading">
        <h2>Кэш анализа <span class="accent">{{ size(project().cache.bytes) }}</span></h2>
        <button [disabled]="locked() || dirty() || project().cache.bytes === 0" (click)="clear.emit()">
          Очистить кэш
        </button>
      </div>
      Очистка удалит анализ, расшифровки и восстановленные сюжеты только этого проекта.
      Исходники, настройки, модели и готовые сборки сохранятся.
      @if (project().cache.errors.length) {
        <p role="alert">Размер может быть неполным. {{ project().cache.errors.join(' · ') }}</p>
      }
    </section>
  `,
})
export class Materials {
  readonly project = input.required<Project>();
  readonly draft = inject(Draft);
  readonly locked = input.required<boolean>();
  readonly dirty = input.required<boolean>();
  readonly picker = input.required<boolean>();
  readonly pick = output<keyof Sources>();
  readonly clear = output();
  readonly refresh = output();
  private readonly paths = [
    { id: 'film', title: 'Фильм', type: 'MKV', hint: 'Полный путь к фильму' },
    { id: 'csv', title: 'Пересказ', type: 'CSV', hint: 'Полный путь к файлу реплик' },
    { id: 'voiceDir', title: 'Озвучка', type: 'Папка', hint: 'Папка с записями WAV и MP3' },
  ] as const;

  // @requirement REQ-UI-010
  readonly fields = computed(() => this.paths.filter(p => p.id !== 'voiceDir' || !this.draft.subtitles()));

  // @requirement REQ-CACHE-008
  size(bytes: number | null) {
    if (bytes === null) return 'Нет данных';
    const unit = Math.min(3, Math.floor(Math.log2(Math.max(1, bytes)) / 10));
    return `${(bytes / 1024 ** unit).toLocaleString('ru-RU', { maximumFractionDigits: 2 })} ${
      ['Б', 'КиБ', 'МиБ', 'ГиБ'][unit]}`;
  }
}
