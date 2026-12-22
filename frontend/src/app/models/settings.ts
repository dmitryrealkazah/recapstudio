import { NgTemplateOutlet } from '@angular/common';
import { Component, computed, inject, Injectable, input, OnDestroy, signal } from '@angular/core';
import { Analysis } from '../../bridge';

const models = [
  { title: 'Qwen3-VL 8B · Q4_K_M', model: {
    bundle_id: 'Qwen/Qwen3-VL-8B-Instruct-GGUF', revision: 'f982a07559d4a2f6c8744d840bf6fccab30eea96',
  } },
  { title: 'Qwen3-VL 4B · Q8_0', model: {
    bundle_id: 'Qwen/Qwen3-VL-4B-Instruct-GGUF', revision: '1cd86afb9a95c410a6038ab3b40d8b578c892266',
  } },
];

const labels = {
  image_long_side_px: 'Длинная сторона, пикс.',
  images_per_shot: 'Кадров на план',
  max_images_per_request: 'Кадров в запросе',
  context_tokens: 'Контекст, токенов',
  reply_tokens: 'Резерв ответа, токенов',
  temperature: 'Температура',
  top_p: 'Вероятность top_p',
  seed: 'Начальное число (seed)',
};
type Key = keyof typeof labels;
const keys = Object.keys(labels) as Key[];

const help: Record<keyof Analysis, string> = {
  model: 'Qwen сопоставляет текст реплики с кадрами фильма. 8B и 4B означают 8 и 4 миллиарда параметров, Q4 и Q8 — точность хранения весов. Из этих двух комплектов 4B Q8_0 обычно требует меньше видеопамяти. Скорость анализа и подбор планов могут отличаться.',
  sampling: 'Фиксированная выборка берёт кадры из доступного участка плана целиком. Плотная делит его на части до 71 кадра и применяет лимит к каждой части. Так модель видит больше моментов длинного плана. Новых склеек в Resolve это не создаёт.',
  image_long_side_px: 'Максимальная длина большей стороны изображения для модели. Маленькие кадры не увеличиваются. При большем лимите можно различить мелкие детали, но крупные изображения занимают больше токенов. Разрешение видео в Resolve не меняется.',
  images_per_shot: 'Сколько разных кадров показать модели: максимум на весь план при фиксированной выборке или на каждую часть при плотной. Например, для 72 доступных кадров при лимите 3 получится 3 или 6 изображений соответственно. Между ними можно пропустить короткое действие.',
  max_images_per_request: 'Сколько изображений из всех планов вместе можно передать модели за один запрос. Если не хватает места в контексте, в запрос попадёт меньше кадров. При низком лимите для одной реплики может понадобиться больше запросов.',
  context_tokens: 'Токены — единицы измерения объёма текста и изображений. Контекст ограничивает размер запроса вместе с ответом. Больший контекст вмещает больше кадров, но может потребовать больше видеопамяти. Радиус поиска в секундах не меняется.',
  reply_tokens: 'Сколько токенов контекста оставить модели для ответа с оценками планов. При малом резерве ответ может оборваться, при большом останется меньше места для текста и кадров. Резерв должен быть меньше контекста.',
  temperature: 'При температуре 0 модель каждый раз выбирает самый вероятный следующий токен, поэтому top_p и seed не влияют на выбор. При положительной температуре выбор случайный: чем она выше, тем больше шансов у менее вероятных вариантов.',
  top_p: 'При температуре выше 0 ограничивает случайный выбор следующего токена. Например, при 0,9 модель набирает наиболее вероятные варианты до суммарной вероятности не менее 90 %. При 1 этот фильтр ничего не отсекает.',
  seed: 'При температуре выше 0 значение по умолчанию 4294967295 означает автоматический выбор начального числа. Чтобы повторить случайную последовательность при тех же данных и настройках, укажите одно и то же число, например 42. Это не гарантирует одинаковых ответов в разных версиях программы.',
};

// @requirement REQ-MDL-004
@Injectable()
export class AnalysisDraft {
  readonly value = signal<Analysis | undefined>(undefined);
  readonly edits = signal<Partial<Record<Key, string>>>({});
  private readonly original = signal<Analysis | undefined>(undefined);
  readonly dirty = computed(() => this.value() !== this.original());
  readonly selectedModel = computed(() => {
    const saved = this.value()?.model;
    return models.find(({ model }) => model.bundle_id === saved?.bundle_id && model.revision === saved.revision);
  });

  restore(value?: Analysis) {
    this.original.set(value);
    this.value.set(value);
    this.edits.set({});
  }

  change(fields: Partial<Analysis>) {
    this.value.update(value => value && { ...value, ...fields });
  }

  edit(key: Key, text: string) {
    this.edits.update(fields => ({ ...fields, [key]: text }));
    this.change({ [key]: /^[+-]?(?:\d+|\d*[.,]\d+)(e[+-]?\d+)?$/i.test(text)
      ? Number(text.replace(',', '.')) : NaN });
  }

  // @requirement REQ-MDL-005
  readonly error = computed(() => {
    const a = this.value();
    if (!a) return '';
    if (!this.selectedModel()) return 'Выберите поддерживаемую версию модели';
    if (!['fixed', 'dense'].includes(a.sampling)) return 'Выберите способ выборки кадров';
    for (const key of keys) {
      const n = a[key];
      if (!Number.isFinite(n)) return `${labels[key]}: введите число`;
      if (key === 'temperature') {
        if (n < 0) return 'Температура не может быть отрицательной';
      } else if (key === 'top_p') {
        if (n < 0 || n > 1) return 'Введите top_p от 0 до 1';
      } else if (!Number.isSafeInteger(n) || (key !== 'seed' && n <= 0)) {
        return `${labels[key]}: введите ${key === 'seed' ? '' : 'положительное '}целое число`;
      }
    }
    return a.reply_tokens >= a.context_tokens ? 'Резерв ответа должен быть меньше контекста' : '';
  });
}

// @requirement REQ-UI-012
@Component({
  selector: 'app-settings',
  imports: [NgTemplateOutlet],
  host: {
    '(document:keydown.escape)': 'close()',
    '(window:resize)': 'position()',
  },
  styleUrl: '../shell/controls.css',
  styles: `
    .fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr));
      gap: 1rem; margin: 1rem 0; }
    select { font: inherit; color: inherit; background: #11161c; border: 1px solid #414b59;
      border-radius: .45rem; padding: .5rem; width: 100%; }
    input, select { margin-top: .4rem; }
    .heading { display: flex; align-items: center; gap: .4rem; }
    .help { display: flex; }
    .help button { width: 1.3rem; height: 1.3rem; border-radius: 50%; padding: 0;
      font: bold .9rem/1 Georgia, serif; color: #a7e7db; border-color: #63817f; }
    [role=tooltip] { position: fixed; inset: auto; margin: 0; width: min(24rem, 100vw - 16px);
      padding: .8rem 1rem; border: 1px solid #546372; border-radius: .55rem;
      background: #222c38; color: #eef3fa; box-shadow: 0 .4rem 1rem #0006;
      font-size: .92rem; line-height: 1.5; overflow-wrap: anywhere; z-index: 1; }
  `,
  template: `
    @if (draft.value(); as a) {
      <ng-template #heading let-key let-title="title">
        <div class="heading">
          <label [for]="key">{{ title }}</label>
          <span class="help" (mouseenter)="open(icon, tip)" (mouseleave)="close(tip)">
            <button type="button" #icon [attr.aria-label]="'Подсказка: ' + title"
              [attr.aria-describedby]="key + '-help'" (focus)="open(icon, tip)"
              (blur)="close(tip)" (click)="open(icon, tip)">i</button>
            <span #tip role="tooltip" popover="manual" hidden [id]="key + '-help'">{{ descriptions[key] }}</span>
          </span>
        </div>
      </ng-template>
      <div class="fields">
        <div>
          <ng-container *ngTemplateOutlet="heading; context: {$implicit: 'model', title: 'Модель и веса'}" />
          <select id="model" #model [disabled]="locked()" (change)="draft.change({model: models[model.selectedIndex].model})">
            @for (option of models; track option.title) {
              <option [selected]="option === draft.selectedModel()">{{ option.title }}</option>
            }
            @if (!draft.selectedModel()) {
              <option disabled selected>Не поддерживается: {{ a.model.bundle_id }} · {{ a.model.revision }}</option>
            }
          </select>
        </div>
        <div>
          <ng-container *ngTemplateOutlet="heading; context: {$implicit: 'sampling', title: 'Выборка кадров'}" />
          <select id="sampling" #sampling [disabled]="locked()" [value]="a.sampling"
            (change)="draft.change({sampling: sampling.value === 'fixed' ? 'fixed' : 'dense'})">
            <option value="dense">Плотная</option><option value="fixed">Фиксированная</option>
          </select>
        </div>
        @for (key of keys; track key) {
          <div>
            <ng-container *ngTemplateOutlet="heading; context: {$implicit: key, title: labels[key]}" />
            <input #field [id]="key" [disabled]="locked()" [value]="draft.edits()[key] ?? a[key]"
              (input)="draft.edit(key, field.value)" />
          </div>
        }
      </div>
      @if (a.temperature === 0) { <p>При нулевой температуре top_p и seed не влияют на выбор.</p> }
    }
  `,
})
export class AnalysisSettings implements OnDestroy {
  readonly locked = input.required<boolean>();
  readonly draft = inject(AnalysisDraft);
  readonly keys = keys;
  readonly labels = labels;
  readonly models = models;
  readonly descriptions: Record<string, string> = help;
  private active?: { icon: HTMLElement; tip: HTMLElement };

  open(icon: HTMLElement, tip: HTMLElement) {
    if (this.active?.tip === tip) return;
    this.close();
    this.active = { icon, tip };
    tip.hidden = false;
    tip.showPopover?.();
    this.position();
    document.addEventListener('scroll', this.position, true);
  }

  readonly position = () => {
    if (!this.active) return;
    const { icon, tip } = this.active;
    const rect = icon.getBoundingClientRect();
    const width = document.documentElement.clientWidth;
    const height = document.documentElement.clientHeight;
    if (rect.bottom < 0 || rect.top > height) return this.close();
    const below = height - rect.bottom;
    tip.style.maxHeight = `${Math.max(below, rect.top) - 8}px`;
    const left = rect.left + (rect.width - tip.offsetWidth) / 2;
    tip.style.left = `${Math.max(8, Math.min(left, width - tip.offsetWidth - 8))}px`;
    tip.style.top = `${below >= rect.top ? rect.bottom : rect.top - tip.offsetHeight}px`;
  };

  close(tip = this.active?.tip) {
    if (!tip || tip !== this.active?.tip) return;
    document.removeEventListener('scroll', this.position, true);
    tip.hidePopover?.();
    tip.hidden = true;
    this.active = undefined;
  }

  ngOnDestroy() { this.close(); }
}
