import { Component, computed, inject, Injectable, input, signal } from '@angular/core';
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

@Component({
  selector: 'app-settings',
  styleUrl: '../shell/controls.css',
  styles: `
    .fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr));
      gap: 1rem; margin: 1rem 0; }
    select { font: inherit; color: inherit; background: #11161c; border: 1px solid #414b59;
      border-radius: .45rem; padding: .5rem; width: 100%; }
    input, select { margin-top: .4rem; }
  `,
  template: `
    @if (draft.value(); as a) {
      <div class="fields">
        <label>Модель и веса
          <select #model [disabled]="locked()" (change)="draft.change({model: models[model.selectedIndex].model})">
            @for (option of models; track option.title) {
              <option [selected]="option === draft.selectedModel()">{{ option.title }}</option>
            }
            @if (!draft.selectedModel()) {
              <option disabled selected>Не поддерживается: {{ a.model.bundle_id }} · {{ a.model.revision }}</option>
            }
          </select>
        </label>
        <label>Выборка кадров
          <select #sampling [disabled]="locked()" [value]="a.sampling"
            (change)="draft.change({sampling: sampling.value === 'fixed' ? 'fixed' : 'dense'})">
            <option value="dense">Плотная</option><option value="fixed">Фиксированная</option>
          </select>
        </label>
        @for (key of keys; track key) {
          <label>{{ labels[key] }}
            <input #field [id]="key" [disabled]="locked()" [value]="draft.edits()[key] ?? a[key]"
              (input)="draft.edit(key, field.value)" />
          </label>
        }
      </div>
      @if (a.temperature === 0) { <p>При нулевой температуре top_p и seed не влияют на выбор.</p> }
    }
  `,
})
export class AnalysisSettings {
  readonly locked = input.required<boolean>();
  readonly draft = inject(AnalysisDraft);
  readonly keys = keys;
  readonly labels = labels;
  readonly models = models;
}
