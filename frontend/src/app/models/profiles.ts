import { Injectable, signal } from '@angular/core';
import { AuditModels, ContinuityModels, DialogueModels, SceneModels, StoryModels, Target } from '../../bridge';

type Assignments = DialogueModels & AuditModels & SceneModels & StoryModels & ContinuityModels;
export type Stage = keyof Assignments;
export const labels = {
  events: 'События', draft: 'Черновик', audit: 'Проверка хронологии', blocks: 'Блоки', scenes: 'Сцены',
  threads: 'Сюжетные линии', plan: 'План', recap: 'Итоговый текст',
  states: 'История персонажей', arcs: 'Проверка сюжетных линий',
};
export const stages = Object.keys(labels) as Stage[];
const storageKey = 'recapstudio.stageModels.v1';
const initial: Target = { baseUrl: 'http://127.0.0.1:8080/v1', model: '', context: 12288, reasoning: 'default' };

export function validUrl(value: string) {
  const match = /^http:\/\/(?:127\.0\.0\.1|localhost):(\d{1,5})\/v1$/.exec(value);
  return !!match && Number(match[1]) > 0 && Number(match[1]) <= 65535;
}

function valid(target: Target) {
  return typeof target?.baseUrl === 'string' && validUrl(target.baseUrl) &&
    typeof target.model === 'string' && !!target.model.trim() && target.model === target.model.trim() &&
    [12288, 32768, 65536, 131072].includes(target.context) && ['default', 'off', 'low', 'high'].includes(target.reasoning);
}

export function describe(target?: Target) {
  return target ? `${target.model} · ${target.context} · ${target.reasoning} · ${target.baseUrl}` : 'Встроенная';
}

const groups = {
  dialogue: ['events', 'draft'], scenes: ['blocks', 'scenes'],
  story: ['threads', 'plan', 'recap'], continuity: ['states', 'arcs'],
} as const;

export function profile(group: keyof typeof groups, models: Assignments = {}) {
  return groups[group].map(key => `${labels[key]}: ${describe(models[key])}`).join(' / ');
}

export function same(a: Assignments, b: Assignments) {
  return stages.every(key => {
    const x = a[key], y = b[key];
    return x === y || (!!x && !!y && x.baseUrl === y.baseUrl && x.model === y.model &&
      x.context === y.context && x.reasoning === y.reasoning);
  });
}

// @requirement REQ-LLM-002
@Injectable({ providedIn: 'root' })
export class Profiles {
  readonly assignments = signal<Assignments>({});
  readonly editor = signal(initial);
  readonly warning = signal('');

  constructor() {
    try {
      const saved = localStorage.getItem(storageKey);
      if (!saved) return;
      const { assignments, editor } = JSON.parse(saved);
      if (Object.entries<Target>(assignments).some(([key, target]) =>
        !stages.includes(key as Stage) || !valid(target))) throw new Error();
      this.assignments.set(assignments);
      if (valid({ ...editor, model: editor.model || 'empty' })) this.editor.set(editor);
    } catch {
      this.warning.set('Не удалось прочитать настройки моделей. Проверьте назначения.');
    }
  }

  pick<K extends Stage>(...keys: K[]): Partial<Record<K, Target>> {
    const models: Partial<Record<K, Target>> = {};
    for (const key of keys) {
      const target = this.assignments()[key];
      if (target) models[key] = target;
    }
    return models;
  }

  update(editor: Target, keys: Stage[] = [], builtin = false) {
    if (!builtin && keys.length && !valid(editor)) return;
    this.editor.set(editor);
    const assignments = { ...this.assignments() };
    for (const key of keys) {
      if (builtin) delete assignments[key];
      else assignments[key] = editor;
    }
    this.assignments.set(assignments);
    try {
      localStorage.setItem(storageKey, JSON.stringify({ editor, assignments }));
      this.warning.set('');
    } catch {
      this.warning.set('Настройки действуют только до закрытия приложения.');
    }
  }
}
