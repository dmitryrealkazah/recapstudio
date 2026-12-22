import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { AnalysisDraft, AnalysisSettings } from '../settings';

function form(locked = false) {
  TestBed.configureTestingModule({ providers: [AnalysisDraft] });
  const fixture = TestBed.createComponent(AnalysisSettings);
  const draft = TestBed.inject(AnalysisDraft);
  draft.restore({
    model: fixture.componentInstance.models[0].model,
    sampling: 'dense', image_long_side_px: 512, images_per_shot: 3, max_images_per_request: 12,
    context_tokens: 8192, reply_tokens: 1536, temperature: 0, top_p: 0.9, seed: 1,
  });
  fixture.componentRef.setInput('locked', locked);
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  const buttons = Array.from(root.querySelectorAll('button'));
  const tips = Array.from(root.querySelectorAll<HTMLElement>('[role=tooltip]'));
  return { root, draft, buttons, tips };
}

// @verifies REQ-UI-012
it('показывает пояснение именно к названному полю, сохраняя связь с подписью и значения', () => {
  const { root, draft, tips } = form();
  const original = structuredClone(draft.value());
  const explanations: Record<string, RegExp> = {
    model: /видеопамяти/, sampling: /до 71 кадра/, image_long_side_px: /Resolve/,
    images_per_shot: /3 или 6/, max_images_per_request: /больше запросов/,
    context_tokens: /Радиус поиска/, reply_tokens: /ответ может оборваться/,
    temperature: /top_p и seed не влияют/, top_p: /90 %/, seed: /не гарантирует/,
  };
  const fields = root.querySelectorAll<HTMLInputElement | HTMLSelectElement>('select, input');
  expect(fields).toHaveLength(10);
  expect(tips).toHaveLength(10);
  for (const field of fields) {
    const label = field.labels![0];
    const trigger = label.nextElementSibling!;
    const button = trigger.querySelector('button')!;
    expect(button.getAttribute('aria-label')).toContain(label.textContent);
    const tip = root.querySelector<HTMLElement>('#' + button.getAttribute('aria-describedby'))!;
    expect(tip.hidden).toBe(true);
    trigger.dispatchEvent(new MouseEvent('mouseenter'));
    expect(tip.hidden).toBe(false);
    expect(tip.textContent).toMatch(explanations[field.id]);
    trigger.dispatchEvent(new MouseEvent('mouseleave'));
    expect(tip.hidden).toBe(true);
  }
  expect(draft.value()).toEqual(original);
  expect(draft.dirty()).toBe(false);
});

// @verifies REQ-UI-012
it('при блокировке оставляет подсказки доступными по Tab, Escape не уводит фокус', () => {
  const { root, draft, buttons, tips } = form(true);
  expect(root.querySelector('input:enabled, select:enabled')).toBeNull();
  expect(buttons).toHaveLength(10);
  for (const [i, button] of buttons.entries()) {
    button.focus();
    expect(tips.filter(t => !t.hidden)).toEqual([tips[i]]);
    button.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(tips[i].hidden).toBe(true);
    expect(document.activeElement).toBe(button);
    button.click();
    expect(tips[i].hidden).toBe(false);
    button.blur();
    expect(tips[i].hidden).toBe(true);
  }
  expect(draft.dirty()).toBe(false);
});
