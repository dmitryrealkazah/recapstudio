import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { App } from './app';

it('выводит метку PrimeNG в корневом компоненте', () => {
  const fixture = TestBed.createComponent(App);
  fixture.detectChanges();
  expect(fixture.nativeElement.querySelector('p-tag').textContent).toContain('Среда разработки');
  const el: HTMLElement = fixture.nativeElement;
  expect(el.textContent).toContain('а не в браузере');
  expect(el.querySelector('app-models')).toBeNull();
  const vertical = el.querySelector('app-vertical')!;
  const [models, testing] = Array.from(el.querySelectorAll('nav button')) as HTMLButtonElement[];
  expect(vertical.hasAttribute('hidden')).toBe(true);
  testing.click();
  fixture.detectChanges();
  expect(vertical.hasAttribute('hidden')).toBe(false);
  models.click();
  fixture.detectChanges();
  expect(el.querySelector('app-vertical')).toBe(vertical);
  expect(vertical.hasAttribute('hidden')).toBe(true);
});
