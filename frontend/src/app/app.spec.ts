import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { App } from './app';

it('выводит метку PrimeNG в корневом компоненте', () => {
  const fixture = TestBed.createComponent(App);
  fixture.detectChanges();
  expect(fixture.nativeElement.querySelector('p-tag').textContent).toContain('Среда разработки');
});
