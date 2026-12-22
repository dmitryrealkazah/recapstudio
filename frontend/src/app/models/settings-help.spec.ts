import { TestBed } from '@angular/core/testing';
import { expect, it, vi } from 'vitest';
import { AnalysisDraft, AnalysisSettings } from './settings';

// @verifies REQ-UI-012
it('переносит подсказку над значком у правого нижнего края окна', () => {
  TestBed.configureTestingModule({ providers: [AnalysisDraft] });
  const settings = TestBed.createComponent(AnalysisSettings).componentInstance;
  const icon = document.createElement('button');
  const tip = document.createElement('span');
  const viewport = document.documentElement;
  vi.spyOn(viewport, 'clientWidth', 'get').mockReturnValue(800);
  vi.spyOn(viewport, 'clientHeight', 'get').mockReturnValue(600);
  vi.spyOn(icon, 'getBoundingClientRect').mockReturnValue(new DOMRect(775, 570, 20, 20));
  vi.spyOn(tip, 'offsetWidth', 'get').mockReturnValue(384);
  vi.spyOn(tip, 'offsetHeight', 'get').mockReturnValue(160);
  try {
    settings.open(icon, tip);
    expect(tip.style.left).toBe('408px');
    expect(tip.style.top).toBe('410px');
  } finally {
    settings.close();
    vi.restoreAllMocks();
  }
});
