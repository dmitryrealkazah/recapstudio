import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { AuditReport, BRIDGE, Command, Finding, Message, SceneSource } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { Audit } from '../audit';

const target = { baseUrl: 'http://localhost:9000/v1', model: 'alpha', context: 32768, reasoning: 'low' } as const;
const source: SceneSource = {
  bundleId: 'asr', revision: 'v', streamIndex: 1, title: 'Речь', transcriptId: 't',
  dialogueId: 'd', mode: 'multimodal', eventCount: 2, models: { events: target },
  audits: [{ auditId: 'old', auditModels: { audit: target } }],
};
const key = { inputRevision: 'input', transcriptId: 't', dialogueId: 'd', mode: 'multimodal', models: source.models };
const gaps = [['s1', 's2']];
const rows: Finding[] = [
  { segmentIds: ['s0'], status: 'covered', fact: 'Пришёл', eventIds: ['a'], text: '' },
  { segmentIds: ['s1', 's2'], status: 'missing', fact: 'Позвонил', eventIds: [], text: 'Он звонит.' },
  { segmentIds: ['s1', 's2'], status: 'conflict', fact: 'Не ушёл', eventIds: ['b'], text: 'Остался.' },
];
const report: AuditReport = { auditId: 'old', dialogueId: 'd', elapsedMs: 200, rows, decisions: [], correctedId: null };

async function setup() {
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const bridge = testBridge((cmd, emit) => { send = emit; commands.push(cmd); });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(Audit);
  const segments = ['Вход', 'Телефон', 'Останусь'].map((text, i) => ({
    segmentId: 's' + i, text, startMs: 1000 * i, endMs: 1000 * i + 700,
  }));
  const events = new Map([
    ['a', { eventId: 'a', segmentIds: ['s0'], text: 'Входит.', start: 0, end: 700 }],
    ['b', { eventId: 'b', segmentIds: ['s0'], text: 'Уходит.', start: 0, end: 700 }],
  ]);
  for (const [k, v] of Object.entries({ revision: 'input', source, events, blocked: false, speech: { segments } })) {
    fixture.componentRef.setInput(k, v);
  }
  const root: HTMLElement = fixture.nativeElement;
  const settle = async () => {
    fixture.detectChanges();
    await new Promise(resolve => setTimeout(resolve, 0));
    fixture.detectChanges();
  };
  const button = (text: string) => [...root.querySelectorAll('button')].find(b => b.textContent.includes(text))!;
  const click = async (text: string) => {
    expect(button(text).disabled).toBe(false);
    button(text).click();
    await settle();
  };
  const last = () => commands.at(-1)!;
  const reply = async (result: object, command = last()) => {
    send({ type: 'response', requestId: command.requestId, result });
    await settle();
  };
  const emit = async (event: Message) => { send(event); await settle(); };
  await settle();
  expect(commands).toHaveLength(0);
  await click('Проверка хронологии');
  expect(last()).toMatchObject({ method: 'audit', params: key });
  return { root, fixture, commands, last, button, click, reply, emit, settle };
}

// @verifies REQ-AUDIT-005
it('различает встроенные проверки и показывает немые сомнения без кнопки принятия', async () => {
  const { root, reply, click, last, emit, commands } = await setup();
  await reply({ gaps, report });
  await click('Противоречия · речь и видеоряд');
  const params = { ...key, auditKind: 'contradictions' };
  expect(last().params).toEqual(params);
  await reply({ gaps, report: null });
  expect(root.textContent).toContain('События: Встроенная');
  await click('Проверить противоречия');
  expect(last()).toMatchObject({ method: 'generateAudit', params });
  await reply({ runId: 'v' });
  await emit({ type: 'event', stage: 'audit', runId: 'v', event: 'auditReady', auditId: 'video' });
  const visual = { ...report, auditId: 'video', rows: [
    { status: 'uncertain', fact: 'Движение', frames: [{ frameId: 'f4', timeMs: 1200 }], cutsBefore: ['f4'],
      reason: 'Не видно начала', segmentIds: [], eventIds: [], checkedIds: ['a'], text: '' },
    ...rows.map(r => ({ ...r, reason: 'По словам', checkedIds: r.eventIds, frames: [], cutsBefore: [] })),
  ] };
  await reply({ gaps, report: visual });
  const first = root.querySelector('[data-index="0"]')!;
  expect(first.textContent).toContain('Требует проверки');
  expect(first.textContent).toContain('Склейка · Кадр f4 · 00:00:01.200');
  expect(first.textContent).toContain('Не видно начала');
  expect(first.textContent).toContain('Входит.');
  expect(first.querySelector('button')).toBeNull();
  await click('По речи');
  expect(last().params).toEqual(key);
  await reply({ gaps, report });
  await click('Противоречия · речь и видеоряд');
  expect(last().params).toEqual(params);
  await reply({ gaps, report: visual });
  expect(commands.filter(c => c.method === 'generateAudit')).toHaveLength(1);
  await click('Принять');
  await click('Сохранить решения');
  expect(last()).toMatchObject({ method: 'saveAudit', params: { ...params, auditId: 'video', decisions: [{ index: 2, action: 'accept' }] } });
});

// @verifies REQ-AUDIT-001
// @verifies REQ-AUDIT-002
it('показывает участки без сервера, запускает обе фазы одной командой и читает только готовый отчёт', async () => {
  const { root, reply, click, button, commands, emit, last, settle } = await setup();
  await reply({ gaps, report: null });
  expect(root.textContent).toContain('Всего фраз: 3 · С прямой ссылкой: 1 · Без ссылки: 2');
  root.querySelector('summary')!.click();
  await settle();
  expect(root.querySelector('details')!.textContent).toContain('00:00:01.000 — 00:00:01.700 Телефон');
  expect(root.querySelector('details')!.textContent).toContain('Останусь');
  expect(commands.map(c => c.method)).toEqual(['audit']);
  await click('Проверить хронологию');
  expect(last()).toMatchObject({ method: 'generateAudit', params: key });
  expect(button('Проверить хронологию').disabled).toBe(true);
  await reply({ runId: 'r' });
  const step = { type: 'event', stage: 'audit', runId: 'r' } as const;
  await emit({ ...step, event: 'progress', current: 1, total: 2 });
  expect(root.textContent).toContain('1 из 2');
  await click('Остановить');
  expect(last()).toMatchObject({ method: 'stop', params: { runId: 'r' } });
  await reply({ accepted: true });
  await emit({ ...step, event: 'stopped' });
  expect(root.textContent).toContain('Проверка остановлена');
  await click('Проверить хронологию');
  await reply({ runId: 'r2' });
  await emit({ ...step, event: 'auditReady', auditId: 'stale' });
  expect(last().method).toBe('generateAudit');
  await emit({ ...step, event: 'auditReady', auditId: 'new', runId: 'r2' });
  expect(last().method).toBe('audit');
  await reply({ gaps, report: { ...report, auditId: 'new' } });
  expect(root.textContent).toContain('Предложения · 2');
  expect(root.textContent).not.toContain('Пришёл');
  await click('Все факты · 3');
  expect(root.textContent).toContain('Учтено · Пришёл');
  expect(root.querySelector('[data-index="0"] button')).toBeNull();
  expect(root.textContent).toContain('Входит.');
});

// @verifies REQ-AUDIT-003
it('при принятии без правки отправляет только индекс и действие без поля text', async () => {
  const { reply, click, last } = await setup();
  await reply({ gaps, report });
  await click('Принять');
  await click('Сохранить решения');
  expect(last().method).toBe('saveAudit');
  expect(last().params).toStrictEqual({
    ...key, auditId: report.auditId, decisions: [{ index: 1, action: 'accept' }],
  });
});

// @verifies REQ-AUDIT-003
// @verifies REQ-AUDIT-004
it('различает факты одной группы, сохраняет все решения вручную, читает другой профиль без модели', async () => {
  const { root, fixture, reply, click, button, last, commands, settle, emit } = await setup();
  const late = last();
  await click('alpha');
  const params = { ...key, auditModels: { audit: target } };
  expect(last().params).toEqual(params);
  await reply({ gaps, report });
  await reply({ gaps, report: null }, late);
  expect(root.textContent).toContain('Противоречие · Не ушёл');
  expect(root.textContent).toContain('Уходит.');
  await click('Принять');
  const input = root.querySelector<HTMLTextAreaElement>('textarea')!;
  input.value = 'Он звонит маме.';
  input.dispatchEvent(new Event('input'));
  root.querySelectorAll<HTMLButtonElement>('[data-index="2"] button')[1].click();
  await settle();
  expect(button('Из настроек').disabled).toBe(true);
  expect(commands.map(c => c.method)).toEqual(['audit', 'audit']);
  await click('Сохранить решения');
  const decisions = [{ index: 1, action: 'accept', text: input.value }, { index: 2, action: 'reject' }];
  expect(last()).toMatchObject({ method: 'saveAudit', params: { ...params, auditId: 'old', decisions } });
  await emit({ type: 'response', requestId: last().requestId, error: { code: 'busy', stage: 'audit', message: 'Уже занято' } });
  expect(root.textContent).toContain('Уже занято');
  expect(root.textContent).toContain('Несохранённые решения');
  await click('Сохранить решения');
  const saved = { ...report, auditId: 'new', decisions, correctedId: 'fixed' };
  await reply({ report: saved });
  expect(last().method).toBe('sceneSources');
  const updated = { ...source, audits: [{ auditId: 'new', auditModels: params.auditModels }] };
  fixture.componentInstance.updated.subscribe(list => fixture.componentRef.setInput('source', list[0]));
  await reply({ sources: [updated, { ...source, originalId: 'd', dialogueId: 'fixed' }] });
  expect(root.textContent).toContain('Исправленная · fixed');
  await click('Из настроек');
  await reply({ gaps, report: null });
  await click('alpha');
  await reply({ gaps, report: saved });
  expect(root.querySelector('textarea')!.value).toBe('Он звонит маме.');
  await click('Отложить');
  await click('Сохранить решения');
  expect(last().params).toEqual({ ...params, auditId: 'new', decisions: [decisions[1]] });
});

// @verifies REQ-AUDIT-003
it('не блокирует переход при повторе решений и возврате к сохранённому тексту', async () => {
  const { root, button, click, reply, settle } = await setup();
  await reply({ gaps, report });
  await click('Отложить');
  expect(button('alpha').disabled).toBe(false);
  await click('Принять');
  expect(button('alpha').disabled).toBe(true);
  await click('Отложить');
  expect(button('alpha').disabled).toBe(false);
  await click('alpha');
  await reply({ gaps, report: { ...report, decisions: [
    { index: 2, action: 'reject' }, { index: 1, action: 'accept', text: 'Правка' },
  ] } });
  await click('Принять');
  root.querySelectorAll<HTMLButtonElement>('[data-index="2"] button')[1].click();
  await settle();
  expect(button('Из настроек').disabled).toBe(false);
  const input = root.querySelector('textarea')!;
  for (const value of ['Другой текст', 'Правка']) {
    input.value = value;
    input.dispatchEvent(new Event('input'));
    await settle();
    expect(button('Из настроек').disabled).toBe(value !== 'Правка');
  }
  expect(root.textContent).not.toContain('Сохранить решения');
});

// @verifies REQ-AUDIT-002
it('не публикует неполный отчёт и не подменяет версию выбранного профиля', async () => {
  const { root, click, reply } = await setup();
  await reply({ gaps, report: { ...report, rows: rows.slice(1) } });
  expect(root.textContent).toContain('Отчёт не соответствует хронологии');
  await click('alpha');
  await reply({ gaps, report: { ...report, auditId: 'replaced' } });
  expect(root.textContent).toContain('Проверка изменилась');
  expect(root.querySelector('textarea')).toBeNull();
});

// @verifies REQ-AUDIT-003
it('запрещает пустое принятие и две замены одного события', async () => {
  const { root, button, reply, settle } = await setup();
  await reply({ gaps, report: { ...report, rows: [...rows, { ...rows[2], fact: 'Вернулся', text: 'Он вернулся.' }] } });
  const input = root.querySelector('textarea')!;
  input.value = '  ';
  input.dispatchEvent(new Event('input'));
  await settle();
  expect(button('Сохранить решения').disabled).toBe(true);
  root.querySelectorAll<HTMLButtonElement>('[data-index="1"] button')[2].click();
  for (const i of [2, 3]) root.querySelector<HTMLButtonElement>(`[data-index="${i}"] button`)!.click();
  await settle();
  expect(root.textContent).toContain('только одну замену');
  expect(button('Сохранить решения').disabled).toBe(true);
});
