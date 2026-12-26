import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { BRIDGE, Command, Message, RecheckAnswer, SceneSource } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { Profiles } from '../../models/profiles';
import { Plot } from '../plot';

const text = { model: 'text', baseUrl: 'http://localhost:9000/v1', context: 32768, reasoning: 'low' } as const;
const video = { ...text, model: 'video' };
const key = { inputRevision: 'input', transcriptId: 't', dialogueId: 'd', mode: 'multimodal' } as const;
const source: SceneSource = {
  ...key, title: 'Речь', streamIndex: 1, revision: 'r', bundleId: 'b', eventCount: 2,
};
const events = [
  { eventId: 'e1', text: 'Нашла письмо.', segmentIds: [], frames: [{ frameId: 'a', timeMs: 1200 }] },
  { eventId: 'e2', text: 'Признание.', segmentIds: ['s'] },
];
const analysis = {
  dialogueId: 'd', analysisId: 'v', edited: true, elapsedMs: 100,
  scenes: events.map(e => ({ title: e.text, summary: e.text, importance: 'high',
    blocks: [{ text: e.text, eventIds: [e.eventId] }] })),
};
const phase = { status: 'present', text: 'Поиск', sceneIds: [1], segmentIds: [] };
const check = { continuityId: 'c', continuityModels: { states: text }, elapsedMs: 3100 };
const report = {
  ...check, analysisId: 'v', narrativeId: 'n',
  histories: [{ name: 'Ира', warnings: [{ text: 'Уже знала?', sceneIds: [1, 2] }], changes: [] }],
  arcs: [{ thread: 1, setup: phase, development: phase,
    outcome: { status: 'gap', text: 'Эпилог', sceneIds: [], segmentIds: ['s'] } }],
};
const summary = { eventId: 'e1', recheckId: 'q', question: 'Кто знал?', visual: false, target: text, elapsedMs: 800 };
const result: RecheckAnswer = {
  ...summary, status: 'uncertain', answer: 'Неясно.', segmentIds: ['s'], eventIds: ['e2'], sceneIds: [],
  frameIds: [], frames: [], startMs: 1000, endMs: 2400, speaker: 'За кадром', addressee: 'Ира',
  subject: 'Письмо', actor: 'Сестра', knowledge: 'Лишь подозревала', level: '',
  correction: '', alternatives: ['Знала раньше'],
};
const run = { type: 'event', stage: 'recheck', runId: 'run' } as const;

async function setup(withReport = false, defer: Command['method'][] = []) {
  let send!: (message: Message) => void;
  const commands: Command[] = [];
  const calls = (method: Command['method']) => commands.filter(c => c.method === method);
  const reply = (cmd: Command, result: object) => send({ type: 'response', requestId: cmd.requestId, result });
  const bridge = testBridge((cmd, emit) => {
    send = emit;
    commands.push(cmd);
    if (defer.includes(cmd.method)) return;
    const respond = (data: object) => reply(cmd, data);
    switch (cmd.method) {
      case 'sceneSources': return respond({ sources: [{ ...source, variants: withReport ? [{
        analysisId: 'v', sceneModels: { blocks: text }, edited: true, elapsedMs: 100, sceneCount: 2, blockCount: 2,
        narratives: [{ narrativeId: 'n', storyModels: { recap: text }, elapsedMs: 200, threadCount: 1,
          recapCount: 1, checks: [check] }],
      }] : [] }, { ...source, dialogueId: 'fixed', originalId: 'd' }] });
      case 'transcript': return respond({ transcript: { ...cmd.params, segments: [
        { segmentId: 's', startMs: 2300, endMs: 2400, text: 'Теперь знаю.' },
      ] } });
      case 'dialogue': return respond({ dialogue: { ...cmd.params, events, lines: [] } });
      case 'scenes': return respond({ analysis: withReport && cmd.params.dialogueId === 'd' ? analysis : null });
      case 'narrative': return respond({ result: { ...cmd.params, narrativeId: 'n', threads: [phase],
        links: [], plan: [phase], recap: [phase], elapsedMs: 200 } });
      case 'continuity': return respond({ result: report });
      case 'rechecks': return respond({ items: cmd.params.continuityId || !withReport ? [summary] : [] });
      case 'generateRecheck': return respond({ runId: run.runId });
      case 'stop': return respond({ accepted: true });
    }
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  TestBed.inject(Profiles).assignments.set({ audit: text, events: video, blocks: text, recap: text, states: text });
  const fixture = TestBed.createComponent(Plot);
  fixture.componentRef.setInput('revision', 'input');
  const root: HTMLElement = fixture.nativeElement;
  const settle = async () => {
    fixture.detectChanges();
    await new Promise(resolve => setTimeout(resolve, 0));
    fixture.detectChanges();
  };
  const field = (selector: string) => root.querySelector<HTMLInputElement>(selector)!;
  const click = async (selector: string) => {
    expect(field(selector).disabled).toBe(false);
    field(selector).click();
    await settle();
  };
  const change = (selector: string, value: string) => {
    const input = field(selector);
    input.value = value;
    input.dispatchEvent(new Event(input.tagName === 'SELECT' ? 'change' : 'input'));
    fixture.detectChanges();
  };
  await settle();
  return { root, click, field, change, calls, reply, settle, emit: (m: Message) => send(m) };
}

// @verifies REQ-REV-001
// @verifies REQ-REV-004
it('требует выбрать сцену замечания, но не ограничивает выбор по фразам эпилога; находит ответ после открытия отчёта', async () => {
  const { root, click, field, change, calls, reply, settle } = await setup(true);
  await click('app-continuity .toggle');
  await click('.warning .ask');
  expect(field('.event-choice').disabled).toBe(true);
  change('.episode', '2');
  expect([...root.querySelectorAll<HTMLOptionElement>('.event-choice option')].map(e => e.value)).toEqual(['', 'e2']);
  change('.event-choice', 'e2');
  expect(field('app-recheck article').textContent).toContain('00:00:02.300 — 00:00:02.400');
  await click('app-continuity article:last-child p:last-of-type .ask');
  expect(root.querySelector('.episode')).toBeNull();
  change('.event-choice', 'e1');
  expect(field('app-recheck article').textContent).toContain('Нашла письмо.');
  await click('app-continuity .toggle');
  expect(root.querySelector('app-recheck .saved')).toBeNull();
  await click('app-continuity .toggle');
  await click('app-recheck .saved');
  expect(calls('recheck')[0].params).toEqual({ ...key, analysisId: 'v', sceneModels: { blocks: text },
    narrativeId: 'n', storyModels: { recap: text }, continuityId: 'c', continuityModels: check.continuityModels, recheckId: 'q' });
  reply(calls('recheck')[0], { result: { ...result, sceneIds: [2] } });
  await settle();
  await click('.answer button');
  expect(document.activeElement?.id).toBe('scene-2');
  expect(calls('generateRecheck')).toHaveLength(0);
});

// @verifies REQ-REV-002
// @verifies REQ-REV-003
it('до разбора задаёт вопрос по тексту и повторяет с кадрами без смены события', async () => {
  const { click, field, change, calls, reply, settle, emit } = await setup();
  await click('app-recheck .toggle');
  change('.event-choice', 'e1');
  expect(field('app-recheck article').textContent).toContain('00:00:01.200');
  change('app-recheck input', 'Кто знал?');
  await click('app-recheck .primary');
  const params = { ...key, eventId: 'e1', question: summary.question, visual: false, target: text };
  expect(calls('generateRecheck')[0].params).toEqual(params);
  for (const selector of ['.sources button', '.variants button', 'app-audit .toggle', '.event-choice']) {
    expect(field(selector).disabled).toBe(true);
  }
  emit({ ...run, event: 'recheckReady', recheckId: 'q' });
  await settle();
  expect(field('.sources button').disabled).toBe(true);
  reply(calls('recheck')[0], { result });
  await settle();
  expect(field('.answer').textContent).toMatch(/Вопрос открыт.*За кадром.*Ира.*Письмо.*Сестра.*Лишь подозревала.*Знала раньше.*Признание.*Теперь знаю/s);
  expect(field('.answer').textContent).not.toContain('Предложение');
  await click('app-recheck input[type=checkbox]');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[1].params).toEqual({ ...params, visual: true, target: video });
  emit({ ...run, event: 'recheckReady', recheckId: 'v' });
  await settle();
  reply(calls('recheck')[1], { result: { ...result, visual: true, target: video, recheckId: 'v', frameIds: ['b'],
    status: 'conflict', answer: 'Письмо было закрыто.', level: 'Событие', correction: 'Уточнить время',
    frames: [{ frameId: 'a', timeMs: 1200, original: true, png: 'QQ==' },
      { frameId: 'b', timeMs: 1300, original: false, png: 'Qg==' }] } });
  await settle();
  expect(field('.answer').textContent).toMatch(/Противоречие.*Уровень ошибки: Событие.*Предложение: Уточнить время/s);
  expect(field('.frames').textContent).toMatch(/Опорный.*00:00:01.200.*Новый.*00:00:01.300.*Ссылка в ответе/s);
  expect(field('figure:last-child img').src).toBe('data:image/png;base64,Qg==');
});

// @verifies REQ-REV-004
it('после появления разбора и пересказа открывает ранние ответы и возвращает полный контекст из замечания', async () => {
  const { click, field, change, calls, reply, settle, root } = await setup(true, ['rechecks']);
  await click('app-recheck .toggle');
  const scenes = { ...key, analysisId: 'v', sceneModels: { blocks: text } };
  const story = { ...scenes, narrativeId: 'n', storyModels: { recap: text } };
  expect(calls('rechecks')[0].params).toEqual(story);
  expect(field('.scope').value).toBe('2');
  await click('app-continuity .toggle');
  const full = { ...story, continuityId: 'c', continuityModels: check.continuityModels };
  expect(calls('rechecks').at(-1)?.params).toEqual(full);
  for (const [level, params] of [['0', key], ['1', scenes]] as const) {
    change('.scope', level);
    await settle();
    expect(root.querySelector('.answer')).toBeNull();
    const list = calls('rechecks').at(-1)!;
    expect(list.params).toEqual(params);
    const item = { ...summary, recheckId: `q${level}`, question: `Вопрос ${level}` };
    reply(list, { items: [item] });
    reply(calls('rechecks')[Number(level)], { items: [] });
    await settle();
    await click('app-recheck .saved');
    const read = calls('recheck').at(-1)!;
    expect(read.params).toEqual({ ...params, recheckId: item.recheckId });
    reply(read, { result: { ...result, ...item } });
    await settle();
    expect(field('.answer').textContent).toContain(item.question);
  }
  await click('.warning .ask');
  expect(field('.scope').value).toBe('3');
  expect(calls('rechecks').at(-1)?.params).toEqual(full);
  expect(root.querySelector('.answer')).toBeNull();
  expect(calls('generateRecheck')).toHaveLength(0);
});

// @verifies REQ-REV-004
it('перед первым запуском дожидается старых вопросов и сохраняет их рядом с новым ответом', async () => {
  const { click, field, change, calls, reply, settle, emit, root } = await setup(false, ['rechecks']);
  await click('app-recheck .toggle');
  change('.event-choice', 'e1');
  change('app-recheck input', 'Новый вопрос?');
  expect(field('app-recheck .primary').disabled).toBe(true);
  reply(calls('rechecks')[0], { items: [summary] });
  await settle();
  await click('app-recheck .primary');
  expect(field('.scope').disabled).toBe(true);
  emit({ ...run, event: 'recheckReady', recheckId: 'new' });
  await settle();
  reply(calls('recheck')[0], { result: { ...result, question: 'Новый вопрос?', recheckId: 'new' } });
  await settle();
  const saved = [...root.querySelectorAll('app-recheck .saved')];
  expect(saved).toHaveLength(2);
  expect(saved[0].textContent).toContain('Новый вопрос?');
  expect(saved[1].textContent).toContain(summary.question);
});

// @verifies REQ-REV-001
it('блокирует вопрос у исходного события, пока читается пересказ или отчёт', async () => {
  const { click, field, calls, reply, settle, root } = await setup(true, ['narrative', 'continuity']);
  root.querySelector<HTMLElement>('.card details:nth-of-type(2) summary')!.click();
  await settle();
  root.querySelector<HTMLElement>('.card article summary')!.click();
  await settle();
  expect(field('.event button').disabled).toBe(true);
  reply(calls('narrative')[0], { result: { analysisId: 'v', narrativeId: 'n', threads: [phase],
    links: [], plan: [phase], recap: [phase], elapsedMs: 200 } });
  await settle();
  expect(field('.event button').disabled).toBe(false);
  await click('app-continuity .toggle');
  expect(field('.event button').disabled).toBe(true);
  reply(calls('continuity')[0], { result: report });
  await settle();
  await click('.event button');
  expect(field('.event-choice').value).toBe('e1');
});

// @verifies REQ-REV-004
it('не подменяет ответ после остановки, смены варианта или несовпадения события', async () => {
  const { root, click, field, calls, reply, settle, emit } = await setup();
  await click('app-recheck .toggle');
  await click('app-recheck .saved');
  reply(calls('recheck')[0], { result });
  await settle();
  await click('app-recheck .primary');
  await click('app-recheck .stop');
  expect(calls('stop')[0].params).toEqual({ runId: run.runId });
  emit({ ...run, event: 'stopped' });
  emit({ ...run, event: 'recheckReady', recheckId: 'late' });
  await settle();
  expect(calls('recheck')).toHaveLength(1);
  expect(field('.answer').textContent).toContain('Неясно.');
  await click('app-recheck .saved');
  await click('.sources button:last-child');
  reply(calls('recheck')[1], { result });
  await settle();
  expect(root.querySelector('.answer')).toBeNull();
  await click('app-recheck .toggle');
  await click('app-recheck .saved');
  expect(calls('recheck')[2].params).toEqual({ ...key, dialogueId: 'fixed', recheckId: 'q' });
  reply(calls('recheck')[2], { result: { ...result, eventId: 'e2' } });
  await settle();
  expect(root.querySelector('.answer')).toBeNull();
  expect(field('app-recheck [role=alert]').textContent).toContain('не соответствует');
});

// @verifies REQ-REV-004
it('не теряет правку сцены при позднем чтении и не запускает проверку по несохранённому разбору', async () => {
  const { root, click, field, change, calls, reply, settle } = await setup(true);
  await click('app-continuity .toggle');
  await click('app-recheck .toggle');
  await click('app-recheck .saved');
  root.querySelector<HTMLElement>('.card summary')!.click();
  await settle();
  change('.card input', 'Моя правка');
  reply(calls('recheck')[0], { result });
  await settle();
  expect(field('.card input').value).toBe('Моя правка');
  expect(field('.sources button').disabled).toBe(true);
  expect(root.querySelector('app-recheck')).toBeNull();
  expect(calls('saveScenes')).toHaveLength(0);
  expect(calls('generateRecheck')).toHaveLength(0);
});
