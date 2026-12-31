import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Project, SceneAnalysis, SceneSource } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

afterEach(() => vi.unstubAllGlobals());

const project: Project = {
  path: 'D:\\Проект', name: 'Серия', film: 'film.mkv', inputRevision: 'input', csv: '', voiceDir: '',
  mode: 'narration', radiusSeconds: 15, readingSpeed: 15, lineLimit: 42, audioStream: null,
  allowSilent: false, unavailable: [], cache: { bytes: 42, errors: [] }, warning: '',
};
const model = { bundleId: 'asr', revision: 'r1', streamIndex: 7, transcriptId: 'speech' };
const source: SceneSource = {
  ...model, title: 'Речь', dialogueId: 'cast', mode: 'characters', eventCount: 3,
};
const plain: SceneSource = { ...source, dialogueId: 'plain', mode: 'dialogue', eventCount: 1 };
const key = { inputRevision: 'input', transcriptId: 'speech', dialogueId: 'cast', mode: 'characters' };
const events = [
  { eventId: 'e1', segmentIds: ['s'], text: 'Приветствие.' },
  { eventId: 'e2', segmentIds: [], text: 'Взмах.', frames: [{ frameId: 'f', timeMs: 1200 }],
    characters: [{ name: 'Маша', id: 'p' }] },
  { eventId: 'e3', segmentIds: [], text: 'Уход.', frames: [{ frameId: 'g', timeMs: 2300 }] },
];
const analysis: SceneAnalysis = {
  dialogueId: 'cast', analysisId: 'v1', edited: true, elapsedMs: 500,
  scenes: [{ title: 'Встреча', summary: 'Общий пересказ', importance: 'medium',
    blocks: [{ text: 'Начало', eventIds: ['e1', 'e2'] }, { text: 'Финал', eventIds: ['e3'] }] }],
};

async function setup(sources = [plain, source], chronology = events, versions: Record<string, object> = {},
  phrase = 'Добрый день!', later?: string) {
  const confirm = vi.fn(() => true);
  vi.stubGlobal('confirm', confirm);
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const calls = (method: Command['method']) => commands.filter(c => c.method === method);
  const reply = (command: Command, result: object) =>
    send({ type: 'response', requestId: command.requestId, result });
  const bridge = testBridge((cmd, emit) => {
    send = emit;
    commands.push(cmd);
    if (cmd.method === 'sceneSources') reply(cmd, { sources });
    if (cmd.method === 'transcript') reply(cmd, { transcript: { ...model, title: 'Речь',
      segments: [{ segmentId: 's', text: phrase, startMs: 25, endMs: 330 },
        ...(later ? [{ segmentId: 's2', text: later, startMs: 340, endMs: 680 }] : [])] } });
    if (cmd.method === 'dialogue') reply(cmd, { dialogue: { ...cmd.params, lines: [], castId: 'c',
      ...(cmd.params.models ? { elapsedMs: 13500 } : {}),
      events: cmd.params.mode === 'characters' ? chronology : events.slice(0, 1),
      ...versions[cmd.params.dialogueId!] } });
    if (cmd.method === 'generateScenes') reply(cmd, { runId: `r${calls('generateScenes').length}` });
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const app = fixture.componentInstance;
  app.ready.set(true);
  app.restore(project);
  const root: HTMLElement = fixture.nativeElement;
  const settle = async () => {
    fixture.detectChanges();
    await new Promise(resolve => setTimeout(resolve, 0));
    fixture.detectChanges();
  };
  const button = (text: string) => Array.from(root.querySelectorAll('button'))
    .find(b => b.textContent.trim() === text)!;
  const click = async (target: string | HTMLButtonElement) => {
    const b = typeof target === 'string' ? button(target) : target;
    expect(b.disabled).toBe(false);
    b.click();
    await settle();
  };
  const expand = async (label: string) => {
    Array.from(root.querySelectorAll('summary')).find(el => el.textContent.includes(label))!.click();
    await settle();
  };
  const change = (selector: string, value: string) => {
    const field = root.querySelector<HTMLInputElement>(selector)!;
    field.value = value;
    field.dispatchEvent(new Event(field.tagName === 'SELECT' ? 'change' : 'input'));
    fixture.detectChanges();
  };
  await settle();
  await click('Сюжет');
  return { root, calls, click, expand, change, button, reply, confirm, settle, emit: (m: Message) => send(m) };
}

const target = { baseUrl: 'http://localhost:9000/v1', model: 'alpha', context: 32768, reasoning: 'low' } as const;
const models = { events: target };
const sceneModels = { blocks: target };
const storyModels = { recap: target };

// @verifies REQ-FACT-008
it.each([false, true])('показывает автора и событие только с опорного кадра, признание: %s', async admission => {
  const text = admission ? 'Я отец Лены.' : 'Я знаю, что Виктор — отец Лены.';
  const chronology = [{ ...events[0], frames: [{ frameId: 'late', timeMs: 500 }] }, ...events.slice(1)];
  const { root, click, calls, reply, settle } = await setup([source], events, { cast: { events: chronology } }, text);
  reply(calls('scenes')[0], { analysis });
  await settle();
  const saved = { kind: 'draft', memoryId: 'm', insightId: 'd', target: null, elapsedMs: 42 };
  await click(root.querySelector<HTMLButtonElement>('app-insights .toggle')!);
  reply(calls('insights')[0], { items: [saved] });
  await settle();
  const unknown = { segmentId: 's', basis: 'unknown', characterId: '' };
  const speaker = { ...unknown, basis: 'direct', characterId: 'P1', frameIds: ['voice'], reason: 'По артикуляции' };
  const fact = { id: 'f1', text, kind: admission ? 'uncertain' : 'knowledge', important: true,
    certainty: admission ? 'admission' : 'reported',
    roles: { subject: admission ? 'Я' : 'Виктор', state: 'отец Лены' }, segmentIds: ['s'], eventIds: ['e1'],
    startMs: 25, endMs: 330, revealedMs: 330, knownBy: admission ? [] : ['я'],
    frames: [{ frameId: 'voice', timeMs: 500, segmentIds: ['s'], eventIds: [] },
      { frameId: 'late', timeMs: 500, segmentIds: [], eventIds: ['e1'] }],
    participants: { speaker, subject: admission ? speaker : { ...unknown, basis: 'phrase', characterId: 'P2' },
      actor: unknown, addressee: unknown },
    relation: { fromId: admission ? 'P1' : 'P2', toId: 'P3', predicate: 'отец', negated: false,
      holderId: 'P1', status: admission ? 'admission' : 'knowledge' },
    relationTarget: { ...unknown, basis: 'phrase', characterId: 'P3', quote: 'Лены' },
    knowledge: admission ? [] : [{ person: 'я', characterId: 'P1', kind: 'knowledge', sinceMs: 330 }] };
  for (const [i, [time, repeat]] of ([[500, true], [500, false], [0, false], [510, true]] as const).entries()) {
    const ref = { memoryId: 'm', factIds: ['f1', 'f2'] };
    const blocks = [{ ...ref, text, throughMs: 330, eventIds: [] },
      ...(repeat ? [{ ...ref, text, throughMs: time, eventIds: ['e1'] }] : []),
      { ...ref, text: 'Уход.', throughMs: 2300, factIds: [], eventIds: repeat ? ['e2', 'e3'] : ['e1', 'e2', 'e3'] }];
    const plan = blocks.map((b, n) => ({ ...b, sceneIds: [1], blockIds: [n + 1] }));
    await click(root.querySelector<HTMLButtonElement>('[data-kind=draft]')!);
    reply(calls('insight')[i], { result: { ...saved,
      ...(time ? { storyDigest: 'new' } : {}),
      facts: [{ ...fact, ...(time ? { knowledgeEvidenceMs: time } : {}) },
        { ...fact, id: 'f2', relation: undefined, relationTarget: undefined, knownBy: ['я'],
          kind: 'knowledge', knowledge: [{ person: 'я', characterId: 'P1', kind: 'knowledge', sinceMs: time || 330 }] }],
      scenes: [{ ...analysis.scenes[0], ...ref, blocks, throughMs: 2300 }],
      threads: [{ ...ref, throughMs: 2300, sceneIds: [1], title: 'Семья', text }],
      links: [], plan, recap: plan } });
    await settle();
    if (time && (!repeat || time !== 500)) expect(root.textContent).toContain('Анализ не соответствует источникам');
    else {
      const details = root.querySelectorAll('app-insights details.evidence');
      expect(details).toHaveLength(blocks.length);
      if (!time) {
        expect(details[0].textContent).toContain('P1');
        expect(details[0].querySelectorAll('button.ask')).toHaveLength(1);
        continue;
      }
      const [early, late] = Array.from(details);
      expect(early.textContent).toContain(text);
      expect(early.textContent).not.toMatch(/P1|По артикуляции|Кадр voice|Кадр late|Знание|событии e1/);
      expect(early.querySelector('.relation')).toBeNull();
      expect(early.querySelectorAll('button.ask')).toHaveLength(0);
      expect(late.querySelector('.relation')?.textContent).toContain(
        `${admission ? 'Признание' : 'Узнавание'}: P1 · с 00:00:00.500`);
      expect(late.textContent).toContain('По артикуляции');
      expect(late.textContent).toContain('Кадр voice');
      expect(late.textContent).toContain('Знание · я P1 · с 00:00:00.500');
      expect(late.textContent).not.toContain('P1 · с 00:00:00.330');
      expect(late.querySelectorAll('button.ask')).toHaveLength(2);
    }
  }
});

// @verifies REQ-FACT-001
it('показывает направление, источник и момент подозрения, отвергает подмену участника или цитаты', async () => {
  const text = 'Я подозреваю, что Виктор — отец Лены.';
  const { root, click, calls, reply, settle } = await setup([source], events, {}, text);
  reply(calls('scenes')[0], { analysis });
  await settle();
  const saved = { kind: 'facts', insightId: 'm', target: null, elapsedMs: 42 };
  await click(root.querySelector<HTMLButtonElement>('app-insights .toggle')!);
  reply(calls('insights')[0], { items: [saved] });
  await settle();
  const unknown = { segmentId: 's', basis: 'unknown', characterId: '' };
  const fact = { id: 'fact1', text, kind: 'suspicion', certainty: 'uncertain', important: true,
    segmentIds: ['s'], eventIds: ['e1'], startMs: 25, endMs: 330, revealedMs: 330,
    roles: { subject: 'Виктор', state: 'отец Лены' }, frames: [], knownBy: ['я'],
    participants: { speaker: { ...unknown, basis: 'direct', characterId: 'P1' },
      subject: { ...unknown, basis: 'phrase', characterId: 'P2' }, actor: unknown, addressee: unknown },
    knowledge: [{ person: 'я', characterId: 'P1', kind: 'suspicion', sinceMs: 330 }] };
  const variants = [['P1', 'P3', 'Лены'], ['P3', 'P3', 'Лены'], ['P1', 'P4', 'Лены'], ['P1', 'P3', 'Елены']];
  for (const [i, [holderId, toId, quote]] of variants.entries()) {
    await click(root.querySelector<HTMLButtonElement>('[data-kind=facts]')!);
    const relation = { fromId: 'P2', toId, predicate: 'отец', negated: false, holderId, status: 'suspicion' };
    const relationTarget = { ...unknown, basis: 'phrase', characterId: 'P3', quote };
    reply(calls('insight')[i], { result: { ...saved, facts: [{ ...fact, relation, relationTarget }] } });
    await settle();
    if (!i) {
      expect(root.querySelector('.relation')?.textContent).toBe('P2 → P3 · отец · Подозрение: P1 · с 00:00:00.330 · s');
      expect(root.querySelector('app-insights article')?.textContent).toContain(text);
    } else expect(root.textContent).toContain('Анализ не соответствует источникам');
  }
});

// @verifies REQ-CAST-010
// @verifies REQ-GEN-013
it('показывает сохранённый способ в исходном событии и не переносит его в другую версию с теми же ID', async () => {
  const row = { segmentId: 's', text: 'Добрый день!', startMs: 25, endMs: 330, basis: 'profile',
    faceId: 'p7', name: 'Ира', reason: 'Совпал профиль.', frameIds: ['check1'] };
  const version = (text: string) => ({ voiceModel: 'tracks', streamIndex: 7,
    events: events.map(e => ({ ...e, speakers: e.segmentIds.length ? [{ ...row, text }] : [],
      roles: { subject: [], addressee: [],
        speaker: e.segmentIds.length ? [{ sourceId: 's', basis: 'profile', faceId: 'p7',
          name: 'Ира', quote: '', confirmed: false }] : [],
        actor: e.eventId === 'e2' ? [{ sourceId: 'f', basis: 'frame', faceId: 'p',
          name: 'Маша', quote: '', confirmed: false }] : [] } })) });
  const { root, click, calls, expand, reply, settle } = await setup(
    [source, { ...source, dialogueId: 'old' }, { ...source, dialogueId: 'bad' }], events,
    { cast: version(row.text), bad: version('Подмена') });
  const open = async (index: number, dialogueId: string) => {
    reply(calls('scenes')[index], { analysis: { ...analysis, dialogueId } });
    await settle();
    await expand('Смысловые блоки');
    await expand('Исходные события');
  };
  await open(0, 'cast');
  // @verifies REQ-CAST-012
  const roles = root.querySelectorAll('.event app-event-roles');
  expect(roles[0].textContent).toContain('s · предположение по профилю · Ира · p7');
  expect(roles[1].textContent).toContain('f · предположение по кадру · Маша · p');
  const phrase = root.querySelector('.event blockquote')!;
  for (const text of ['s · 00:00:00.025 — 00:00:00.330', row.text, 'Предположение по профилю',
    'Ира · p7', row.reason, 'WeSpeaker + TalkNet', 'Кадры проверки речи: check1']) {
    expect(phrase.textContent).toContain(text);
  }
  const buttons = root.querySelectorAll<HTMLButtonElement>('.sources button');
  await click(buttons[1]);
  await open(1, 'old');
  expect(root.querySelector('app-event-roles')).toBeNull();
  expect(root.querySelector('.event blockquote')?.textContent).toContain(row.text);
  expect(root.textContent).not.toContain('Ира · p7');
  await click(buttons[2]);
  reply(calls('scenes')[2], { analysis: null });
  await settle();
  expect(root.textContent).toContain('Источники речи не совпадают');
  expect(root.querySelector('.card')).toBeNull();
  expect(calls('generateInsight')).toHaveLength(0);
  expect(calls('generateDialogue')).toHaveLength(0);
});

// @verifies REQ-AUDIT-004
it('не смешивает поздние проверки и исправленные источники, защищает решения от ухода', async () => {
  const corrected = { ...plain, dialogueId: 'fixed', originalId: 'plain', auditModels: { audit: target } };
  const { root, calls, click, button, reply, settle, change } = await setup([corrected, plain, source]);
  const sources = root.querySelectorAll<HTMLButtonElement>('.sources button');
  const open = () => click(root.querySelector<HTMLButtonElement>('app-audit .toggle')!);
  const result = (dialogueId: string) => ({ gaps: [], report: {
    dialogueId, auditId: 'a', decisions: [], correctedId: null, elapsedMs: 200,
    rows: [{ segmentIds: ['s'], eventIds: [], status: 'missing', fact: `Факт ${dialogueId}`, text: 'Привет.' }],
  } });
  reply(calls('scenes')[0], { analysis });
  await settle();
  expect(calls('audit')).toHaveLength(0);
  await open();
  await click(sources[1]);
  reply(calls('scenes')[1], { analysis: null });
  await settle();
  await open();
  reply(calls('audit')[1], result('plain'));
  reply(calls('audit')[0], result('cast'));
  await settle();
  expect(root.textContent).toContain('Факт plain');
  expect(root.textContent).not.toContain('Факт cast');
  change('app-audit textarea', 'Свой текст');
  await open();
  expect(root.textContent).toContain('Несохранённые решения');
  expect(sources[0].disabled).toBe(true);
  for (const label of ['Модели', 'Материалы', 'Обновить список', 'Разобрать на сцены']) expect(button(label).disabled).toBe(true);
  const leaving = new Event('beforeunload', { cancelable: true });
  window.dispatchEvent(leaving);
  expect(leaving.defaultPrevented).toBe(true);
  await open();
  expect(root.querySelector<HTMLTextAreaElement>('app-audit textarea')!.value).toBe('Свой текст');
  await click('Отменить правки');
  expect(sources[0].textContent).toContain('Исправленная · fixed · alpha');
  await click(sources[0]);
  reply(calls('scenes')[2], { analysis: null });
  await settle();
  expect(root.querySelector('app-audit')).toBeNull();
  expect(calls('audit')).toHaveLength(2);
  await click('Разобрать на сцены');
  expect(calls('generateScenes')[0].params).toEqual({ ...key, dialogueId: 'fixed', mode: 'dialogue', analysisId: null });
});
const story = {
  analysisId: 'v1', narrativeId: 'n1', elapsedMs: 1200,
  threads: [{ title: 'Друзья', text: 'Встречаются.', sceneIds: [1] }],
  links: [], plan: [{ text: 'Вход', sceneIds: [1] }], recap: [{ text: 'Они встретились.', sceneIds: [1] }],
};
const comparison: SceneSource = {
  ...source, models, variants: [
    { analysisId: 'local', sceneModels: {}, edited: false, elapsedMs: 100, sceneCount: 1, blockCount: 1, narratives: [] },
    { analysisId: 'v1', sceneModels, edited: true, elapsedMs: 500, sceneCount: 1, blockCount: 2, narratives: [
      { narrativeId: 'n1', storyModels: {}, elapsedMs: 1200, threadCount: 1, recapCount: 1 },
      { narrativeId: 'n2', storyModels, elapsedMs: 2000, threadCount: 1, recapCount: 1 },
    ] },
  ],
};

// @verifies REQ-FACT-007
it('не восстанавливает позднее событие по фразе или сцене проверяемой строки, читает старый отчёт', async () => {
  const phrase = 'Я подозреваю, что Виктор — отец Лены.';
  const admission = 'Виктор признал отцовство.';
  const variant = { ...comparison.variants![1], sceneModels: {} };
  const chronology = [{ eventId: 'e1', segmentIds: ['s', 's2'], text: admission }, ...events.slice(1)];
  const { root, click, calls, reply, settle } = await setup(
    [{ ...source, variants: [variant] }], chronology, {}, phrase, 'Я отец Лены.');
  reply(calls('scenes')[0], { analysis });
  await settle();
  reply(calls('narrative')[0], { result: story });
  await settle();
  const saved = { kind: 'review', memoryId: 'm', insightId: 'r', target: null, elapsedMs: 1 };
  await click(root.querySelector<HTMLButtonElement>('app-insights .toggle')!);
  reply(calls('insights')[0], { items: [saved] });
  await settle();
  await click(root.querySelector<HTMLButtonElement>('[data-kind=review]')!);
  const row = { paragraph: 1, sentence: 1, claim: 'Игорь подозревает, что Виктор — отец Лены.',
    status: 'confirmed', text: phrase, reason: 'Подозрение', correction: '', factIds: ['fact1'],
    segmentIds: ['s'], eventIds: [], sceneIds: [1] };
  reply(calls('insight')[0], { result: { ...saved, rows: [
    { ...row, claimId: 'early' }, { ...row, claimId: 'scene', segmentIds: [] }, row,
  ] } });
  await settle();
  const articles = root.querySelectorAll('app-insights article');
  expect(articles).toHaveLength(3);
  expect(articles[0].textContent).toContain('s · 00:00:00.025');
  for (const article of [articles[0], articles[1]]) {
    expect(article.textContent).not.toContain(admission);
    expect(article.querySelector('.ask')?.textContent).toContain('Выбрать событие');
  }
  expect(articles[2].querySelector('.ask')?.textContent).toContain(admission);
});

const phase = { status: 'present', text: 'Встреча', sceneIds: [1], segmentIds: [] };
const report = {
  analysisId: 'v1', narrativeId: 'n1', continuityId: 'c1', elapsedMs: 3700,
  histories: [{ name: 'Ира', warnings: [{ text: 'Откуда она знает?', sceneIds: [1] }],
    changes: ['belief', 'plan', 'motive', 'fact', 'knowledge'].map(kind => ({ scene: 1, kind, text: kind })) }],
  arcs: [{ thread: 1, setup: phase, development: { ...phase, status: 'uncertain' },
    outcome: { status: 'gap', text: 'Не учли приветствие', sceneIds: [], segmentIds: ['s'] } }],
};

async function openChecks(saved = true) {
  const checks = saved ? [
    { continuityId: 'c1', continuityModels: {}, elapsedMs: 3700 },
    { continuityId: 'c2', continuityModels: { states: target }, elapsedMs: 100 },
  ] : undefined;
  const variant = comparison.variants![1];
  const ui = await setup([plain, { ...source, variants: [{ ...variant, sceneModels: {},
    narratives: variant.narratives.map(n => ({ ...n, checks })) }] }]);
  ui.reply(ui.calls('scenes')[0], { analysis });
  await ui.settle();
  ui.reply(ui.calls('narrative')[0], { result: story });
  await ui.settle();
  const toggle = () => ui.click(ui.root.querySelector<HTMLButtonElement>('app-continuity .toggle')!);
  const checksUI = () => ui.root.querySelectorAll<HTMLButtonElement>('.checks button');
  expect(ui.calls('continuity')).toHaveLength(0);
  await toggle();
  return { ...ui, toggle, checksUI };
}

// @verifies REQ-PLT-003
// @verifies REQ-PLT-004
it('показывает историю, предупреждение и пропуск с фразой, переходит к сцене', async () => {
  const { root, calls, reply, click, settle, toggle } = await openChecks();
  reply(calls('continuity')[0], { result: report });
  await settle();
  const panel = root.querySelector('app-continuity')!;
  expect(panel.textContent).toMatch(/Ира.*Откуда она знает.*Предположение: belief.*План: plan.*Мотив: motive.*Факт: fact.*Знание: knowledge/s);
  expect(panel.textContent).toMatch(/Друзья.*Завязка · Есть в сценах.*Развитие · Неясно.*Развязка · Возможный пропуск/s);
  expect(panel.querySelector('blockquote')?.textContent).toContain('00:00:00.025 — 00:00:00.330');
  expect(panel.querySelector('blockquote')?.textContent).toContain('Добрый день!');
  await click(panel.querySelector<HTMLButtonElement>('article:last-child button')!);
  expect(document.activeElement?.id).toBe('scene-1');
  await toggle();
  expect(panel.textContent).toContain('Возможных пропусков: 1 · Предупреждений: 1');
  expect(panel.querySelector('article')).toBeNull();
});

// @verifies REQ-LLM-003
// @verifies REQ-PLT-005
it('открывает проверки без генерации, игнорирует поздние ответы после смены варианта, пересказа и источника', async () => {
  const { checksUI, root, calls, reply, click, settle, toggle } = await openChecks();
  await click(checksUI()[1]);
  expect(calls('continuity')[1].params).toEqual({ ...key, analysisId: 'v1', narrativeId: 'n1', continuityModels: { states: target } });
  reply(calls('continuity')[1], { result: { ...report, continuityId: 'c2', histories: [], elapsedMs: 100,
    arcs: [{ ...report.arcs[0], outcome: { ...phase, status: 'open', text: 'Встретятся ли снова?' } }] } });
  reply(calls('continuity')[0], { result: report });
  await settle();
  expect(root.textContent).toContain('Открытый финал');
  expect(root.textContent).toContain('0.1 с · Персонажей: 0 · Линий: 1');
  expect(root.textContent).not.toContain('Откуда она знает');
  await click(checksUI()[0]);
  await click(root.querySelectorAll<HTMLButtonElement>('[aria-label="Варианты пересказа"] button')[1]);
  reply(calls('narrative')[1], { result: { ...story, narrativeId: 'n2' } });
  await settle();
  await toggle();
  reply(calls('continuity')[2], { result: report });
  await settle();
  expect(root.textContent).not.toContain('Откуда она знает');
  await click(root.querySelector<HTMLButtonElement>('.sources button')!);
  reply(calls('continuity')[3], { result: { ...report, narrativeId: 'n2' } });
  await settle();
  expect(root.querySelector('app-continuity')).toBeNull();
  expect(calls('generateContinuity')).toHaveLength(0);
});

// @verifies REQ-PLT-005
it('блокирует правки и другие операции до остановки или чтения готового отчёта', async () => {
  const { root, calls, reply, click, button, settle, emit, expand, checksUI } = await openChecks(false);
  const start = 'Проверить персонажей и линии';
  const run = { type: 'event', stage: 'continuity', runId: 'check' } as const;
  await expand('Изменить сцену');
  await click(start);
  expect(calls('generateContinuity')[0].params).toEqual({ ...key, analysisId: 'v1', narrativeId: 'n1' });
  reply(calls('generateContinuity')[0], { runId: run.runId });
  emit({ ...run, event: 'progress', current: 1, total: 3 });
  await settle();
  expect(root.textContent).toContain('Проверка персонажей и линий · 1 из 3');
  expect(root.querySelector<HTMLInputElement>('.card input')!.disabled).toBe(true);
  expect(root.querySelector<HTMLButtonElement>('app-audit .toggle')!.disabled).toBe(true);
  for (const label of [start, 'Пересказать заново', 'Модели', 'Обновить список']) expect(button(label).disabled).toBe(true);
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: run.runId });
  reply(calls('stop')[0], { accepted: true });
  emit({ ...run, event: 'stopped' });
  await settle();
  expect(root.textContent).toContain('Проверка остановлена');
  await click(start);
  reply(calls('generateContinuity')[1], { runId: 'again' });
  emit({ ...run, event: 'continuityReady', continuityId: 'old' });
  emit({ ...run, runId: 'again', event: 'continuityReady', continuityId: 'c1' });
  await settle();
  expect(calls('continuity')).toHaveLength(1);
  expect(button('Модели').disabled).toBe(true);
  reply(calls('continuity')[0], { result: report });
  await settle();
  expect(button('Модели').disabled).toBe(false);
  expect(checksUI()[0].textContent).toContain('Сохранено · 3.7 с');
  expect(root.textContent).toContain('Откуда она знает');
  expect(button(start)).toBeUndefined();
});

// @verifies REQ-LLM-002
// @verifies REQ-PLT-005
it('передаёт оба назначения для исправленной хронологии и не публикует результат при ошибке', async () => {
  const continuityModels = { states: target, arcs: { ...target, model: 'beta' } };
  vi.stubGlobal('localStorage', { getItem: () => JSON.stringify({
    assignments: { ...sceneModels, ...storyModels, ...continuityModels }, editor: target,
  }) });
  const { root, click, calls, settle, reply, emit, button } = await setup([
    { ...comparison, originalId: 'original', auditModels: { audit: target } },
  ]);
  reply(calls('scenes')[0], { analysis });
  await settle();
  reply(calls('narrative')[0], { result: { ...story, narrativeId: 'n2' } });
  await settle();
  await click(root.querySelector<HTMLButtonElement>('app-continuity .toggle')!);
  await click('Проверить персонажей и линии');
  expect(calls('generateContinuity')[0].params).toEqual({
    ...key, models, sceneModels, analysisId: 'v1', storyModels, narrativeId: 'n2', continuityModels,
  });
  reply(calls('generateContinuity')[0], { runId: 'check' });
  emit({ type: 'event', stage: 'continuity', event: 'failed', runId: 'check',
    error: { code: 'offline', stage: 'continuity', message: 'Сервер недоступен' } });
  await settle();
  expect(root.textContent).toContain('Сервер недоступен');
  expect(root.textContent).toContain('Готовых проверок: 0');
  expect(root.textContent).toContain('Они встретились.');
  expect(button('Проверить персонажей и линии').disabled).toBe(false);
  expect(calls('continuity')).toHaveLength(0);
});

// @verifies REQ-PLT-005
it.each(['Сервер недоступен', 'Проверка остановлена'])('при выборе сохранённой проверки убирает только её прежнее сообщение: %s', async message => {
  vi.stubGlobal('localStorage', { getItem: () => JSON.stringify({ assignments: { arcs: target }, editor: target }) });
  const { root, click, calls, settle, reply, emit, checksUI } = await openChecks();
  await click('Проверить персонажей и линии');
  const error = { code: 'offline', stage: 'continuity', message };
  if (message === 'Сервер недоступен') {
    emit({ type: 'response', requestId: calls('generateContinuity')[0].requestId, error });
  } else {
    reply(calls('generateContinuity')[0], { runId: 'check' });
    emit({ type: 'event', stage: 'continuity', runId: 'check', event: 'stopped' });
  }
  await settle();
  expect(root.textContent).toContain(message);
  await click(checksUI()[0]);
  reply(calls('continuity')[0], { result: report });
  await settle();
  expect(root.textContent).toContain('Откуда она знает');
  expect(root.textContent).not.toContain(message);

  await click('Пересказать заново');
  emit({ type: 'response', requestId: calls('generateNarrative')[0].requestId,
    error: { ...error, stage: 'narrative', message: 'Не удалось создать пересказ' } });
  await settle();
  await click(checksUI()[1]);
  expect(root.textContent).toContain('Не удалось создать пересказ');
});

// @verifies REQ-PLT-005
it.each([{ narrativeId: 'n2' }, { analysisId: 'wrong' }, { continuityId: 'changed' },
  { arcs: [{ ...report.arcs[0], outcome: { ...phase, status: 'open', sceneIds: [] } }] },
  { arcs: [{ ...report.arcs[0], outcome: { ...phase, segmentIds: ['unknown'] } }] },
])('не показывает несогласованную проверку %j', async patch => {
  const { root, reply, calls, settle } = await openChecks();
  reply(calls('continuity')[0], { result: { ...report, ...patch } });
  await settle();
  expect(root.textContent).toContain('Проверка не соответствует пересказу');
  expect(root.textContent).not.toContain('Откуда она знает');
});

// @verifies REQ-AUDIT-004
it.each(['v2', 'v1'])('после сохранения решений перечитывает изменённые данные другого экземпляра: разбор %s', async analysisId => {
  const snapshot = (version: string, narrativeId: string, auditId: string): SceneSource => ({
    ...source, audits: [{ auditModels: {}, auditId }],
    variants: [{
      sceneModels: {}, analysisId: version, elapsedMs: 200, edited: false, blockCount: 2, sceneCount: 1,
      narratives: [{ narrativeId, storyModels: {}, elapsedMs: 100, threadCount: 1, recapCount: 1 }],
    }],
  });
  const sources = [snapshot('v1', 'n1', 'a1')];
  const { root, calls, click, reply, settle } = await setup(sources);
  reply(calls('scenes')[0], { analysis });
  await settle();
  reply(calls('narrative')[0], { result: story });
  await settle();
  expect(root.querySelector('.story')?.textContent).toContain('Они встретились.');
  await click(root.querySelector<HTMLButtonElement>('app-audit .toggle')!);
  const report = {
    dialogueId: 'cast', auditId: 'a1', decisions: [], correctedId: null, elapsedMs: 200,
    rows: [{ segmentIds: ['s'], eventIds: [], status: 'missing', fact: 'Приветствие', text: 'Привет.' }],
  };
  reply(calls('audit')[0], { gaps: [], report });
  await settle();
  await click('Отклонить');
  await click('Сохранить решения');
  sources[0] = snapshot(analysisId, 'n2', 'a2');
  reply(calls('saveAudit')[0], { report: { ...report, auditId: 'a2', decisions: [{ index: 0, action: 'reject' }] } });
  await settle();
  expect(root.querySelector('.story')).toBeNull();
  if (analysisId !== 'v1') {
    expect(root.querySelector('.card')).toBeNull();
    reply(calls('scenes')[1], { analysis: { ...analysis, analysisId, scenes: [{ ...analysis.scenes[0], title: 'Новая сцена' }] } });
    await settle();
    expect(root.querySelector('.card h2')?.textContent).toBe('Новая сцена');
  } else {
    expect(calls('scenes')).toHaveLength(1);
    expect(root.querySelector('.card h2')?.textContent).toBe('Встреча');
  }
  expect(calls('narrative')[1].params).toEqual({ ...key, analysisId });
  reply(calls('narrative')[1], { result: { ...story, analysisId, narrativeId: 'n2', recap: [{ text: 'Обновлено.', sceneIds: [1] }] } });
  await settle();
  expect(root.querySelector('.story')?.textContent).toContain('Обновлено.');
  expect(calls('audit')).toHaveLength(1);
});

// @verifies REQ-LLM-003
it('после возврата из моделей предлагает новый профиль и запускает именно его на старой хронологии', async () => {
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: vi.fn() });
  const { root, calls, click, reply, settle, change, expand, emit } = await setup([comparison]);
  await click('Модели');
  await expand('Локальный сервер');
  change('app-local-server .row:nth-of-type(2) input', 'new-model');
  change('app-local-server select', '65536');
  await click('Применить ко всем');
  await click('Проект');
  const next = { baseUrl: 'http://127.0.0.1:8080/v1', model: 'new-model', context: 65536, reasoning: 'default' };
  const params = { ...key, models, sceneModels: { blocks: next, scenes: next } };
  expect(calls('scenes')[1].params).toEqual(params);
  expect(root.querySelector('app-plot')?.textContent).toContain('Новый разбор · Блоки: new-model');
  reply(calls('scenes')[1], { analysis: null });
  reply(calls('scenes')[0], { analysis });
  await settle();
  await click('Разобрать на сцены');
  expect(calls('generateScenes')[0].params).toEqual({ ...params, analysisId: null });
  emit({ type: 'event', stage: 'scenes', event: 'scenesReady', analysisId: 'v3', runId: 'r1' });
  await settle();
  reply(calls('scenes')[2], { analysis: { ...analysis, analysisId: 'v3' } });
  await settle();
  await click('Создать пересказ');
  expect(calls('generateNarrative')[0].params).toEqual({
    ...params, analysisId: 'v3', storyModels: { threads: next, plan: next, recap: next },
  });
});

// @verifies REQ-LLM-003
// @verifies REQ-PLT-001
it('сравнивает разборы и два пересказа без сервера, сохраняет правки только выбранного варианта', async () => {
  const { root, calls, click, reply, settle, expand, change } = await setup([comparison]);
  const variants = () => root.querySelectorAll<HTMLButtonElement>('[aria-label="Варианты разбора"] button');
  const narratives = () => root.querySelectorAll<HTMLButtonElement>('[aria-label="Варианты пересказа"] button');
  expect(root.querySelector('.sources')?.textContent).toContain('События: alpha');
  expect(variants()[1].textContent).toContain('0.5 с · Блоков: 2 · Сцен: 1');
  expect(calls('scenes')[0].params).toEqual({ ...key, models });
  await click(variants()[1]);
  expect(calls('dialogue')[1].params).toEqual({ ...key, models });
  expect(calls('scenes')[1].params).toEqual({ ...key, models, sceneModels });
  reply(calls('scenes')[1], { analysis });
  await settle();
  const params = { ...key, models, sceneModels, analysisId: 'v1' };
  expect(calls('narrative')[0].params).toEqual(params);
  await click(narratives()[1]);
  expect(calls('narrative')[1].params).toEqual({ ...params, storyModels });
  reply(calls('narrative')[1], { result: { ...story, narrativeId: 'n2', recap: [{ text: 'Второй текст.', sceneIds: [1] }] } });
  reply(calls('narrative')[0], { result: story });
  await settle();
  expect(root.textContent).toContain('Второй текст.');
  expect(root.textContent).not.toContain('Они встретились.');
  expect(root.textContent).toContain('Для пересказа: Сюжетные линии: Встроенная / План: Встроенная / Итоговый текст: alpha');
  await click(narratives()[0]);
  reply(calls('narrative')[2], { result: story });
  await settle();
  for (const text of ['Друзья', 'Встречаются.', 'Нет подтверждённых связей.', 'Вход', 'Они встретились.']) {
    expect(root.querySelector('.story')?.textContent).toContain(text);
  }
  await click('Сцена 1');
  expect(document.activeElement?.id).toBe('scene-1');
  await expand('Изменить сцену');
  change('.card input', 'Другая встреча');
  expect(variants()[0].disabled).toBe(true);
  expect(root.querySelector('.story')).toBeNull();
  await click('Сохранить сцены');
  expect(calls('saveScenes')[0].params).toMatchObject(params);
  reply(calls('saveScenes')[0], { analysis: { ...analysis, analysisId: 'v2' } });
  await settle();
  expect(narratives()).toHaveLength(1);
  expect(root.textContent).not.toContain('Они встретились.');
  await click('Разобрать заново');
  expect(calls('generateScenes')[0].params).toEqual({ ...params, analysisId: 'v2' });
  for (const method of ['localModels', 'probeModel', 'generateNarrative'] as const) expect(calls(method)).toHaveLength(0);
});

// @verifies REQ-PLT-001
// @verifies REQ-PLT-002
it('генерирует по выбранному профилю, изолирует остановку и проверяет версию перед показом связей и текста', async () => {
  const { root, calls, click, reply, settle, emit, button } = await setup([comparison]);
  const variant = root.querySelectorAll<HTMLButtonElement>('[aria-label="Варианты разбора"] button')[1];
  await click(variant);
  const scenes = [
    { ...analysis.scenes[0], blocks: [analysis.scenes[0].blocks[0]] },
    { ...analysis.scenes[0], title: 'Конец', blocks: [analysis.scenes[0].blocks[1]] },
  ];
  reply(calls('scenes')[1], { analysis: { ...analysis, scenes } });
  await settle();
  await click(root.querySelectorAll<HTMLButtonElement>('[aria-label="Варианты пересказа"] button')[1]);
  reply(calls('narrative')[1], { result: { ...story, narrativeId: 'n2', analysisId: 'other' } });
  await settle();
  expect(root.textContent).toContain('не соответствует выбранному разбору');
  expect(root.querySelector('.story')).toBeNull();
  await click('Пересказать заново');
  const params = { ...key, models, sceneModels, analysisId: 'v1', storyModels };
  expect(calls('generateNarrative')[0].params).toEqual(params);
  reply(calls('generateNarrative')[0], { runId: 'a' });
  await settle();
  expect(button('Модели').disabled).toBe(true);
  const run = { type: 'event', runId: 'a', stage: 'narrative' } as const;
  emit({ ...run, event: 'progress', current: 2, total: 3 });
  await settle();
  expect(root.textContent).toContain('Создание пересказа · 2 из 3');
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: 'a' });
  emit({ ...run, event: 'stopped' });
  await settle();
  await click('Пересказать заново');
  reply(calls('generateNarrative')[1], { runId: 'b' });
  emit({ ...run, event: 'narrativeReady', narrativeId: 'late' });
  emit({ ...run, runId: 'b', event: 'narrativeReady', narrativeId: 'new' });
  await settle();
  expect(calls('narrative')).toHaveLength(3);
  expect(calls('narrative')[2].params).toEqual(params);
  reply(calls('narrative')[2], { result: { ...story, narrativeId: 'new',
    links: [{ fromScene: 1, toScene: 2, text: 'После встречи друзья разошлись.' }] } });
  await settle();
  expect(root.textContent).toContain('После встречи друзья разошлись.');
  expect(root.querySelector('.story ol')?.textContent).toContain('Вход');
  expect(root.querySelector('.story p:last-child')?.textContent).toContain('Они встретились.');
  await click('Сцена 2');
  expect(document.activeElement?.id).toBe('scene-2');
});

// @verifies REQ-LLM-003
it('показывает время выбранной хронологии и сбрасывает его для старой записи без обращения к серверу', async () => {
  const { root, calls, click, reply, settle } = await setup([plain, { ...source, models }]);
  const sources = root.querySelectorAll<HTMLButtonElement>('.sources button');
  reply(calls('scenes')[0], { analysis: null });
  await settle();
  expect(root.textContent).toContain('Хронология: 13.5 с');
  await click(sources[0]);
  expect(root.textContent).not.toContain('Хронология: 13.5 с');
  reply(calls('scenes')[1], { analysis: null });
  await settle();
  expect(root.textContent).toContain('Время неизвестно');
  await click(sources[1]);
  reply(calls('scenes')[2], { analysis: null });
  await settle();
  expect(root.textContent).toContain('Хронология: 13.5 с');
  expect(root.textContent).not.toContain('Время неизвестно');
  expect(calls('localModels')).toHaveLength(0);
  expect(calls('probeModel')).toHaveLength(0);
});

// @verifies REQ-LLM-003
// @verifies REQ-PLT-002
it.each([
  ['scenes', 'io'], ['scenes', 'version'], ['narrative', 'io'], ['narrative', 'version'],
] as const)('после публикации %s сразу снимает старый результат даже при сбое чтения (%s)', async (stage, failure) => {
  const { root, calls, click, reply, settle, emit, button } = await setup([comparison]);
  await click(root.querySelectorAll<HTMLButtonElement>('[aria-label="Варианты разбора"] button')[1]);
  reply(calls('scenes')[1], { analysis });
  await settle();
  reply(calls('narrative')[0], { result: story });
  await settle();
  const scenes = stage === 'scenes';
  const start = async (runId: string) => {
    await click(scenes ? 'Разобрать заново' : 'Пересказать заново');
    if (!scenes) reply(calls('generateNarrative').at(-1)!, { runId });
    await settle();
  };
  await start('r1');
  emit({ type: 'event', stage, runId: 'r1', event: 'stopped' });
  await settle();
  expect(root.textContent).toContain('Они встретились.');
  await start('r2');
  emit({ type: 'event', stage, runId: 'r2', event: 'failed', error: { code: 'failed', stage, message: 'Сбой' } });
  await settle();
  expect(root.textContent).toContain('Они встретились.');
  await start('r3');
  if (scenes) emit({ type: 'event', stage, runId: 'r3', event: 'scenesReady', analysisId: 'new' });
  else emit({ type: 'event', stage, runId: 'r3', event: 'narrativeReady', narrativeId: 'new' });
  await settle();
  expect(root.querySelector('.story')).toBeNull();
  expect(!!root.querySelector('.card')).toBe(!scenes);
  expect(root.textContent).not.toContain('1.2 с · Линий: 1');
  expect(button('Обновить список').disabled).toBe(true);
  if (scenes) expect(root.textContent).not.toContain('0.5 с · Блоков: 2');
  const read = calls(stage).at(-1)!;
  if (failure === 'version') reply(read, scenes ? { analysis } : { result: story });
  else {
    emit({ type: 'response', requestId: read.requestId,
      error: { code: 'io', stage, message: 'Ошибка чтения' } });
  }
  await settle();
  expect(root.querySelector('[role=alert]')?.textContent).toContain('Обновите список');
  expect(button('Обновить список').disabled).toBe(false);
  expect(root.querySelector('.story')).toBeNull();
  expect(!!root.querySelector('.card')).toBe(!scenes);
  if (scenes) expect(button('Разобрать на сцены')).toBeUndefined();
  if (failure === 'io') expect(root.textContent).toContain('Ошибка чтения');
});

// @verifies REQ-UI-002
// @verifies REQ-SCN-001
it('выбирает персонажей, игнорирует запоздалый разбор и при возврате помнит выбранный вариант', async () => {
  const { root, calls, reply, settle, click } = await setup();
  expect(calls('sceneSources')[0].params).toEqual({ inputRevision: 'input' });
  expect(calls('transcript')[0].params).toEqual({ inputRevision: 'input', ...model });
  expect(calls('dialogue')[0].params).toEqual(key);
  expect(calls('scenes')[0].params).toEqual(key);
  expect(root.querySelector('.sources [aria-pressed=true]')?.textContent).toContain('Событий: 3');
  expect(root.textContent).toContain('Дорожка №7 · Речь · Диалоги, видеоряд и персонажи');
  await click(root.querySelector<HTMLButtonElement>('.sources button')!);
  reply(calls('scenes')[1], { analysis: null });
  reply(calls('scenes')[0], { analysis });
  await settle();
  expect(root.textContent).not.toContain('Встреча');
  expect(root.textContent).toContain('Разобрать на сцены');
  await click('Материалы');
  await click('Сюжет');
  expect(calls('scenes')[2].params).toEqual({ ...key, dialogueId: 'plain', mode: 'dialogue' });
  expect(calls('generateScenes')).toHaveLength(0);
});

// @verifies REQ-SCN-001
it('изолирует запуск, остановку и чтение конкретной версии, не заменяет результат после сбоя', async () => {
  const { root, calls, button, click, reply, emit, settle, confirm } = await setup();
  reply(calls('scenes')[0], { analysis: null });
  await settle();
  await click('Разобрать на сцены');
  expect(calls('generateScenes')[0].params).toEqual({ ...key, analysisId: null });
  expect(confirm).not.toHaveBeenCalled();
  for (const label of ['Распознавание', 'Модели', '← Недавние', 'Материалы']) expect(button(label).disabled).toBe(true);
  const run = { type: 'event', runId: 'r1', stage: 'scenes' } as const;
  emit({ ...run, event: 'progress', current: 1, total: 3 });
  await settle();
  expect(root.textContent).toContain('1 из 3');
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: 'r1' });
  emit({ ...run, event: 'stopped' });
  await settle();
  await click('Разобрать на сцены');
  reply(calls('stop')[0], { accepted: false });
  emit({ ...run, event: 'scenesReady', analysisId: 'late' });
  emit({ ...run, runId: 'r2', event: 'scenesReady', analysisId: 'v1' });
  await settle();
  expect(calls('scenes')).toHaveLength(2);
  expect(button('Материалы').disabled).toBe(true);
  reply(calls('scenes')[1], { analysis });
  await settle();
  expect(root.textContent).toContain('Встреча');
  confirm.mockReturnValueOnce(false);
  await click('Разобрать заново');
  expect(calls('generateScenes')).toHaveLength(2);
  await click('Разобрать заново');
  expect(calls('generateScenes')[2].params).toEqual({ ...key, analysisId: 'v1' });
  emit({ ...run, runId: 'r3', event: 'failed', error: { code: 'failed', stage: 'scenes', message: 'Сбой Qwen' } });
  await settle();
  expect(root.textContent).toContain('Сбой Qwen');
  expect(root.textContent).toContain('Общий пересказ');
});

// @verifies REQ-SCN-002
// @verifies REQ-SCN-003
it('раскрывает фразы, немое действие и кадры, отклоняет повтор события вместо пропущенного', async () => {
  const { root, calls, expand, reply, settle, click } = await setup();
  reply(calls('scenes')[0], { analysis });
  await settle();
  const card = root.querySelector('.card')!;
  expect(card.textContent).toContain('00:00:00.025 — 00:00:02.300');
  expect(card.textContent).toContain('Маша · p');
  expect(card.textContent).toContain('Значимость: Средняя');
  expect(card.textContent).not.toContain('Добрый день!');
  await expand('Смысловые блоки');
  await expand('Исходные события');
  for (const text of ['Добрый день!', 'Взмах.', 'Кадр f · 00:00:01.200']) expect(card.textContent).toContain(text);
  await click('Обновить список');
  const blocks = [{ text: 'Ошибка', eventIds: ['e1', 'e1', 'e3'] }];
  reply(calls('scenes')[1], { analysis: { ...analysis, scenes: [{ ...analysis.scenes[0], blocks }] } });
  await settle();
  expect(root.textContent).toContain('не соответствует хронологии');
  expect(root.querySelector('.card')).toBeNull();
});

// @verifies REQ-SCN-004
it('защищает правки, разделяет изменённый блок по событиям и сохраняет порядок при объединении после конфликта', async () => {
  const { root, calls, button, click, expand, change, reply, settle, emit, confirm } = await setup();
  reply(calls('scenes')[0], { analysis });
  await settle();
  await expand('Изменить сцену');
  change('.card input', 'В зале');
  change('.card select', 'high');
  change('.card textarea', 'Своё описание');
  await expand('Смысловые блоки');
  change('article textarea', 'Моя правка');
  for (const label of ['Материалы', 'Обновить список', 'Разобрать заново', '← Недавние']) {
    expect(button(label).disabled).toBe(true);
  }
  await expand('Исходные события');
  confirm.mockReturnValueOnce(false);
  await click('Разделить перед событием');
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining('текстами исходных событий'));
  expect(root.querySelector<HTMLTextAreaElement>('article textarea')?.value).toBe('Моя правка');
  await click('Разделить перед событием');
  expect(root.querySelectorAll('.card')).toHaveLength(2);
  await click('Сохранить сцены');
  const left = { title: 'В зале', importance: 'high', summary: 'Своё описание',
    blocks: [{ text: 'Приветствие.', eventIds: ['e1'] }] };
  const right = { title: 'В зале · продолжение', importance: 'high', summary: 'Взмах. Финал',
    blocks: [{ text: 'Взмах.', eventIds: ['e2'] }, analysis.scenes[0].blocks[1]] };
  const save = calls('saveScenes')[0];
  expect(save.params).toEqual({ ...key, analysisId: 'v1', scenes: [left, right] });
  expect(button('Объединить со следующей').disabled).toBe(true);
  emit({ type: 'response', requestId: save.requestId,
    error: { code: 'conflict', stage: 'scenes', message: 'Версия устарела' } });
  await settle();
  expect(root.textContent).toContain('Версия устарела');
  expect(button('Материалы').disabled).toBe(true);
  await click('Объединить со следующей');
  await click('Сохранить сцены');
  const merged = { ...left, title: left.title + ' / ' + right.title,
    summary: left.summary + '\n' + right.summary, blocks: [...left.blocks, ...right.blocks] };
  expect(calls('saveScenes')[1].params).toEqual({ ...key, analysisId: 'v1', scenes: [merged] });
  reply(calls('saveScenes')[1], { analysis: { ...analysis, analysisId: 'v2', scenes: [merged] } });
  await settle();
  expect(button('Материалы').disabled).toBe(false);
  await click('Разобрать заново');
  expect(calls('generateScenes')[0].params).toEqual({ ...key, analysisId: 'v2' });
});

// @verifies REQ-SCN-004
it('в длинном списке открывает только нужные источники, делит по границе без замены текстов и отменяет правки', async () => {
  const chronology = Array.from({ length: 250 }, (_, i) => ({ ...events[0], eventId: `e${i}` }));
  const { root, calls, click, expand, change, reply, settle, confirm } =
    await setup([{ ...source, eventCount: chronology.length }], chronology);
  const scenes = Array.from({ length: 125 }, (_, i) => ({
    ...analysis.scenes[0], blocks: [0, 1].map(n => ({ text: `Текст ${n}`, eventIds: [`e${2 * i + n}`] })),
  }));
  reply(calls('scenes')[0], { analysis: { ...analysis, scenes } });
  await settle();
  expect(root.querySelectorAll('.card')).toHaveLength(125);
  expect(root.querySelectorAll('article')).toHaveLength(0);
  await expand('Смысловые блоки');
  expect(root.querySelectorAll('article')).toHaveLength(2);
  root.querySelectorAll<HTMLElement>('article summary')[1].click();
  await settle();
  change('article textarea', 'Оставить');
  await click('Разделить перед событием');
  expect(confirm).not.toHaveBeenCalled();
  expect(root.querySelectorAll('.card')).toHaveLength(126);
  expect(root.querySelector<HTMLTextAreaElement>('article textarea')?.value).toBe('Оставить');
  expect(root.querySelectorAll('.card')[1].textContent).toContain('Текст 1');
  confirm.mockReturnValueOnce(false);
  await click('Отменить правки');
  expect(root.querySelectorAll('.card')).toHaveLength(126);
  await click('Отменить правки');
  expect(root.querySelectorAll('.card')).toHaveLength(125);
  expect(calls('saveScenes')).toHaveLength(0);
});
