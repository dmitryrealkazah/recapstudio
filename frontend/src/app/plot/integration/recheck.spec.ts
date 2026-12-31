import { TestBed } from '@angular/core/testing';
import { expect, it } from 'vitest';
import { BRIDGE, Command, Dialogue, Message, RecheckAnswer, SceneSource } from '../../../bridge';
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

const phrase = { segmentId: 's', startMs: 2300, endMs: 2400, text: 'Теперь знаю.' };
async function setup(withReport = false, defer: Command['method'][] = [], storyEvents: Dialogue['events'] = events,
  segments = [phrase]) {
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
      case 'models': return respond({ models: [], comparisonModels: [
        { bundleId: 'Wespeaker/wespeaker-voxceleb-resnet34-LM', state: 'downloaded' },
      ] });
      case 'sceneSources': return respond({ sources: [{ ...source, variants: withReport ? [{
        analysisId: 'v', sceneModels: { blocks: text }, edited: true, elapsedMs: 100, sceneCount: 2, blockCount: 2,
        narratives: [{ narrativeId: 'n', storyModels: { recap: text }, elapsedMs: 200, threadCount: 1,
          recapCount: 1, checks: [check] }],
      }] : [] }, { ...source, dialogueId: 'fixed', originalId: 'd' }] });
      case 'transcript': return respond({ transcript: { ...cmd.params, segments } });
      case 'dialogue': return respond({ dialogue: { ...cmd.params, events: storyEvents, lines: [] } });
      case 'scenes': return respond({ analysis: withReport && cmd.params.dialogueId === 'd' ? analysis : null });
      case 'narrative': return respond({ result: { ...cmd.params, narrativeId: 'n', threads: [phase],
        links: [], plan: [phase], recap: [phase], elapsedMs: 200 } });
      case 'continuity': return respond({ result: report });
      case 'rechecks': return respond({ items: cmd.params.continuityId || !withReport ? [summary] : [] });
      case 'generateRecheck': return respond({ runId: run.runId });
      case 'generateInsight': return respond({ runId: `i${calls('generateInsight').length}` });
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

const voices = { kind: 'speakers', insightId: 'voices', elapsedMs: 1200, target: null };
const facts = { kind: 'facts', insightId: 'memory', elapsedMs: 3000, speakersId: 'voices', target: text };
const insight = { type: 'event', stage: 'insight', runId: 'i1' } as const;
const memory = { ...facts, facts: [{ id: 'f', text: 'Ира подозревает сестру.', important: true,
  kind: 'suspicion', startMs: 2300, endMs: 2400, knownBy: ['Ира'], eventIds: ['e2'], segmentIds: ['s'],
  roles: { speaker: 'Ира', subject: 'Сестра', state: 'Не уверена' } }] };

// @verifies REQ-FACT-001
// @verifies REQ-FACT-006
it('показывает роль и гипотезу отдельно, открывает только связанные свидетельства', async () => {
  const { click, field, calls, reply, settle, root } = await setup();
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [facts] });
  await settle();
  const unknown = { segmentId: 's', basis: 'unknown', characterId: '' };
  const row = { ...memory.facts[0], text: 'Теперь знаю.', kind: 'knowledge', knownBy: ['Говорящий'],
    roles: { action: 'узнать' }, revealedMs: 2400, certainty: 'admission', eventTime: null,
    knowledge: [{ person: 'Говорящий', characterId: '', sinceMs: 2400, kind: 'knowledge' }],
    participants: { speaker: { ...unknown, basis: 'profile', characterId: 'P007', reason: 'По тембру' },
      actor: unknown, subject: unknown, addressee: unknown },
    frames: [{ frameId: 'f10', timeMs: 2350, segmentIds: ['s'], eventIds: [] }] };
  await click('[data-kind=facts]');
  reply(calls('insight')[0], { result: { ...facts, facts: [row] } });
  await settle();
  expect(field('app-insights article').textContent?.replace(/\s+/g, ' ')).toMatch(
    /Признание.*Раскрыто: 00:00:02.400.*Время события: не установлено.*P007.*Гипотеза.*По тембру.*Адресат: не установлено.*узнать.*Говорящий.*с 00:00:02.400.*Кадр f10.*00:00:02.350.*Теперь знаю.*Признание/s);
  await click('[data-kind=facts]');
  reply(calls('insight')[1], { result: { ...facts, facts: [{ ...row, participants: {
    ...row.participants, actor: { ...unknown, segmentId: 'foreign' },
  } }] } });
  await settle();
  expect(root.textContent).toContain('Анализ не соответствует источникам');
});

// @verifies REQ-FACT-006
// @verifies REQ-FACT-011
it.each(['tracks', 'community'])('передаёт %s без подмены и не требует WeSpeaker для Community-1', async voiceModel => {
  const { click, field, change, calls, reply, settle, emit } = await setup(false, ['models']);
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [] });
  reply(calls('models')[0], { models: [], comparisonModels: [
    { bundleId: 'taaranath/TalkNet_ASD', state: 'downloaded' },
    { bundleId: 'Wespeaker/wespeaker-voxceleb-resnet34-LM', state: voiceModel === 'tracks' ? 'downloaded' : 'damaged' },
  ] });
  await settle();
  expect(field('.voice-model').value).toBe('community');
  expect(field('app-insights').textContent).toContain('TalkNet не устанавливает Community-1');
  if (voiceModel === 'tracks') change('.voice-model', 'tracks');
  expect(calls('generateInsight')).toHaveLength(0);
  await click('app-insights .speakers');
  expect(calls('generateInsight')[0].params).toEqual({ ...key, kind: 'speakers', voiceModel });
  if (voiceModel === 'community') {
    const message = 'Укажите абсолютный путь к Community-1 в RECAP_PYANNOTE.';
    emit({ ...insight, event: 'failed', error: { code: 'model', stage: 'insight', message } });
    await settle();
    expect(field('app-insights [role=alert]').textContent).toContain(message);
    expect(field('.voice-model').value).toBe('community');
    expect(calls('generateInsight')).toHaveLength(1);
    change('.voice-model', 'tracks');
    expect(field('app-insights .speakers').disabled).toBe(true);
  }
});

// @verifies REQ-FACT-006
it('открывает сохранённый WeSpeaker без подмены способа нового запуска', async () => {
  const { click, field, calls, reply, settle } = await setup();
  await click('app-insights .toggle');
  const saved = { ...voices, voiceModel: 'wespeaker' };
  reply(calls('insights')[0], { items: [saved] });
  await settle();
  expect(field('.voice-model').value).toBe('community');
  expect(field('app-insights .speakers').disabled).toBe(true);
  await click('app-insights .saved');
  reply(calls('insight')[0], { result: { ...saved, speakers: [{ segmentId: 's', startMs: 2300, endMs: 2400,
    voice: 'Группа 2', name: '', status: 'unknown', reason: 'Лицо скрыто', frameIds: [] }] } });
  await settle();
  expect(field('app-insights').textContent).toContain('Способ сопоставления: WeSpeaker');
  expect(field('app-insights article').textContent).toMatch(/Группа 2.*Лицо скрыто/s);
  expect(field('.voice-model').value).toBe('community');
  expect(calls('generateInsight')).toHaveLength(0);
});

// @verifies REQ-FACT-012
// @verifies REQ-FACT-013
it.each([
  ['direct', 'candidate', 'P001', 'Совпала артикуляция: P001'],
  ['profile', 'candidate', 'P002', 'По голосовому профилю: P002'],
  ['narrator', 'narrator', '', 'Возможный рассказчик'],
  ['unknown', 'unknown', '', 'Говорящий не установлен'],
])('открывает и фильтрует %s без TalkNet', async (basis, status, faceId, label) => {
  const { click, field, change, calls, reply, settle } = await setup(false, ['models']);
  await click('app-insights .toggle');
  const saved = { ...voices, voiceModel: 'community' };
  reply(calls('insights')[0], { items: [saved] });
  reply(calls('models')[0], { models: [], comparisonModels: [] });
  await settle();
  change('.voice-model', 'community');
  expect(field('app-insights .speakers').disabled).toBe(true);
  await click('app-insights .saved');
  reply(calls('insight')[0], { result: { ...saved, speakers: [{ segmentId: 's', startMs: 2300, endMs: 2400,
    text: 'Теперь знаю.', voice: 'V1', name: '', status, basis, faceId, reason: 'Основание', frameIds: [] }] } });
  await settle();
  expect(field('app-insights article').textContent).toContain(label);
  expect(field('app-insights article').textContent).toContain('s · 00:00:02.300 — 00:00:02.400');
  change('app-speaker-rows input', 'v2');
  expect(field('app-insights article')).toBeNull();
  change('app-speaker-rows input', 'знаю');
  expect(field('app-insights article').textContent).toContain('Теперь знаю.');
});

// @verifies REQ-FACT-010
it('показывает основания профиля без весов, отличает прежние способы и блокирует только новый расчёт голосов', async () => {
  const { click, field, change, calls, reply, settle } = await setup(false, ['models']);
  await click('app-insights .toggle');
  const saved = { ...voices, insightId: 'profile', voiceModel: 'profiles' };
  reply(calls('insights')[0], { items: [saved, voices, { ...voices, insightId: 'ws', voiceModel: 'wespeaker' }] });
  reply(calls('models')[0], { models: [], comparisonModels: [] });
  await settle();
  change('.voice-model', 'profiles');
  expect(field('app-insights .speakers').disabled).toBe(true);
  expect(field('app-insights').textContent).toContain('Скачайте или подключите WeSpeaker');
  expect(field('.voices').textContent).toMatch(/profile.*Silero VAD.*voices.*Встроенный способ.*ws.*WeSpeaker/s);
  await click('app-insights .saved');
  reply(calls('insight')[0], { result: { ...saved, speakers: [{ segmentId: 's', startMs: 2300, endMs: 2400,
    voice: 'Группа 2', name: 'Ира', status: 'candidate', reason: 'Совпала артикуляция в двух сценах', frameIds: ['a'] }] } });
  await settle();
  change('.voice-model', '');
  expect(field('app-insights .speakers').disabled).toBe(false);
  expect(field('app-insights article').textContent).toContain('Совпала артикуляция в двух сценах');
  expect(field('app-insights').textContent).toContain('Способ сопоставления: Голосовые профили');
  expect(calls('generateInsight')).toHaveLength(0);
});

// @verifies REQ-FACT-010
it('сохраняет выбор профилей после отмены и отклоняет подмену ответа на WeSpeaker', async () => {
  const { click, field, change, calls, reply, settle, emit } = await setup();
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [voices] });
  await settle();
  change('.voice-model', 'profiles');
  await click('app-insights .speakers');
  expect(field('.voice-model').disabled).toBe(true);
  await click('app-insights .stop');
  emit({ ...insight, event: 'stopped' });
  await settle();
  expect(field('.voice-model').value).toBe('profiles');
  await click('app-insights .speakers');
  expect(calls('generateInsight').map(c => c.params)).toEqual(Array(2).fill({ ...key, kind: 'speakers', voiceModel: 'profiles' }));
  emit({ ...insight, runId: 'i2', event: 'insightReady', insightId: 'new' });
  await settle();
  reply(calls('insight')[0], { result: { ...voices, insightId: 'new', voiceModel: 'wespeaker', speakers: [] } });
  await settle();
  expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
  expect(field('.voices').value).toBe('');
});

// @verifies REQ-FACT-006
it('отличает WeSpeaker от прежних голосов и отклоняет результат другого способа', async () => {
  const { click, field, change, calls, reply, settle, emit } = await setup();
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [voices] });
  await settle();
  change('.voice-model', 'wespeaker');
  expect(field('app-insights').textContent).toContain('WeSpeaker подключён');
  await click('app-insights .speakers');
  expect(calls('generateInsight')[0].params).toEqual({ ...key, kind: 'speakers', voiceModel: 'wespeaker' });
  emit({ ...insight, event: 'failed', error: { code: 'model', stage: 'insight', message: 'Нет весов' } });
  await settle();
  expect(field('app-insights [role=alert]').textContent).toContain('Нет весов');
  expect(calls('generateInsight')).toHaveLength(1);
  await click('app-insights .speakers');
  emit({ ...insight, runId: 'i2', event: 'insightReady', insightId: 'new' });
  await settle();
  const result = { ...voices, insightId: 'new', speakers: [] };
  reply(calls('insight')[0], { result: { ...result, voiceModel: 'wespeaker' } });
  await settle();
  change('.voice-model', '');
  expect(field('app-insights .saved').textContent).toContain('WeSpeaker');
  expect(field('.voices').textContent).toMatch(/new.*WeSpeaker.*voices.*Встроенный способ/s);
  expect(field('.voices').value).toBe('new');
  await click('app-insights .saved');
  reply(calls('insight')[1], { result });
  await settle();
  expect(field('app-insights [role=alert]').textContent).toContain('Анализ не соответствует');
});

// @verifies REQ-FACT-006
// @verifies REQ-FACT-001
it('получает подсказку и память до разбора и использует только ссылки на сохранённые результаты', async () => {
  const { click, field, calls, reply, settle, emit, change } = await setup();
  await click('app-insights .toggle');
  expect(calls('insights')[0].params).toEqual(key);
  reply(calls('insights')[0], { items: [] });
  await settle();
  expect(field('.draft').disabled).toBe(true);
  change('.voice-model', '');
  await click('app-insights .speakers');
  expect(calls('generateInsight')[0].params).toEqual({ ...key, kind: 'speakers' });
  for (const selector of ['.sources button', '.variants button', 'app-audit .toggle', 'app-recheck .toggle']) {
    expect(field(selector).disabled).toBe(true);
  }
  emit({ ...insight, event: 'insightReady', insightId: 'voices' });
  await settle();
  expect(field('.sources button').disabled).toBe(true);
  reply(calls('insight')[0], { result: { ...voices, speakers: [{ segmentId: 's', startMs: 2300, endMs: 2400,
    voice: 'Группа 2', name: '', status: 'unknown', reason: 'Лицо скрыто', frameIds: [] }] } });
  await settle();
  expect(field('app-insights article').textContent).toMatch(/00:00:02.300.*Теперь знаю.*Группа 2.*Не установлен.*Лицо скрыто/s);
  await click('app-insights .facts');
  expect(calls('generateInsight')[1].params).toEqual({ ...key, kind: 'facts', speakersId: 'voices', target: text });
  emit({ ...insight, runId: 'i2', event: 'insightReady', insightId: 'memory' });
  await settle();
  reply(calls('insight')[1], { result: memory });
  await settle();
  expect(field('app-insights article').textContent).toMatch(/Подозрение.*Кому известно: Ира.*Сестра.*Не уверена.*Теперь знаю.*Признание/s);
  expect(field('.memory').value).toBe('memory');
  await click('app-insights .ask');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[0].params).toMatchObject({ eventId: 'e2', memoryId: 'memory', speakersId: 'voices' });
});

// @verifies REQ-FACT-007
// @verifies REQ-FACT-003
it('из отчёта переходит к источникам и вопросу с кадрами в контексте нужного пересказа', async () => {
  const { click, field, calls, reply, settle, emit, change } = await setup(true);
  const story = { ...key, analysisId: 'v', sceneModels: { blocks: text }, narrativeId: 'n', storyModels: { recap: text } };
  await click('app-insights .toggle');
  expect(calls('insights')[0].params).toEqual(story);
  reply(calls('insights')[0], { items: [facts, voices] });
  await settle();
  change('.memory', 'memory');
  change('.voices', 'voices');
  await click('app-insights .review');
  expect(calls('generateInsight')[0].params).toEqual({ ...story, kind: 'review', memoryId: 'memory', target: text });
  emit({ ...insight, event: 'insightReady', insightId: 'report' });
  await settle();
  const row = { paragraph: 1, sentence: 2, text: 'Ира знает.', claim: 'Знала раньше', status: 'conflict',
    reason: 'Только сейчас', correction: 'Узнала позже', segmentIds: ['s'], eventIds: ['e2'], sceneIds: [2], factIds: ['f'] };
  reply(calls('insight')[0], { result: { kind: 'review', insightId: 'report', memoryId: 'memory', target: text,
    elapsedMs: 1, rows: [row, { ...row, paragraph: 0, sentence: 0, status: 'missing' }] } });
  await settle();
  expect(field('app-insights').textContent).toMatch(/предложение 2.*Противоречие.*Узнала позже.*Теперь знаю.*Сцена 2.*Возможные пропуски/s);
  await click('app-insights article button');
  expect(document.activeElement?.id).toBe('scene-2');
  await click('app-insights .ask');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[0].params).toEqual({ ...story, question: 'Подтверждается ли утверждение: «Знала раньше»?',
    eventId: 'e2', memoryId: 'memory', speakersId: 'voices', visual: true, target: video });
});

// @verifies REQ-FACT-004
// @verifies REQ-GEN-015
it('показывает правку конкретной строки до согласия и не сохраняет её при отказе', async () => {
  const { click, field, calls, reply, settle, emit, change } = await setup(true);
  const report = { kind: 'review', memoryId: 'memory', insightId: 'report', target: text, elapsedMs: 1 };
  const row = { claimId: 'c', paragraph: 1, sentence: 1, text: 'Она знала.', claim: 'Она знала', status: 'confirmed',
    reason: 'По памяти', correction: '', segmentIds: ['s'], eventIds: [], sceneIds: [2], factIds: ['f'] };
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [facts, report] });
  await settle();
  await click('[data-kind=review]');
  reply(calls('insight')[0], { result: { ...report, rows: [row] } });
  await settle();
  change('.verify-reason', 'high');
  await click('.verify');
  const ids = { reportId: 'report', memoryId: 'memory', claimId: 'c' };
  const options = { ...ids, kind: 'verification', visual: false, target: { ...text, reasoning: 'high' } };
  expect(calls('generateInsight')[0].params).toMatchObject({ ...options, narrativeId: 'n' });
  expect(TestBed.inject(Profiles).assignments().audit).toEqual(text);
  emit({ ...insight, event: 'insightReady', insightId: 'check' });
  await settle();
  const refs = { segmentIds: ['s'], frameIds: [] };
  const proposal = { paragraph: 1, before: row.text, after: 'В разговоре звучит: «Теперь знаю.»' };
  const check = { ...options, row, proposal, shownIds: ['s'], targetSegmentIds: ['s'], frames: [], omittedPhrases: 0,
    insightId: 'check', elapsedMs: 1, primary: { ...refs, certainty: 'clear', explanation: 'Узнала', basis: 'Теперь', alternative: 'Догадка' },
    judgement: { ...refs, comparison: 'Не раньше', verdict: 'conflict', limitation: 'Только речь', quoteId: 's' } };
  reply(calls('insight')[1], { result: check });
  await settle();
  expect(field('.verification').textContent).toMatch(/Догадка.*Не раньше.*Только речь.*Было: Она знала.*Станет: В разговоре/s);
  await click('.reject');
  expect(calls('generateInsight')).toHaveLength(1);
  await click('[data-kind=verification]');
  reply(calls('insight')[2], { result: { ...check, claimId: 'other' } });
  await settle();
  expect(field('app-insights .accept')).toBeNull();
  await click('[data-kind=verification]');
  reply(calls('insight')[3], { result: { ...check, row: { ...row, ambiguous: true } } });
  await settle();
  expect(field('app-insights .accept')).toBeNull();
  await click('[data-kind=verification]');
  reply(calls('insight')[4], { result: { ...check, targetSegmentIds: [], proposal: null,
    primary: { ...check.primary, certainty: 'uncertain', segmentIds: [] },
    judgement: { ...check.judgement, verdict: 'uncertain', quoteId: '', segmentIds: [] } } });
  await settle();
  expect(field('.verification').textContent).toContain('для контекста, а не как доказательство');
  expect(field('.verification').textContent).toContain('Теперь знаю.');
  expect(field('app-insights .accept')).toBeNull();
  await click('[data-kind=verification]');
  reply(calls('insight')[5], { result: check });
  await settle();
  await click('.accept');
  expect(calls('generateInsight')[1].params).toMatchObject({ ...ids, kind: 'correction', accept: true, verificationId: 'check' });
  emit({ ...insight, runId: 'i2', event: 'insightReady', insightId: 'fixed' });
  await settle();
  reply(calls('insight')[6], { result: { ...check, kind: 'correction', target: null, visual: undefined,
    insightId: 'fixed', originalId: 'n', verificationId: 'check', recap: [{ text: proposal.after, sceneIds: [2] }] } });
  await settle();
  expect(field('app-insights').textContent).toMatch(/исходный пересказ n.*В разговоре звучит.*Перепроверка: check/s);
});

// @verifies REQ-FACT-002
// @verifies REQ-FACT-004
it('сравнивает роли и показывает альтернативу без изменения внешнего профиля и старого ответа при ошибке', async () => {
  const { click, field, calls, reply, settle, emit, change } = await setup();
  const profiles = TestBed.inject(Profiles);
  const assigned = { ...text, reasoning: 'off' as const };
  profiles.assignments.set({ audit: assigned });
  await click('app-recheck .toggle');
  change('.event-choice', 'e1');
  change('app-recheck input', 'Кто знал?');
  await click('.independent');
  change('app-recheck .reasoning', 'low');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[0].params).toMatchObject({ independent: true, target: text });
  expect(profiles.assignments().audit).toEqual(assigned);
  emit({ ...run, event: 'recheckReady', recheckId: 'q' });
  await settle();
  reply(calls('recheck')[0], { result: { ...result, independent: true, challenge: 'Могла догадаться.',
    differences: [{ role: 'actor', expected: 'Ира', actual: 'Сестра' }] } });
  await settle();
  expect(field('.answer').textContent).toMatch(/Действует.*По источнику: Ира.*В утверждении: Сестра.*Могла догадаться/s);
  await click('app-recheck .primary');
  emit({ ...run, event: 'failed', error: { code: 'model', stage: 'recheck', message: 'Не поддерживается' } });
  await settle();
  expect(field('.answer').textContent).toContain('Могла догадаться');
  expect(field('app-recheck [role=alert]').textContent).toContain('Не поддерживается');
});

// @verifies REQ-FACT-004
it('отключает исходный low только для независимой проверки', async () => {
  const { click, field, calls, change, emit, settle } = await setup();
  await click('app-recheck .toggle');
  change('.event-choice', 'e1');
  change('app-recheck input', 'Кто знал?');
  await click('.independent');
  expect(field('app-recheck .reasoning').value).toBe('low');
  change('app-recheck .reasoning', 'off');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[0].params).toMatchObject({ independent: true, target: { ...text, reasoning: 'off' } });
  expect(TestBed.inject(Profiles).assignments().audit).toEqual(text);
  emit({ ...run, event: 'stopped' });
  await settle();
  await click('.independent');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[1].params).toMatchObject({ target: text });
});

// @verifies REQ-FACT-003
// @verifies REQ-FACT-008
it('ждёт чтения другой памяти и голосов перед запуском вопроса', async () => {
  const { click, field, calls, change, reply, settle } = await setup();
  await click('app-insights .toggle');
  const nextMemory = { ...facts, insightId: 'memoryB' };
  const nextVoices = { ...voices, insightId: 'voicesB' };
  reply(calls('insights')[0], { items: [nextMemory, nextVoices, facts, voices] });
  await settle();
  change('.memory', 'memory');
  change('.voices', 'voices');
  await click('app-recheck .toggle');
  change('.event-choice', 'e1');
  change('app-recheck input', 'Кто знал?');
  for (const result of [{ ...memory, ...nextMemory }, { ...nextVoices, speakers: [] }]) {
    await click(`app-insights [data-kind=${result.kind}]`);
    const read = calls('insight').at(-1)!;
    expect(read.params).toMatchObject({ insightId: result.insightId });
    expect(field('app-recheck .primary').disabled).toBe(true);
    field('app-recheck .primary').click();
    expect(calls('generateRecheck')).toHaveLength(0);
    reply(read, { result });
    await settle();
    expect(field('app-recheck .primary').disabled).toBe(false);
  }
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[0].params).toMatchObject({ memoryId: 'memoryB', speakersId: 'voicesB' });
});

// @verifies REQ-FACT-005
it('различает автовыбор и ручную область, не скрывает кадр при отсутствии OCR', async () => {
  const { click, field, calls, reply, settle, emit, change } = await setup();
  await click('app-recheck .toggle');
  change('.event-choice', 'e1');
  change('app-recheck input', 'Кто знал?');
  await click('app-recheck input[type=checkbox]');
  await click('.detail');
  await click('app-recheck .primary');
  expect(calls('generateRecheck')[0].params).not.toHaveProperty('region');
  expect(calls('generateRecheck')[0].params).toMatchObject({ detail: true, visual: true });
  emit({ ...run, event: 'stopped' });
  await settle();
  await click('.manual');
  change('[name=x]', '10');
  expect(field('app-recheck .primary').disabled).toBe(true);
  change('[name=width]', '40');
  await click('app-recheck .primary');
  const region = { x: .1, y: 0, width: .4, height: 1 };
  expect(calls('generateRecheck')[1].params).toMatchObject({ detail: true, region });
  emit({ ...run, event: 'recheckReady', recheckId: 'q' });
  await settle();
  reply(calls('recheck')[0], { result: { ...result, visual: true, target: video, withDetail: true, region,
    detail: { ocrStatus: 'unavailable', ocrText: 'Нет языка', crops: [{ frameId: 'a', timeMs: 1200, png: 'QQ==' }] } } });
  await settle();
  expect(field('.answer').textContent).toMatch(/Распознавание недоступно: Нет языка.*00:00:01.200/s);
  expect(field('.answer img').src).toBe('data:image/png;base64,QQ==');
});

// @verifies REQ-FACT-008
it('показывает фразы абзаца и не подменяет версию памяти при том же ID факта', async () => {
  const { click, calls, reply, settle, field } = await setup(false, [], [
    events[0], { ...events[1], text: 'Анна сожгла письмо.', frames: [{ frameId: 'b', timeMs: 2340 }] },
  ]);
  const draft = { kind: 'draft', memoryId: 'memory', insightId: 'draft', target: null, elapsedMs: 42 };
  const scope = { memoryId: 'memory', throughMs: 2400, factIds: ['f'] };
  const first = { ...scope, throughMs: 1200, factIds: [], blockIds: [1], text: 'Письмо.', sceneIds: [1] };
  const row = { ...scope, title: 'Письмо', text: 'Ира сомневалась.', sceneIds: [1], blockIds: [2] };
  const blocks = [{ ...analysis.scenes[0].blocks[0], ...first }, { ...analysis.scenes[1].blocks[0], ...scope }];
  const result = { ...draft, facts: memory.facts,
    scenes: [{ ...analysis.scenes[1], ...scope, blocks }],
    threads: [row], links: [], plan: [first, row], recap: [first, row] };
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [facts, draft] });
  await settle();
  await click('[data-kind=draft]');
  reply(calls('insight')[0], { result });
  await settle();
  expect(field('.evidence').textContent).not.toContain('Теперь знаю.');
  expect(field('.evidence').textContent).not.toContain('Анна сожгла письмо.');
  const evidence = field('.evidence ~ .evidence').textContent;
  expect(evidence).toContain('Исходное описание · только для видимых действий: Анна сожгла письмо.');
  expect(evidence).toContain('Говорящий и содержание речи в описании могут быть ошибочны');
  expect(evidence).toContain('Подозрение');
  expect(evidence).toContain('Теперь знаю.');
  expect(evidence).toContain('Спросить о событии e2');
  for (const change of [
    { recap: [first, { ...row, memoryId: 'other' }] },
    { links: [{ fromScene: 999, toScene: 1, text: 'Связь' }] },
    { scenes: [{ ...result.scenes[0], blocks: [{ ...blocks[0], eventIds: ['e2'] }, blocks[1]] }] },
    { scenes: [{ ...result.scenes[0], blocks: [{ ...blocks[0], throughMs: 2399 }, blocks[1]] }] },
    { recap: [{ ...first, blockIds: [2] }, row] },
  ]) {
    await click('[data-kind=draft]');
    reply(calls('insight').at(-1)!, { result: { ...result, ...change } });
    await settle();
    expect(field('app-insights').textContent).toContain('Анализ не соответствует источникам');
  }
});

// @verifies REQ-FACT-008
// @verifies REQ-GEN-008
it('передаёт цель и запреты, показывает выбор на трёх уровнях и отклоняет подмену пункта', async () => {
  const { click, field, calls, reply, settle, change, emit } = await setup(true, [], events, [
    {segmentId: 'q', startMs: 2100, endMs: 2200, text: 'Кто там?'}, phrase,
  ]);
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [facts] });
  await settle();
  change('.memory', 'memory');
  change('.theme', 'Сомнения');
  change('.minutes', '11');
  change('.speed', '90');
  await click('.draft');
  expect(field('app-insights [role=alert]').textContent).toContain('1–10 минут');
  change('.minutes', '1');
  change('.include', 'f');
  change('.exclude', 'f');
  await click('.draft');
  expect(calls('generateInsight')).toHaveLength(0);
  change('.exclude', 'action:e1');
  await click('.draft');
  const draftGoal = {theme: 'Сомнения', minutes: 1, wordsPerMinute: 90, includeIds: ['f'], excludeIds: ['action:e1']};
  const options = { kind: 'draft', memoryId: 'memory', modelsForDraft: { blocks: text, recap: text }, draftGoal };
  expect(calls('generateInsight')[0].params).toEqual({ ...key, ...options, analysisId: 'v', sceneModels: { blocks: text } });
  emit({ ...insight, event: 'insightReady', insightId: 'selected' });
  await settle();
  const common = {memoryId: 'memory', questionIds: [], selectedQuestionIds: [], selectedActionIds: []};
  const first = {...common, actionIds: ['action:e1'], selectedFactIds: [], factIds: [], throughMs: 1200};
  const second = {...common, actionIds: [], selectedFactIds: ['f'], factIds: ['f'], throughMs: 2400};
  const point = {...second, blockIds: [2], sceneIds: [2], text: 'Ира сомневалась 🗝.'};
  const unknown = {segmentId: 's', basis: 'unknown', characterId: ''};
  const status = {kind: 'suspicion', certainty: 'reported', roles: memory.facts[0].roles, knowledge: [],
    participants: {speaker: {...unknown, characterId: 'p1', basis: 'direct', frameIds: ['f1']},
      actor: {...unknown, segmentId: 'q', basis: 'introduction', identityId: 's', frameIds: ['f1']},
      subject: unknown, addressee: {...unknown, segmentId: 'q', basis: 'reply', replyId: 's', frameIds: ['f1']}}};
  const frame = {frameId: 'f1', timeMs: 2340};
  const claim = {sourceId: 'f', text: point.text, start: 0, end: Array.from(point.text).length,
    segmentIds: ['q','s'], eventIds: ['e2'], frames: [frame], frameIds: ['f1'], status};
  const result = {...options, insightId: 'selected', elapsedMs: 42, analysisId: 'v', draftAnalysisId: 'v',
    selectionVersion: 1, claimsVersion: 1, storyDigest: 'digest', target: null,
    facts: [{...memory.facts[0], ...status, startMs: 2100, segmentIds: ['q','s'], revealedMs: 2400,
      frames: [{...frame, segmentIds: ['s'], eventIds: []}]}],
    selection: {memoryId: 'memory', storyDigest: 'digest', options: draftGoal, wordBudget: 90, sourceWords: 4,
      selectedIds: ['f'], mandatoryIds: ['f'], importantIds: ['f'], later: {}, questions: {},
      choices: [], outcomes: [], dependencies: [], decisions: [{id: 'action:e1', selected: false, reason: 'Исключено автором'},
        {id: 'f', selected: true, reason: 'Включено автором'}]},
    scenes: [first, second].map((s, i) => ({...analysis.scenes[i], ...s, blocks: [{...analysis.scenes[i].blocks[0], ...s}]})),
    threads: [{...point, title: 'Встреча'}], links: [], plan: [point], recap: [{...point, claims: [claim]}]};
  reply(calls('insight')[0], {result});
  await settle();
  expect(field('.decisions').textContent).toContain('Исключено автором');
  expect(field('app-insights').textContent?.match(/Выбрано: f/g)).toHaveLength(4);
  expect(field('.claim').textContent).toContain('00:00:02.300 — 00:00:02.400 · Теперь знаю.');
  expect(field('.claim').textContent).toMatch(/ответ: s\s*· кадры роли: f1/);
  expect(field('.claim').textContent).toMatch(/представление: s\s*· кадры роли: f1/);
  expect(calls('insight')).toHaveLength(1);
  await click('.claim-frame');
  const address = {paragraph: 1, claim: 1, frameId: 'f1', sourceId: 'f'};
  expect(calls('insight')[1].params).toMatchObject({insightId: 'selected', claimFrame: address});
  const shot = {result: null, claimFrame: {...address, ...frame, insightId: 'selected', png: 'YWJj'}};
  reply(calls('insight')[1], shot);
  await settle();
  expect(field('.claim img').getAttribute('src')).toContain('YWJj');
  await click('.claim-frame');
  const late = calls('insight').at(-1)!;
  await click('[data-kind=draft]');
  reply(calls('insight').at(-1)!, {result});
  await settle();
  reply(late, shot);
  await settle();
  expect(field('.claim img')).toBeNull();
  for (const bad of [point, ...[{end: point.text.length}, {status: {...status, certainty: 'confirmed'}},
    {sourceId: 'action:e1'}, {frames: [{...frame, timeMs: 3400}]}].map(edit => ({...point, claims: [{...claim, ...edit}]}))]) {
    await click('[data-kind=draft]');
    reply(calls('insight').at(-1)!, {result: {...result, recap: [bad]}});
    await settle();
    expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
  }
  await click('[data-kind=draft]');
  reply(calls('insight').at(-1)!, {result: {...result, plan: [{...point, selectedActionIds: ['action:e1']}]}});
  await settle();
  expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
});

// @verifies REQ-FACT-001
// @verifies REQ-PLT-006
it.each([2400, 2500])('проверяет вопрос по выбранной памяти и срезу %i без повторной генерации', async throughMs => {
  const question = {...phrase, text: 'Кто там?'};
  const {click, field, calls, reply, settle} = await setup(false, [], events, [question]);
  const draft = {kind: 'draft', insightId: 'asked', memoryId: 'memory', target: null, elapsedMs: 1,
    selectionVersion: 1, claimsVersion: 1};
  const common = {memoryId: 'memory', factIds: [], selectedFactIds: [], selectedActionIds: []};
  const first = {...common, actionIds: ['action:e1'], throughMs: 1200, questionIds: [], selectedQuestionIds: []};
  const second = {...common, actionIds: [], throughMs, questionIds: ['s'], selectedQuestionIds: ['s']};
  const point = {...second, blockIds: [3], sceneIds: [2], text: 'Раздался вопрос.'};
  const frame = {frameId: 'f5', timeMs: 2500};
  const speaker = {segmentId: 's', basis: 'direct', characterId: 'p5', frameIds: ['f5'], reason: 'Артикуляция'};
  const saved = {...memory, storyDigest: 'digest', story: {dialogueId: 'd', transcriptId: 't', actions: [],
    frames: [frame], segments: [{...question, speaker, revealedMs: 2400}]}};
  const hidden = throughMs < 2500;
  const claim = {sourceId: 's', start: 0, end: point.text.length, text: point.text, segmentIds: ['s'], eventIds: ['e2'],
    frames: hidden ? [] : [frame], frameIds: hidden ? [] : ['f5'],
    status: {kind: 'question', speaker: hidden ? {segmentId: 's', characterId: '', basis: 'unknown'} : speaker}};
  const result = {...draft, facts: [], storyDigest: 'digest',
    selection: {memoryId: 'memory', storyDigest: 'digest', options: {}, wordBudget: null, sourceWords: 4,
      selectedIds: ['s'], mandatoryIds: [], importantIds: [], later: {}, questions: {s: throughMs},
      choices: [], outcomes: [], dependencies: [], decisions: []},
    scenes: [
      {...analysis.scenes[0], ...first, blocks: [{...analysis.scenes[0].blocks[0], ...first}]},
      {...analysis.scenes[1], ...second, blocks: [
        {...analysis.scenes[1].blocks[0], ...first, actionIds: [], throughMs: 2400},
        {...second, text: point.text, eventIds: []},
      ]},
    ],
    threads: [{...point, title: 'Вопрос'}], links: [], plan: [point], recap: [{...point, claims: [claim]}]};
  await click('app-insights .toggle');
  reply(calls('insights')[0], {items: [facts, draft]});
  await settle();
  for (const invalid of [false, true]) {
    await click('[data-kind=draft]');
    reply(calls('insight').at(-1)!, {result: invalid ? {...result, recap: [{...point, claims: [{...claim,
      status: {kind: 'question', speaker: {...speaker, characterId: 'foreign'}}}]}]} : result});
    await settle();
    expect(calls('insight').at(-1)!.params).toEqual({...key, insightId: 'memory'});
    reply(calls('insight').at(-1)!, {result: saved});
    await settle();
    if (invalid) expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
    else {
      expect(field('.claim').textContent).toContain('Вопрос · e2');
      expect(field('.claim').textContent).toContain(hidden ? 'не установлено' : 'p5');
      expect(!!field('.claim-frame')).toBe(!hidden);
    }
  }
  expect(calls('generateInsight')).toHaveLength(0);
});

// @verifies REQ-PLT-002
// @verifies REQ-FACT-008
it('различает два действия внутри предложения и не выдаёт фон и речь за опоры смешанного события', async () => {
  const b = {frameId: 'b', timeMs: 2350};
  const background = {frameId: 'c', timeMs: 2380};
  const {root, click, field, calls, reply, settle} = await setup(false, [], [events[0], {
    ...events[1], frames: [b, background], roles: {speaker: [], addressee: [], subject: [],
      actor: [{sourceId: 'b', basis: 'frame', faceId: 'p2', name: '', quote: '', confirmed: false}]},
  }]);
  const draft = {kind: 'draft', insightId: 'two', memoryId: 'memory', target: null, elapsedMs: 1,
    selectionVersion: 1, claimsVersion: 1};
  const actionIds = ['action:e1', 'action:e2'];
  const scope = {memoryId: 'memory', throughMs: 2400, factIds: [], selectedFactIds: [], questionIds: [],
    selectedQuestionIds: [], actionIds, selectedActionIds: actionIds};
  const first = 'Нашли письмо ✉️,';
  const last = 'а потом его спрятали.';
  const text = `${first} ${last}`;
  const point = {...scope, blockIds: [1], sceneIds: [1], text};
  const left = {sourceId: actionIds[0], text: first, start: 0, end: Array.from(first).length, segmentIds: [],
    eventIds: ['e1'], frameIds: ['a'], frames: events[0].frames, status: {kind: 'visual', actors: []}};
  const right = {sourceId: actionIds[1], text: last, start: left.end + 1, end: Array.from(text).length,
    segmentIds: [], eventIds: ['e2'], frameIds: ['b'], frames: [b],
    status: {kind: 'mixed', actors: [{frameId: 'b', characterId: 'p2', basis: 'frame', confirmed: false}]}};
  const result = {...draft, facts: [], storyDigest: 'digest',
    selection: {memoryId: 'memory', storyDigest: 'digest', options: {}, wordBudget: null, sourceWords: 4,
      selectedIds: actionIds, mandatoryIds: [], importantIds: [], later: {}, questions: {},
      choices: [], outcomes: [], dependencies: [], decisions: []},
    scenes: [{...analysis.scenes[0], ...scope, blocks: [{...scope, text, eventIds: ['e1', 'e2']}]}],
    threads: [{...point, title: 'Письмо'}], links: [], plan: [point], recap: [{...point, claims: [left, right]}]};
  await click('app-insights .toggle');
  reply(calls('insights')[0], {items: [facts, draft]});
  await settle();
  await click('[data-kind=draft]');
  reply(calls('insight')[0], {result});
  await settle();
  const claims = root.querySelectorAll('.claim');
  expect(claims).toHaveLength(2);
  expect(claims[0].textContent).toContain('кадр a');
  expect(claims[1].textContent).toContain('p2 · b · не подтверждено');
  expect(claims[1].textContent).not.toContain('Теперь знаю');
  expect(claims[1].querySelectorAll('button')).toHaveLength(1);
  for (const edit of [{frames: [background], frameIds: ['c']}, {segmentIds: ['s']}, {status: left.status}]) {
    await click('[data-kind=draft]');
    reply(calls('insight').at(-1)!, {result: {...result, recap: [{...point, claims: [left, {...right, ...edit}]}]}});
    await settle();
    expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
  }
  await click('[data-kind=draft]');
  reply(calls('insight').at(-1)!, {result});
  await settle();
  await click('.draft-review');
  expect(calls('generateInsight')[0].params).toEqual({...key, kind: 'draftReview',
    draftId: 'two', memoryId: 'memory', target: TestBed.inject(Profiles).assignments().audit});
});

// @verifies REQ-FACT-004
// @verifies REQ-FACT-007
it('показывает отчёт варианта без обычного пересказа, не подменяет его вывод перепроверкой', async () => {
  const {click, field, calls, reply, settle, emit} = await setup();
  const draft = {kind: 'draft', insightId: 'variant', memoryId: 'memory', claimsVersion: 1, selectionVersion: 1};
  const report = {kind: 'draftReview', draftId: 'variant', insightId: 'report', memoryId: 'memory', elapsedMs: 1, target: text};
  const row = {claimId: 'claim', paragraph: 1, sentence: 1, text: 'Она знала.', claim: 'Она знала', status: 'confirmed',
    reason: 'По памяти', correction: '', segmentIds: ['s'], eventIds: ['e2'], sceneIds: [1], factIds: ['f']};
  await click('app-insights .toggle');
  reply(calls('insights')[0], {items: [facts, draft, report]});
  await settle();
  await click('[data-kind=draftReview]');
  reply(calls('insight')[0], {result: {...report, storyDigest: 'digest', scenes: [{title: 'Раскрытие', summary: 'Узнала о письме.'}],
    rows: [row, {...row, claimId: 'missing', status: 'missing', paragraph: 0, claim: 'Открыла дверь.'}]}});
  await settle();
  expect(field('app-insights').textContent).toMatch(/По памяти.*Теперь знаю.*Сцена варианта 1.*Раскрытие.*Возможные пропуски.*Открыла дверь/s);
  await click('.verify');
  const options = {kind: 'draftVerification', draftId: 'variant', reportId: 'report', claimId: 'claim',
    memoryId: 'memory', target: text, visual: false};
  expect(calls('generateInsight')[0].params).toEqual({...key, ...options});
  emit({...insight, event: 'insightReady', insightId: 'check'});
  await settle();
  const refs = {segmentIds: ['s'], frameIds: []};
  reply(calls('insight')[1], {result: {...options, insightId: 'check', elapsedMs: 2, row,
    frames: [], targetSegmentIds: ['s'], shownIds: ['s'], omittedPhrases: 0, proposal: null,
    primary: {...refs, explanation: 'Узнала только сейчас', alternative: 'Догадка', certainty: 'clear', basis: 'Теперь'},
    judgement: {...refs, comparison: 'Ошибка памяти', verdict: 'conflict', limitation: 'Только речь', quoteId: ''}}});
  await settle();
  expect(field('.verification').textContent).toMatch(/По памяти.*Догадка.*Противоречие.*Ошибка памяти/s);
  expect(field('app-insights .accept')).toBeNull();
});

// @verifies REQ-FACT-008
// @verifies REQ-GEN-015
it('проверяет предложение по кадру, не передаёт замену при принятии, открывает обе версии', async () => {
  const {click, calls, field, emit, reply, settle, root} = await setup();
  const memoryId = 'memory', draftId = 'original', verificationId = 'check', proposalId = 'suggestion';
  const draft = {kind: 'draft', insightId: draftId, memoryId, elapsedMs: 1, target: null, selectionVersion: 1, claimsVersion: 1};
  const source = {draftId, memoryId, reportId: 'report', claimId: 'claim'};
  const verification = {...source, kind: 'draftVerification', insightId: verificationId, target: video, visual: true};
  const before = 'Потеряла письмо.', after = 'Нашла письмо.';
  const frame = {frameId: 'a', timeMs: 1200};
  const actionIds = ['action:e1'];
  const row = {claimId: 'claim', paragraph: 1, sentence: 1, text: before, claim: before, status: 'uncertain',
    reason: 'По памяти', correction: '', segmentIds: [], eventIds: ['e1'], sceneIds: [1], factIds: actionIds, actionFrames: [frame]};
  const refs = {segmentIds: [], frameIds: ['a']};
  const evidence = {row, primary: {...refs, certainty: 'clear', basis: 'Письмо в руках', explanation: after, alternative: 'Догадка'},
    judgement: {...refs, verdict: 'conflict', quoteId: '', comparison: 'Письмо найдено', limitation: 'Один кадр'}};
  await click('app-insights .toggle');
  reply(calls('insights')[0], {items: [facts, draft, verification]});
  await settle();
  const read = async (result: object) => {
    reply(calls('insight').at(-1)!, {result});
    await settle();
  };
  await click('[data-kind=draftVerification]');
  await read({...verification, ...evidence, frames: [{...frame, png: 'AA=='}], shownIds: [], targetSegmentIds: [], proposal: null});
  await click('.retry-draft');
  const options = {...source, verificationId, kind: 'draftProposal', target: text};
  expect(calls('generateInsight')[0].params).toEqual({...key, ...options});
  await click('app-insights .stop');
  emit({...insight, event: 'stopped'});
  await settle();
  expect(field('.accept')).toBeNull();
  await click('.retry-draft');
  emit({...insight, runId: 'i2', event: 'insightReady', insightId: proposalId});
  await settle();
  const confirmed = {...row, claimId: 'new', text: after, claim: after, status: 'confirmed', coveredIds: actionIds};
  const confirmation = {...evidence, row: confirmed, frames: [{...frame, png: 'AA=='}], shownIds: [], targetSegmentIds: [],
    proposal: null, judgement: {...evidence.judgement, verdict: 'confirmed', comparison: 'Кадр подтверждает замену'}};
  const suggestion = {...options, insightId: proposalId, elapsedMs: 2, ...evidence, confirmation,
    edit: {paragraph: 1, before, after, replacement: after.slice(0, -1), start: 0, end: before.length - 1},
    review: {storyDigest: 'digest', rows: [confirmed]}};
  await read(suggestion);
  expect(field('.draft-proposal').textContent).toMatch(/Потеряла письмо.*Нашла письмо.*Письмо в руках.*Подтверждено/s);
  expect(field('.draft-proposal').textContent).toContain('Кадр подтверждает замену');
  await click('.reject');
  expect(calls('generateInsight')).toHaveLength(2);
  await click('[data-kind=draftProposal]');
  await read({...suggestion, verificationId: 'another'});
  expect(field('.accept')).toBeNull();
  for (const change of [{verdict: 'conflict'}, {frameIds: ['other']}]) {
    await click('[data-kind=draftProposal]');
    await read({...suggestion, confirmation: {...confirmation, judgement: {...confirmation.judgement, ...change}}});
    expect(field('.accept')).toBeNull();
  }
  await click('[data-kind=draftProposal]');
  await read({...suggestion, edit: {...suggestion.edit, after: after + ' Ещё одна правка.'}});
  expect(field('.accept')).toBeNull();
  await click('[data-kind=draftProposal]');
  await read(suggestion);
  await click('.accept');
  const accepted = {...source, verificationId, proposalId, kind: 'draft'};
  expect(calls('generateInsight')[2].params).toEqual({...key, ...accepted, accept: true});
  emit({...insight, runId: 'i3', event: 'insightReady', insightId: 'copy'});
  await settle();
  const scope = {memoryId, throughMs: 2400, factIds: [], selectedFactIds: [], questionIds: [],
    selectedQuestionIds: [], actionIds, selectedActionIds: actionIds};
  const point = {...scope, blockIds: [1], sceneIds: [1], text: 'Авторский план'};
  const variant = (value: string) => ({...draft, facts: [], storyDigest: 'digest',
    selection: {memoryId, storyDigest: 'digest', options: {}, wordBudget: null, sourceWords: 4,
      selectedIds: actionIds, mandatoryIds: [], importantIds: [], later: {}, questions: {},
      choices: [], outcomes: [], dependencies: [], decisions: []},
    scenes: [{...analysis.scenes[0], ...scope, blocks: [{...scope, text: 'Ручная правка', eventIds: ['e1', 'e2']}]}],
    threads: [{...point, title: 'Письмо'}], links: [], plan: [point], recap: [{...point, text: value,
      claims: [{text: value, sourceId: actionIds[0], start: 0, end: value.length, segmentIds: [], eventIds: ['e1'],
        frameIds: ['a'], frames: [frame], status: {kind: 'visual', actors: []}}]}]});
  const copy = {...variant(after), ...accepted, insightId: 'copy'};
  await read(copy);
  expect(root.querySelectorAll('[data-kind=draft]')).toHaveLength(2);
  await click('[data-kind=draft][aria-pressed=false]');
  await read(variant(before));
  expect(field('app-insights').textContent).toContain(before);
  await click('[data-kind=draft]');
  await read(copy);
  expect(field('app-insights').textContent).toContain('принято предложение suggestion');
  expect(field('app-insights').textContent).toContain('Авторский план');
  expect(calls('generateInsight')).toHaveLength(3);
});

// @verifies REQ-SCN-004
// @verifies REQ-PLT-006
it('позднее раскрытие после разделения сцены сохраняет исходную сцену пункта', async () => {
  const { click, field, calls, reply, settle } = await setup(true, [], [
    { eventId: 'e1', text: 'Речь.', segmentIds: ['s'] },
    { eventId: 'e2', text: 'Дверь.', segmentIds: [], frames: [{ frameId: 'b', timeMs: 2500 }] },
  ]);
  const draft = {kind: 'draft', insightId: 'late', memoryId: 'memory', target: null, elapsedMs: 10,
    draftAnalysisId: 'v', selectionVersion: 1};
  const common = {memoryId: 'memory', questionIds: [], selectedQuestionIds: [], selectedActionIds: []};
  const first = {...common, actionIds: [], factIds: ['f'], selectedFactIds: [], throughMs: 2400};
  const second = {...common, actionIds: ['action:e2'], factIds: [], selectedFactIds: [], throughMs: 2500};
  const late = {...first, selectedFactIds: ['f'], throughMs: 2600};
  const point = {...late, sceneIds: [1], blockIds: [3], text: 'Ира сомневалась.'};
  const result = {...draft, analysisId: 'v', storyDigest: 'digest',
    facts: [{...memory.facts[0], eventIds: ['e1']}],
    selection: {memoryId: 'memory', storyDigest: 'digest', options: {}, wordBudget: null, sourceWords: 4,
      selectedIds: ['f'], mandatoryIds: ['f'], importantIds: ['f'], later: {f: 2600}, questions: {},
      choices: [], outcomes: [], dependencies: [], decisions: []},
    scenes: [
      {...analysis.scenes[0], ...late, blocks: [{...first, text: 'Речь.', eventIds: ['e1']}]},
      {...analysis.scenes[1], ...second, throughMs: 2600, blocks: [
        {...second, text: 'Дверь.', eventIds: ['e2']}, {...late, text: 'Сомнения.', eventIds: []}]},
    ],
    threads: [{...late, title: 'Встреча', text: 'Встреча.', sceneIds: [1]},
      {...second, throughMs: 2600, title: 'Дверь', text: 'Дверь.', sceneIds: [2]}],
    links: [], plan: [point], recap: [point]};
  await click('app-insights .toggle');
  reply(calls('insights')[0], {items: [facts, draft]});
  await settle();
  await click('[data-kind=draft]');
  reply(calls('insight')[0], {result});
  await settle();
  expect(field('app-insights').textContent).toContain('Ира сомневалась. Сцены: 1');
  for (const key of ['scenes', 'threads'] as const) {
    await click('[data-kind=draft]');
    const changed = result[key].map((row, i) => ({...row, selectedFactIds: i ? ['f'] : []}));
    reply(calls('insight').at(-1)!, {result: {...result, [key]: changed}});
    await settle();
    expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
  }
  await click('[data-kind=draft]');
  reply(calls('insight').at(-1)!, {result: {...result, plan: [{...point, sceneIds: [2]}]}});
  await settle();
  expect(field('app-insights [role=alert]').textContent).toContain('не соответствует');
});

// @verifies REQ-FACT-008
it('отдельный вариант не меняет сцены; отмена и запоздалое чтение не подменяют результат', async () => {
  const { click, field, calls, reply, settle, emit, root } = await setup(true);
  await click('app-insights .toggle');
  reply(calls('insights')[0], { items: [voices, facts] });
  await settle();
  await click('[data-kind=facts]');
  reply(calls('insight')[0], { result: memory });
  await settle();
  await click('.draft');
  const options = { kind: 'draft', memoryId: 'memory', modelsForDraft: { blocks: text, recap: text } };
  expect(calls('generateInsight')[0].params).toEqual({ ...key, ...options, analysisId: 'v', sceneModels: { blocks: text } });
  await click('app-insights .stop');
  emit({ ...insight, event: 'stopped' });
  emit({ ...insight, event: 'insightReady', insightId: 'late' });
  await settle();
  expect(calls('insight')).toHaveLength(1);
  expect(field('app-insights article').textContent).toContain('Подозрение');
  await click('.draft');
  emit({ ...insight, runId: 'i2', event: 'insightReady', insightId: 'new' });
  await settle();
  reply(calls('insight')[1], { result: { ...options, insightId: 'new', target: null, elapsedMs: 150,
    scenes: analysis.scenes, recap: [{ text: 'Другой пересказ', sceneIds: [1] }], threads: [phase], plan: [phase], links: [] } });
  await settle();
  expect(field('app-insights').textContent).toContain('Другой пересказ');
  expect(field('.story').textContent).not.toContain('Другой пересказ');
  expect(calls('saveScenes')).toHaveLength(0);
  await click('[data-kind=facts]');
  await click('.sources button:last-child');
  reply(calls('insight')[2], { result: memory });
  await settle();
  expect(root.querySelector('app-insights article')).toBeNull();
  expect(root.textContent).not.toContain('Другой пересказ');
});
