import { TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';
import { expect, it } from 'vitest';
import { BRIDGE, Cast, Command, Message, Project } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';
import { Profiles } from '../../models/profiles';
import { CastView } from '../cast';

const faces = Array.from({ length: 49 }, (_, i) => ({ faceId: `f${i}`, timeMs: i * 500, jpeg: 'AA==' }));
const groups = Array.from({ length: 25 }, (_, i) => ({
  id: `p${i}`, name: i === 1 ? 'Аня' : '', firstMs: 1250, excluded: false,
  count: faces.length, samples: faces.slice(0, 3),
}));
const saved = { castId: 'v1', groups };
const speech = { bundleId: 'asr', revision: 'r1', title: 'Whisper' };
const target = { baseUrl: 'http://127.0.0.1:8080/v1', context: 65536, reasoning: 'off', model: 'vision' } as const;
const evidence = {
  name: 'Аня', segmentId: 's1', text: 'Я Аня', timeMs: 1800, frameId: 'f45', jpeg: 'AQ==',
  speaker: 'p1', addressee: '', subject: 'p1', reason: 'Представление.', conflict: false,
};
const project: Project = {
  path: 'D:\\Проект', name: 'Серия', film: 'film.mkv', inputRevision: 'input', csv: '', voiceDir: '',
  mode: 'narration', radiusSeconds: 15, readingSpeed: 15, lineLimit: 42, audioStream: null,
  allowSilent: false, unavailable: [], cache: { bytes: 0, errors: [] }, warning: '',
};

async function setup(cast: Cast | null = saved, installed = true, mobile = false, voice = false, talk = false,
  alignmentModels: object[] = []) {
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const calls = (method: Command['method']) => commands.filter(c => c.method === method);
  const reply = (command: Command, result: object) =>
    send({ type: 'response', requestId: command.requestId, result });
  const bridge = testBridge((cmd, emit) => {
    send = emit;
    commands.push(cmd);
    if (cmd.method === 'models') reply(cmd, {
      models: [], speechModels: [speech], alignmentModels, faceModels: installed ? [{ state: 'downloaded' }] : [],
      comparisonModels: [
        ...(mobile ? [{ bundleId: 'sangwan001/findly-mobilefacenet', state: 'downloaded' }] : []),
        ...(voice ? [{ bundleId: 'Wespeaker/wespeaker-voxceleb-resnet34-LM', state: 'downloaded' }] : []),
        ...(talk ? [{ bundleId: 'taaranath/TalkNet_ASD', state: 'downloaded' }] : []),
      ],
    });
    if (cmd.method === 'audioTracks') reply(cmd, {
      film: project.film, inputRevision: project.inputRevision, tracks: [{ index: 2, language: 'rus' }],
    });
    if (cmd.method === 'cast' && calls('cast').length === 1) reply(cmd, { cast });
    if (cmd.method === 'recognizeCast') reply(cmd, { runId: `run${calls('recognizeCast').length}` });
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const app = fixture.componentInstance;
  app.ready.set(true);
  app.restore(project);
  app.tab.set('Персонажи');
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
  const buttons = (selector: string) => root.querySelectorAll<HTMLButtonElement>(selector);
  const page = async (offset = 0) => {
    reply(calls('castFaces').at(-1)!, { faces: faces.slice(offset, offset + 48), total: faces.length });
    await settle();
  };
  await settle();
  const view: CastView = fixture.debugElement.query(By.directive(CastView)).componentInstance;
  const choose = async (selector: string, value: string) => {
    const field = root.querySelector<HTMLSelectElement>(selector)!;
    field.value = value;
    field.dispatchEvent(new Event('change'));
    await settle();
  };
  return { app, view, root, calls, click, buttons, button, page, reply, settle, choose, emit: (m: Message) => send(m) };
}

// @verifies REQ-CAST-002
it.each([[true, false], [false, true], [true, true]])('для двух моделей требует оба комплекта (%s, %s)', async (face, mobile) => {
  const { choose, calls, button, click, emit, settle, root } = await setup({ ...saved, canRegroup: true }, face, mobile);
  await choose('.face-model', 'ensemble');
  const start = button('Повторно сопоставить лица');
  expect(start.disabled).toBe(!(face && mobile));
  if (!face || !mobile) return;
  await click(start);
  expect(calls('recognizeCast')[0].params).toEqual({
    inputRevision: 'input', castId: 'v1', operation: 'regroup', faceModel: 'ensemble',
  });
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'failed',
    error: { code: 'model', stage: 'cast', message: 'Повреждён комплект' } });
  await settle();
  expect(root.querySelector('[role=alert]')?.textContent).toContain('Повреждён комплект');
  expect(root.querySelector<HTMLSelectElement>('.face-model')!.value).toBe('ensemble');
  expect(calls('recognizeCast')).toHaveLength(1);
});

// @verifies REQ-CAST-002
// @verifies REQ-CAST-004
it('без весов открывает спорную пару с другой страницы, не заменяет выбор и ждёт подтверждения', async () => {
  const suggestions = [{ id: 'p24', targetId: 'p1', score: 0.7295600771903992, reason: 'Разные ракурсы', voiceSupport: true as const }];
  const { root, click, buttons, calls, page, reply, settle } = await setup({ ...saved, suggestions }, false);
  const list = root.querySelector<HTMLDetailsElement>('.pairs')!;
  list.open = true;
  expect(list.querySelectorAll('img')).toHaveLength(6);
  expect(list.textContent).toMatch(/p24.*Аня.*Сходство: 0,73 · Разные ракурсы/s);
  // @verifies REQ-CAST-011
  expect(list.textContent).toContain('Совпал голос с подтверждённой артикуляцией в обеих группах');
  expect(suggestions[0].score).toBe(0.7295600771903992);
  const compare = buttons('.pair button')[0];
  await click(buttons('.group')[0]);
  expect(compare.disabled).toBe(true);
  await page();
  await click(buttons('.faces button')[0]);
  expect(compare.disabled).toBe(true);
  await click('Снять выбор');
  await click(compare);
  expect(calls('castFaces').at(-1)?.params).toMatchObject({ id: 'p24' });
  expect(root.textContent).toContain('Переименование сохранит спорные пары');
  expect(root.textContent).toContain('исчезнут только пары с изменёнными группами');
  expect(buttons('.confirm-merge')[0].disabled).toBe(true);
  await page();
  expect(compare.disabled).toBe(true);
  await click('Отмена');
  expect(calls('editCast')).toHaveLength(0);
  list.open = true;
  await click(compare);
  await page();
  await click('Подтвердить объединение');
  expect(compare.disabled).toBe(true);
  expect(calls('editCast')[0].params).toEqual({
    inputRevision: 'input', castId: 'v1', id: 'p24', action: 'merge', targetId: 'p1',
  });
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: groups.slice(0, 24) } });
  await settle();
  expect(root.querySelector('.pairs')).toBeNull();
});

// @verifies REQ-CAST-010
// @verifies REQ-FACT-011
it('показывает смену и пропуск по словам и передаёт выбранную версию без весов CTC', async () => {
  const model = { bundleId: 'ctc', revision: 'v1', title: 'CTC', state: 'available' };
  const cast: Cast = { ...saved, dialogues: { voiceModel: 'community', transcriptId: 'old', speakers: [{
    segmentId: 's1', startMs: 1200, endMs: 2400, text: 'Да? Да! Да.', voice: '', faceId: '', name: '',
    status: 'unknown', basis: 'unknown', reason: 'Смена', frameIds: [], words: [
      { index: 0, raw: 'Да?', normalized: 'да', startMs: 1210, endMs: 1460, voice: 'V1', reason: '' },
      { index: 1, raw: 'Да!', normalized: 'да', startMs: 1460, endMs: 1810, voice: 'V2', reason: '' },
      { index: 2, raw: 'Да.', normalized: 'да', voice: '', reason: 'Нет времени слова.' },
    ],
  }] } };
  const { root, click, calls, reply, settle, choose } = await setup(cast, false, false, false, true, [model]);
  expect(root.querySelector('app-speaker-rows')!.textContent)
    .toMatch(/Да\?.*1210–1460.*V1.*Да!.*1460–1810.*Смена голоса:.*V2.*Да\..*Неизвестно: Нет времени слова/s);
  TestBed.inject(Profiles).assignments.set({ events: target });
  await click('Найти расшифровки');
  const transcript = { ...speech, streamIndex: 2, transcriptId: 't2', segments: [{}] };
  reply(calls('transcript')[0], { transcript });
  await settle();
  const alignment = { bundleId: 'ctc', revision: 'v1', sourceTranscriptId: 't2' };
  expect(calls('transcript')[1].params).toEqual({ ...calls('transcript')[0].params, alignment });
  reply(calls('transcript')[1], { transcript: { ...transcript, transcriptId: 'words', alignment } });
  await settle();
  expect(root.textContent).toMatch(/Исходная.*Время слов · CTC/s);
  await choose('app-cast select', 'words');
  expect(calls('recognizeCast')).toHaveLength(0);
  await click('Распознать персонажей и диалоги');
  expect(calls('recognizeCast')[0].params).toMatchObject({ transcriptId: 'words', voiceModel: 'community' });
});

// @verifies REQ-CAST-010
it('без весов читает диалоги, но не запускает ни один способ всей дорожки без TalkNet', async () => {
  const { root, click, calls, reply, settle, choose, button } = await setup({
    ...saved, dialogues: { voiceModel: 'community', transcriptId: 'old', speakers: [{
      segmentId: 's1', startMs: 1200, endMs: 2400, text: 'Привет!', voice: 'V1', faceId: 'P002',
      name: '', mentionedName: 'Ирина', status: 'candidate', basis: 'profile', reason: 'За кадром', frameIds: [],
    }] },
  }, false);
  expect(root.textContent).toMatch(/Community-1.*Расшифровка: old.*Привет!.*P002.*За кадром/s);
  const search = root.querySelector<HTMLInputElement>('app-speaker-rows input')!;
  search.value = 'ирина';
  search.dispatchEvent(new Event('input'));
  await settle();
  expect(root.querySelector('app-speaker-rows strong')!.textContent!.trim()).toBe('По голосовому профилю: P002');
  expect(root.textContent).toContain('О ком говорят: Ирина. Упоминание не связывает имя с лицом в кадре.');
  TestBed.inject(Profiles).assignments.set({ events: target });
  await click('Найти расшифровки');
  reply(calls('transcript')[0], { transcript: { ...speech, streamIndex: 2, transcriptId: 't2', segments: [{}] } });
  await settle();
  await choose('app-cast select', 't2');
  expect(root.querySelector<HTMLSelectElement>('.name-model')!.value).toBe('community');
  expect(root.textContent).toContain('TalkNet не устанавливает Community-1');
  expect(calls('recognizeCast')).toHaveLength(0);
  expect(root.textContent).toMatch(/в основном окружении.*uv sync --locked --extra speech.*отдельное окружение с pyannote\.audio 4\.0\.4/s);
  for (const method of ['community', 'tracks']) {
    await choose('.name-model', method);
    expect(button('Распознать персонажей и диалоги').disabled).toBe(true);
    expect(root.textContent).toContain('Подключите TalkNet');
  }
  await choose('.name-model', '');
  expect(button('Определить имена').disabled).toBe(false);
});

// @verifies REQ-CAST-010
// @verifies REQ-CAST-011
it.each(['', 'profiles'])('предупреждает об удалении диалогов и подсказок до определения имён (%s)', async method => {
  const { root, click, calls, reply, settle, choose, emit } = await setup({
    ...saved, dialogues: { voiceModel: 'tracks', transcriptId: 'old', speakers: [] },
    suggestions: [{ id: 'p1', targetId: 'p2', score: 0.7, reason: 'Похожи', voiceSupport: true }],
  }, false, false, true, true);
  TestBed.inject(Profiles).assignments.set({ events: target });
  await click('Найти расшифровки');
  reply(calls('transcript')[0], { transcript: { ...speech, streamIndex: 2, transcriptId: 't2', segments: [{}] } });
  await settle();
  await choose('app-cast select', 't2');
  const warning = 'После успешного определения имён сохранённые диалоги и голосовые подсказки';
  await choose('.name-model', 'tracks');
  expect(root.textContent).not.toContain(warning);
  await choose('.name-model', method);
  expect(root.textContent).toContain(warning);
  await click('Определить имена');
  expect(root.textContent).toMatch(/Расшифровка: old.*Совпал голос/s);
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'castReady' });
  await settle();
  reply(calls('cast')[1], { cast: { ...saved, castId: 'v2',
    suggestions: [{ id: 'p1', targetId: 'p2', score: 0.7, reason: 'Похожи' }] } });
  await settle();
  expect(root.textContent).toContain('Похожи');
  expect(root.textContent).not.toMatch(/Расшифровка: old|Совпал голос|После успешного определения имён/);
});

// @verifies REQ-CAST-010
it.each(['tracks', 'community'])('запускает %s по каталогу и сохраняет старые диалоги при отмене', async voiceModel => {
  const cast: Cast = { ...saved, dialogues: { voiceModel: 'tracks', transcriptId: 'old', speakers: [{
    segmentId: 's1', startMs: 1200, endMs: 2400, text: 'Привет!', voice: 'V1', faceId: 'P002',
    name: '', status: 'candidate', basis: 'direct', reason: 'Лицо в кадре', frameIds: ['f1'],
  }] } };
  const { app, choose, calls, click, reply, settle, button, emit, root } =
    await setup(cast, false, false, voiceModel === 'tracks', true);
  TestBed.inject(Profiles).assignments.set({ events: target });
  await click('Найти расшифровки');
  reply(calls('transcript')[0], { transcript: { ...speech, streamIndex: 2, transcriptId: 't2', segments: [{}] } });
  await settle();
  await choose('app-cast select', 't2');
  const action = 'Распознать персонажей и диалоги';
  expect(root.querySelector<HTMLSelectElement>('.name-model')!.value).toBe('community');
  expect(root.textContent).toMatch(/Диалоги · .*WeSpeaker.*Расшифровка: old/);
  if (voiceModel === 'tracks') await choose('.name-model', 'tracks');
  expect(button(action).disabled).toBe(false);
  expect(calls('recognizeCast')).toHaveLength(0);
  await click(action);
  expect(calls('recognizeCast')[0].params).toEqual({
    inputRevision: 'input', operation: 'names', castId: 'v1', transcriptId: 't2', target, voiceModel,
  });
  await click('Остановить');
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'stopped' });
  await settle();
  expect(root.querySelector<HTMLSelectElement>('.name-model')!.value).toBe(voiceModel);
  expect(root.textContent).toMatch(/Расшифровка: old.*Привет!.*Совпала артикуляция: P002/s);
  await choose('.name-model', 'tracks');
  expect(button(action).disabled).toBe(voiceModel !== 'tracks');
  app.restore({ ...project, path: 'D:\\Другой' });
  await settle();
  expect(root.textContent).not.toContain('Привет!');
});

// @verifies REQ-CAST-007
// @verifies REQ-FACT-010
it.each([false, true])('явно запрашивает профили для имён только с WeSpeaker (%s)', async installed => {
  const { choose, calls, click, reply, settle, button, emit, root } = await setup(saved, false, false, installed);
  TestBed.inject(Profiles).assignments.set({ events: target });
  await click('Найти расшифровки');
  reply(calls('transcript')[0], { transcript: { ...speech, streamIndex: 2, transcriptId: 't2', segments: [{}] } });
  await settle();
  await choose('app-cast select', 't2');
  await choose('.name-model', 'profiles');
  expect(button('Определить имена').disabled).toBe(!installed);
  if (!installed) return;
  await click('Определить имена');
  expect(calls('recognizeCast')[0].params).toEqual({
    inputRevision: 'input', operation: 'names', castId: 'v1', transcriptId: 't2', target, voiceModel: 'profiles',
  });
  await click('Остановить');
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'stopped' });
  await settle();
  expect(root.querySelector<HTMLSelectElement>('.name-model')!.value).toBe('profiles');
  expect(calls('recognizeCast')).toHaveLength(1);
  expect(root.textContent).toContain('Аня');
});

// @verifies REQ-CAST-002
it('сопоставляет MobileFaceNet без YuNet и SFace, не подменяет модель после ошибки', async () => {
  const { root, calls, click, button, emit, settle, reply } = await setup({ ...saved, canRegroup: true }, false, true);
  expect(calls('models')[0].params).toEqual({ locations: true });
  const select = root.querySelector<HTMLSelectElement>('.face-model')!;
  expect(select.value).toBe('sface');
  expect(button('Повторно сопоставить лица').disabled).toBe(true);
  select.value = 'mobilefacenet';
  select.dispatchEvent(new Event('change'));
  await settle();
  expect(button('Распознать персонажей').disabled).toBe(true);
  await click('Повторно сопоставить лица');
  expect(calls('recognizeCast')[0].params).toEqual({
    inputRevision: 'input', castId: 'v1', operation: 'regroup', faceModel: 'mobilefacenet',
  });
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'failed',
    error: { code: 'model', stage: 'cast', message: 'Нет весов' } });
  await settle();
  expect(root.textContent).toContain('Нет весов');
  expect(calls('recognizeCast')).toHaveLength(1);
  expect(root.querySelector<HTMLSelectElement>('.face-model')!.value).toBe('mobilefacenet');
  await click('Найти расшифровки');
  reply(calls('transcript')[0], { transcript: null });
  await settle();
  expect(calls('transcript')).toHaveLength(1);
  expect(calls('transcript')[0].params).toMatchObject({ bundleId: 'asr' });
});

// @verifies REQ-CAST-002
it('не использует SFace вместо отсутствующей MobileFaceNet', async () => {
  const { root, button, settle } = await setup({ ...saved, canRegroup: true });
  const select = root.querySelector<HTMLSelectElement>('.face-model')!;
  select.value = 'mobilefacenet';
  select.dispatchEvent(new Event('change'));
  await settle();
  expect(button('Повторно сопоставить лица').disabled).toBe(true);
  expect(root.textContent).toContain('Скачайте или подключите MobileFaceNet');
});

// @verifies REQ-CAST-003
it('отличает отсутствие каталога от проверки без лиц и ведёт к комплекту моделей', async () => {
  const { root, click, app } = await setup(null, false);
  expect(root.textContent).toContain('Каталога пока нет');
  expect(root.textContent).not.toContain('Лица не обнаружены');
  await click('Перейти к моделям');
  expect(app.screen()).toBe('models');
});

// @verifies REQ-CAST-002
// @verifies REQ-CAST-003
it('блокирует проект, сохраняет каталог при отмене и сбое, после castReady читает даже пустой результат', async () => {
  const { root, calls, click, button, emit, reply, settle, app } = await setup();
  expect(calls('recognizeCast')).toHaveLength(0);
  const run = { type: 'event', stage: 'cast', runId: 'run1' } as const;
  await click('Распознать персонажей');
  expect(calls('recognizeCast')[0].params).toEqual({ inputRevision: 'input' });
  expect(app.locked()).toBe(true);
  expect(button('Материалы').disabled).toBe(true);
  expect(button('Модели').disabled).toBe(true);
  emit({ ...run, event: 'progress', current: 25, total: 100 });
  await settle();
  expect(root.textContent).toContain('25 из 100');
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: 'run1' });
  emit({ ...run, event: 'stopped' });
  await settle();
  expect(root.textContent).toContain('Аня');
  await click('Распознать персонажей');
  reply(calls('stop')[0], { runId: 'run1', accepted: false });
  emit({ ...run, event: 'castReady' });
  emit({ ...run, event: 'failed', runId: 'run2', error: { code: 'fail', stage: 'cast', message: 'Сбой' } });
  await settle();
  expect(root.textContent).toContain('Сбой');
  expect(root.textContent).toContain('Аня');
  await click('Распознать персонажей');
  emit({ ...run, event: 'castReady', runId: 'run3' });
  await settle();
  expect(app.locked()).toBe(true);
  expect(calls('cast')).toHaveLength(2);
  reply(calls('cast')[1], { cast: { castId: 'new', groups: [] } });
  await settle();
  expect(app.locked()).toBe(false);
  expect(root.textContent).toContain('Лица не обнаружены');
  expect(root.textContent).not.toContain('Аня');
});

// @verifies REQ-CAST-003
it.each(['выбор', 'подтверждение'])('если после castReady каталог исчез, сбрасывает группу, цель и %s', async state => {
  const { view, root, calls, click, buttons, page, emit, reply, settle } = await setup();
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.target')[0]);
  if (state === 'выбор') await click(buttons('.faces button')[0]);
  else await click('Объединить группы…');
  await click('Распознать персонажей');
  emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'castReady' });
  await settle();
  reply(calls('cast')[1], { cast: null });
  await settle();
  expect(root.textContent).toContain('Готовый каталог не найден');
  expect(buttons('.group')).toHaveLength(0);
  expect(view.group()).toBeNull();
  expect(view.target()).toBeNull();
  expect(view.selected().size).toBe(0);
  expect(view.confirming()).toBe(false);
  expect(view.faces()).toHaveLength(0);
});

// @verifies REQ-CAST-003
// @verifies REQ-CAST-004
it.each(['Распознать персонажей', 'Обновить список'])('%s: тот же castId обновляет образцы и открытую страницу без потери выбора', async action => {
  const { calls, click, buttons, page, emit, reply, settle, root } = await setup();
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.target')[0]);
  await click(buttons('.faces button')[0]);
  await click('Следующие');
  await page(48);
  await click(buttons('.faces button')[0]);
  await click(action);
  if (action === 'Распознать персонажей') {
    emit({ type: 'event', stage: 'cast', runId: 'run1', event: 'castReady' });
    await settle();
  }
  const fresh = groups.slice(0, 2).reverse().map(g => ({
    ...g, samples: [{ ...faces[1], jpeg: 'AQ==' }],
  }));
  reply(calls('cast')[1], { cast: { castId: saved.castId, groups: fresh } });
  await settle();
  expect(calls('castFaces')).toHaveLength(3);
  expect(calls('castFaces')[2].params).toEqual({ inputRevision: 'input', castId: 'v1', id: 'p0', offset: 48 });
  reply(calls('castFaces')[2], { faces: [{ ...faces[48], jpeg: 'Ag==' }], total: faces.length });
  await settle();
  expect(buttons('.group')[1].getAttribute('aria-expanded')).toBe('true');
  expect(buttons('.target')[0].getAttribute('aria-pressed')).toBe('true');
  expect(root.querySelector('.current img')?.getAttribute('src')).toContain('AQ==');
  expect(root.querySelector('.faces [aria-pressed=true] img')?.getAttribute('src')).toContain('Ag==');
  await click('Перенести выбранные');
  expect(calls('editCast')[0].params).toMatchObject({ id: 'p0', targetId: 'p1', faceIds: ['f0', 'f48'] });
});

// @verifies REQ-CAST-003
it('ограничивает список, фильтрует и отбрасывает запоздалую страницу другой группы без моделей', async () => {
  const { root, calls, click, button, buttons, page, reply, settle } = await setup(saved, false);
  expect(button('Распознать персонажей').disabled).toBe(true);
  expect(button('Повторно сопоставить лица').disabled).toBe(true);
  expect(button('Перейти к моделям').disabled).toBe(false);
  expect(buttons('.group')).toHaveLength(24);
  expect(buttons('.group')[0].textContent).toContain('Лиц: 49 · с 00:00:01.250');
  expect(buttons('.group')[0].querySelectorAll('img')).toHaveLength(3);
  await click(buttons('.group')[0]);
  const search = root.querySelector<HTMLInputElement>('input[type=search]')!;
  search.value = 'аня';
  search.dispatchEvent(new Event('input'));
  await settle();
  expect(buttons('.group')).toHaveLength(1);
  await click(buttons('.group')[0]);
  expect(calls('castFaces')[1].params).toEqual({ inputRevision: 'input', castId: 'v1', id: 'p1', offset: 0 });
  await page();
  reply(calls('castFaces')[0], { faces: [], total: 0 });
  await settle();
  expect(buttons('.faces button')).toHaveLength(48);
  expect(root.textContent).not.toContain('Обновите каталог');
});

// @verifies REQ-CAST-007
it('сопоставляет отдельно от поиска лиц, выбирает расшифровку без сюжета и останавливает определение имён', async () => {
  const { root, calls, click, button, emit, reply, settle, app, choose } = await setup({ ...saved, canRegroup: true });
  await click('Повторно сопоставить лица');
  expect(calls('recognizeCast')[0].params).toEqual({ inputRevision: 'input', castId: 'v1', operation: 'regroup' });
  const run = { type: 'event', stage: 'cast', runId: 'run1' } as const;
  emit({ ...run, event: 'castReady' });
  await settle();
  reply(calls('cast')[1], { cast: { ...saved, castId: 'v2', canRegroup: false } });
  await settle();
  expect(button('Повторно сопоставить лица').disabled).toBe(true);
  TestBed.inject(Profiles).assignments.set({});
  await click('Найти расшифровки');
  expect(calls('transcript')[0].params).toEqual({ inputRevision: 'input', streamIndex: 2, bundleId: 'asr', revision: 'r1' });
  reply(calls('transcript')[0], { transcript: { ...speech, streamIndex: 2, transcriptId: 't2', segments: [{}] } });
  await settle();
  const select = root.querySelector<HTMLSelectElement>('app-cast select')!;
  expect(select.textContent).toContain('Дорожка 2 · rus · Whisper');
  select.value = 't2';
  select.dispatchEvent(new Event('change'));
  await settle();
  await choose('.name-model', '');
  expect(button('Определить имена').disabled).toBe(true);
  TestBed.inject(Profiles).assignments.set({ events: target });
  await settle();
  await click('Определить имена');
  expect(calls('recognizeCast')[1].params).toEqual({
    inputRevision: 'input', operation: 'names', castId: 'v2', transcriptId: 't2', target,
  });
  expect(calls('sceneSources')).toHaveLength(0);
  expect(app.locked()).toBe(true);
  await click('Остановить');
  expect(calls('stop')[0].params).toEqual({ runId: 'run2' });
  emit({ ...run, runId: 'run2', event: 'stopped' });
  await settle();
  expect(root.textContent).toContain('Определение имён: остановлено');
  expect(root.textContent).toContain('Аня');
  expect(app.locked()).toBe(false);
  expect(root.querySelector<HTMLSelectElement>('app-cast select')!.value).toBe('t2');
});

// @verifies REQ-CAST-007
it('не предлагает пустую расшифровку и не переносит запоздавший ответ в другой проект', async () => {
  const { app, calls, click, button, root, reply, settle } = await setup();
  TestBed.inject(Profiles).assignments.set({ events: target });
  await click('Найти расшифровки');
  const transcript = { ...speech, streamIndex: 2, transcriptId: 'old', segments: [] };
  reply(calls('transcript')[0], { transcript });
  await settle();
  expect(root.textContent).toContain('Нет непустых расшифровок');
  expect(button('Распознать персонажей и диалоги').disabled).toBe(true);
  await click('Найти расшифровки');
  app.restore({ ...project, path: 'D:\\Другой' });
  await settle();
  reply(calls('cast')[1], { cast: saved });
  reply(calls('transcript')[1], { transcript: { ...transcript, segments: [{}] } });
  await settle();
  expect(root.querySelector('app-cast select')).toBeNull();
  expect(button('Распознать персонажей и диалоги').disabled).toBe(true);
  expect(button('Повторно сопоставить лица').disabled).toBe(true);
});

// @verifies REQ-CAST-008
// @verifies REQ-CAST-009
it('показывает основания автоматического и спорного имени, позволяет отклонить назначение', async () => {
  const disputed = { ...groups[0], evidence: [{ ...evidence, conflict: true, subject: 'p0' }] };
  const named = { ...groups[1], autoName: true, evidence: [evidence] };
  const { root, calls, click, buttons, page, reply, settle } = await setup({ castId: 'v1', groups: [disputed, named] });
  expect(buttons('.group')[1].textContent).toContain('Автоматическое имя');
  await click(buttons('.group')[1]);
  await page();
  root.querySelector('summary')!.click();
  const row = root.querySelector('.evidence')!;
  expect(row.querySelector('img')?.getAttribute('src')).toBe('data:image/jpeg;base64,AQ==');
  for (const text of ['00:00:01.800', 's1', 'f45', 'Я Аня', 'Говорит: p1', 'Адресат: неизвестно', 'О ком говорят: p1', 'Представление.']) {
    expect(row.textContent).toContain(text);
  }
  await click('Убрать имя');
  expect(calls('editCast')[0].params).toEqual({ inputRevision: 'input', castId: 'v1', id: 'p1', action: 'rename', name: '' });
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: [disputed, { ...groups[1], name: '' }] } });
  await settle();
  expect(root.textContent).not.toContain('Автоматическое имя');
  expect(root.querySelector('.evidence')).toBeNull();
  await click(buttons('.group')[0]);
  await page();
  expect(buttons('.group')[0].textContent).not.toContain('Аня');
  expect(root.querySelector('.evidence')?.textContent).toContain('Противоречие');
});

// @verifies REQ-CAST-004
it('не теряет выбор между страницами, при исключении и при отказе устаревшей правки', async () => {
  const { calls, click, buttons, page, reply, emit, settle, root } = await setup();
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.faces button')[0]);
  await click('Следующие');
  expect(calls('castFaces')[1].params).toMatchObject({ offset: 48 });
  await page(48);
  await click(buttons('.faces button')[0]);
  await click('Исключить из разметки');
  expect(calls('editCast')[0].params).toMatchObject({ action: 'exclude', excluded: true, castId: 'v1' });
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: [{ ...groups[0], excluded: true }, groups[1]] } });
  await settle();
  expect(root.textContent).toContain('Вернуть в разметку');
  await click(buttons('.target')[0]);
  await click('Перенести выбранные');
  const source = { inputRevision: 'input', castId: 'v2', id: 'p0', faceIds: ['f0', 'f48'] };
  expect(calls('editCast')[1].params).toEqual({ ...source, action: 'move', targetId: 'p1' });
  emit({ type: 'response', requestId: calls('editCast')[1].requestId,
    error: { stage: 'cast', code: 'stale', message: 'Устаревшая версия' } });
  await settle();
  expect(root.textContent).toContain('Устаревшая версия');
  expect(root.textContent).toContain('Выбрано: 2');
  await click('В новую группу');
  expect(calls('editCast')[2].params).toEqual({ ...source, action: 'split' });
});

// @verifies REQ-CAST-008
// @verifies REQ-CAST-009
it('перед объединением предупреждает о снятии автоимени цели и зависимых оснований', async () => {
  const { root, click, buttons, page } = await setup({
    castId: 'v1', groups: [groups[0], { ...groups[1], autoName: true, evidence: [evidence] }],
  });
  await click(buttons('.group')[0]);
  await page();
  await click(buttons('.target')[0]);
  await click('Объединить группы…');
  expect(root.textContent).toContain('Сохранится только ID p1');
  expect(root.textContent).not.toContain('Сохранится имя «Аня»');
  expect(root.textContent).toContain('удалятся автоматические имена и основания');
  expect(root.textContent).toContain('с голосовыми профилями, это затронет все группы');
  expect(root.textContent).toContain('Без профилей — только изменённые группы');
  expect(root.textContent).toContain('чьи основания на них ссылаются');
});

// @verifies REQ-CAST-008
it.each(['Аня', 'Нина'])('после исключения сохраняет в поле «%s» только ручной черновик', async value => {
  const { root, click, buttons, button, page, reply, calls, settle } = await setup({
    castId: 'v1', groups: [{ ...groups[1], autoName: true, evidence: [evidence] }],
  });
  await click(buttons('.group')[0]);
  await page();
  const input = root.querySelector<HTMLInputElement>('input[aria-label="Имя персонажа"]')!;
  expect(input.value).toBe('Аня');
  if (value !== input.value) {
    input.value = value;
    input.dispatchEvent(new Event('input'));
    await settle();
  }
  await click('Исключить из разметки');
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: [{ ...groups[1], name: '', excluded: true }] } });
  await settle();
  expect(input.value).toBe(value === 'Аня' ? '' : value);
  expect(button('Сохранить имя').disabled).toBe(value === 'Аня');
  expect(root.querySelector('.evidence')).toBeNull();
});

// @verifies REQ-CAST-004
// @verifies REQ-CAST-008
it('после переименования требует проверить оба имени перед объединением', async () => {
  const { root, calls, click, buttons, page, reply, settle } = await setup({
    castId: 'v1', groups: [{ ...groups[0], name: 'Инна', autoName: true }, groups[1]],
  });
  await click(buttons('.group')[0]);
  await page();
  const input = root.querySelector<HTMLInputElement>('input[aria-label="Имя персонажа"]')!;
  expect(input.value).toBe('Инна');
  input.value = 'Нина';
  input.dispatchEvent(new Event('input'));
  await settle();
  await click('Сохранить имя');
  expect(calls('editCast')[0].params).toMatchObject({ action: 'rename', name: 'Нина' });
  reply(calls('editCast')[0], { cast: { castId: 'v2', groups: [{ ...groups[0], name: 'Нина' }, groups[1]] } });
  await settle();
  expect(root.textContent).not.toContain('Автоматическое имя');
  await click(buttons('.target')[0]);
  await click('Объединить группы…');
  expect(root.textContent).toContain('«Нина · p0» с «Аня · p1»');
  expect(root.textContent).toContain('Сохранится имя «Аня»');
  expect(calls('editCast')).toHaveLength(1);
  await click('Подтвердить объединение');
  expect(calls('editCast')[1].params).toEqual({
    inputRevision: 'input', castId: 'v2', id: 'p0', action: 'merge', targetId: 'p1',
  });
  reply(calls('editCast')[1], { cast: { castId: 'v3', groups: [groups[1]] } });
  await settle();
  expect(buttons('.group')).toHaveLength(1);
  expect(root.textContent).not.toContain('Нина');
  expect(calls('castFaces').at(-1)?.params).toMatchObject({ castId: 'v3', id: 'p1', offset: 0 });
});
