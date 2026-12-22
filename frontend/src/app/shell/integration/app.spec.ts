import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Project } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

afterEach(() => vi.unstubAllGlobals());

const project: Project = {
  mode: 'narration', readingSpeed: 15, lineLimit: 42, audioStream: null, allowSilent: false,
  path: 'D:\\Второй', name: 'Фильм', radiusSeconds: 2, inputRevision: 'v1',
  film: '', csv: '', voiceDir: '', unavailable: [], cache: { bytes: 2048, errors: [] }, warning: '',
};

async function setup(opened?: Project, manualSave = false) {
  vi.stubGlobal('isTauri', true);
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const bridge = testBridge((command, emit) => {
    send = emit;
    commands.push(command);
    const reply = (result: object) => emit({ type: 'response', requestId: command.requestId, result });
    switch (command.method) {
      case 'hello': reply({ protocolVersion: 1 }); break;
      case 'recent': reply({ projects: ['C:\\Первый', project.path].map((path, i) => ({
        path, name: project.name, openedAt: '2026-01-02T03:04:05Z', available: !!i,
      })) }); break;
      case 'create': reply({ ...project, ...command.params }); break;
      case 'open': reply(opened ?? { ...project, film: 'D:\\Нет.mkv', unavailable: ['D:\\Нет.mkv'] }); break;
      case 'audioTracks':
      case 'subtitlePreview':
      case 'refresh': break; // Тест сам задаёт порядок ответов.
      case 'models': reply({ models: [] }); break;
      case 'materials': {
        const { audioReconfirmed, ...fields } = command.params;
        if (!manualSave) reply({ ...project, ...fields, inputRevision: 'v2' });
        break;
      }
      case 'clearCache': reply({ bytes: 0, errors: [] }); break;
      case 'build': reply({ runId: 'running' }); break;
      default: throw new Error(command.method);
    }
  });
  TestBed.configureTestingModule({ providers: [{ provide: BRIDGE, useValue: bridge }] });
  const fixture = TestBed.createComponent(App);
  fixture.detectChanges();
  const root: HTMLElement = fixture.nativeElement;
  const button = (label: string) => Array.from(root.querySelectorAll('button'))
    .find(el => el.textContent.trim() === label)!;
  const click = (label: string) => {
    button(label).click();
    fixture.detectChanges();
  };
  const input = (id: string, value: string) => {
    const field = root.querySelector<HTMLInputElement>(`#${id}`)!;
    field.value = value;
    field.dispatchEvent(new Event('input'));
    fixture.detectChanges();
  };
  await vi.waitFor(() => {
    fixture.detectChanges();
    expect(root.querySelectorAll('.recent')).toHaveLength(2);
  });
  const reply = (command: Command, result: object) =>
    send({ type: 'response', requestId: command.requestId, result });
  const open = async () => {
    root.querySelector<HTMLButtonElement>('.recent:enabled')!.click();
    await vi.waitFor(() => expect(root.querySelector('#film')).not.toBeNull());
  };
  const film = (path: string) => {
    input('film', path);
    root.querySelector('#film')!.dispatchEvent(new Event('blur'));
  };
  return { root, commands, button, click, input, fixture, emit: (m: Message) => send(m), reply, open, film };
}

// @verifies REQ-UI-009
// @verifies REQ-UI-010
it('показывает общие пути и только поля активного режима, отменяет правки', async () => {
  const { root, button, click, input, open, commands } = await setup({
    ...project, csv: 'план.csv', voiceDir: 'нет', unavailable: ['нет'],
  });
  await open();
  expect(button('С диктором').getAttribute('aria-pressed')).toBe('true');
  expect(root.textContent).toContain('Путь недоступен');
  expect(root.querySelector('#readingSpeed, #lineLimit, #audioLabel')).toBeNull();
  click('С субтитрами');
  expect(root.querySelector('#voiceDir')).toBeNull();
  expect(root.textContent).not.toContain('Путь недоступен');
  expect(root.querySelector<HTMLInputElement>('#csv')!.value).toBe('план.csv');
  input('film', 'новый.mkv');
  click('С диктором');
  expect(root.querySelector<HTMLInputElement>('#film')!.value).toBe('новый.mkv');
  expect(root.querySelector<HTMLInputElement>('#voiceDir')!.value).toBe('нет');
  click('Отменить правки');
  expect(root.querySelector<HTMLInputElement>('#film')!.value).toBe('');
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent', 'open']);
});

// @verifies REQ-SUB-001
// @verifies REQ-SUB-007
it('проверяет скорость и целый лимит, сохраняет незавершённый проект', async () => {
  const { root, button, click, input, open, commands } = await setup(project);
  await open();
  click('С субтитрами');
  expect(root.querySelector<HTMLInputElement>('#readingSpeed')!.value).toBe('15');
  expect(root.querySelector<HTMLInputElement>('#lineLimit')!.value).toBe('42');
  for (const speed of ['0', '-1', '', 'Infinity']) {
    input('readingSpeed', speed);
    expect(button('Сохранить').disabled).toBe(true);
  }
  input('readingSpeed', '12,5');
  for (const limit of ['0', '1.2', '-2']) {
    input('lineLimit', limit);
    expect(button('Сохранить').disabled).toBe(true);
  }
  input('lineLimit', '30');
  click('Сохранить');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
    method: 'materials', params: { mode: 'subtitles', film: '', csv: '', readingSpeed: 12.5, lineLimit: 30 },
  }));
});

// @verifies REQ-PRJ-006
it('ошибка скрытой скорости не блокирует сохранение папки диктора', async () => {
  const { open, click, input, commands, root } = await setup(project);
  await open();
  click('С субтитрами');
  input('readingSpeed', '0');
  click('С диктором');
  input('voiceDir', 'диктор');
  expect(root.textContent).not.toContain('Исправьте настройки');
  click('Сохранить');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
    method: 'materials', params: { mode: 'narration', readingSpeed: 15, voiceDir: 'диктор' },
  }));
});

const main = { index: 4, title: 'Оригинал', language: 'en', isDefault: true };
const other = { index: 2, title: '', language: '', isDefault: false };

// @verifies REQ-PRJ-006
it('после проекта с субтитрами не выдаёт непроверенную папку диктора за доступную', async () => {
  const { root, click, open } = await setup({
    ...project, mode: 'subtitles', voiceDir: 'D:\\голос',
  });
  await open();
  click('С диктором');
  const voice = () => root.querySelector('#voiceDir')!.closest('.source')!;
  expect(voice().textContent).toContain('Не проверено');
  expect(voice().textContent).not.toContain('Путь доступен');
  click('Сохранить');
  await vi.waitFor(() => expect(voice().textContent).toContain('Путь доступен'));
});

// @verifies REQ-PRJ-005
// @verifies REQ-AUD-004
it.each([true, false])('выбор из проекта с диктором при audioChanged=%s', async audioChanged => {
  const { root, click, open, commands, reply } = await setup({
    ...project, film: 'D:\\фильм.mkv', audioStream: other.index,
  });
  await open();
  click('С субтитрами');
  await vi.waitFor(() => expect(commands[3]?.method).toBe('audioTracks'));
  reply(commands[3], { ...commands[3].params, tracks: [other, main], audioChanged });
  const index = audioChanged ? main.index : other.index;
  await vi.waitFor(() => expect(root.querySelector<HTMLSelectElement>('#audioStream')?.value).toBe(String(index)));
  click('Сохранить');
  await vi.waitFor(() => expect(commands[4]).toMatchObject({
    method: 'materials', params: { audioStream: index, allowSilent: false },
  }));
  expect(commands[4].params).not.toHaveProperty('audioReconfirmed');
});

// @verifies REQ-AUD-005
it('не переносит разрешение на новый MKV под тем же именем и игнорирует запоздалый сброс', async () => {
  const { root, click, open, commands, reply, fixture } = await setup({
    ...project, film: 'D:\\тихо.mkv', allowSilent: true,
  });
  await open();
  click('С субтитрами');
  await vi.waitFor(() => expect(commands[3]?.method).toBe('audioTracks'));
  click('Отменить правки');
  click('С субтитрами');
  await vi.waitFor(() => expect(commands[4]?.method).toBe('audioTracks'));
  reply(commands[4], { ...commands[4].params, tracks: [], audioChanged: true });
  const silent = () => root.querySelector<HTMLInputElement>('#allowSilent')!;
  await vi.waitFor(() => expect(silent()?.checked).toBe(false));
  silent().click();
  reply(commands[3], { ...commands[3].params, tracks: [main], audioChanged: true });
  await fixture.whenStable();
  expect(silent().checked).toBe(true);
  click('Обновить дорожки');
  await vi.waitFor(() => expect(commands[5]?.method).toBe('audioTracks'));
  reply(commands[5], { ...commands[5].params, tracks: [] });
  await vi.waitFor(() => expect(silent()?.checked).toBe(false));
});

// @verifies REQ-PRJ-005
// @verifies REQ-AUD-004
it('после отказа сохранения перечитывает дорожки без потери остальных правок', async () => {
  const saved = { ...project, mode: 'subtitles' as const, film: 'D:\\фильм.mkv', audioStream: 2 };
  const { root, click, input, open, commands, reply, emit, fixture } = await setup(saved, true);
  await open();
  await vi.waitFor(() => expect(commands[3]?.method).toBe('audioTracks'));
  reply(commands[3], { ...commands[3].params, tracks: [other, main] });
  const stream = () => root.querySelector<HTMLSelectElement>('#audioStream')?.value;
  await vi.waitFor(() => expect(stream()).toBe('2'));
  input('readingSpeed', '19');
  input('csv', 'D:\\правки.csv');
  click('Сохранить');
  await vi.waitFor(() => expect(commands[4]).toMatchObject({ method: 'materials', params: { audioStream: 2 } }));
  emit({ type: 'response', requestId: commands[4].requestId, error: {
    code: 'projectError', stage: 'materials', message: 'Фильм изменился, проверьте выбор звука заново',
  } });
  await vi.waitFor(() => expect(root.textContent).toContain('Фильм изменился'));
  click('Обновить дорожки');
  expect(stream()).toBeUndefined();
  await vi.waitFor(() => expect(commands[5]).toMatchObject({
    method: 'audioTracks', params: { film: saved.film, inputRevision: 'v1' },
  }));
  reply(commands[5], { ...commands[5].params, tracks: [other, main] });
  await vi.waitFor(() => expect(stream()).toBe('4'));
  click('Сохранить');
  await vi.waitFor(() => expect(commands[6]).toMatchObject({ method: 'materials', params: {
    readingSpeed: 19, csv: 'D:\\правки.csv', audioStream: 4, allowSilent: false, inputRevision: 'v1',
  } }));
  reply(commands[6], { ...saved, ...commands[6].params, inputRevision: 'v2' });
  await vi.waitFor(() => expect(fixture.componentInstance.dirty()).toBe(false));
  expect(root.textContent).not.toContain('Фильм изменился');
});

// @verifies REQ-PRJ-005
// @verifies REQ-AUD-005
it.each([
  { allowSilent: true, audioStream: null, editFilm: false },
  { allowSilent: false, audioStream: 2, editFilm: true },
])('после отмены в режим диктора сохранение CSV не переносит старый звук: %o',
  async ({ allowSilent, audioStream, editFilm }) => {
    const saved = { ...project, film: 'D:\\фильм.mkv', allowSilent, audioStream };
    const { root, click, open, commands, reply, input, fixture } = await setup(saved);
    await open();
    click('С субтитрами');
    await vi.waitFor(() => expect(commands[3]?.method).toBe('audioTracks'));
    reply(commands[3], { ...commands[3].params, tracks: allowSilent ? [] : [other, main], audioChanged: true });
    await vi.waitFor(() => expect(root.textContent).toContain('Прежний выбор звука сброшен'));
    if (editFilm) input('film', 'D:\\другой.mkv');
    click('Отменить правки');
    expect(fixture.componentInstance.dirty()).toBe(false);
    input('csv', 'D:\\новый.csv');
    click('Сохранить');
    await vi.waitFor(() => expect(commands[4]).toMatchObject({
      method: 'materials', params: { inputRevision: 'v1', mode: 'narration', film: saved.film,
        csv: 'D:\\новый.csv', audioStream: null, allowSilent: false },
    }));
    expect(commands[4].params).not.toHaveProperty('audioReconfirmed');
    await vi.waitFor(() => expect(fixture.componentInstance.project()?.inputRevision).toBe('v2'));
    expect(fixture.componentInstance.draft.audioChanged()).toBe(false);
  });

// @verifies REQ-PRJ-005
// @verifies REQ-AUD-005
it.each([
  { allowSilent: true, audioStream: null, manual: true },
  { allowSilent: false, audioStream: 2, manual: true },
  { allowSilent: false, audioStream: 2, manual: false },
])('в режиме диктора подтверждает только ручной выбор после замены MKV: %o',
  async ({ allowSilent, audioStream, manual }) => {
    const { root, click, open, commands, reply, input, fixture } = await setup({
      ...project, film: 'D:\\фильм.mkv', allowSilent, audioStream,
    });
    await open();
    click('С субтитрами');
    await vi.waitFor(() => expect(commands[3]?.method).toBe('audioTracks'));
    reply(commands[3], { ...commands[3].params, tracks: allowSilent ? [] : [other, main], audioChanged: true });
    await vi.waitFor(() => expect(root.textContent).toContain('Прежний выбор звука сброшен'));
    if (allowSilent) {
      root.querySelector<HTMLInputElement>('#allowSilent')!.click();
    } else {
      const select = root.querySelector<HTMLSelectElement>('#audioStream')!;
      expect(select.value).toBe('4');
      if (manual) {
        select.value = String(audioStream);
        select.dispatchEvent(new Event('change'));
      }
    }
    click('С диктором');
    if (!manual) input('csv', 'D:\\новый.csv');
    click('Сохранить');
    await vi.waitFor(() => expect(commands[4]).toMatchObject({
      method: 'materials', params: { mode: 'narration', audioStream: manual ? audioStream : null, allowSilent },
    }));
    if (manual) expect(commands[4].params).toHaveProperty('audioReconfirmed', true);
    else expect(commands[4].params).not.toHaveProperty('audioReconfirmed');
    await vi.waitFor(() => expect(fixture.componentInstance.project()?.inputRevision).toBe('v2'));
    expect(fixture.componentInstance.project()).not.toHaveProperty('audioReconfirmed');
    input('csv', 'D:\\ещё.csv');
    click('Сохранить');
    await vi.waitFor(() => expect(commands[5]?.method).toBe('materials'));
    expect(commands[5].params).not.toHaveProperty('audioReconfirmed');
  });

// @verifies REQ-AUD-005
it('после отмены не возвращает устаревшее согласие и позволяет выйти из проекта', async () => {
  const { root, click, open, commands, reply, button } = await setup({
    ...project, mode: 'subtitles', film: 'D:\\тихо.mkv', allowSilent: true,
  });
  await open();
  const silent = () => root.querySelector<HTMLInputElement>('#allowSilent')!;
  const changed = async (index: number) => {
    await vi.waitFor(() => expect(commands[index]?.method).toBe('audioTracks'));
    reply(commands[index], { ...commands[index].params, tracks: [], audioChanged: true });
    await vi.waitFor(() => expect(silent()?.checked).toBe(false));
  };
  await changed(3);
  silent().click();
  await vi.waitFor(() => expect(button('Сохранить')?.disabled).toBe(false));
  click('Отменить правки');
  await changed(4);
  expect(button('← Недавние').disabled).toBe(false);
});

// @verifies REQ-PRJ-004
// @verifies REQ-UI-006
it('восстанавливает режим, перечитывает расчёт и не показывает прошлые реплики при ошибке', async () => {
  const saved = { ...project, mode: 'subtitles' as const, csv: 'план.csv', readingSpeed: 12, lineLimit: 20 };
  const { root, click, open, input, commands, reply, emit } = await setup(saved);
  await open();
  expect(root.querySelector<HTMLInputElement>('#readingSpeed')!.value).toBe('12');
  expect(root.querySelector<HTMLInputElement>('#lineLimit')!.value).toBe('20');
  input('lineLimit', '30');
  click('Реплики');
  expect(root.textContent).toContain('Сохраните или отмените правки');
  expect(commands).toHaveLength(3);
  click('Отменить правки');
  await vi.waitFor(() => expect(commands[3]).toMatchObject({
    method: 'subtitlePreview', params: { inputRevision: 'v1' },
  }));
  const phrase = { phraseId: 'А', text: 'Первая', anchorMs: 1000, startFrame: 0, endFrame: 24,
    cues: [{ text: 'Первая', startFrame: 0, endFrame: 24, warnings: [] }] };
  reply(commands[3], { inputRevision: 'v1', fps: '24000/1001', phrases: [
    phrase, { ...phrase, phraseId: 'Б', text: 'Два слова', startFrame: 24, endFrame: 48,
      cues: [{ text: 'Два\nслова', warnings: ['Длинное слово'], startFrame: 24, endFrame: 48 }] },
  ] });
  await vi.waitFor(() => expect(root.querySelectorAll('.phrase')).toHaveLength(2));
  root.querySelectorAll<HTMLButtonElement>('.phrase')[1].click();
  await vi.waitFor(() => expect(root.querySelector('.cue')?.textContent).toBe('Два\nслова'));
  expect(root.textContent).toContain('1,001 с');
  expect(root.textContent).toContain('Длинное слово');
  expect(root.textContent).toContain('до подбора видео');
  click('Перечитать материалы');
  expect(root.querySelector('.cue')).toBeNull();
  await vi.waitFor(() => expect(commands[4]?.method).toBe('refresh'));
  reply(commands[4], { ...saved, inputRevision: 'v2' });
  await vi.waitFor(() => expect(commands[5]).toMatchObject({
    method: 'subtitlePreview', params: { inputRevision: 'v2' },
  }));
  reply(commands[5], { inputRevision: 'v2', fps: '25', phrases: [{ ...phrase, endFrame: 50,
    cues: [{ ...phrase.cues[0], endFrame: 50 }] }] });
  await vi.waitFor(() => expect(root.textContent).toContain('Реплика А · 2 с'));
  expect(root.textContent).not.toContain('Два слова');
  click('Перечитать материалы');
  await vi.waitFor(() => expect(commands[6]?.method).toBe('refresh'));
  reply(commands[6], { ...saved, inputRevision: 'v3' });
  await vi.waitFor(() => expect(commands[7]?.method).toBe('subtitlePreview'));
  emit({ type: 'response', requestId: commands[7].requestId,
    error: { code: 'csv', stage: 'preview', phraseId: 'Б', message: 'Повтор ID' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Реплика Б: Повтор ID'));
  expect(root.querySelector('.cue')).toBeNull();
});

// @verifies REQ-AUD-004
// @verifies REQ-PRJ-005
it('игнорирует старый список, предлагает основную и сохраняет ручной выбор после переключения', async () => {
  const { root, click, open, film, input, commands, reply } = await setup(project);
  await open();
  input('voiceDir', 'диктор');
  click('С субтитрами');
  film('а.mkv');
  film('б.mkv');
  await vi.waitFor(() => expect(commands).toHaveLength(5));
  expect(commands[4]).toMatchObject({ method: 'audioTracks', params: { inputRevision: 'v1', film: 'б.mkv' } });
  reply(commands[4], { ...commands[4].params, tracks: [other, main] });
  reply(commands[3], { ...commands[3].params, tracks: [] });
  const select = () => root.querySelector<HTMLSelectElement>('#audioStream')!;
  await vi.waitFor(() => expect(select()?.value).toBe('4'));
  expect(select().textContent).toContain('en · Оригинал');
  expect(select().textContent).toContain('Без названия');
  select().value = '2';
  select().dispatchEvent(new Event('change'));
  input('readingSpeed', '18');
  input('lineLimit', '24');
  click('С диктором');
  click('С субтитрами');
  expect(select().value).toBe('2');
  click('Сохранить');
  await vi.waitFor(() => expect(commands[5]).toMatchObject({
    method: 'materials', params: { mode: 'subtitles', film: 'б.mkv', voiceDir: 'диктор',
      readingSpeed: 18, lineLimit: 24, audioStream: 2, allowSilent: false },
  }));
  await vi.waitFor(() => expect(commands[6]?.method).toBe('audioTracks'));
  reply(commands[6], { ...commands[6].params, tracks: [other, main] });
  await vi.waitFor(() => expect(select()?.value).toBe('2'));
});

// @verifies REQ-UI-011
// @verifies REQ-AUD-005
it('отличает ошибку чтения от отсутствия звука и сбрасывает согласие при замене фильма', async () => {
  const { root, click, open, film, commands, reply, emit, button } = await setup(project);
  await open();
  click('С субтитрами');
  film('нет.mkv');
  await vi.waitFor(() => expect(commands[3]?.method).toBe('audioTracks'));
  emit({ type: 'response', requestId: commands[3].requestId,
    error: { code: 'probe', stage: 'audioTracks', message: 'Не удалось прочитать MKV' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Не удалось прочитать MKV'));
  expect(root.querySelector('#allowSilent')).toBeNull();
  film('тихо.mkv');
  await vi.waitFor(() => expect(commands[4]?.method).toBe('audioTracks'));
  reply(commands[4], { ...commands[4].params, tracks: [] });
  const silent = () => root.querySelector<HTMLInputElement>('#allowSilent');
  await vi.waitFor(() => expect(silent()?.checked).toBe(false));
  expect(root.textContent).toContain('Нет доступных звуковых дорожек');
  silent()!.click();
  click('Сохранить');
  await vi.waitFor(() => expect(commands[5]).toMatchObject({ method: 'materials',
    params: { allowSilent: true, audioStream: null } }));
  await vi.waitFor(() => expect(commands[6]?.method).toBe('audioTracks'));
  film('звук.mkv');
  click('Сохранить');
  expect(button('С диктором').disabled).toBe(true);
  await vi.waitFor(() => expect(commands[7]?.method).toBe('audioTracks'));
  reply(commands[7], { ...commands[7].params, tracks: [other] });
  await vi.waitFor(() => expect(commands[8]).toMatchObject({ method: 'materials',
    params: { audioStream: 2, allowSilent: false } }));
  expect(silent()).toBeNull();
});

// @verifies REQ-UI-001
// @verifies REQ-UI-002
it('различает одноимённые проекты, сохраняет вкладку и ввод при возврате из моделей', async () => {
  const { root, commands, click, input, fixture } = await setup();
  const [missing, present] = Array.from(root.querySelectorAll<HTMLButtonElement>('.recent'));
  expect(missing.disabled).toBe(true);
  expect(missing.textContent).toContain('Первый');
  expect(present.textContent).toContain(project.path);
  present.click();
  await vi.waitFor(() => expect(root.querySelector('app-materials')?.textContent).toContain('Путь недоступен'));
  expect(commands.at(-1)).toMatchObject({ method: 'open', params: { path: project.path } });
  input('film', 'D:\\Новый.mkv');
  expect(root.textContent).not.toContain('Путь недоступен');
  click('Сборки');
  expect(root.textContent).toContain('История сборок');
  click('Реплики');
  expect(root.querySelectorAll('.workspace section')).toHaveLength(2);
  click('Параметры');
  input('radius', '4,5');
  click('Перейти к моделям');
  await vi.waitFor(() => expect(root.textContent).toContain('Комплекты GGUF'));
  click('← Вернуться в проект');
  expect(root.querySelector<HTMLInputElement>('#radius')!.value).toBe('4,5');
  click('Материалы');
  expect(root.querySelector<HTMLInputElement>('#film')!.value).toBe('D:\\Новый.mkv');
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent', 'open', 'models']);
  click('Сохранить');
  await vi.waitFor(() => expect(fixture.componentInstance.dirty()).toBe(false));
  expect(commands.at(-1)).toMatchObject({
    method: 'materials', params: { film: 'D:\\Новый.mkv', csv: '', voiceDir: '', radiusSeconds: 4.5 },
  });
});

// @verifies REQ-SEL-004
// @verifies REQ-PRJ-001
it('требует явный радиус и отправляет все текущие пути вместе', async () => {
  const { root, commands, click, input, button } = await setup();
  click('＋ Создать проект');
  input('name', 'Мой фильм');
  input('directory', project.path);
  expect(root.querySelector<HTMLInputElement>('#initial')!.value).toBe('');
  expect(button('Создать').disabled).toBe(true);
  input('initial', '-1');
  expect(button('Создать').disabled).toBe(true);
  input('initial', '1,5');
  click('Создать');
  await vi.waitFor(() => expect(root.querySelector('#film')).not.toBeNull());
  expect(commands.at(-1)).toMatchObject({ method: 'create', params: { radiusSeconds: 1.5 } });
  const paths = { film: 'D:\\Ф.mkv', csv: 'D:\\Р.csv', voiceDir: 'D:\\Диктор' };
  for (const [id, value] of Object.entries(paths)) input(id, value);
  expect(button('Очистить кэш').disabled).toBe(true);
  expect(button('← Недавние').disabled).toBe(true);
  click('Сохранить');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
    method: 'materials', params: { ...paths, inputRevision: 'v1', radiusSeconds: 1.5 },
  }));
});

// @verifies REQ-CACHE-008
// @verifies REQ-CACHE-009
it('не теряет активную тестовую сборку и обновляет размер после очистки', async () => {
  const { root, commands, button, click, emit } = await setup();
  click('Открыть с диска');
  const path = root.querySelector<HTMLInputElement>('#directory')!;
  path.value = project.path;
  path.dispatchEvent(new Event('input'));
  await vi.waitFor(() => expect(button('Открыть').disabled).toBe(false));
  click('Открыть');
  await vi.waitFor(() => expect(root.textContent).toContain('2 КиБ'));
  click('Тестовый режим');
  click('Собрать контрольный пример');
  await vi.waitFor(() => expect(button('Остановить').disabled).toBe(false));
  click('← Вернуться в проект');
  expect(button('Очистить кэш').disabled).toBe(true);
  expect(button('← Недавние').disabled).toBe(true);
  emit({ type: 'event', event: 'stopped', runId: 'running', stage: 'edit' });
  await vi.waitFor(() => expect(button('Очистить кэш').disabled).toBe(false));
  click('Очистить кэш');
  await vi.waitFor(() => expect(root.textContent).toContain('0 Б'));
  expect(commands.at(-1)).toMatchObject({ method: 'clearCache', params: { inputRevision: 'v1' } });
});
