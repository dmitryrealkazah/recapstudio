import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { Analysis, BRIDGE, Command, Message, Project, Version } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

afterEach(() => vi.unstubAllGlobals());

const project: Project = {
  mode: 'narration', readingSpeed: 15, lineLimit: 42, audioStream: null, allowSilent: false,
  path: 'D:\\Второй', name: 'Фильм', radiusSeconds: 2, inputRevision: 'v1',
  film: '', csv: '', voiceDir: '', unavailable: [], cache: { bytes: 2048, errors: [] }, warning: '',
};

async function setup(opened?: Project, manualSave = false, versions: Version[] = []) {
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
      case 'models': reply({ models: [{
        bundleId: analysis.model.bundle_id, revision: analysis.model.revision, state: 'available',
        language: { filename: 'Qwen3VL-8B-Instruct-Q4_K_M.gguf', sizeBytes: 512 },
        mmproj: { filename: 'mmproj-Qwen3VL-8B-Instruct-F16.gguf', sizeBytes: 256 },
      }] }); break;
      case 'download': reply({ runId: 'download-1' }); break;
      case 'materials': {
        const { audioReconfirmed, ...fields } = command.params;
        if (!manualSave) reply({ ...project, ...fields, inputRevision: 'v2' });
        break;
      }
      case 'clearCache': reply({ bytes: 0, errors: [] }); break;
      case 'build': reply({ runId: commands.filter(c => c.method === 'build').length === 1 ? 'running' : 'again' }); break;
      case 'stop':
      case 'transfer': break;
      case 'versions': reply({ versions }); break;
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
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent', 'open', 'versions', 'models']);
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
  expect(commands.at(-1)).toMatchObject({ method: 'create', params: { radiusSeconds: 1.5, adaptiveSearch: false } });
  const paths = { film: 'D:\\Ф.mkv', csv: 'D:\\Р.csv', voiceDir: 'D:\\Диктор' };
  for (const [id, value] of Object.entries(paths)) input(id, value);
  expect(button('Очистить кэш').disabled).toBe(true);
  expect(button('← Недавние').disabled).toBe(true);
  click('Сохранить');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
    method: 'materials', params: { ...paths, inputRevision: 'v1', radiusSeconds: 1.5, adaptiveSearch: false },
  }));
});

// @verifies REQ-SEL-004
it('сбрасывает выбор при отмене создания и создаёт адаптивный проект без ввода радиуса', async () => {
  const { root, click, input, commands, fixture } = await setup();
  const toggle = () => root.querySelector<HTMLInputElement>('.panel input[type=checkbox]')!;
  click('＋ Создать проект');
  toggle().click();
  click('Отмена');
  click('＋ Создать проект');
  expect(toggle().checked).toBe(false);
  input('name', 'Фильм');
  input('directory', project.path);
  toggle().click();
  fixture.detectChanges();
  expect(root.querySelector('#initial')).toBeNull();
  expect(root.textContent).toContain('±15 → ±30 → ±60 → ±120 с');
  click('Создать');
  await vi.waitFor(() => expect(root.querySelector('#film')).not.toBeNull());
  expect(commands.at(-1)).toMatchObject({ method: 'create', params: { adaptiveSearch: true, radiusSeconds: 15 } });
  click('Параметры');
  expect(toggle().checked).toBe(true);
  expect(root.querySelector('#radius')).toBeNull();
  toggle().click();
  fixture.detectChanges();
  input('radius', '9');
  click('Сохранить');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
    method: 'materials', params: { adaptiveSearch: false, radiusSeconds: 9 },
  }));
});

// @verifies REQ-SEL-004
it('отменяет смену поиска и блокирует переключатель до ответа на сохранение', async () => {
  const { open, root, click, input, commands, fixture, button, reply } = await setup(project, true);
  await open();
  click('Параметры');
  const toggle = root.querySelector<HTMLInputElement>('.panel input[type=checkbox]')!;
  toggle.click();
  fixture.detectChanges();
  expect(button('← Недавние').disabled).toBe(true);
  click('Отменить правки');
  expect(toggle.checked).toBe(false);
  expect(root.querySelector<HTMLInputElement>('#radius')!.value).toBe('2');
  input('radius', '');
  expect(button('Сохранить').disabled).toBe(true);
  toggle.click();
  fixture.detectChanges();
  click('Сохранить');
  expect(toggle.disabled).toBe(true);
  const params = { adaptiveSearch: true, radiusSeconds: 15 };
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({ method: 'materials', params }));
  reply(commands.at(-1)!, { ...project, ...params });
  await vi.waitFor(() => expect(fixture.componentInstance.dirty()).toBe(false));
  expect(toggle.checked).toBe(true);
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
  // @verifies REQ-SCN-004
  vi.stubGlobal('confirm', vi.fn(() => true).mockReturnValueOnce(false));
  click('Очистить кэш');
  expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('правками'));
  expect(commands.some(c => c.method === 'clearCache')).toBe(false);
  click('Очистить кэш');
  await vi.waitFor(() => expect(root.textContent).toContain('0 Б'));
  expect(commands.at(-1)).toMatchObject({ method: 'clearCache', params: { inputRevision: 'v1' } });
});

const analysis: Analysis = {
  model: { bundle_id: 'Qwen/Qwen3-VL-8B-Instruct-GGUF', revision: 'f982a07559d4a2f6c8744d840bf6fccab30eea96' },
  sampling: 'dense', image_long_side_px: 512, images_per_shot: 3, max_images_per_request: 12,
  context_tokens: 8192, reply_tokens: 1536, temperature: 0, top_p: 1, seed: 4294967295,
};
const ready = { ...project, film: 'film.mkv', csv: 'plan.csv', voiceDir: 'voice', analysis };
const issue = {
  phraseId: '024', startFrame: 180, endFrame: 210, reason: 'Нет сцены',
  startTimecode: '01:00:06;00', endTimecode: '01:00:07;00',
};
const version: Version = {
  buildId: 'sub-1', publishedAt: '2026-01-02T03:04:05Z', folder: 'D:\\sub-1',
  mode: 'subtitles', durationSeconds: 127, fps: '30000/1001', totalMs: 2000, stageMs: { selection: 970 },
  cachedPhrases: 3, qwenRequests: 7, gapFrames: 30, radiusSeconds: 61, analysis: { ...analysis, seed: 108 },
  readingSpeed: 14, lineLimit: 37, audioTrack: null, timelineFile: null,
  issues: [{ ...issue, kind: 'gap' }, { ...issue, kind: 'identity', reason: 'Кто в кадре?' }],
};

// @verifies REQ-MDL-004
// @verifies REQ-MDL-005
it('проверяет резерв и сохраняет модель вместе с параметрами проекта', async () => {
  const { open, root, input, click, button, commands, fixture } = await setup(ready);
  await open();
  click('Параметры');
  input('reply_tokens', '8192');
  expect(root.textContent).toContain('Резерв ответа должен быть меньше контекста');
  expect(button('Сохранить').disabled && button('Собрать').disabled).toBe(true);
  click('Отменить правки');
  expect(root.querySelector<HTMLInputElement>('#reply_tokens')!.value).toBe('1536');
  const select = root.querySelector<HTMLSelectElement>('app-settings select')!;
  select.selectedIndex = 1;
  select.dispatchEvent(new Event('change'));
  input('radius', '8');
  input('top_p', '1,5');
  expect(button('Сохранить').disabled).toBe(true);
  input('top_p', '0,5');
  click('Сохранить');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({ method: 'materials', params: {
    radiusSeconds: 8, analysis: { ...analysis, model: {
      bundle_id: 'Qwen/Qwen3-VL-4B-Instruct-GGUF', revision: '1cd86afb9a95c410a6038ab3b40d8b578c892266',
    }, top_p: 0.5 },
  } }));
  fixture.componentInstance.restore(ready);
  fixture.detectChanges();
  expect(select.selectedIndex).toBe(0);
  expect(root.querySelector<HTMLInputElement>('#top_p')!.value).toBe('1');
});

// @verifies REQ-MDL-005
it.each([{ ...analysis.model, revision: 'old' }, { ...analysis.model, bundle_id: 'other' }])(
  'не подменяет неподдерживаемую пару %o и позволяет выбрать 8B', async model => {
    const { open, click, root, button, commands, fixture } = await setup({
      ...ready, analysis: { ...analysis, model },
    });
    await open();
    click('Параметры');
    const select = root.querySelector<HTMLSelectElement>('app-settings select')!;
    const unknown = () => {
      expect(select.selectedOptions[0].textContent).toContain(`Не поддерживается: ${model.bundle_id} · ${model.revision}`);
      expect(button('Собрать').disabled).toBe(true);
    };
    const choose = () => {
      select.selectedIndex = 0;
      select.dispatchEvent(new Event('change'));
      fixture.detectChanges();
      expect(select.selectedOptions[0].textContent).toContain('8B');
      expect(button('Сохранить').disabled).toBe(false);
    };
    unknown();
    choose();
    click('Отменить правки');
    unknown();
    choose();
    click('Сохранить');
    await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
      method: 'materials', params: { analysis },
    }));
  },
);

// @verifies REQ-UI-007
// @verifies REQ-UI-008
it('не даёт сменить проект или входы и сохраняет статус на четырёх вкладках', async () => {
  const { open, root, button, click, emit } = await setup(ready);
  await open();
  click('Собрать');
  await vi.waitFor(() => expect(button('Остановить').disabled).toBe(false));
  emit({ type: 'event', runId: 'running', event: 'progress', stage: 'windows' });
  await vi.waitFor(() => expect(root.textContent).toContain('Поиск планов'));
  for (const label of ['Реплики', 'Сборки', 'Параметры', 'Материалы']) {
    click(label);
    expect(root.textContent).toContain('Поиск планов');
    expect(button('Остановить').disabled).toBe(false);
    expect(root.querySelector('input:enabled, select:enabled')).toBeNull();
  }
  for (const label of ['Модели', 'Тестовый режим', '← Недавние', 'С субтитрами', 'Очистить кэш']) {
    expect(button(label).disabled).toBe(true);
  }
});

// @verifies REQ-RUN-005
// @verifies REQ-RUN-006
it('ждёт stopped после квитанции и перезапускается с новой ревизией', async () => {
  const { open, root, input, button, click, commands, emit, reply, fixture } = await setup(ready);
  await open();
  click('Собрать');
  await vi.waitFor(() => expect(button('Остановить').disabled).toBe(false));
  click('Остановить');
  click('Остановка…');
  await vi.waitFor(() => expect(commands.filter(c => c.method === 'stop')).toHaveLength(1));
  reply(commands.at(-1)!, { runId: 'running', accepted: true });
  await fixture.whenStable();
  expect(button('Остановка…').disabled).toBe(true);
  emit({ type: 'event', event: 'stopped', runId: 'running', stage: 'selection' });
  await vi.waitFor(() => expect(root.textContent).toContain('Сборка остановлена'));
  input('csv', 'changed.csv');
  click('Сохранить');
  await vi.waitFor(() => expect(button('Собрать').disabled).toBe(false));
  click('Собрать');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({ method: 'build', params: { inputRevision: 'v2' } }));
  emit({ type: 'event', event: 'completed', runId: 'running', stage: 'export', buildId: 'late' });
  await fixture.whenStable();
  expect(button('Остановить').disabled).toBe(false);
  expect(root.textContent).not.toContain('late');
});

// @verifies REQ-RUN-002
// @verifies REQ-HIST-001
it('показывает счётчик и новую версию при публикации до квитанции остановки', async () => {
  const versions: Version[] = [];
  const { open, button, root, click, commands, emit, reply, fixture } = await setup({
    ...ready, mode: 'subtitles', allowSilent: true,
  }, false, versions);
  await open();
  await vi.waitFor(() => expect(commands.at(-1)?.method).toBe('audioTracks'));
  reply(commands.at(-1)!, { film: ready.film, inputRevision: 'v1', tracks: [] });
  await vi.waitFor(() => expect(button('Собрать').disabled).toBe(false));
  click('Собрать');
  click('Реплики');
  expect(root.textContent).toContain('Расчёт субтитров доступен после завершения операции');
  click('Сборки');
  await vi.waitFor(() => expect(root.textContent).toContain('Пока нет опубликованных версий'));
  expect(commands.some(c => c.method === 'subtitlePreview')).toBe(false);
  emit({ type: 'event', event: 'progress', runId: 'running', stage: 'selection', current: 18, total: 42, phraseId: '024' });
  await vi.waitFor(() => expect(root.textContent).toContain('Реплика 18 из 42 · ID 024'));
  click('Остановить');
  await vi.waitFor(() => expect(commands.at(-1)?.method).toBe('stop'));
  const stop = commands.at(-1)!;
  versions.push(version);
  emit({ type: 'event', event: 'completed', stage: 'export', runId: 'running', buildId: version.buildId });
  await vi.waitFor(() => expect(root.textContent).toContain('Версия sub-1'));
  reply(stop, { runId: 'running', accepted: false });
  await fixture.whenStable();
  expect(root.textContent).not.toContain('отклонён');
  expect(root.querySelector('.version')?.textContent).toContain('127 с');
  expect(commands.filter(c => c.method === 'versions')).toHaveLength(2);
  const invoke = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal('__TAURI_INTERNALS__', { invoke });
  click('Открыть папку');
  expect(invoke.mock.calls[0].slice(0, 2)).toEqual(['open_build_folder', { path: version.folder }]);
});

// @verifies REQ-RUN-003
// @verifies REQ-MDL-008
it('показывает ошибку и рекомендации без скрытой смены модели', async () => {
  const { open, button, root, click, emit, fixture } = await setup(ready);
  await open();
  click('Собрать');
  await vi.waitFor(() => expect(button('Остановить').disabled).toBe(false));
  emit({ type: 'event', event: 'failed', stage: 'selection', runId: 'running',
    error: { code: 'vram', stage: 'selection', message: 'Недостаточно VRAM', phraseId: '023' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Подбор Qwen · ID 023: Недостаточно VRAM'));
  expect(root.textContent).toContain('Уменьшите контекст');
  expect(fixture.componentInstance.analysis.value()).toEqual(analysis);
  expect(button('Открыть модели').disabled).toBe(false);
});

it('ведёт к установке отсутствующей пары и блокирует обе сборки на время загрузки', async () => {
  const { open, button, click, emit, commands } = await setup(ready);
  await open();
  click('Собрать');
  await vi.waitFor(() => expect(button('Остановить').disabled).toBe(false));
  emit({ type: 'event', event: 'failed', stage: 'selection', runId: 'running',
    error: { code: 'buildFailed', stage: 'selection', message: 'Скачайте модель в разделе «Модели».' } });
  await vi.waitFor(() => expect(button('Открыть модели').disabled).toBe(false));
  click('Открыть модели');
  await vi.waitFor(() => expect(button('Скачать').disabled).toBe(false));
  click('Скачать');
  click('← Вернуться в проект');
  await vi.waitFor(() => expect(commands.at(-1)?.method).toBe('download'));
  expect(button('Собрать').disabled).toBe(true);
  expect(button('Тестовый режим').disabled).toBe(true);
  emit({ type: 'event', event: 'downloaded', runId: 'download-1', stage: 'verify' });
  await vi.waitFor(() => expect(button('Собрать').disabled).toBe(false));
});

// @verifies REQ-HIST-002
// @verifies REQ-HIST-003
it('фильтрует замечания и копирует стартовый таймкод Resolve без пересчёта', async () => {
  const { open, click, root } = await setup(ready, false, [version]);
  const writeText = vi.fn().mockRejectedValueOnce(new Error('Нет доступа')).mockResolvedValue(undefined);
  vi.stubGlobal('navigator', { clipboard: { writeText } });
  await open();
  click('Сборки');
  await vi.waitFor(() => expect(root.querySelectorAll('article')).toHaveLength(2));
  click('Личность персонажа');
  expect(root.querySelector('article')!.textContent).toContain('Кто в кадре?');
  click('Пробел');
  expect(root.textContent).not.toContain('Кто в кадре?');
  expect(root.querySelector('article')!.textContent).toContain('01:00:06;00 — 01:00:07;00');
  click('Копировать начало');
  await vi.waitFor(() => expect(root.textContent).toContain('Нет доступа'));
  click('Копировать начало');
  expect(writeText).toHaveBeenLastCalledWith('01:00:06;00');
  await vi.waitFor(() => expect(root.textContent).toContain('Скопировано: 01:00:06;00'));
});

// @verifies REQ-HIST-004
// @verifies REQ-HIST-005
it('показывает только выполненные проходы версии и суммарный кэш независимо от настроек проекта', async () => {
  const { open, click, root, fixture } = await setup(ready, false, [
    { ...version, radiusSeconds: 15, searchPasses: [[15, 11], [30, 2]] },
    { ...version, buildId: 'fixed', searchPasses: [] },
  ]);
  await open();
  click('Сборки');
  await vi.waitFor(() => expect(root.textContent).toContain('Адаптивный поиск'));
  for (const text of ['±15 с — 11', '±30 с — 2', 'Оценки из кэша: 3 (сумма по проходам)']) {
    expect(root.textContent).toContain(text);
  }
  expect(root.textContent).not.toContain('±60');
  root.querySelectorAll<HTMLButtonElement>('.version')[1].click();
  fixture.detectChanges();
  expect(root.textContent).toContain('Радиус 61 с');
  expect(root.textContent).not.toContain('Адаптивный поиск');
  expect(root.textContent).not.toContain('сумма по проходам');
});

// @verifies REQ-HIST-004
// @verifies REQ-HIST-005
it('показывает фактические показатели и параметры отчёта, а не текущие', async () => {
  const { open, click, root } = await setup(ready, false, [version]);
  await open();
  click('Сборки');
  await vi.waitFor(() => expect(root.textContent).toContain('Оценки из кэша: 3'));
  for (const text of ['Запросы к Qwen: 7', 'Пробелы на V1: 1,001 с', 'Подбор Qwen: 970 мс',
    'Радиус 61 с', 'seed: 108', analysis.model.revision]) expect(root.textContent).toContain(text);
});

// @verifies REQ-HIST-006
it('различает режимы и параметры прошлой сборки с субтитрами', async () => {
  const { open, click, root } = await setup(ready, false, [
    { ...version, mode: 'narration', buildId: 'voice-1' }, version,
  ]);
  await open();
  click('Сборки');
  await vi.waitFor(() => expect(root.textContent).toContain('Версия voice-1'));
  expect(root.textContent).not.toContain('Передать в Resolve');
  root.querySelectorAll<HTMLButtonElement>('.version')[1].click();
  await vi.waitFor(() => expect(root.textContent).toContain('14 знаков/с · до 37 знаков в строке · Без звука'));
});

// @verifies REQ-OUT-012
it('обновляет путь DRT в отчёте после повторной передачи, сохраняя текущий выбор', async () => {
  const { open, click, root, commands, button, reply } = await setup(ready, false, [
    { ...version, buildId: 'other', timelineFile: 'other.drt' }, version,
  ]);
  await open();
  click('Сборки');
  await vi.waitFor(() => expect(button('Передать в Resolve').disabled).toBe(false));
  const choose = (index: number) => root.querySelectorAll<HTMLButtonElement>('.version')[index].click();
  const report = () => root.querySelector('app-builds')!.textContent;
  choose(1);
  await vi.waitFor(() => expect(report()).toContain('Версия sub-1'));
  click('Передать в Resolve');
  await vi.waitFor(() => expect(commands.at(-1)?.method).toBe('transfer'));
  reply(commands.at(-1)!, { timelineFile: 'first.drt' });
  await vi.waitFor(() => expect(report()).toContain('Таймлайн: first.drt'));
  click('Передать в Resolve');
  await vi.waitFor(() => expect(commands.filter(c => c.method === 'transfer')).toHaveLength(2));
  choose(0);
  reply(commands.at(-1)!, { timelineFile: 'second.drt' });
  await vi.waitFor(() => expect(button('Передать в Resolve').disabled).toBe(false));
  expect(report()).toContain('Таймлайн: other.drt');
  choose(1);
  await vi.waitFor(() => expect(report()).toContain('Таймлайн: second.drt'));
  expect(report()).not.toContain('first.drt');
});

// @verifies REQ-OUT-011
// @verifies REQ-OUT-012
it('передаёт выбранную версию, показывает ошибку или путь к DRT после смены вкладки', async () => {
  const { open, click, root, commands, button, emit, reply } = await setup(ready, false, [version]);
  await open();
  click('Сборки');
  await vi.waitFor(() => expect(button('Передать в Resolve').disabled).toBe(false));
  click('Передать в Resolve');
  await vi.waitFor(() => expect(commands.at(-1)).toMatchObject({
    method: 'transfer', params: { inputRevision: 'v1', buildId: 'sub-1' },
  }));
  expect(button('Собрать').disabled).toBe(true);
  emit({ type: 'response', requestId: commands.at(-1)!.requestId,
    error: { code: 'resolve', stage: 'transfer', message: 'Нет открытого проекта' } });
  await vi.waitFor(() => expect(root.textContent).toContain('Нет открытого проекта'));
  click('Передать в Resolve');
  click('Материалы');
  await vi.waitFor(() => expect(commands.filter(c => c.method === 'transfer')).toHaveLength(2));
  reply(commands.at(-1)!, { timelineFile: 'D:\\sub-1\\copy.drt' });
  await vi.waitFor(() => expect(root.textContent).toContain('D:\\sub-1\\copy.drt'));
  expect(root.textContent).not.toContain('Нет открытого проекта');
});
