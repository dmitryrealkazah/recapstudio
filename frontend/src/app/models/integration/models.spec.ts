import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Problem, Project, SpeechModelEntry } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';
import { Profiles, stages } from '../profiles';

declare const process: {
  getBuiltinModule(name: 'fs'): { readFileSync(path: string, encoding: string): string };
};

const [hello, ready, , catalog, download, receipt, progress, verify, downloaded] =
  process.getBuiltinModule('fs').readFileSync('tests/fixtures/models.jsonl', 'utf8')
    .trim().split('\n').map(line => JSON.parse(line));
const model = catalog.result.models[0];
const title = 'Qwen3-VL Instruct 8B Q4_K_M';
const failure = { code: 'downloadFailed', stage: 'verify', message: 'Не совпадает SHA-256' };

afterEach(() => vi.unstubAllGlobals());

async function open(project?: Project) {
  vi.stubGlobal('isTauri', true);
  const commands: Command[] = [];
  let emit!: (message: Message) => void;
  const bridge = testBridge((command, send) => {
    commands.push(command);
    emit = send;
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  const el: HTMLElement = fixture.nativeElement;
  const settle = async () => {
    fixture.detectChanges();
    await new Promise(resolve => setTimeout(resolve, 0));
    fixture.detectChanges();
  };
  await settle();
  expect(commands.map(c => c.method)).toEqual(['hello']);
  expect(commands[0].params).toEqual(hello.params);
  const reply = (result: object, command = commands.at(-1)!) =>
    emit({ type: 'response', requestId: command.requestId, result });
  const reject = (error: Problem, command = commands.at(-1)!) =>
    emit({ type: 'response', requestId: command.requestId, error });
  reply(ready.result);
  await settle();
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent']);
  reply({ projects: [] });
  await settle();
  if (project) fixture.componentInstance.restore(project);
  const tab = (name: 'Модели' | 'Тестовый режим') =>
    Array.from(el.querySelectorAll<HTMLButtonElement>('header nav button'))
      .find(button => button.textContent.trim().startsWith(name))!.click();
  tab('Модели');
  await settle();
  expect(commands.map(c => c.method)).toEqual(['hello', 'recent', 'models']);
  return {
    commands, emit, reply, reject, settle, el, app: fixture.componentInstance,
    text: () => el.querySelector('app-models')!.textContent!,
    card: (label: string) => el.querySelector<HTMLElement>(`article[aria-label="${label}"]`)!,
    action: (name: string, label = title) =>
      el.querySelector<HTMLButtonElement>(`button[aria-label="${name} ${label}"]`)!,
    tab,
  };
}

// @verifies REQ-ASR-011
it('показывает выравнивание отдельно от распознавания и устанавливает выбранную ревизию', async () => {
  const ui = await open();
  const ctc = { ...whisper, title: 'Прямой CTC', bundleId: 'internalhell/wav2vec2-large-ru-5ep' };
  ui.reply({ models: [], alignmentModels: [ctc] });
  await ui.settle();
  expect(ui.text()).toContain('Выравнивание слов');
  expect(ui.text()).not.toContain('Распознавание речи');
  ui.action('Скачать', ctc.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ bundleId: ctc.bundleId, revision: ctc.revision });
});

// @verifies REQ-MDL-010
// @verifies REQ-MDL-011
it('показывает отдельные комплекты сравнения с лицензиями и независимыми путями', async () => {
  const ui = await open();
  const face = { ...whisper, title: 'MobileFaceNet', bundleId: 'sangwan001/findly-mobilefacenet' };
  const voice = { ...giga, title: 'WeSpeaker', bundleId: 'Wespeaker/wespeaker-voxceleb-resnet34-LM' };
  const talk = { ...giga, title: 'TalkNet', bundleId: 'taaranath/TalkNet_ASD' };
  expect(ui.commands.at(-1)?.params).toEqual({ locations: true });
  ui.reply({ models: [], comparisonModels: [face, voice, talk] });
  await ui.settle();
  expect(ui.text()).toContain('Модели для сравнения');
  expect(ui.text()).not.toContain('Распознавание речи');
  expect(ui.card(face.title).textContent).toContain('Apache-2.0');
  expect(ui.card(voice.title).textContent).toContain('CC BY 4.0');
  expect(ui.card(talk.title).textContent).toMatch(/TalkSet.*MIT.*uv sync --locked --extra speech/s);
  expect(ui.card(talk.title).textContent).toContain('git -c core.autocrlf=false clone https://huggingface.co/pyannote/speaker-diarization-community-1');
  expect(ui.card(talk.title).textContent).toMatch(/git lfs pull.*RECAP_PYANNOTE_PYTHON.*pyannote\.audio 4\.0\.4/s);
  const folder = ui.card(face.title).querySelector('input')!;
  folder.value = 'D:\\faces';
  folder.dispatchEvent(new Event('input'));
  await ui.settle();
  expect(ui.card(face.title).textContent).toContain(`${folder.value}\\${face.revision}`);
  ui.action('Скачать', face.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ bundleId: face.bundleId, revision: face.revision, destination: folder.value });
  ui.reject(failure);
  await ui.settle();
  const existing = ui.card(voice.title).querySelector<HTMLInputElement>('.existing input')!;
  existing.value = 'D:\\voice';
  existing.dispatchEvent(new Event('input'));
  await ui.settle();
  ui.action('Подключить', voice.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ bundleId: voice.bundleId, revision: voice.revision, existing: existing.value });
});

// @verifies REQ-LLM-001
// @verifies REQ-LLM-002
it('проверяет адрес и обе пробы, сохраняет раздельные назначения без подключения при чтении', async () => {
  const storage = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => storage.get(key),
    setItem: (key: string, value: string) => storage.set(key, value),
  });
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  const root = ui.el.querySelector('app-local-server')!;
  root.querySelector('summary')!.click();
  const button = (text: string, parent: Element = root) => Array.from(parent.querySelectorAll('button'))
    .find(b => b.textContent.trim() === text)!;
  const change = async (label: string, value: string) => {
    const field = Array.from(root.querySelectorAll('label')).find(el => el.textContent.trim().startsWith(label))!
      .querySelector<HTMLInputElement>('input, select')!;
    field.value = value;
    field.dispatchEvent(new Event(field.tagName === 'SELECT' ? 'change' : 'input'));
    await ui.settle();
  };
  const list = button('Получить список моделей');
  for (const host of ['https://localhost:80/v1', 'http://localhost:0/v1', 'http://127.0.0.1:65536/v1',
    'http://localhost:80@site/v1', 'http://127.0.0.2:1/v1', 'http://localhost:1/v1?x', 'http://localhost/v1']) {
    await change('Адрес API', host);
    expect(list.disabled).toBe(true);
  }
  await change('Адрес API', 'http://127.0.0.1:8080/v1');
  list.click();
  await ui.settle();
  const stale = ui.commands.at(-1)!;
  const baseUrl = 'http://localhost:8081/v1';
  await change('Адрес API', baseUrl);
  list.click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'localModels', params: { baseUrl } });
  ui.reply({ models: ['alpha', 'beta'] });
  ui.reply({ models: ['obsolete'] }, stale);
  await ui.settle();
  expect(root.textContent).not.toContain('obsolete');
  await change('Модели сервера', 'beta');
  await change('Контекст', '32768');
  await change('Рассуждение', 'low');
  const target = { baseUrl, model: 'beta', context: 32768, reasoning: 'low' };
  for (const vision of [false, true]) {
    button(vision ? 'Проверить изображение' : 'Проверить текст').click();
    await ui.settle();
    expect(ui.commands.at(-1)).toMatchObject({ method: 'probeModel', params: { target, vision } });
    if (vision) ui.reject({ code: 'failed', stage: 'probeModel', message: 'Не принимает изображения' });
    else ui.reply({ ok: true });
    await ui.settle();
    expect(root.textContent).toContain(vision ? 'Не принимает изображения' : 'Структурированный ответ получен');
  }
  expect(new Profiles().assignments()).toEqual({});
  button('Применить ко всем').click();
  await ui.settle();
  expect(new Profiles().assignments()).toEqual(Object.fromEntries(stages.map(key => [key, target])));
  await change('Модели сервера', 'alpha');
  await change('Контекст', '65536');
  button('Назначить', root.querySelector('[aria-label="Сцены"]')!).click();
  button('Назначить', root.querySelector('[aria-label="Проверка хронологии"]')!).click();
  await change('Контекст', '131072');
  button('Назначить', root.querySelector('[aria-label="История персонажей"]')!).click();
  button('Встроенная', root.querySelector('[aria-label="План"]')!).click();
  await ui.settle();
  const restored = new Profiles();
  const large = { ...target, model: 'alpha', context: 131072 };
  expect(restored.editor()).toEqual(large);
  expect(restored.pick('states', 'arcs')).toEqual({ states: large, arcs: target });
  expect(restored.pick('audit')).toEqual({ audit: { ...target, model: 'alpha', context: 65536 } });
  expect(restored.pick('blocks', 'scenes')).toEqual({ blocks: target, scenes: { ...target, model: 'alpha', context: 65536 } });
  expect(restored.pick('plan', 'recap')).toEqual({ recap: target });
  expect(ui.commands.slice(3).map(c => c.method)).toEqual(['localModels', 'localModels', 'probeModel', 'probeModel']);
});

// @verifies REQ-LLM-002
it('не восстанавливает назначение с неизвестным размером контекста', () => {
  const editor = { baseUrl: 'http://localhost:8081/v1', model: 'alpha', context: 131073, reasoning: 'off' };
  vi.stubGlobal('localStorage', { getItem: () => JSON.stringify({ editor, assignments: { events: editor } }) });
  const restored = new Profiles();
  expect(restored.assignments()).toEqual({});
  expect(restored.warning()).not.toBe('');
});

const whisper: SpeechModelEntry = {
  bundleId: 'Systran/faster-whisper-large-v3', title: 'Whisper large-v3 (faster-whisper)',
  revision: 'edaa852ec7e145841d8ffdb056a99866b5f0a478', state: 'available',
  files: [{ filename: 'config.json', sizeBytes: 1024 }, { filename: 'model.bin', sizeBytes: 2048 }],
};
const giga: SpeechModelEntry = {
  bundleId: 'ai-sage/GigaAM-v4', title: 'GigaAM-v4 RNNT',
  revision: '9fe3ebf50c9e0cce5eed60d546938632238b6a96', state: 'available',
  files: [
    { filename: 'config.json', sizeBytes: 512 }, { filename: 'model.safetensors', sizeBytes: 4096 },
    { filename: 'vad.safetensors', sizeBytes: 512 },
  ],
};
const all = { ...catalog.result, speechModels: [whisper, giga] };

const standardRoot = 'C:\\models';
const modelRoot = 'D:\\Мои модели';
const directory = 'E:\\Комплект';
const defaultDirectory = `${modelRoot}\\other\\${model.revision}`;
const connected = {
  modelRoot, standardRoot, models: [{ ...model, state: 'downloaded', directory, defaultDirectory }],
};

function enter(input: HTMLInputElement, value: string) {
  input.value = value;
  input.dispatchEvent(new Event('input'));
}

// @verifies REQ-MDL-013
it('сохраняет и сбрасывает корень, не заменяя индивидуальный выбор и подключение', async () => {
  const invoke = vi.fn().mockResolvedValueOnce(modelRoot).mockResolvedValueOnce(null);
  vi.stubGlobal('__TAURI_INTERNALS__', { invoke });
  vi.stubGlobal('navigator', { userAgent: 'Windows' });
  const ui = await open();
  const initial = { ...connected, modelRoot: '', speechModels: [whisper, giga] };
  ui.reply(initial);
  await ui.settle();
  const panel = ui.el.querySelector('.root')!;
  const [pick, save, reset] = panel.querySelectorAll('button');
  const override = 'F:\\Отдельная';
  enter(ui.card(whisper.title).querySelector('input')!, override);
  pick.click();
  await ui.settle();
  pick.click();
  await ui.settle();
  expect(panel.querySelector('input')!.value).toBe(modelRoot);
  expect(ui.commands).toHaveLength(3);
  save.click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'setModelRoot', params: { root: modelRoot } });
  expect(ui.action('Скачать', whisper.title).disabled).toBe(true);
  ui.reject({ ...failure, message: 'Нет доступа' });
  await ui.settle();
  expect(panel.textContent).toContain('Нет доступа');
  expect(panel.querySelector('code')!.textContent).toBe(standardRoot);
  save.click();
  await ui.settle();
  ui.reply({});
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'models', params: { locations: true } });
  ui.reply({ ...connected, speechModels: [whisper, giga].map(entry =>
    ({ ...entry, defaultDirectory: `${modelRoot}\\speech\\${entry.revision}` })) });
  await ui.settle();
  expect(panel.querySelector('code')!.textContent).toBe(modelRoot);
  expect(ui.card(whisper.title).textContent).toContain(`${override}\\${whisper.revision}`);
  expect(ui.card(giga.title).textContent).toContain(`${modelRoot}\\speech\\${giga.revision}`);
  expect(ui.card(title).textContent).toContain(directory);
  reset.click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'setModelRoot', params: { root: '' } });
  ui.reply({});
  await ui.settle();
  ui.reply(initial);
  await ui.settle();
  expect(panel.querySelector('code')!.textContent).toBe(standardRoot);
  expect(panel.querySelector('input')!.value).toBe('');
});

// @verifies REQ-MDL-013
it.each(['available', 'downloaded', 'damaged'])('отличает стандартный путь от папки комплекта: %s', async state => {
  const ui = await open();
  const directory = `${standardRoot}\\${model.revision}`;
  ui.reply({ modelRoot, standardRoot, models: [{ ...model, state, directory, defaultDirectory }] });
  await ui.settle();
  const text = ui.card(title).textContent;
  if (state === 'available') {
    expect(text).not.toContain(directory);
    expect(text).not.toContain('Папка комплекта');
  } else {
    expect(text).toContain(`Папка комплекта: ${directory}`);
  }
  if (state !== 'downloaded') expect(text).toContain(`Скачать в: ${defaultDirectory}`);
});

// @verifies REQ-MDL-014
it('не подключает найденную папку без команды и проверяет именно её, а не путь скачивания', async () => {
  const ui = await open();
  const found = `${modelRoot}\\${model.revision}`;
  const result = { modelRoot, standardRoot, models: [{ ...model, defaultDirectory, discoveredDirectory: found }] };
  ui.reply(result);
  await ui.settle();
  const card = ui.card(title);
  expect(card.textContent).toContain(found);
  expect(card.textContent).toContain('Не скачано');
  expect(ui.commands).toHaveLength(3);
  ui.action('Проверить и подключить').click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ ...download.params, existing: found });
  ui.reply(receipt.result);
  ui.emit({ ...downloaded, event: 'failed', error: failure });
  await ui.settle();
  ui.reply(result);
  await ui.settle();
  expect(card.textContent).toContain(failure.message);
  expect(card.textContent).not.toContain('Файлы проверены');
  expect(ui.action('Проверить и подключить').disabled).toBe(false);
});

// @verifies REQ-MDL-015
it('копирует в родителя ревизии, при ошибке оставляет источник и переключает путь только по каталогу', async () => {
  const invoke = vi.fn().mockResolvedValueOnce('F:\\Копия').mockResolvedValueOnce(null);
  vi.stubGlobal('__TAURI_INTERNALS__', { invoke });
  vi.stubGlobal('navigator', { userAgent: 'Windows' });
  const ui = await open();
  ui.reply(connected);
  await ui.settle();
  const card = ui.card(title);
  const copy = card.querySelector('.copy')!;
  const input = copy.querySelector('input')!;
  expect(input.value).toBe(`${modelRoot}\\other`);
  expect(copy.textContent).toContain(defaultDirectory);
  expect(copy.textContent).toContain('Исходные файлы останутся');
  for (let i = 0; i < 2; i++) {
    ui.action('Выбрать папку копирования').click();
    await ui.settle();
    expect(input.value).toBe('F:\\Копия');
  }
  const copyTo = 'G:\\Новая';
  enter(input, copyTo);
  await ui.settle();
  const target = `${copyTo}\\${model.revision}`;
  expect(copy.textContent).toContain(target);
  ui.action('Скопировать и подключить').click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ ...download.params, copyTo });
  ui.reply(receipt.result);
  ui.emit(progress);
  await ui.settle();
  expect(card.textContent).toContain('Копирование');
  ui.emit({ ...downloaded, event: 'failed', error: failure });
  await ui.settle();
  ui.reply(connected);
  await ui.settle();
  expect(card.textContent).toContain(directory);
  expect(card.textContent).toContain(failure.message);
  ui.action('Скопировать и подключить').click();
  await ui.settle();
  ui.reply({ runId: 'again' });
  ui.emit({ ...downloaded, runId: 'again' });
  await ui.settle();
  expect(card.textContent).toContain(directory);
  ui.reply({ ...connected, models: [{ ...connected.models[0], directory: target }] });
  await ui.settle();
  expect(card.textContent).not.toContain(directory);
  expect(card.textContent).toContain(target);
  expect(ui.action('Скопировать и подключить').disabled).toBe(true);
});

// @verifies REQ-MDL-015
it('восстанавливает перенос, блокирует смену корня и ждёт итог отмены', async () => {
  const ui = await open();
  ui.reply({ ...connected, activeDownload: { ...download.params, ...receipt.result } });
  ui.emit(progress);
  await ui.settle();
  const reset = ui.el.querySelector<HTMLButtonElement>('.root button:last-child')!;
  expect(reset.disabled).toBe(true);
  ui.action('Отменить').click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'stop', params: receipt.result });
  ui.reply({ accepted: true });
  await ui.settle();
  expect(reset.disabled).toBe(true);
  ui.emit({ ...verify, event: 'stopped' });
  await ui.settle();
  ui.reply(connected);
  await ui.settle();
  expect(reset.disabled).toBe(false);
  expect(ui.card(title).textContent).toContain('Копирование отменено');
  expect(ui.card(title).textContent).toContain(directory);
});

// @verifies REQ-MDL-010
it('показывает папку ревизии, сохраняет выбор при отмене диалога и передаёт только родителя', async () => {
  const destination = 'D:\\Мои модели';
  const invoke = vi.fn().mockResolvedValueOnce(destination).mockResolvedValueOnce(null);
  vi.stubGlobal('__TAURI_INTERNALS__', { invoke });
  vi.stubGlobal('navigator', { userAgent: 'Windows' });
  const ui = await open();
  const defaultDirectory = `C:\\models\\${whisper.revision}`;
  ui.reply({ ...all, speechModels: [{ ...whisper, defaultDirectory }, giga] });
  await ui.settle();
  const card = ui.card(whisper.title);
  expect(card.textContent).toContain(defaultDirectory);
  for (let i = 0; i < 2; i++) {
    ui.action('Выбрать папку скачивания', whisper.title).click();
    await ui.settle();
    expect(invoke.mock.calls[i].slice(0, 2)).toEqual(['pick_path', { kind: 'directory' }]);
    expect(card.textContent).toContain(`${destination}\\${whisper.revision}`);
    expect(ui.card(giga.title).textContent).not.toContain(destination);
    expect(ui.commands).toHaveLength(3);
  }
  ui.action('Скачать', whisper.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ bundleId: whisper.bundleId, revision: whisper.revision, destination });
});

// @verifies REQ-MDL-011
// @verifies REQ-MDL-012
it('проверяет новый путь установленной модели, сохраняет ошибку и старую папку до успешной замены', async () => {
  const ui = await open();
  const directory = 'D:\\Прежняя';
  const installed = (directory: string) => ({ ...all, models: [{ ...model, state: 'downloaded', directory }] });
  ui.reply(installed(directory));
  await ui.settle();
  const card = ui.card(title);
  expect(card.textContent).toContain(directory);
  expect(ui.el.querySelector('.root')).toBeNull();
  expect(card.querySelector('.copy')).toBeNull();
  expect(ui.action('Подключить').disabled).toBe(true);
  const connect = async (existing: string) => {
    const input = card.querySelector<HTMLInputElement>('.existing input')!;
    input.value = existing;
    input.dispatchEvent(new Event('input'));
    await ui.settle();
    ui.action('Подключить').click();
    await ui.settle();
    expect(ui.commands.at(-1)?.params).toEqual({ ...download.params, existing });
  };
  await connect('D:\\Неполная');
  ui.reply(receipt.result);
  ui.emit(verify);
  await ui.settle();
  expect(card.textContent).toContain('Проверка');
  expect(card.textContent).toContain('100%');
  ui.emit({ ...downloaded, event: 'failed', error: failure });
  await ui.settle();
  ui.reply(installed(directory));
  await ui.settle();
  expect(card.querySelector('[role=alert]')!.textContent).toContain(failure.message);
  expect(card.textContent).toContain(directory);
  expect(ui.card(giga.title).textContent).not.toContain(failure.message);
  const next = 'E:\\Полная';
  await connect(next);
  ui.reply({ runId: 'again' });
  ui.emit({ ...downloaded, runId: 'again' });
  await ui.settle();
  ui.reply(installed(next));
  await ui.settle();
  expect(card.textContent).toContain(next);
  expect(card.textContent).not.toContain(directory);
  expect(card.textContent).not.toContain(failure.message);
});

// @verifies REQ-MDL-012
it('после отмены восстановленной проверки показывает прежнюю папку и предлагает исправить недоступный путь', async () => {
  const ui = await open();
  const directory = 'E:\\Комплект';
  const entry = { ...model, directory, defaultDirectory: `C:\\models\\${model.revision}` };
  const installed = { models: [{ ...entry, state: 'downloaded' }] };
  ui.reply({ ...installed, activeDownload: { ...download.params, ...receipt.result } });
  ui.emit(verify);
  await ui.settle();
  expect(ui.card(title).textContent).toContain('Проверка');
  ui.action('Отменить').click();
  await ui.settle();
  ui.reply({ ...receipt.result, accepted: true });
  ui.emit({ ...verify, event: 'stopped' });
  await ui.settle();
  ui.reply(installed);
  await ui.settle();
  expect(ui.card(title).textContent).toContain('Подключение отменено');
  expect(ui.card(title).textContent).toContain(directory);
  ui.tab('Тестовый режим');
  await ui.settle();
  ui.tab('Модели');
  await ui.settle();
  ui.reply({ models: [{ ...entry, state: 'damaged' }] });
  await ui.settle();
  expect(ui.card(title).textContent).toContain(directory);
  expect(ui.card(title).textContent).toContain('укажите путь к файлам заново');
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'stop', 'models', 'models']);
});

// @verifies REQ-MDL-011
it.each(['available', 'damaged'])('не предлагает повторить проверку через сеть после восстановления: %s', async state => {
  const ui = await open();
  const result = { models: [{ ...model, state }] };
  const action = state === 'damaged' ? 'Скачать заново' : 'Скачать';
  for (const event of ['stopped', 'failed']) {
    const runId = `restored-${event}`;
    ui.reply({ ...result, activeDownload: { ...download.params, runId } });
    ui.emit({ ...verify, runId });
    await ui.settle();
    expect(ui.card(title).textContent).toContain('Проверка');
    ui.emit({ ...downloaded, runId, event, error: failure });
    await ui.settle();
    ui.reply(result);
    await ui.settle();
    expect(ui.card(title).textContent).toContain(event === 'stopped' ? 'Операция отменена' : failure.message);
    expect(ui.card(title).textContent).not.toContain('Загрузка отменена');
    expect(ui.action('Повторить')).toBeNull();
    expect(ui.action(action).disabled).toBe(false);
    expect(ui.commands.some(command => command.method === 'download')).toBe(false);
    if (event === 'stopped') {
      ui.tab('Тестовый режим');
      await ui.settle();
      ui.tab('Модели');
      await ui.settle();
    }
  }
});

// @verifies REQ-CAST-001
it('показывает состав комплекта лиц, прогресс и отмену отдельно от речи и монтажа', async () => {
  const ui = await open();
  const face = {
    ...whisper, bundleId: 'faces', title: 'YuNet и SFace',
    files: ['yunet.onnx', 'sface.onnx'].map(filename => ({ filename, sizeBytes: 512 })),
  };
  const result = { ...all, faceModels: [face] };
  ui.reply(result);
  await ui.settle();
  expect(ui.text()).toContain('Персонажи');
  for (const file of face.files) expect(ui.card(face.title).textContent).toContain(file.filename);
  ui.action('Скачать', face.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)?.params).toEqual({ bundleId: 'faces', revision: face.revision });
  const runId = 'faces-1';
  ui.reply({ runId });
  ui.emit({ type: 'event', runId, event: 'progress', stage: 'download', current: 512, total: 1024 });
  await ui.settle();
  expect(ui.card(face.title).textContent).toContain('50%');
  expect(ui.action('Скачать', whisper.title).disabled).toBe(true);
  ui.action('Отменить', face.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'stop', params: { runId } });
  ui.reply({ runId, accepted: true });
  ui.emit({ type: 'event', runId, event: 'stopped', stage: 'download' });
  await ui.settle();
  ui.reply(result);
  await ui.settle();
  expect(ui.card(face.title).textContent).toContain('Загрузка отменена');
  expect(ui.action('Скачать', whisper.title).disabled).toBe(false);
});

// @verifies REQ-ASR-001
it('показывает речь первой, считает размеры файлов и комплектов отдельно от Qwen', async () => {
  const ui = await open();
  ui.reply(all);
  await ui.settle();
  expect(Array.from(ui.el.querySelectorAll('app-models h2'), h => h.textContent))
    .toEqual(['Распознавание речи', 'Комплекты GGUF']);
  for (const [label, revision, total, files] of [
    [whisper.title, whisper.revision, '3 КиБ', [['config.json', '1 КиБ'], ['model.bin', '2 КиБ']]],
    [giga.title, giga.revision, '5 КиБ', [
      ['config.json', '512 Б'], ['model.safetensors', '4 КиБ'], ['vad.safetensors', '512 Б'],
    ]],
    [title, model.revision, '5,76 ГиБ', [
      [model.language.filename, '4,68 ГиБ'], [model.mmproj.filename, '1,08 ГиБ'],
    ]],
  ] as const) {
    const card = ui.card(label);
    expect(card.querySelector('strong')!.textContent).toBe(total);
    expect(card.textContent).toContain(revision.slice(0, 8));
    const details = card.querySelector('details')!;
    expect(details.open).toBe(false);
    details.querySelector('summary')!.click();
    expect(details.open).toBe(true);
    expect(Array.from(details.querySelectorAll('.file'), row =>
      Array.from(row.children, cell => cell.textContent))).toEqual(files);
    expect(ui.action('Скачать', label).disabled).toBe(false);
  }
  expect(ui.commands).toHaveLength(3);
});

// @verifies REQ-ASR-002
// @verifies REQ-ASR-004
it.each([whisper, giga])('устанавливает только $title и ждёт подтверждения каталога', async selected => {
  const ui = await open();
  const other = selected.bundleId === giga.bundleId ? whisper : giga;
  const { bundleId, revision, title: label } = selected;
  ui.reply(all);
  await ui.settle();
  ui.action('Скачать', label).click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'download', params: { bundleId, revision } });
  ui.reply(receipt.result);
  const total = selected.files.reduce((sum, file) => sum + file.sizeBytes, 0);
  const step = { ...progress, filename: selected.files[1].filename, current: total / 2, total };
  ui.emit(step);
  await ui.settle();
  expect(ui.card(label).textContent).toContain('50%');
  for (const idle of [other.title, title]) {
    expect(ui.card(idle).querySelector('progress')).toBeNull();
    expect(ui.action('Скачать', idle).disabled).toBe(true);
  }
  ui.emit({ ...step, stage: 'verify', current: total });
  await ui.settle();
  expect(ui.card(label).textContent).toContain('Проверка');
  expect(ui.card(label).textContent).toContain('100%');
  ui.emit(downloaded);
  await ui.settle();
  expect(ui.text()).not.toContain('Файлы проверены');
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'download', 'models']);
  ui.reply({ ...all, speechModels: [other, { ...selected, state: 'downloaded' }] });
  await ui.settle();
  expect(ui.card(label).textContent).toContain('Файлы проверены');
  expect(ui.action('Скачать', label)).toBeNull();
  expect(ui.action('Скачать', other.title).disabled).toBe(false);
  expect(ui.action('Скачать').disabled).toBe(false);
});

// @verifies REQ-ASR-003
// @verifies REQ-ASR-004
it('после восстановления отменяет загрузку, показывает сбой VAD только у GigaAM и позволяет повторить', async () => {
  const ui = await open();
  const params = { bundleId: giga.bundleId, revision: giga.revision };
  const damaged = { ...all, speechModels: [whisper, { ...giga, state: 'damaged' }] };
  ui.reply({ ...damaged, activeDownload: { ...params, ...receipt.result } });
  ui.emit(progress);
  await ui.settle();
  ui.action('Отменить', giga.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'stop', params: receipt.result });
  ui.reply({ ...receipt.result, accepted: true });
  ui.emit({ ...downloaded, event: 'stopped' });
  await ui.settle();
  ui.reply(damaged);
  await ui.settle();
  expect(ui.card(giga.title).textContent).toContain('Загрузка отменена');
  ui.action('Скачать заново', giga.title).click();
  await ui.settle();
  ui.reply({ runId: 'd2' });
  const message = 'Не совпадает SHA-256: vad.safetensors';
  ui.emit({ ...downloaded, runId: 'd2', event: 'failed', error: { ...failure, message } });
  await ui.settle();
  ui.reply(damaged);
  await ui.settle();
  expect(ui.card(giga.title).querySelector('[role=alert]')!.textContent).toContain(message);
  expect(ui.card(whisper.title).textContent).not.toContain(message);
  expect(ui.card(title).textContent).not.toContain(message);
  ui.action('Повторить', giga.title).click();
  await ui.settle();
  expect(ui.commands.at(-1)).toMatchObject({ method: 'download', params });
  ui.reply({ runId: 'd3' });
  ui.emit({ ...downloaded, runId: 'd2' });
  await ui.settle();
  expect(ui.action('Отменить', giga.title).disabled).toBe(false);
  ui.emit({ ...downloaded, runId: 'd3' });
  await ui.settle();
  ui.reply({ ...all, speechModels: [whisper, { ...giga, state: 'downloaded' }] });
  await ui.settle();
  expect(ui.card(giga.title).textContent).toContain('Файлы проверены');
  expect(ui.text()).not.toContain(message);
});

// @verifies REQ-ASR-005
it('при открытии из проекта читает общую установку и не меняет параметры подбора планов', async () => {
  const project: Project = {
    mode: 'narration', readingSpeed: 15, lineLimit: 42, audioStream: null, allowSilent: false,
    name: 'Эпизод', path: 'D:\\Проект', inputRevision: 'v1', radiusSeconds: 4,
    film: '', csv: '', voiceDir: '', unavailable: [], cache: { bytes: 0, errors: [] }, warning: '',
    analysis: {
      model: { bundle_id: model.bundleId, revision: model.revision },
      sampling: 'dense', image_long_side_px: 512, images_per_shot: 3, max_images_per_request: 12,
      context_tokens: 8192, reply_tokens: 1536, temperature: 0, top_p: 0.9, seed: 1,
    },
  };
  const original = structuredClone(project.analysis);
  const ui = await open(project);
  expect(ui.commands.at(-1)!.params).toEqual({ locations: true });
  const installed = { ...whisper, state: 'downloaded' };
  ui.reply({ ...all, speechModels: [installed, giga] });
  await ui.settle();
  expect(ui.card(whisper.title).textContent).toContain('Файлы проверены');
  ui.action('Скачать', giga.title).click();
  await ui.settle();
  ui.reply(receipt.result);
  ui.emit(downloaded);
  await ui.settle();
  ui.reply({ ...all, speechModels: [installed, { ...giga, state: 'damaged' }] });
  await ui.settle();
  expect(ui.card(giga.title).textContent).toContain('Файлы повреждены');
  expect(ui.action('Скачать заново', giga.title).disabled).toBe(false);
  expect(ui.card(whisper.title).textContent).toContain('Файлы проверены');
  ui.el.querySelector<HTMLButtonElement>('.back')!.click();
  await ui.settle();
  expect(ui.app.screen()).toBe('projects');
  expect(ui.app.analysis.value()).toEqual(original);
  expect(ui.app.dirty()).toBe(false);
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'download', 'models']);
});

// @verifies REQ-MDL-001
// @verifies REQ-MDL-003
it('только по команде запрашивает пару, различает этапы свыше 4 ГиБ и перечитывает общий каталог', async () => {
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.commands).toHaveLength(3);
  expect(ui.text()).toContain('%LOCALAPPDATA%\\RecapStudio\\models');
  expect(ui.text()).toContain(model.language.filename);
  expect(ui.text()).toContain(model.mmproj.filename);
  expect(ui.text()).toContain('5,76 ГиБ');
  expect(ui.text()).toContain(model.revision.slice(0, 8));
  ui.action('Скачать').click();
  ui.action('Скачать').click();
  await ui.settle();
  expect(ui.commands).toHaveLength(4);
  expect(ui.commands[3]).toMatchObject({ method: 'download', params: download.params });
  ui.reply(receipt.result);
  ui.emit(progress);
  await ui.settle();
  expect(ui.text()).toContain('Загрузка');
  expect(ui.text()).toContain('4,68 ГиБ из 5,76 ГиБ · 81%');
  expect(ui.el.querySelector('.progress')!.textContent).toContain(progress.filename);
  ui.emit(verify);
  await ui.settle();
  expect(ui.text()).toContain('Проверка');
  expect(ui.text()).toContain('100%');
  expect(ui.text()).not.toContain('Файлы проверены');
  ui.emit(downloaded);
  await ui.settle();
  expect(ui.commands[4].method).toBe('models');
  ui.reply({ models: [{ ...model, state: 'downloaded' }] });
  await ui.settle();
  expect(ui.text()).toContain('Файлы проверены');
  expect(ui.text()).toContain('Оба комплекта проверены с llama.cpp b13604. Выберите модель в параметрах проекта.');
  expect(ui.action('Скачать')).toBeNull();
});

it('учитывает отказ busy, мгновенный сбой проверки и повтор для повреждённых файлов', async () => {
  const ui = await open();
  const damaged = { models: [{ ...model, state: 'damaged' }] };
  ui.reply(damaged);
  await ui.settle();
  ui.action('Скачать заново').click();
  await ui.settle();
  ui.reject({ code: 'busy', stage: 'download', message: 'Уже выполняется сборка' });
  await ui.settle();
  expect(ui.commands.at(-1)!.method).toBe('models');
  ui.reply(damaged);
  await ui.settle();
  expect(ui.text()).toContain('Уже выполняется сборка');
  ui.action('Повторить').click();
  await ui.settle();
  ui.reply(receipt.result);
  ui.emit({ ...downloaded, event: 'failed', error: failure });
  await ui.settle();
  expect(ui.commands.at(-1)!.method).toBe('models');
  ui.reply(damaged);
  await ui.settle();
  expect(ui.text()).toContain(failure.message);
  expect(ui.action('Повторить').disabled).toBe(false);
  expect(ui.text()).not.toContain('Уже выполняется сборка');
});

it.each([
  { terminal: { ...downloaded, event: 'failed', error: failure }, notice: failure.message },
  { terminal: { ...downloaded, event: 'stopped' }, notice: 'Загрузка отменена' },
])('после установки в другом окне снимает сообщение «$notice»', async ({ terminal, notice }) => {
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  ui.action('Скачать').click();
  await ui.settle();
  ui.reply(receipt.result);
  ui.emit(terminal);
  await ui.settle();
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.text()).toContain(notice);

  for (const state of ['downloaded', 'available']) {
    ui.tab('Тестовый режим');
    await ui.settle();
    ui.tab('Модели');
    await ui.settle();
    ui.reply({ models: [{ ...model, state }] });
    await ui.settle();
    expect(ui.text()).toContain(state === 'downloaded' ? 'Файлы проверены' : 'Не скачано');
    expect(ui.text()).not.toContain(notice);
  }
});

it('восстанавливает активную пару, ждёт итог отмены и отбрасывает запоздалые ответы', async () => {
  const ui = await open();
  const active = {
    models: [model, { ...model, revision: 'other' }],
    activeDownload: { ...download.params, ...receipt.result },
  };
  ui.reply(active);
  ui.emit(progress);
  await ui.settle();
  expect(ui.action('Скачать').disabled).toBe(true);
  ui.tab('Тестовый режим');
  await ui.settle();
  ui.tab('Модели');
  await ui.settle();
  const stale = ui.commands.at(-1)!;
  expect(stale.method).toBe('models');
  ui.action('Отменить').click();
  await ui.settle();
  const stop = ui.commands.at(-1)!;
  expect(stop).toMatchObject({ method: 'stop', params: receipt.result });
  expect(ui.action('Отменить').disabled).toBe(true);
  ui.emit({ ...progress, event: 'stopped' });
  await ui.settle();
  ui.reply(catalog.result);
  ui.reply(active, stale);
  await ui.settle();
  expect(ui.text()).toContain('Загрузка отменена');
  ui.action('Скачать').click();
  await ui.settle();
  ui.reply({ runId: 'd2' });
  ui.reject({ code: 'notRunning', message: 'Нет такой операции', stage: 'stop' }, stop);
  ui.emit(downloaded);
  ui.emit({ ...verify, runId: 'd2' });
  await ui.settle();
  expect(ui.text()).not.toContain('Нет такой операции');
  expect(ui.text()).toContain('Проверка');
  ui.emit({ type: 'disconnected', message: 'EOF' });
  await ui.settle();
  expect(ui.text()).toContain('Связь с Python потеряна: EOF');
  expect(ui.action('Отменить')).toBeNull();
});

it('после ошибки каталога повторяет чтение без скачивания', async () => {
  const ui = await open();
  ui.reject({ code: 'modelsUnavailable', stage: 'models', message: 'Нет доступа' });
  await ui.settle();
  expect(ui.text()).toContain('Нет доступа');
  ui.el.querySelector<HTMLButtonElement>('app-models button')!.click();
  await ui.settle();
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'models']);
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.action('Скачать').disabled).toBe(false);
});

it('при возврате находит активную загрузку и не завершает отмену по одной квитанции', async () => {
  const ui = await open();
  ui.reply(catalog.result);
  await ui.settle();
  ui.tab('Тестовый режим');
  await ui.settle();
  ui.tab('Модели');
  await ui.settle();
  ui.reply({ ...catalog.result, activeDownload: { ...download.params, ...receipt.result } });
  await ui.settle();
  ui.action('Отменить').click();
  await ui.settle();
  ui.reply({ ...receipt.result, accepted: true });
  ui.emit(progress);
  await ui.settle();
  expect(ui.action('Отменить').disabled).toBe(true);
  expect(ui.text()).toContain('Отмена…');
  ui.emit({ type: 'event', event: 'stopped', runId: receipt.result.runId, stage: 'download' });
  await ui.settle();
  ui.reply(catalog.result);
  await ui.settle();
  expect(ui.text()).toContain('Загрузка отменена');
  expect(ui.action('Скачать').disabled).toBe(false);
  expect(ui.commands.map(c => c.method)).toEqual(['hello', 'recent', 'models', 'models', 'stop', 'models']);
});
