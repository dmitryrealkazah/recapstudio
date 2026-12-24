import { filter, firstValueFrom } from 'rxjs';
import { expect, it } from 'vitest';
import { Bridge, Operations, RunEvent } from '..';

// Vitest запускается в Node, но сборка спецификаций Angular рассчитана на браузер.
declare const process: {
  platform: string;
  getBuiltinModule(name: 'fs'): { readFileSync(path: string, encoding: string): string };
  getBuiltinModule(name: 'child_process'): {
    spawn(file: string, args: string[]): {
      stdin: { write(line: string): void; end(): void };
      stdout: {
        setEncoding(encoding: string): void;
        on(event: 'data', cb: (chunk: string) => void): void;
      };
      on(event: 'close', cb: () => void): void;
    };
  };
};

function fixture(name = 'ipc') {
  return process.getBuiltinModule('fs').readFileSync(`tests/fixtures/${name}.jsonl`, 'utf8')
    .trim().split('\n').map(line => JSON.parse(line));
}

function python(module: string, ...args: string[]) {
  const child = process.getBuiltinModule('child_process').spawn(
    process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python',
    ['-X', 'utf8', '-u', '-m', module, ...args],
  );
  const bridge = new Bridge({
    async connect(receive) {
      let buffer = '';
      child.stdout.setEncoding('utf8');
      child.stdout.on('data', chunk => {
        const lines = (buffer + chunk).split('\n');
        buffer = lines.pop()!;
        lines.forEach(line => receive(JSON.parse(line)));
      });
      child.on('close', () => receive({ type: 'disconnected', message: 'EOF' }));
    },
    async send(command) { child.stdin.write(JSON.stringify(command) + '\n'); },
  }, ''); // q1…q9 из диалога T01
  return { bridge, close: () => child.stdin.end() };
}

it('получает несовместимость от настоящей точки входа Python', async () => {
  const { bridge, close } = python('backend');
  const [command, response] = fixture('incompatible');
  try {
    await expect(bridge.call('hello', command.params)).rejects.toEqual(response.error);
  } finally { close(); }
});

// @verifies REQ-MDL-001
it('получает каталог, прогресс больше 4 ГиБ и итог установки без buildId', async () => {
  const { bridge, close } = python('tests.integration.test_model_ipc', 'large');
  const data = fixture('models');
  try {
    await bridge.call('hello', data[0].params);
    const { speechModels, faceModels, ...catalog } = await bridge.call('models', {});
    expect(faceModels?.map(m => m.state)).toEqual(['available']);
    expect(catalog).toEqual(data[3].result);
    expect(speechModels?.map(m => [m.bundleId, m.title, m.state])).toEqual([
      ['Systran/faster-whisper-large-v3', 'Whisper large-v3 (faster-whisper)', 'available'],
      ['ai-sage/GigaAM-v4', 'GigaAM-v4 RNNT', 'available'],
    ]);
    const { bundleId, revision } = catalog.models[0];
    let active: string | undefined;
    const events: unknown[] = [];
    const done = new Promise<void>((resolve, reject) => {
      bridge.events$.pipe(filter(e => e.runId === active)).subscribe({
        next: e => {
          events.push(e);
          if (e.event !== 'progress') resolve();
        },
        error: reject,
      });
    });
    active = (await bridge.call('download', { bundleId, revision })).runId;
    await done;
    expect(events).toEqual(data.slice(6).map(event => ({ ...event, runId: active })));
  } finally { close(); }
});

// @verifies REQ-ASR-002
// @verifies REQ-ASR-003
it.each([0, 1])('устанавливает только выбранный комплект речи %i', async index => {
  const { bridge, close } = python('tests.integration.test_speech_model_ipc', 'install');
  try {
    await bridge.call('hello', { protocolVersion: 1 });
    const before = await bridge.call('models', {});
    const { bundleId, revision, files } = before.speechModels![index];
    const total = files.reduce((sum, file) => sum + file.sizeBytes, 0);
    const events: RunEvent[] = [];
    const done = new Promise<void>((resolve, reject) => {
      bridge.events$.subscribe({
        next: event => {
          events.push(event);
          if (event.event !== 'progress') resolve();
        },
        error: reject,
      });
    });
    const run = await bridge.call('download', { bundleId, revision });
    await done;
    const after = await bridge.call('models', {});
    expect(after).toEqual({
      models: before.models,
      faceModels: before.faceModels,
      speechModels: before.speechModels!.map((m, i) => i === index ? { ...m, state: 'downloaded' } : m),
    });
    const expected = ['download', 'verify'].flatMap(stage => {
      let count = 0;
      return files.flatMap(({ filename, sizeBytes }) => {
        const start = count;
        count += sizeBytes;
        return [start, count].map(current => ({
          type: 'event', event: 'progress', stage, filename, current, total, ...run,
        }));
      });
    });
    expect(events).toEqual([
      ...expected, { type: 'event', event: 'downloaded', stage: 'verify', ...run },
    ]);
  } finally { close(); }
});

// @verifies REQ-ASR-004
it('при падении Python после прогресса не получает итог установки речи', async () => {
  const { bridge, close } = python('tests.integration.test_speech_model_ipc', 'crash');
  try {
    await bridge.call('hello', { protocolVersion: 1 });
    const { speechModels } = await bridge.call('models', {});
    const { bundleId, revision } = speechModels![0];
    const events: RunEvent[] = [];
    const disconnected = new Promise<unknown>((resolve, reject) => {
      bridge.events$.subscribe({
        next: event => events.push(event),
        error: resolve,
        complete: () => reject(new Error('Ожидалась ошибка связи')),
      });
    });
    const run = await bridge.call('download', { bundleId, revision });
    expect(await disconnected).toMatchObject({ code: 'disconnected' });
    expect(events).toMatchObject([{ ...run, event: 'progress', stage: 'download' }]);
    await expect(bridge.call('models', {})).rejects.toMatchObject({ code: 'disconnected' });
    await expect(bridge.call('download', { bundleId, revision })).rejects.toMatchObject({ code: 'disconnected' });
  } finally { close(); }
});

// @verifies REQ-RUN-002
it('не считает приём остановки итогом запуска', async () => {
  const data = fixture();
  const { bridge, close } = python('tests.integration.test_ipc_peer', 'stop');
  try {
    expect(await bridge.call('hello', data[0].params)).toEqual(data[1].result);
    const progress = firstValueFrom(bridge.events$);
    const run = await bridge.call('build', data[14].params);
    expect(await progress).toEqual({ ...data[16], ...run });
    const stopped = firstValueFrom(bridge.events$);
    expect(await bridge.call('stop', run)).toEqual({ ...run, accepted: true });
    expect(await stopped).toEqual({ ...data[19], ...run });
  } finally { close(); }
});

it('отклоняет запрос при обрыве связи', async () => {
  const { bridge, close } = python('tests.integration.test_ipc_peer', 'crash');
  try {
    await bridge.call('hello', { protocolVersion: 1 });
    await expect(bridge.call('build', { inputRevision: 'v1' })).rejects.toMatchObject({ code: 'disconnected' });
  } finally { close(); }
});

// @verifies REQ-PRJ-001
// @verifies REQ-MDL-004
it('передаёт пути материалов локального проекта в процесс Python', async () => {
  const { bridge, close } = python('tests.integration.test_project_ipc');
  try {
    await bridge.call('hello', { protocolVersion: 1 });
    const { projects: [{ path }] } = await bridge.call('recent', {});
    const { inputRevision, analysis } = await bridge.call('open', { path });
    expect(analysis).toMatchObject({
      model: { bundle_id: 'Qwen/Qwen3-VL-8B-Instruct-GGUF' },
      sampling: 'dense', image_long_side_px: 512, images_per_shot: 3, max_images_per_request: 12,
      context_tokens: 8192, reply_tokens: 1536, temperature: 0, top_p: 1,
    });
    const base = path + (process.platform === 'win32' ? '\\' : '/');
    const params = {
      mode: 'narration' as const, readingSpeed: 15, lineLimit: 42, audioStream: null, allowSilent: false,
      inputRevision, film: base + 'фильм.mkv', csv: base + 'план.csv',
      voiceDir: base + 'Диктор', radiusSeconds: 3.5,
      analysis: { ...analysis!, sampling: 'fixed' as const, seed: 19 },
    };
    const saved: Operations['materials'][1] = await bridge.call('materials', params);
    expect(saved.inputRevision).not.toBe(inputRevision);
    const expected: Operations['materials'][1] = {
      ...params, adaptiveSearch: false, inputRevision: expect.any(String), path, name: 'Фильм', unavailable: [params.csv],
      cache: { bytes: 0, errors: [] }, warning: '',
    };
    expect(saved).toEqual(expected);
    expect(await bridge.call('open', { path })).toEqual(expected);
  } finally { close(); }
});

// @verifies REQ-RUN-003
it('сопоставляет q4 до q3, передаёт ошибку r3 без потери фразы', async () => {
  const data = fixture();
  const { bridge, close } = python('tests.integration.test_ipc_peer', 'replay');
  try {
    await bridge.call('hello', data[0].params);
    await bridge.call('validate', data[2].params);
    const old = bridge.call('preview', data[4].params);
    const selected = bridge.call('preview', data[5].params);
    await expect(old).rejects.toMatchObject({ code: 'superseded' });
    expect(await selected).toEqual(data[6].result);
    const failed = firstValueFrom(bridge.events$.pipe(filter(e => e.runId === 'r3')));
    expect(await bridge.call('build', data[8].params)).toEqual(data[9].result);
    expect(await failed).toEqual(data[22]);
  } finally { close(); }
});
