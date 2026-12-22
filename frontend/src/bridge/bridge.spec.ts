import { filter, firstValueFrom } from 'rxjs';
import { expect, it } from 'vitest';
import { Bridge, Message, Operations, Transport } from './index';
import { testBridge } from './testing';

// @verifies REQ-PRJ-001
it('передаёт пути MKV, CSV и каталога диктора одной ревизией', async () => {
  const params = {
    mode: 'narration' as const, readingSpeed: 15, lineLimit: 42, audioStream: null, allowSilent: false,
    inputRevision: 'v1', film: 'D:\\film.mkv', csv: 'D:\\план.csv', voiceDir: 'D:\\голос', radiusSeconds: 2,
  };
  const result: Operations['materials'][1] = {
    ...params, inputRevision: 'v2', name: 'Фильм', path: 'D:\\Проект',
    unavailable: [params.csv], cache: { bytes: 42, errors: [] }, warning: '',
  };
  const bridge = testBridge((command, emit) => {
    expect(command).toMatchObject({ type: 'command', method: 'materials', params });
    emit({ type: 'response', requestId: command.requestId, result });
  });
  expect(await bridge.call('materials', params)).toEqual(result);
});

it('передаёт пакет событий и разрыв после присвоения runId из квитанции', async () => {
  const bridge = testBridge(({ requestId }, emit) => {
    const runId = crypto.randomUUID();
    emit({ type: 'response', requestId, result: { runId } });
    emit({ type: 'event', runId, event: 'progress', stage: 'voice' });
    emit({ type: 'event', runId, event: 'completed', stage: 'export', buildId: 'b1' });
    emit({ type: 'disconnected', message: 'EOF' });
  });
  let active: string | undefined;
  const seen: string[] = [];
  const closed = new Promise<void>(resolve => {
    bridge.events$.pipe(filter(e => e.runId === active)).subscribe({
      next: e => seen.push(e.event),
      error: problem => { seen.push(problem.code); resolve(); },
    });
  });
  active = (await bridge.call('build', { inputRevision: 'v1' })).runId;
  await closed;
  expect(seen).toEqual(['progress', 'completed', 'disconnected']);
});

it('не принимает ответ предыдущего окна на первый запрос нового окна', async () => {
  let receive!: (message: Message) => void;
  let previous!: string;
  let markSent!: () => void;
  const sent = new Promise<void>(resolve => { markSent = resolve; });
  const transport: Transport = {
    async connect(listener) { receive = listener; },
    async send({ requestId }) {
      if (!previous) {
        previous = requestId;
        markSent();
        return;
      }
      const old: Operations['cache'][1] = { bytes: 42, errors: [] };
      const current: Operations['cache'][1] = { bytes: 7, errors: ['Ошибка чтения'] };
      receive({ type: 'response', requestId: previous, result: old });
      receive({ type: 'response', requestId, result: current });
    },
  };
  void new Bridge(transport).call('cache', { inputRevision: 'old' });
  await sent;
  expect(await new Bridge(transport).call('cache', { inputRevision: 'new' }))
    .toEqual({ bytes: 7, errors: ['Ошибка чтения'] });
});

// @verifies REQ-RUN-002
it('передаёт счётчик реплик и ход загрузки весов с разными ID', async () => {
  const bridge = testBridge((command, emit) => {
    const build = command.method === 'build';
    const runId = build ? 'r1' : 'd1';
    emit({ type: 'response', requestId: command.requestId, result: { runId } });
    emit({
      type: 'event', runId, event: 'progress', current: 1, total: 3,
      ...(build ? { stage: 'selection', phraseId: '001' } : { stage: 'download' }),
    });
  });
  const progress = firstValueFrom(bridge.events$);
  const download = await bridge.call('download', { bundleId: 'local', revision: 'v1' });
  expect(await progress).toEqual({
    type: 'event', ...download, event: 'progress', stage: 'download', current: 1, total: 3,
  });
  const phrase = firstValueFrom(bridge.events$);
  const run = await bridge.call('build', { inputRevision: 'v1' });
  expect(run.runId).not.toEqual(download.runId);
  expect(await phrase).toEqual({
    type: 'event', ...run, event: 'progress', stage: 'selection', current: 1, total: 3, phraseId: '001',
  });
});

// @verifies REQ-RUN-003
it('не скрывает этап, причину и ID при отказе предпросмотра', async () => {
  const error = { code: 'previewUnavailable', stage: 'preview', message: 'Сбой', phraseId: '002' };
  const bridge = testBridge(({ requestId }, emit) => emit({ type: 'response', requestId, error }));
  await expect(bridge.call('preview', { inputRevision: 'v1', phraseId: '002' })).rejects.toEqual(error);
});
