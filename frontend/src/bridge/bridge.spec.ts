import { filter, firstValueFrom } from 'rxjs';
import { expect, it } from 'vitest';
import { Bridge, Message, Transport } from './index';
import { testBridge } from './testing';

// @verifies REQ-PRJ-001
it('передаёт пути MKV, CSV и каталога диктора одной ревизией', async () => {
  const params = {
    inputRevision: 'v1', film: 'film.mkv', csv: 'план.csv', voiceDir: 'голос', radiusSeconds: 2,
  };
  const bridge = testBridge((command, emit) => {
    expect(command).toMatchObject({ type: 'command', method: 'materials', params });
    emit({ type: 'response', requestId: command.requestId, result: { inputRevision: 'v2' } });
  });
  expect(await bridge.call('materials', params)).toEqual({ inputRevision: 'v2' });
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
      receive({ type: 'response', requestId: previous, result: { bytes: 42 } });
      receive({ type: 'response', requestId, result: { bytes: 7 } });
    },
  };
  void new Bridge(transport).call('cache', {});
  await sent;
  expect(await new Bridge(transport).call('cache', {})).toEqual({ bytes: 7 });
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
