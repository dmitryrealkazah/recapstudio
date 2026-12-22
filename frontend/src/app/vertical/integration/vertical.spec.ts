import { TestBed } from '@angular/core/testing';
import { expect, it, vi } from 'vitest';
import { BRIDGE, Bridge, Message } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

// В тестовой сборке Angular нет типов Node. Только тест соединяет Bridge с Python без Tauri.
declare const process: {
  platform: string;
  env: Record<string, string>;
  getBuiltinModule(name: 'fs'): {
    mkdtempSync(prefix: string): string;
    readFileSync(path: string, encoding: string): string;
    readdirSync(path: string): string[];
    unlinkSync(path: string): void;
    rmSync(path: string, options: { recursive: true }): void;
  };
  getBuiltinModule(name: 'os'): { tmpdir(): string };
  getBuiltinModule(name: 'child_process'): {
    spawn(file: string, args: string[], options: { env: Record<string, string> }): {
      stdin: { write(line: string): void; end(): void };
      stdout: {
        setEncoding(encoding: string): void;
        on(event: 'data', cb: (chunk: string) => void): void;
      };
      on(event: 'close', cb: () => void): void;
    };
  };
};

function render(bridge: Bridge) {
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(App);
  fixture.detectChanges();
  const el: HTMLElement = fixture.nativeElement.querySelector('app-vertical');
  const start = el.querySelector('button')!;
  return {
    start,
    text() {
      fixture.detectChanges();
      return el.textContent!;
    },
    path: () => el.querySelector('code')?.textContent,
  };
}

// @verifies REQ-RUN-003
it('показывает опубликованный Python XML, затем ошибку 004 без прошлой версии', async () => {
  const fs = process.getBuiltinModule('fs');
  const home = fs.mkdtempSync(`${process.getBuiltinModule('os').tmpdir()}/recap-`);
  const child = process.getBuiltinModule('child_process').spawn(
    process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python',
    ['-X', 'utf8', '-u', '-m', 'backend'],
    { env: { ...process.env, HOME: home, USERPROFILE: home } },
  );
  const closed = new Promise<void>(resolve => child.on('close', resolve));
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
  });
  try {
    await bridge.call('hello', { protocolVersion: 1 });
    const ui = render(bridge);
    ui.start.click();
    await vi.waitFor(() => expect(ui.text()).toContain('Тестовая версия готова'), { timeout: 20000 });
    const xml = ui.path()!;
    expect(fs.readFileSync(xml, 'utf8')).toContain('<xmeml');
    const report = JSON.parse(fs.readFileSync(xml.replace(/timeline.xml$/, 'report.json'), 'utf8'));
    expect(report.timeline_file).toBe(xml);
    const root = `${home}/RecapStudio-Test-T27`;
    fs.unlinkSync(`${root}/voice/004.mp3`);
    ui.start.click();
    expect(ui.text()).not.toContain(xml);
    await vi.waitFor(() => expect(ui.text()).toContain('Подготовка озвучки · ID 004:'), { timeout: 10000 });
    expect(ui.text()).toContain('Подготовка озвучки · ID 004: Не найден файл озвучки 004.mp3.');
    expect(ui.text()).not.toContain(home);
    expect(ui.text()).not.toContain('готова');
    expect(ui.path()).toBeUndefined();
    expect(fs.readdirSync(`${root}/exports`)).toEqual([report.build_id]);
  } finally {
    child.stdin.end();
    await closed;
    fs.rmSync(home, { recursive: true });
  }
}, 40000);

it('различает итоги рядом с квитанцией, позднее событие и обрыв активной сборки', async () => {
  let count = 0;
  const old: Message = {
    type: 'event', event: 'completed', runId: 'r1', stage: 'export', buildId: 'b1', timelineFile: 'old.xml',
  };
  const ui = render(testBridge(({ requestId }, emit) => {
    emit({ type: 'response', requestId, result: { runId: `r${++count}` } });
    emit(old);
    if (count === 2) emit({ type: 'disconnected', message: 'EOF' });
  }));
  ui.start.click();
  ui.start.click();
  await vi.waitFor(() => expect(ui.text()).toContain('old.xml'));
  expect(count).toBe(1);
  ui.start.click();
  await vi.waitFor(() => expect(ui.text()).toContain('Связь с Python: EOF'));
  expect(ui.start.disabled).toBe(true);
  expect(ui.path()).toBeUndefined();
});
