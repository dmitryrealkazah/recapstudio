import { TestBed } from '@angular/core/testing';
import { afterEach, expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message, Project } from '../../../bridge';
import { testBridge } from '../../../bridge/testing';
import { App } from '../../app';

afterEach(() => vi.unstubAllGlobals());

const project: Project = {
  path: 'D:\\Второй', name: 'Фильм', radiusSeconds: 2, inputRevision: 'v1',
  film: '', csv: '', voiceDir: '', unavailable: [], cache: { bytes: 2048, errors: [] }, warning: '',
};

async function setup() {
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
      case 'open': reply({ ...project, film: 'D:\\Нет.mkv', unavailable: ['D:\\Нет.mkv'] }); break;
      case 'models': reply({ models: [] }); break;
      case 'materials': reply({ ...project, ...command.params, inputRevision: 'v2' }); break;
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
  return { root, commands, button, click, input, fixture, emit: (m: Message) => send(m) };
}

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
