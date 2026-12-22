import { TestBed } from '@angular/core/testing';
import { expect, it, vi } from 'vitest';
import { BRIDGE, Command, Message } from '../../bridge';
import { testBridge } from '../../bridge/testing';
import { Phrases } from './phrases';

// @verifies REQ-UI-006
it('при перечитывании отбрасывает запоздалый результат и не принимает чужую ревизию', async () => {
  const commands: Command[] = [];
  let send!: (message: Message) => void;
  const bridge = testBridge((command, emit) => {
    commands.push(command);
    send = emit;
  });
  TestBed.overrideProvider(BRIDGE, { useValue: bridge });
  const fixture = TestBed.createComponent(Phrases);
  const root: HTMLElement = fixture.nativeElement;
  const load = async (version: number) => {
    fixture.componentRef.setInput('project', { inputRevision: String(version) });
    fixture.detectChanges();
    await vi.waitFor(() => expect(commands).toHaveLength(version));
  };
  const reply = (index: number, inputRevision: string, text: string) => {
    send({ type: 'response', requestId: commands[index].requestId, result: {
      inputRevision, fps: '25', phrases: [
        { phraseId: 'А', anchorMs: 0, startFrame: 0, endFrame: 25, text, cues: [] },
      ],
    } });
  };
  await load(1);
  await load(2);
  reply(1, '2', 'Новый текст');
  reply(0, '1', 'Старый текст');
  await fixture.whenStable();
  expect(root.textContent).toContain('Новый текст');
  expect(root.textContent).not.toContain('Старый текст');
  await load(3);
  expect(root.querySelector('.phrase')).toBeNull();
  reply(2, '2', 'Чужой текст');
  await fixture.whenStable();
  expect(root.textContent).toContain('Расчёт устарел');
  expect(root.querySelector('.phrase')).toBeNull();
});
