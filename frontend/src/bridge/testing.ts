import { Bridge, Command, Message } from './index';

export function testBridge(handle: (command: Command, emit: (message: Message) => void) => void) {
  let emit: (message: Message) => void;
  return new Bridge({
    async connect(receive) { emit = receive; },
    async send(command) { handle(command, emit); },
  });
}
