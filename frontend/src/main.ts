import { bootstrapApplication } from '@angular/platform-browser';
import { App } from './app/app';
import { BRIDGE, connectNative } from './bridge';

bootstrapApplication(App)
  .then(app => connectNative(app.injector.get(BRIDGE)))
  .catch(console.error);
