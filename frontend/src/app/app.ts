import { Component } from '@angular/core';
import { Tag } from 'primeng/tag';
import { Vertical } from './vertical/vertical';

@Component({
  selector: 'app-root',
  imports: [Tag, Vertical],
  template: `
    <main>
      <header><h1>RecapStudio</h1><p-tag value="Среда разработки" /></header>
      <app-vertical />
    </main>
  `,
  styles: `
    :host { display: block; min-height: 100vh; background: #101419; color: #eef3fa;
      font: 16px/1.5 system-ui, sans-serif; }
    main { max-width: 46rem; margin: auto; padding: 3rem 1rem; }
    header { display: flex; align-items: center; flex-wrap: wrap; gap: 1rem; }
  `,
})
export class App {}
