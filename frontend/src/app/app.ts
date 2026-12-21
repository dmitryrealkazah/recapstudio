import { Component } from '@angular/core';
import { Tag } from 'primeng/tag';

@Component({
  selector: 'app-root',
  imports: [Tag],
  template: '<h1>RecapStudio</h1><p-tag value="Среда разработки" />',
})
export class App {}
