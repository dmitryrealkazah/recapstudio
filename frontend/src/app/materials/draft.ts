import { computed, inject, Injectable, signal } from '@angular/core';
import { AudioTrack, BRIDGE, MaterialSettings, Problem, Project, Settings, Sources } from '../../bridge';

// @requirement REQ-SEL-004
export function positive(text: string) {
  const value = Number(text.replace(',', '.'));
  return Number.isFinite(value) && value > 0 && /^\d*([.,]\d+)?(e[+-]?\d+)?$/i.test(text)
    ? value : 0;
}

@Injectable()
export class Draft {
  private readonly bridge = inject(BRIDGE);
  private readonly saved = signal<Project | null>(null);
  readonly sources = signal<Sources>({ film: '', csv: '', voiceDir: '' });
  readonly mode = signal<Settings['mode']>('narration');
  readonly subtitles = computed(() => this.mode() === 'subtitles');
  readonly speed = signal('15');
  readonly limit = signal('42');
  readonly stream = signal<number | null>(null);
  readonly silent = signal(false);
  readonly tracks = signal<AudioTrack[] | null>(null);
  readonly audioError = signal('');
  private readonly changedFilm = signal<string | null>(null);
  readonly audioChanged = computed(() => this.changedFilm() === this.sources().film.trim());
  private readonly forcedProbe = signal(false);
  readonly loading = signal(false);
  private request = 0;
  private pending?: Promise<AudioTrack[] | undefined>;

  // @requirement REQ-SUB-001
  readonly readingSpeed = computed(() => positive(this.speed()));
  // @requirement REQ-SUB-007
  readonly lineLimit = computed(() => {
    const n = positive(this.limit());
    return Number.isSafeInteger(n) ? n : 0;
  });
  // @requirement REQ-PRJ-006
  readonly invalid = computed(() => this.subtitles() && (!this.readingSpeed() || !this.lineLimit()));
  readonly dirty = computed(() => {
    const p = this.saved();
    const { film, csv, voiceDir } = this.sources();
    if (!p) return false;
    // Устаревший выбор уже недействителен. Автопроверка при открытии или
    // отмене не должна сама блокировать выход из проекта как ручная правка.
    const soundEdited = this.audioChanged()
      ? this.forcedProbe() || this.stream() !== null || this.silent()
      : this.stream() !== p.audioStream || this.silent() !== p.allowSilent;
    return p.film !== film || p.csv !== csv || p.voiceDir !== voiceDir ||
      this.mode() !== p.mode || this.speed() !== String(p.readingSpeed) ||
      this.limit() !== String(p.lineLimit) || soundEdited;
  });

  // @requirement REQ-PRJ-004
  restore(project: Project) {
    const { film, csv, voiceDir, mode, readingSpeed, lineLimit, audioStream, allowSilent } = project;
    this.invalidate();
    // Отмена правок не отменяет обнаруженную замену MKV в той же ревизии.
    if (this.saved()?.inputRevision !== project.inputRevision) this.changedFilm.set(null);
    this.saved.set(project);
    this.sources.set({ film, csv, voiceDir });
    this.mode.set(mode);
    this.speed.set(String(readingSpeed));
    this.limit.set(String(lineLimit));
    this.stream.set(this.audioChanged() ? null : audioStream);
    this.silent.set(!this.audioChanged() && allowSilent);
    this.probe();
  }

  change(id: keyof Sources, path: string) {
    if (path === this.sources()[id]) return;
    this.sources.update(s => ({ ...s, [id]: path }));
    if (id === 'film') {
      this.invalidate();
      this.resetChoice();
    }
  }

  private resetChoice() {
    this.stream.set(null);
    this.silent.set(false);
  }

  refreshTracks() {
    this.invalidate();
    this.forcedProbe.set(true);
    this.resetChoice();
    this.probe();
  }

  switchMode(mode: Settings['mode']) {
    this.mode.set(mode);
    this.probe();
  }

  invalidate() {
    this.request++;
    this.pending = undefined;
    this.loading.set(false);
    this.audioError.set('');
    this.forcedProbe.set(false);
    this.tracks.set(null);
  }

  probe() {
    const film = this.sources().film.trim();
    if (!this.subtitles() || !film || this.tracks()) return;
    if (!this.pending) {
      this.loading.set(true);
      this.audioError.set('');
      this.pending = this.loadTracks(++this.request, film, this.saved()!.inputRevision);
    }
    return this.pending;
  }

  // @requirement REQ-PRJ-005
  // Python хранит одну последнюю пробу. Даже после ухода с вкладки сохранение
  // должно дождаться этой проверки и учесть замену фильма по тому же пути.
  async recognitionTracks({ film, inputRevision }: Project) {
    this.invalidate();
    this.loading.set(true);
    this.pending = this.loadTracks(++this.request, film, inputRevision);
    const tracks = await this.pending;
    if (!tracks) throw new Error(this.audioError() || 'Список дорожек устарел. Повторите проверку.');
    return tracks;
  }

  private async loadTracks(request: number, film: string, inputRevision: string) {
    try {
      const result = await this.bridge.call('audioTracks', { film, inputRevision });
      if (request !== this.request) return;
      if (film !== result.film || inputRevision !== result.inputRevision) {
        this.audioError.set('Список дорожек устарел. Повторите проверку.');
        return;
      }
      // @requirement REQ-PRJ-005
      if (result.audioChanged) {
        // Даже повторный выбор того же индекса нужно привязать к новому MKV.
        this.resetChoice();
        if (film === this.saved()?.film) this.changedFilm.set(film);
      }
      if (this.subtitles()) this.tracks.set(result.tracks);
      return result.tracks;
    } catch (problem) {
      if (request === this.request) this.audioError.set((problem as Problem).message);
    } finally {
      if (request === this.request) {
        this.loading.set(false);
        this.pending = undefined;
      }
    }
  }

  // @requirement REQ-AUD-004
  readonly selected = computed(() => {
    const list = this.tracks();
    if (!list || list.some(t => t.index === this.stream())) return this.stream();
    return (list.find(t => t.isDefault) ?? list[0])?.index ?? null;
  });

  // @requirement REQ-PRJ-005
  settings(confirmSuggestion = true): MaterialSettings {
    const p = this.saved()!;
    // После замены MKV stream и silent заполняются только действиями автора.
    // Автопредложение selected не подтверждает выбор в режиме диктора.
    const changedInNarration = !this.subtitles() && this.audioChanged();
    const audioStream = this.audioChanged() && (!this.subtitles() || !confirmSuggestion)
      ? this.stream() : this.selected();
    const allowSilent = this.silent() && !this.tracks()?.length;
    const reconfirmed = changedInNarration && this.tracks() !== null &&
      (audioStream !== null || allowSilent);
    return {
      mode: this.mode(), readingSpeed: this.readingSpeed() || p.readingSpeed,
      lineLimit: this.lineLimit() || p.lineLimit, audioStream, allowSilent,
      ...(reconfirmed ? { audioReconfirmed: true } : {}),
    };
  }
}
