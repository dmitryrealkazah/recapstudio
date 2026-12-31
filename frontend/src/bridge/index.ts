/// <reference lib="esnext.disposable" />

import { InjectionToken } from '@angular/core';
import { Channel, invoke, isTauri } from '@tauri-apps/api/core';
import { Subject } from 'rxjs';

type Revision = { inputRevision: string };
export type Sources = { film: string; csv: string; voiceDir: string };
export type Analysis = {
  model: { bundle_id: string; revision: string };
  sampling: 'fixed' | 'dense';
  image_long_side_px: number; images_per_shot: number; max_images_per_request: number;
  context_tokens: number; reply_tokens: number; temperature: number; top_p: number; seed: number;
};
export type Settings = {
  analysis?: Analysis;
  mode: 'narration' | 'subtitles'; readingSpeed: number; lineLimit: number;
  audioStream: number | null; allowSilent: boolean;
};
export type MaterialSettings = Settings & { audioReconfirmed?: true };
export type AudioTrack = { index: number; language: string; title: string; isDefault: boolean };
type Interval = { startFrame: number; endFrame: number; text: string };
export type SubtitlePreview = Revision & {
  fps: string;
  phrases: (Phrase & Interval & {
    anchorMs: number; cues: (Interval & { warnings: string[] })[];
  })[];
};
type CacheReport = { bytes: number | null; errors: string[] };
type SearchSettings = { radiusSeconds: number; adaptiveSearch?: boolean };
export type Project = Revision & Sources & Settings & SearchSettings & {
  path: string; name: string; unavailable: string[];
  cache: CacheReport; warning: string;
};
export type Recent = { path: string; name: string; openedAt: string; available: boolean };
type Attempt = { runId: string };
type Build = { buildId: string };
export type Version = Build & {
  publishedAt: string; folder: string; mode: Settings['mode']; durationSeconds: number;
  fps: string; totalMs: number; stageMs: Record<string, number>; cachedPhrases: number;
  qwenRequests: number; gapFrames: number; radiusSeconds: number; analysis: Analysis;
  searchPasses?: [radiusSeconds: number, phraseCount: number][];
  readingSpeed: number | null; lineLimit: number | null; audioTrack: string | null;
  timelineFile: string | null;
  issues: (Issue & {
    kind: 'gap' | 'identity' | 'shortened' | 'subtitle'; startTimecode: string; endTimecode: string;
  })[];
};
type Phrase = { phraseId: string };
type Empty = Record<string, never>;
type Issue = Phrase & { kind: string; startFrame: number; endFrame: number; reason: string };
type Model = { bundleId: string; revision: string };
export type Alignment = Model & { sourceTranscriptId: string };
type Word = { index: number; raw: string; normalized: string | null; startMs?: number; endMs?: number };
type Recognition = Model & Revision & { streamIndex: number; alignment?: Alignment };
export type Face = { faceId: string; timeMs: number; jpeg: string };
type Character = { id: string; name: string };
type NameEvidence = {
  name: string; segmentId: string; text: string; timeMs: number; frameId: string; jpeg: string;
  speaker: string; addressee: string; subject: string; reason: string; conflict: boolean;
};
export type CastGroup = Character & {
  excluded: boolean; firstMs: number; count: number; samples: Face[];
  autoName?: boolean; evidence?: NameEvidence[];
};
export type DialogueModel = 'tracks' | 'community';
export type SpeakerRow = {
  segmentId: string; startMs: number; endMs: number; voice: string; name: string;
  status: 'candidate' | 'narrator' | 'unknown'; reason: string; frameIds: string[];
};
export type DialogueRow = SpeakerRow & {
  words?: (Word & { voice: string; reason: string })[];
  text: string; faceId: string; basis: 'direct' | 'profile' | 'unknown' | 'narrator'; mentionedName?: string;
};
export type Cast = {
  castId: string; groups: CastGroup[]; canRegroup?: boolean;
  suggestions?: { id: string; targetId: string; score: number; reason: string; voiceSupport?: true }[];
  dialogues?: { voiceModel: DialogueModel; transcriptId: string; speakers: DialogueRow[] };
};
type CastRequest = Revision & (
  | { operation?: never }
  | { operation: 'regroup'; castId: string; faceModel?: 'mobilefacenet' | 'ensemble' }
  | { operation: 'names'; castId: string; transcriptId: string; target: Target; voiceModel?: 'profiles' | DialogueModel }
);
type GroupSource = Revision & { castId: string; id: string };
export type CastEdit =
  | { action: 'rename'; name: string }
  | { action: 'exclude'; excluded: boolean }
  | { action: 'merge'; targetId: string }
  | { action: 'move'; faceIds: string[]; targetId: string }
  | { action: 'split'; faceIds: string[] };
export type DialogueMode = 'dialogue' | 'multimodal' | 'characters';
export type Target = {
  baseUrl: string; model: string; context: 12288 | 32768 | 65536 | 131072;
  reasoning: 'default' | 'off' | 'low' | 'high';
};
export type DialogueModels = Partial<Record<'events' | 'draft', Target>>;
export type AuditModels = { audit?: Target; events?: Target };
export type AuditVariant = { auditKind?: 'contradictions'; auditModels: AuditModels; auditId: string };
export type Finding = {
  frames?: { frameId: string; timeMs: number }[]; cutsBefore?: string[]; reason?: string; checkedIds?: string[];
  segmentIds: string[]; fact: string; eventIds: string[]; text: string;
  status: 'covered' | 'merged' | 'repeat' | 'minor' | 'uncertain' | 'missing' | 'conflict';
};
export type Decision = { index: number; action: 'accept' | 'reject'; text?: string };
export type AuditReport = {
  auditId: string; dialogueId: string; elapsedMs: number; rows: Finding[];
  decisions: Decision[]; correctedId: string | null;
};
export type SceneModels = Partial<Record<'blocks' | 'scenes', Target>>;
export type StoryModels = Partial<Record<'threads' | 'plan' | 'recap', Target>>;
export type ContinuityModels = Partial<Record<'states' | 'arcs', Target>>;
export type Check = { continuityModels: ContinuityModels; continuityId: string; elapsedMs: number };
type Phase = {
  status: 'present' | 'gap' | 'uncertain' | 'open'; text: string; sceneIds: number[]; segmentIds: string[];
};
export type ContinuityReport = {
  analysisId: string; narrativeId: string; continuityId: string; elapsedMs: number;
  histories: {
    name: string;
    changes: { scene: number; kind: 'fact' | 'plan' | 'belief' | 'knowledge' | 'motive'; text: string }[];
    warnings: { sceneIds: number[]; text: string }[];
  }[];
  arcs: { thread: number; setup: Phase; development: Phase; outcome: Phase }[];
};
export type StoryVariant = {
  checks?: Check[];
  storyModels: StoryModels; narrativeId: string; elapsedMs: number; threadCount: number; recapCount: number;
};
export type SceneVariant = {
  sceneModels: SceneModels; analysisId: string; edited: boolean; elapsedMs: number;
  sceneCount: number; blockCount: number; narratives: StoryVariant[];
};
type Fragment = { text: string; sceneIds: number[] };
export type Narrative = {
  analysisId: string; narrativeId: string; elapsedMs: number;
  threads: (Fragment & { title: string })[];
  links: { fromScene: number; toScene: number; text: string }[];
  plan: Fragment[]; recap: Fragment[];
};
export type SceneSource = Model & {
  audits?: AuditVariant[];
  originalId?: string; auditModels?: AuditModels; auditKind?: 'contradictions';
  models?: DialogueModels; variants?: SceneVariant[];
  transcriptId: string; dialogueId: string; mode: DialogueMode;
  streamIndex: number; title: string; eventCount: number;
};
type SceneKey = Revision & Pick<SceneSource, 'transcriptId' | 'dialogueId' | 'mode' | 'models'> &
  { sceneModels?: SceneModels };
type AuditKey = Omit<SceneKey, 'sceneModels'> & { auditModels?: AuditModels; auditKind?: 'contradictions' };
type StoryKey = SceneKey & { analysisId: string; storyModels?: StoryModels };
export type ContinuityKey = StoryKey & { narrativeId: string; continuityModels?: ContinuityModels };
export type RecheckKey = SceneKey & Partial<Pick<ContinuityKey, 'analysisId' | 'storyModels' | 'narrativeId' | 'continuityModels'>> &
  { continuityId?: string };
export type Region = { x: number; y: number; width: number; height: number };
export type InsightInputs = { memoryId?: string; speakersId?: string };
export type Roles = Record<'speaker' | 'addressee' | 'actor' | 'subject' | 'action' | 'state', string>;
export type FactRole = Exclude<keyof Roles, 'action' | 'state'>;
export type Participant = {
  characterId: string; basis: SpeechSource['basis'] | 'phrase' | 'reply' | 'introduction'; segmentId: string;
  quote?: string; replyId?: string; identityId?: string; reason?: string; frameIds?: string[];
};
export type Fact = {
  report?: 'rumor' | 'accusation';
  id: string; text: string; kind: 'fact' | 'belief' | 'suspicion' | 'knowledge' | 'motive' | 'plan' | 'uncertain';
  important: boolean; startMs: number; endMs: number; segmentIds: string[]; eventIds: string[];
  knownBy: string[]; roles: Roles;
  participants?: Record<FactRole, Participant>;
  certainty?: 'reported' | 'confirmed' | 'admission' | 'uncertain';
  knowledge?: { person: string; characterId: string; sinceMs: number; kind: Fact['kind'] }[];
  knowledgeEvidenceMs?: number;
  relationTarget?: Participant;
  relation?: {
    fromId: string; toId: string; predicate: string; negated: boolean; holderId: string;
    status: 'suspicion' | 'knowledge' | 'belief' | 'admission' | 'denial' | 'report';
  };
  revealedMs?: number;
  eventTime?: { segmentId: string; text: string } | null;
  frames?: { frameId: string; timeMs: number | null; segmentIds: string[]; eventIds: string[] }[];
};
export type ReviewRow = {
  addition?: boolean; coveredIds?: string[]; actionFrames?: {frameId: string; timeMs: number}[];
  claimId?: string; ambiguous?: boolean; fragmentProblem?: string; availableMs?: number; clauseSubject?: string;
  paragraph: number; sentence: number; text: string; claim: string; reason: string; correction: string;
  status: 'confirmed' | 'uncertain' | 'conflict' | 'missing';
  factIds: string[]; segmentIds: string[]; eventIds: string[]; sceneIds: number[];
};
export type DraftGoal = {
  theme?: string; minutes?: number; wordsPerMinute?: number; includeIds?: string[]; excludeIds?: string[];
};
export type InsightSummary = InsightInputs & {
  draftGoal?: DraftGoal; draftAnalysisId?: string; selectionVersion?: number; claimsVersion?: number;
  voiceModel?: 'wespeaker' | 'profiles' | DialogueModel;
  insightId: string; kind: 'speakers' | 'facts' | 'review' | 'draft' | 'verification' | 'correction' | 'draftReview' | 'draftVerification' | 'draftProposal'; elapsedMs: number;
  draftId?: string; proposalId?: string;
  reportId?: string; claimId?: string; verificationId?: string; visual?: boolean;
  target: Target | null; modelsForDraft?: SceneModels & StoryModels;
};
type DraftSources = {
  memoryId: string; throughMs: number; factIds: string[]; actionIds: string[]; questionIds: string[];
  selectedFactIds: string[]; selectedActionIds: string[]; selectedQuestionIds: string[];
};
type DraftPoint = Fragment & Partial<DraftSources> & { blockIds?: number[] };
export type DraftClaim = {
  text: string; start: number; end: number; sourceId: string;
  segmentIds: string[]; eventIds: string[]; frameIds: string[]; frames: { frameId: string; timeMs: number }[];
  status: Pick<Fact, 'kind' | 'certainty' | 'report' | 'relation' | 'roles' | 'participants' | 'knowledge'> |
    {kind: 'question'; speaker: Participant} | {kind: 'visual' | 'mixed'; actors: {frameId: string; characterId: string; basis: 'frame'; confirmed: false}[]};
};
export type MemoryStory = {
  dialogueId: string; transcriptId: string;
  actions: {id: string; eventId: string; text: string; frameIds: string[]}[];
  segments: (Transcript['segments'][number] & {revealedMs: number; speaker: Participant & {frameIds: string[]}})[];
  frames: {frameId: string; timeMs: number | null}[];
};
type FrameAddress = {paragraph: number; claim: number; sourceId: string; frameId: string};
export type ClaimFrame = FrameAddress & {insightId: string; timeMs: number; png: string};
type Draft = {
  kind: 'draft'; facts?: Fact[]; storyDigest?: string;
  analysisId?: string;
  selection?: {
    memoryId: string; storyDigest: string; options: DraftGoal; wordBudget: number | null; sourceWords: number;
    selectedIds: string[]; mandatoryIds: string[]; importantIds: string[];
    later: Record<string, number>; questions: Record<string, number>;
    decisions: {id: string; selected: boolean; reason: string}[];
    choices: {id: string; reason: string; quote: string}[];
    dependencies: {fromId: string; toId: string; kind: 'cause' | 'requires'; reason: string}[];
    outcomes: {startId: string; endId: string; status: 'shown' | 'open' | 'unknown'; reason: string}[];
  };
  scenes: (Omit<Scene, 'blocks'> & Partial<DraftSources> & {
    blocks: (Scene['blocks'][number] & Partial<DraftSources>)[];
  })[];
  threads: (Narrative['threads'][number] & Partial<DraftSources>)[];
  links: Narrative['links'];
  plan: DraftPoint[];
  recap: (DraftPoint & {claims?: DraftClaim[]})[];
};
type Citations = { segmentIds: string[]; frameIds: string[] };
type Verification = {
  reportId: string; claimId: string; memoryId: string; row: ReviewRow;
  primary: Citations & { explanation: string; basis: string; alternative: string; certainty: 'clear' | 'uncertain' };
  judgement: Citations & { comparison: string; limitation: string; verdict: Exclude<ReviewRow['status'], 'missing'>; quoteId: string };
  proposal: { paragraph: number; before: string; after: string } | null;
  targetSegmentIds?: string[]; shownIds: string[]; omittedPhrases: number; frames: RecheckAnswer['frames'];
};
export type Insight = InsightSummary & (
  | { kind: 'speakers'; voiceModel?: 'wespeaker' | 'profiles'; speakers: SpeakerRow[] }
  | { kind: 'speakers'; voiceModel: DialogueModel; speakers: DialogueRow[] }
  | { kind: 'facts'; facts: Fact[]; storyDigest?: string; story?: MemoryStory }
  | { kind: 'review'; rows: ReviewRow[] }
  | { kind: 'draftReview'; draftId: string; memoryId: string; storyDigest: string; scenes: Pick<Scene, 'title' | 'summary'>[]; rows: ReviewRow[] }
  | (Verification & { kind: 'draftVerification'; draftId: string; visual: boolean })
  | (Pick<Verification, 'reportId' | 'claimId' | 'memoryId' | 'row' | 'primary' | 'judgement'> & {
      kind: 'draftProposal'; draftId: string; verificationId: string;
      edit: {paragraph: number; before: string; after: string; start: number; end: number; replacement: string};
      review: {storyDigest: string; rows: ReviewRow[]};
      confirmation: Omit<Verification, 'reportId' | 'claimId' | 'memoryId'>;
    })
  | (Verification & { kind: 'verification'; visual: boolean })
  | (Verification & { kind: 'correction'; originalId: string; verificationId: string; recap: Fragment[] })
  | Draft
);
export type RecheckOptions = InsightInputs & { independent?: boolean; region?: Region };
export type RecheckSummary = RecheckOptions & {
  withDetail?: boolean;
  recheckId: string; eventId: string; question: string; visual: boolean; target: Target | null; elapsedMs: number;
};
export type RecheckAnswer = RecheckSummary & {
  differences?: { role: keyof Roles; expected: string; actual: string }[];
  challenge?: string;
  detail?: {
    crops: (Region & { frameId: string; timeMs: number; png: string; ocr: string })[];
    ocrStatus: 'read' | 'uncertain' | 'unavailable'; ocrText: string;
  };
  status: 'confirmed' | 'conflict' | 'uncertain';
  answer: string; speaker: string; addressee: string; subject: string; actor: string;
  knowledge: string; level: string; correction: string; alternatives: string[];
  segmentIds: string[]; eventIds: string[]; sceneIds: number[]; frameIds: string[];
  frames: { frameId: string; timeMs: number; original: boolean; png: string }[];
  startMs: number; endMs: number;
};
export type Scene = {
  title: string; summary: string; importance: 'high' | 'medium' | 'low';
  blocks: { text: string; eventIds: string[] }[];
};
export type SceneAnalysis = {
  analysisId: string; dialogueId: string; scenes: Scene[]; elapsedMs: number; edited: boolean;
};
type DialogueSource = Revision & { transcriptId: string; mode?: DialogueMode; models?: DialogueModels };
export type SpeechSource = Pick<DialogueRow,
  'segmentId' | 'startMs' | 'endMs' | 'text' | 'faceId' | 'name' | 'basis' | 'reason' | 'frameIds'>;
export type EventRoles = Record<'speaker' | 'addressee' | 'subject' | 'actor', {
  sourceId: string; basis: SpeechSource['basis'] | 'phrase' | 'frame';
  faceId: string; name: string; quote: string; confirmed: boolean;
}[]>;
export type Dialogue = {
  dialogueId: string; transcriptId: string; mode?: DialogueMode; elapsedMs?: number; castId?: string;
  streamIndex?: number; voiceModel?: DialogueModel;
  events: {
    eventId: string; segmentIds: string[]; text: string;
    speakers?: SpeechSource[];
    roles?: EventRoles;
    frames?: { frameId: string; timeMs: number }[];
    characters?: Character[];
  }[];
  lines: { eventIds: string[]; text: string }[];
};
export type Transcript = Model & {
  alignment?: Alignment & {
    settings: string;
    segments: {
      segmentId: string; reason?: string;
      words: Word[];
    }[];
  };
  transcriptId: string; title: string; streamIndex: number;
  segments: { segmentId: string; startMs: number; endMs: number; text: string }[];
};
// @requirement REQ-ASR-012
export function matchesTranscript(t: Transcript, params: Recognition) {
  const a = params.alignment;
  return !!t.transcriptId?.trim() && t.streamIndex === params.streamIndex &&
    t.bundleId === params.bundleId && t.revision === params.revision &&
    (a ? t.alignment?.sourceTranscriptId === a.sourceTranscriptId && t.transcriptId !== a.sourceTranscriptId &&
      t.alignment.bundleId === a.bundleId && t.alignment.revision === a.revision : !t.alignment);
}

export type ModelFile = { filename: string; sizeBytes: number };
type LocatedModel = Model & { directory?: string; defaultDirectory?: string; discoveredDirectory?: string };
export type SpeechModelEntry = LocatedModel & {
  title: string;
  files: ModelFile[];
  state: ModelEntry['state'];
};
export function hasTalkNet(models?: SpeechModelEntry[]) {
  return !!models?.some(m => m.bundleId.toLowerCase() === 'taaranath/talknet_asd' && m.state === 'downloaded');
}
export function hasWeSpeaker(models?: SpeechModelEntry[]) {
  return !!models?.some(m => m.bundleId.toLowerCase() === 'wespeaker/wespeaker-voxceleb-resnet34-lm' &&
    m.state === 'downloaded');
}
export type ModelEntry = LocatedModel & {
  state: 'available' | 'downloaded' | 'damaged';
  language: ModelFile;
  mmproj: ModelFile;
};

// @requirement REQ-PRJ-001
export type Operations = {
  hello: [{ protocolVersion: number }, { protocolVersion: number }];
  recent: [Empty, { projects: Recent[] }];
  create: [SearchSettings & { path: string; name: string }, Project];
  open: [{ path: string }, Project];
  materials: [Revision & Sources & MaterialSettings & SearchSettings, Project];
  audioTracks: [Revision & { film: string }, Revision & {
    film: string; tracks: AudioTrack[]; audioChanged?: boolean;
  }];
  subtitlePreview: [Revision, SubtitlePreview];
  refresh: [Revision, Project];
  validate: [Revision, Revision & { phraseIds: string[] }];
  preview: [Revision & Phrase, Revision & Phrase & { anchorMs: number }];
  build: [Revision, Attempt];
  recognizeCast: [CastRequest, Attempt];
  cast: [Revision, { cast: Cast | null }];
  castFaces: [GroupSource & { offset: number }, { faces: Face[]; total: number }];
  editCast: [GroupSource & CastEdit, { cast: Cast | null }];
  transcribe: [Recognition, Attempt];
  transcript: [Recognition & { transcriptId?: string }, { transcript: Transcript | null }];
  exportTranscript: [Revision & { transcriptId: string }, { path: string; count: number }];
  generateDialogue: [DialogueSource, Attempt];
  dialogue: [DialogueSource & { dialogueId?: string }, { dialogue: Dialogue | null }];
  sceneSources: [Revision, { sources: SceneSource[] }];
  audit: [AuditKey, { gaps: string[][]; report: AuditReport | null }];
  generateAudit: [AuditKey, Attempt];
  saveAudit: [AuditKey & Pick<AuditReport, 'auditId' | 'decisions'>, { report: AuditReport }];
  localModels: [{ baseUrl: string }, { models: string[] }];
  probeModel: [{ target: Target; vision: boolean }, { ok: true }];
  narrative: [StoryKey, { result: Narrative | null }];
  generateNarrative: [StoryKey, Attempt];
  continuity: [ContinuityKey, { result: ContinuityReport | null }];
  generateContinuity: [ContinuityKey, Attempt];
  rechecks: [RecheckKey, { items: RecheckSummary[] }];
  recheck: [RecheckKey & { recheckId: string }, { result: RecheckAnswer | null }];
  generateRecheck: [RecheckKey & RecheckOptions & Pick<RecheckSummary, 'eventId' | 'question' | 'visual'> &
    { target?: Target; detail?: boolean }, Attempt];
  insights: [RecheckKey, { items: InsightSummary[] }];
  insight: [RecheckKey & { insightId: string; claimFrame?: FrameAddress }, { result: Insight | null; claimFrame?: ClaimFrame }];
  generateInsight: [RecheckKey & InsightInputs & Pick<InsightSummary, 'kind' | 'modelsForDraft' | 'draftGoal' | 'voiceModel' |
    'reportId' | 'claimId' | 'verificationId' | 'visual' | 'draftId' | 'proposalId'> & { target?: Target; accept?: true }, Attempt];
  scenes: [SceneKey, { analysis: SceneAnalysis | null }];
  generateScenes: [SceneKey & { analysisId: string | null }, Attempt];
  saveScenes: [SceneKey & Pick<SceneAnalysis, 'analysisId' | 'scenes'>, { analysis: SceneAnalysis }];
  stop: [Attempt, Attempt & { accepted: boolean }];
  versions: [Revision, { versions: Version[] }];
  transfer: [Revision & Build, { timelineFile: string }];
  report: [Build, Build & { issues: Issue[] }];
  cache: [Revision, CacheReport];
  clearCache: [Revision, CacheReport];
  setModelRoot: [{ root: string }, Empty];
  models: [{ locations?: true }, {
    modelRoot?: string;
    standardRoot?: string;
    models: ModelEntry[];
    speechModels?: SpeechModelEntry[];
    alignmentModels?: SpeechModelEntry[];
    faceModels?: SpeechModelEntry[];
    comparisonModels?: SpeechModelEntry[];
    activeDownload?: Attempt & Model;
  }];
  download: [Model & (
    | { destination?: string; existing?: never; copyTo?: never }
    | { existing: string; destination?: never; copyTo?: never }
    | { copyTo: string; existing?: never; destination?: never }
  ), Attempt];
};

export type Problem = { code: string; stage: string; message: string; phraseId?: string };
export type Command = {
  [K in keyof Operations]: {
    type: 'command'; requestId: string; method: K; params: Operations[K][0];
  }
}[keyof Operations];

// @requirement REQ-RUN-002
export type RunEvent = Attempt & { type: 'event'; stage: string } & (
  | { event: 'progress'; current?: number; total?: number; phraseId?: string; filename?: string }
  | { event: 'downloaded' }
  | { event: 'castReady'; stage: 'cast' }
  | { event: 'transcribed'; stage: 'transcribe'; transcriptId: string }
  | { event: 'dialogueGenerated'; stage: 'dialogue'; dialogueId: string }
  | { event: 'scenesReady'; stage: 'scenes'; analysisId: string }
  | { event: 'auditReady'; stage: 'audit'; auditId: string }
  | { event: 'narrativeReady'; stage: 'narrative'; narrativeId: string }
  | { event: 'continuityReady'; stage: 'continuity'; continuityId: string }
  | { event: 'recheckReady'; stage: 'recheck'; recheckId: string }
  | { event: 'insightReady'; stage: 'insight'; insightId: string }
  | { event: 'completed'; buildId: string; timelineFile?: string }
  | { event: 'stopped' }
  | { event: 'failed'; error: Problem }
);
export type Message = RunEvent | { type: 'disconnected'; message: string }
  | ({ type: 'response'; requestId: string } & ({ result: object } | { error: Problem }));

export interface Transport {
  connect(receive: (message: Message) => void): Promise<void>;
  send(command: Command): Promise<void>;
}

const native: Transport = {
  connect(receive) {
    const channel = new Channel<Message>();
    channel.onmessage = receive;
    return invoke('connect', { channel });
  },
  send: command => invoke('request', { command }),
};

type Pending = { resolve(value: object): void; reject(error: Problem): void };

export class Bridge {
  private readonly pending = new Map<string, Pending>();
  private readonly latest = new Map<string, string>();
  private readonly events = new Subject<RunEvent>();
  readonly events$ = this.events.asObservable();
  private connected?: Promise<void>;
  private delivery = Promise.resolve();
  private failure?: Problem;
  private sequence = 0;

  constructor(
    private readonly transport: Transport = native,
    private readonly prefix = `${crypto.randomUUID()}:`,
  ) {}

  // @requirement REQ-RUN-003
  private disconnect(message: string) {
    if (this.failure) return;
    this.failure = { code: 'disconnected', stage: 'ipc', message };
    for (const request of this.pending.values()) request.reject(this.failure);
    this.pending.clear();
    this.events.error(this.failure);
  }

  private enqueue(message: Message) {
    // Между квитанцией и следующим сообщением выполняется await вызывающей стороны.
    this.delivery = this.delivery.then(() => this.receive(message));
  }

  private receive(message: Message) {
    if (message.type === 'disconnected') return this.disconnect(message.message);
    if (message.type === 'event') {
      this.events.next(message);
      return;
    }
    const request = this.pending.get(message.requestId);
    this.pending.delete(message.requestId);
    if ('error' in message) request?.reject(message.error);
    else request?.resolve(message.result);
  }

  call<K extends keyof Operations>(
    method: K, params: Operations[K][0],
  ): Promise<Operations[K][1]> {
    if (this.failure) return Promise.reject(this.failure);
    const requestId = `${this.prefix}q${++this.sequence}`;
    if (method === 'preview' || method === 'validate' || method === 'report') {
      const previous = this.latest.get(method);
      if (previous) {
        this.pending.get(previous)?.reject({
          code: 'superseded', stage: method, message: 'Запрос заменён',
        });
        this.pending.delete(previous);
      }
      this.latest.set(method, requestId);
    }
    return new Promise<Operations[K][1]>((resolve, reject) => {
      this.pending.set(requestId, { resolve, reject });
      this.connected ??= this.transport.connect(m => this.enqueue(m));
      this.connected.then(() => {
        if (!this.failure) {
          return this.transport.send({ type: 'command', method, requestId, params } as Command);
        }
        return;
      }).catch(error => this.enqueue({ type: 'disconnected', message: String(error) }));
    });
  }
}

export const BRIDGE = new InjectionToken<Bridge>('RecapStudio IPC', {
  providedIn: 'root', factory: () => new Bridge(),
});

export async function connectNative(bridge: Bridge) {
  if (!isTauri()) return;
  const hello = await bridge.call('hello', { protocolVersion: 1 });
  console.info('RecapStudio IPC', hello.protocolVersion);
  bridge.events$.subscribe({ error: problem => console.error(problem) });
}
