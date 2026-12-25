export interface PrimarySource {
  id: string;
  kind: 'textbook' | 'paper' | 'visual_essay' | 'oss_repo';
  title: string;
  authors: string[];
  year: number;
  venue: string;
  url: string;
  pdf_url?: string;
  repo_url?: string;
  doi?: string;
  arxiv?: string;
  license: string;
  language: string;
}

export interface DatasetFileEntry {
  filename: string;
  url: string;
  bytes: number;
  sha256: string;
}

export interface DatasetPreview {
  id: string;
  n_samples: number;
  n_features: number;
  shown_features: string[];
  truncated_columns: boolean;
  target_names?: string[] | null;
  rows: Array<{ features: number[]; target: number }>;
}

export interface FeatureStat {
  name: string;
  mean: number;
  std: number;
  min: number;
  median: number;
  max: number;
  skew: number;
  corr_y: number;
}

export interface DatasetEDA {
  n_samples: number;
  n_features: number;
  raw_condition_number: number | null;
  feature_stats: FeatureStat[];
  corr_features: string[];
  corr_cells: Array<[number, number, number]>;
  target_summary:
    | {
        kind: 'classification';
        classes: Array<{ label: string; count: number; ratio: number }>;
      }
    | {
        kind: 'regression';
        mean: number;
        std: number;
        min: number;
        q25: number;
        median: number;
        q75: number;
        max: number;
      };
}

export interface DatasetEntry {
  id: string;
  name: string;
  domain: string;
  source_citation: string;
  doi?: string;
  paper_doi?: string;
  uci_id?: number;
  upstream_repo: string;
  license: string;
  instances: number;
  features: number;
  target_description: string;
  files: DatasetFileEntry[];
  preview: DatasetPreview;
  eda?: DatasetEDA;
}

export interface ReadingPointer {
  source_id: string;
  section: string;
  focus: string;
  essential: boolean;
}

export interface CanonicalEquation {
  label: string;
  latex: string;
  source_id: string;
  citation_tag: string;
}

export interface ComplexityInfo {
  train: string;
  inference: string;
  memory: string;
  note: string;
}

export interface VisualizerControl {
  key: string;
  label: string;
  label_en?: string;
  type: 'slider' | 'select';
  min?: number;
  max?: number;
  step?: number;
  options?: Array<{ label: string; label_en?: string; value: string }>;
  default: number | string;
}

export interface DojoUnit {
  id: string;
  folder: string;
  order: number;
  stage: string;
  stage_en: string;
  title: string;
  title_en: string;
  subtitle: string;
  difficulty: 'Foundation' | 'Intermediate' | 'Advanced';
  estimated_minutes: number;
  prerequisites: string[];
  dataset_id: string | null;
  business_scenario: {
    title: string;
    domain: string;
    problem: string;
    decision_impact: string;
    evaluation_focus: string;
  };
  primary_readings: ReadingPointer[];
  canonical_equations: CanonicalEquation[];
  derivation_steps: string[];
  complexity: ComplexityInfo;
  industrial_pitfalls: string[];
  reading_checkpoints: string[];
  implementation_tasks: string[];
  research_questions: string[];
  visualizer: {
    kind: string;
    title: string;
    title_en?: string;
    description: string;
    controls: VisualizerControl[];
  };
  starter_code: string;
  reference_code: string;
}

export interface CurriculumBundle {
  schema_version: string;
  audit: {
    ok: boolean;
    checks_passed: number;
    errors: string[];
  };
  provenance: {
    schema_version: string;
    last_verified: string;
    policy: string;
    sources: PrimarySource[];
  };
  datasets: DatasetEntry[];
  units: DojoUnit[];
}

export interface TestCaseResult {
  id: string;
  name: string;
  passed: boolean;
  message: string;
}

export interface EvaluationResult {
  unit_id: string;
  passed: boolean;
  source?: 'user' | 'reference';
  passed_count?: number;
  total_count?: number;
  duration_ms: number;
  stdout: string;
  error: string | null;
  tests: TestCaseResult[];
  metrics: Record<string, string | number>;
  trace: Record<string, any> | null;
}

export interface ExperimentRun {
  id: number;
  unitId: string;
  timestamp: string;
  passed: boolean;
  source?: 'user' | 'reference';
  durationMs: number;
  params: Record<string, number | string>;
  metrics: Record<string, string | number>;
}

export type EngineMode = 'local' | 'pyodide';

export interface EngineStatus {
  mode: EngineMode;
  ready: boolean;
  label: string;
  detail: string;
}
