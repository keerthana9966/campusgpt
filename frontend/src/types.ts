export interface Citation {
  index: number;
  chunk_id: string;
  file: string;
  page: number;
  section_title: string;
  snippet: string;
  score: number;
}

export interface StageLatency {
  rewrite_ms: number;
  retrieve_ms: number;
  rerank_ms: number;
  generate_ms: number;
  total_ms: number;
}

export interface AskResponse {
  answer: string;
  citations: Citation[];
  confidence: number;
  abstained: boolean;
  rewritten_query?: string | null;
  provider?: string | null;
  model?: string | null;
  latency_ms: number;
  stage_latencies: StageLatency;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  candidateCitations?: Citation[];
  confidence?: number;
  abstained?: boolean;
  rewrittenQuery?: string | null;
  provider?: string | null;
  model?: string | null;
  latencyMs?: number;
  stageLatencies?: StageLatency;
  isStreaming?: boolean;
  error?: string;
  retryQuestion?: string;
}

export interface DocumentInfo {
  id: string;
  file_name: string;
  chunk_count: number;
  ingested_at: string;
}

export interface DeleteDocumentResponse {
  status: "deleted";
  id: string;
  file_name: string;
  chunks_removed: number;
}

export interface IngestedFileSummary {
  file: string;
  file_hash: string;
  status: "ingested" | "skipped_duplicate" | "reingested" | "failed";
  pages: number;
  chunks_created: number;
  error?: string | null;
}

export interface IngestResponse {
  files_processed: number;
  chunks_created: number;
  chunks_skipped: number;
  results: IngestedFileSummary[];
}

export interface HealthStatus {
  status: string;
  ready?: boolean;
  app_name: string;
  environment: string;
  version: string;
  llm_provider: string;
  guardrails_enabled: boolean;
  demo_mode?: boolean;
  max_query_length?: number;
  rate_limit_per_minute?: number;
}
