export type QueryMode = "current" | "as_of" | "revision" | "compare";
export type ResponseStatus =
  | "answered"
  | "partial"
  | "insufficient_evidence"
  | "conflict"
  | "needs_context";

export interface ApplicabilityScope {
  product_codes?: string[] | null;
  variants?: string[] | null;
  regions?: string[] | null;
  serial_prefixes?: string[] | null;
  scope_known: boolean;
}

export interface DocumentFamily {
  family_id: string;
  tenant_id: string;
  code: string;
  title: string;
  document_type: string;
  owner: string;
  data_classification: string;
  applicability_scope: ApplicabilityScope;
}

export interface DocumentRevision {
  revision_id: string;
  family_id: string;
  revision_label: string;
  source_filename: string;
  page_count: number;
  valid_from?: string | null;
  valid_to?: string | null;
  status: string;
  authority_rank?: number | null;
  applicability: ApplicabilityScope;
}

export interface BoundingBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  page_width: number;
  page_height: number;
  coordinate_system: string;
}

export interface TableCellData {
  table_id: string;
  row_index: number;
  col_index: number;
  row_headers: string[];
  col_headers: string[];
  raw_value: string;
  numeric_value?: string | null;
  unit?: string | null;
  condition?: string | null;
}

export interface EvidenceAnchor {
  evidence_id: string;
  family_id: string;
  revision_id: string;
  revision_label: string;
  revision_status: string;
  page_number: number;
  bbox?: BoundingBox | null;
  section_path: string[];
  element_type: string;
  raw_text: string;
  table_cell?: TableCellData | null;
  score: number;
  quality_flags: string[];
}

export interface Claim {
  text: string;
  evidence_ids: string[];
  verification_status: string;
  numeric_value?: string | null;
  unit?: string | null;
}

export interface EvidenceResponse {
  query_id: string;
  status: ResponseStatus;
  mode: QueryMode;
  effective_date: string;
  snapshot_id?: string | null;
  operational_valid: boolean;
  evidence: EvidenceAnchor[];
  claims: Claim[];
  missing_context_fields: string[];
  warnings: string[];
  trace_id: string;
  provider_id: string;
  model_id: string;
}

export interface DiffEntry {
  change_type: "added" | "removed" | "modified";
  key: string;
  section_path: string[];
  before_text?: string | null;
  after_text?: string | null;
  before_numeric?: string | null;
  after_numeric?: string | null;
  unit?: string | null;
  before_page?: number | null;
  after_page?: number | null;
}

export interface CompareResponse {
  base_revision_id: string;
  target_revision_id: string;
  base_label: string;
  target_label: string;
  snapshot_id: string;
  operational_valid: boolean;
  warnings: string[];
  changes: DiffEntry[];
}


export type ProcessingProfile = "fast" | "docling" | "adaptive";

export interface SourceRecord {
  source_id: string;
  tenant_id: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  source_sha256: string;
  page_count: number;
  classification: string;
  created_at: string;
  latest_package_id?: string | null;
  latest_package_url?: string | null;
}

export interface SourceListResponse {
  items: SourceRecord[];
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface ProcessingJobRecord {
  job_id: string;
  source_id: string;
  profile: ProcessingProfile;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  stage: string;
  error_code?: string | null;
  error_detail?: string | null;
  package_id?: string | null;
  package_url?: string | null;
}

export interface PackageFileEntry {
  filename: string;
  media_type: string;
  size_bytes: number;
  sha256: string;
  url: string;
  record_count: number;
}

export interface PageRoutingRecord {
  page_number: number;
  chosen_tier: string;
  reason: string;
  char_count: number;
  needs_ocr: boolean;
  warnings: string[];
}

export interface PackageManifest {
  schema_version: string;
  package_id: string;
  source_id: string;
  source_sha256: string;
  parser_name: string;
  parser_version: string;
  profile: ProcessingProfile;
  page_count: number;
  quality_status: "ready" | "needs_review";
  warnings_summary: Record<string, number>;
  needs_review_pages: number[];
  page_routing: PageRoutingRecord[];
  files: PackageFileEntry[];
}

export interface PackageElement {
  element_id: string;
  page_number: number;
  printed_page_label?: string | null;
  reading_order: number;
  section_path: string[];
  element_type: string;
  raw_text: string;
  quality_flags: string[];
  bbox?: BoundingBox | null;
}
