import type {
  CompareResponse,
  DocumentFamily,
  DocumentRevision,
  EvidenceResponse,
  PackageManifest,
  ProcessingJobRecord,
  ProcessingProfile,
  QueryMode,
  SourceListResponse,
  SourceRecord
} from "./types";

export class DocFlowApi {
  constructor(private readonly token: string, private readonly baseUrl = "") {}

  private headers(extra?: Record<string, string>): Record<string, string> {
    return {
      Authorization: `Bearer ${this.token}`,
      ...extra
    };
  }

  private async requestJson<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: this.headers({
        "Content-Type": "application/json",
        ...(init?.headers as Record<string, string> | undefined)
      })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(typeof err.detail === "string" ? err.detail : `HTTP ${res.status}`);
    }
    return (await res.json()) as T;
  }

  listDocuments(): Promise<DocumentFamily[]> {
    return this.requestJson<DocumentFamily[]>("/v1/documents");
  }

  listRevisions(familyId: string): Promise<DocumentRevision[]> {
    return this.requestJson<DocumentRevision[]>(`/v1/documents/${familyId}/revisions`);
  }

  answer(params: {
    query: string;
    mode: QueryMode;
    effective_date?: string;
    revision_id?: string;
    product_code?: string;
    variant?: string;
    region?: string;
    top_k?: number;
  }): Promise<EvidenceResponse> {
    return this.requestJson<EvidenceResponse>("/v1/answer", {
      method: "POST",
      body: JSON.stringify({
        query: params.query,
        mode: params.mode,
        effective_date: params.effective_date || null,
        revision_id: params.revision_id || null,
        scope: {
          product_code: params.product_code || null,
          variant: params.variant || null,
          region: params.region || null
        },
        top_k: params.top_k ?? 5
      })
    });
  }

  compare(baseRevisionId: string, targetRevisionId: string): Promise<CompareResponse> {
    return this.requestJson<CompareResponse>("/v1/compare", {
      method: "POST",
      body: JSON.stringify({
        base_revision_id: baseRevisionId,
        target_revision_id: targetRevisionId
      })
    });
  }

  async fetchPageImageUrl(revisionId: string, pageNumber: number): Promise<string> {
    const res = await fetch(
      `${this.baseUrl}/v1/revisions/${revisionId}/pages/${pageNumber}`,
      { headers: this.headers() }
    );
    if (!res.ok) {
      throw new Error(`Sayfa önizleme alınamadı (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  }

  async uploadSource(file: File, classification = "internal"): Promise<SourceRecord> {
    const form = new FormData();
    form.append("file", file);
    form.append("classification", classification);
    form.append("metadata_json", "{}");
    const res = await fetch(`${this.baseUrl}/v1/sources`, {
      method: "POST",
      headers: this.headers(),
      body: form
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(typeof err.detail === "string" ? err.detail : `HTTP ${res.status}`);
    }
    return (await res.json()) as SourceRecord;
  }

  listSources(limit = 50, offset = 0): Promise<SourceListResponse> {
    return this.requestJson<SourceListResponse>(`/v1/sources?limit=${limit}&offset=${offset}`);
  }

  createProcessingJob(
    sourceId: string,
    profile: ProcessingProfile,
    forceReprocess = false
  ): Promise<ProcessingJobRecord> {
    return this.requestJson<ProcessingJobRecord>(`/v1/sources/${sourceId}/processing-jobs`, {
      method: "POST",
      body: JSON.stringify({ profile, force_reprocess: forceReprocess })
    });
  }

  getProcessingJob(jobId: string): Promise<ProcessingJobRecord> {
    return this.requestJson<ProcessingJobRecord>(`/v1/processing-jobs/${jobId}`);
  }

  getPackage(packageId: string): Promise<PackageManifest> {
    return this.requestJson<PackageManifest>(`/v1/packages/${packageId}`);
  }

  async fetchPackageFileText(packageId: string, filename: string): Promise<string> {
    const res = await fetch(`${this.baseUrl}/v1/packages/${packageId}/files/${filename}`, {
      headers: this.headers()
    });
    if (!res.ok) {
      throw new Error(`Paket dosyası indirilemedi (HTTP ${res.status})`);
    }
    return await res.text();
  }

  async fetchSourcePagePreviewUrl(sourceId: string, pageNumber: number): Promise<string> {
    const res = await fetch(`${this.baseUrl}/v1/sources/${sourceId}/pages/${pageNumber}/preview`, {
      headers: this.headers()
    });
    if (!res.ok) {
      throw new Error(`Kaynak sayfa önizlemesi alınamadı (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  }
}
