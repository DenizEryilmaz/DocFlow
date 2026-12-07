import { useEffect, useState } from "react";
import type { DocFlowApi } from "./api";
import type {
  PackageElement,
  PackageManifest,
  ProcessingProfile,
  SourceRecord
} from "./types";

interface Props {
  api: DocFlowApi;
}

export function PackagePrepView({ api }: Props) {
  const [sources, setSources] = useState<SourceRecord[]>([]);
  const [profile, setProfile] = useState<ProcessingProfile>("adaptive");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [activeSource, setActiveSource] = useState<SourceRecord | null>(null);
  const [manifest, setManifest] = useState<PackageManifest | null>(null);
  const [elements, setElements] = useState<PackageElement[]>([]);
  const [pageNum, setPageNum] = useState(1);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  async function refreshSources() {
    try {
      const res = await api.listSources();
      setSources(res.items);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  useEffect(() => {
    refreshSources();
  }, [api]);

  async function inspectSource(src: SourceRecord) {
    setActiveSource(src);
    setPageNum(1);
    setError("");
    try {
      const imgUrl = await api.fetchSourcePagePreviewUrl(src.source_id, 1);
      setPreviewUrl(imgUrl);
      if (src.latest_package_id) {
        const m = await api.getPackage(src.latest_package_id);
        setManifest(m);
        const ndjson = await api.fetchPackageFileText(src.latest_package_id, "elements.jsonl");
        const parsed = ndjson
          .split("\n")
          .filter((l) => l.trim().length > 0)
          .map((l) => JSON.parse(l) as PackageElement);
        setElements(parsed);
      } else {
        setManifest(null);
        setElements([]);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleUploadAndProcess(file: File | undefined) {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const src = await api.uploadSource(file);
      let job = await api.createProcessingJob(src.source_id, profile);
      for (let i = 0; i < 60 && (job.status === "queued" || job.status === "running"); i++) {
        await new Promise((r) => setTimeout(r, 250));
        job = await api.getProcessingJob(job.job_id);
      }
      if (job.status === "failed") {
        throw new Error(job.error_detail || job.error_code || "İşleme başarısız oldu");
      }
      await refreshSources();
      const updated = (await api.listSources()).items.find((s) => s.source_id === src.source_id) || src;
      await inspectSource(updated);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function goToPage(nextPage: number) {
    if (!activeSource) return;
    const clamped = Math.max(1, Math.min(activeSource.page_count, nextPage));
    setPageNum(clamped);
    try {
      const imgUrl = await api.fetchSourcePagePreviewUrl(activeSource.source_id, clamped);
      setPreviewUrl(imgUrl);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function downloadFile(filename: string) {
    if (!manifest) return;
    const text =
      filename === "manifest.json"
        ? JSON.stringify(manifest, null, 2)
        : await api.fetchPackageFileText(manifest.package_id, filename);
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${manifest.package_id.slice(0, 8)}_${filename}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const pageElements = elements.filter((e) => e.page_number === pageNum);

  return (
    <section className="card">
      <h2>Belge Hazırlama &amp; Sürümlü Paket Dışa Aktarımı</h2>
      <p className="muted">
        PDF, PNG veya JPEG yükleyin → kaynak sayfa ile çıkarılan elemanları ve kalite uyarılarını yan yana inceleyin →
        değişmez <code>manifest.json</code> / <code>elements.jsonl</code> / <code>chunks.jsonl</code> paketini dışa
        aktarın.
      </p>

      <div className="row" style={{ gap: "0.75rem", alignItems: "center", marginBottom: "1rem" }}>
        <select value={profile} onChange={(e) => setProfile(e.target.value as ProcessingProfile)}>
          <option value="fast">Hızlı Yol (PyMuPDF)</option>
          <option value="adaptive">Uyarlamalı (PyMuPDF + Docling OCR)</option>
          <option value="docling">Doğrudan Docling</option>
        </select>
        <input
          type="file"
          accept=".pdf,.png,.jpg,.jpeg"
          disabled={busy}
          onChange={(e) => handleUploadAndProcess(e.target.files?.[0])}
        />
        {busy && <span>İşleniyor...</span>}
      </div>

      {error && <div className="alert error">{error}</div>}

      <div style={{ display: "grid", gridTemplateColumns: "240px 1fr 1fr", gap: "1rem" }}>
        <div>
          <h3>Kaynaklar ({sources.length})</h3>
          <ul style={{ listStyle: "none", padding: 0 }}>
            {sources.map((s) => (
              <li key={s.source_id} style={{ marginBottom: "0.5rem" }}>
                <button
                  type="button"
                  onClick={() => inspectSource(s)}
                  style={{ width: "100%", textAlign: "left" }}
                >
                  <strong>{s.filename}</strong>
                  <div className="muted">
                    {s.page_count} sayfa · {s.latest_package_id ? "Paket hazır" : "İşlenmedi"}
                  </div>
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <h3>
            Kaynak Sayfa Önizleme {activeSource ? `(${pageNum}/${activeSource.page_count})` : ""}
          </h3>
          {activeSource && (
            <div style={{ display: "flex", gap: "0.5rem", marginBottom: "0.5rem" }}>
              <button type="button" onClick={() => goToPage(pageNum - 1)} disabled={pageNum <= 1}>
                ← Önceki
              </button>
              <button
                type="button"
                onClick={() => goToPage(pageNum + 1)}
                disabled={pageNum >= activeSource.page_count}
              >
                Sonraki →
              </button>
            </div>
          )}
          {previewUrl ? (
            <img
              src={previewUrl}
              alt={`Sayfa ${pageNum}`}
              style={{ width: "100%", border: "1px solid #334155", borderRadius: 6 }}
            />
          ) : (
            <p className="muted">Önizlemek için bir kaynak seçin veya yükleyin.</p>
          )}
        </div>

        <div>
          <h3>Çıkarılan Yapı &amp; Paket</h3>
          {manifest ? (
            <>
              <div style={{ marginBottom: "0.75rem" }}>
                <strong>Kalite Durumu:</strong>{" "}
                <code>{manifest.quality_status}</code> · <strong>Ayrıştırıcı:</strong>{" "}
                <code>{manifest.parser_name}</code>
                {manifest.needs_review_pages.length > 0 && (
                  <div className="alert error" style={{ marginTop: "0.5rem" }}>
                    İnceleme gerektiren sayfalar: {manifest.needs_review_pages.join(", ")}
                  </div>
                )}
              </div>
              <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
                <button type="button" onClick={() => downloadFile("manifest.json")}>
                  manifest.json İndir
                </button>
                <button type="button" onClick={() => downloadFile("elements.jsonl")}>
                  elements.jsonl İndir
                </button>
                <button type="button" onClick={() => downloadFile("chunks.jsonl")}>
                  chunks.jsonl İndir
                </button>
              </div>
              <div style={{ maxHeight: 480, overflowY: "auto" }}>
                {pageElements.map((el) => (
                  <div
                    key={el.element_id}
                    style={{
                      padding: "0.5rem",
                      marginBottom: "0.5rem",
                      border: "1px solid #334155",
                      borderRadius: 6
                    }}
                  >
                    <div className="muted">
                      #{el.reading_order} · {el.element_type}
                      {el.printed_page_label ? ` · Etiket: ${el.printed_page_label}` : ""}
                      {el.quality_flags.length > 0 ? ` · Uyarı: ${el.quality_flags.join(", ")}` : ""}
                    </div>
                    <div>{el.raw_text}</div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="muted">Henüz yayımlanmış paket yok.</p>
          )}
        </div>
      </div>
    </section>
  );
}
