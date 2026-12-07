# DocFlow Deney ve Benchmark Metodolojisi

Bu belge DocFlow'un mühendislik hipotezlerini doğrulamak için uygulanan deney protokolünü ve raporlama kurallarını tanımlar.

## 1. Temel İlkeler
1. **Gerçek ve Taklit (Mock) Ayrımı:** Tüm çıktı dosyalarında (`benchmarks/runs/*/summary.json`) kullanılan gömme modeli, yeniden sıralayıcı (reranker), vektör veritabanı modu (`live_docker_qdrant` vs `embedded_local_qdrant`) ve donanım telemetrisi açıkça kaydedilir.
2. **Soğuk Başlatma ve Sıcak Çalışma Ayrımı:** Model ağırlıklarının ilk kez belleğe yüklenme süresi (`docling_cold_init_sec`, `neural_model_load_sec`) ile belge işleme akış süresi (`warm_makespan_sec`) ayrı alanlarda raporlanır.
3. **Önceden Dondurulmuş Kabul Kapıları:**
   - **ACL ve Yanlış Operasyonel Revizyon Sızıntısı:** Tanımlı adversarial fikstürlerde `0`.
   - **Kanıt Kimliği Bütünlüğü:** Yanıtlanan her iddiada geçerli `evidence_id` oranı `%100`.
   - **E1 Uyarlamalı Ayrıştırma Kapısı:** `always_docling_ocr` yoluna göre anahtar alan doğruluğu kaybı `<= 2` yüzde puanı ve sıcak makespan düşüşü `>= %20`. Tutmazsa uyarlamalı yönlendirici varsayılan olarak dayatılmaz, bulgu olduğu gibi raporlanır.

## 2. Deney Matrisi (M0 → M2)

| Kod | Deney | Karşılaştırılan Sistemler | Ana Metrikler |
|---|---|---|---|
| **M0** | CPU Baseline | `BM25`, `Hash-Dense`, `Hybrid` vs `Unfiltered Naive RAG` | Durum doğruluğu, revizyon tam eşleşmesi, sayı+birim doğruluğu, P50 gecikme |
| **E1** | Ayrıştırma & Yönlendirme | `native_only` vs `always_docling_ocr` vs `adaptive_router` | Anahtar alan doğruluğu, taranmış sayfa doğruluğu, sayfa/sn, escalation oranı, RSS RAM / GPU VRAM |
| **E2** | Qdrant Hibrit Arama & Rerank | `qdrant_bm25` vs `qdrant_neural_dense` (`multilingual-e5-small`) vs `qdrant_hybrid_rrf` vs `qdrant_hybrid_rrf_rerank` (`mmarco-mMiniLMv2`) | `Recall@1`, `Recall@5`, `MRR@10`, `nDCG@10`, Exact-SKU Top-1, Uçtan uca doğruluk, P50/P95 gecikme |
| **E3** | Revizyon Çözümleyici Ablation | `unfiltered_rag` vs `metadata_approved_only_filter` vs `full_docflow_resolver` | Yanlış revizyon oranı, geçerli kanıt `Recall@5`, durum doğruluğu, `Conflict/Abstain F1` |
