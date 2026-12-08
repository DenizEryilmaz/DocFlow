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

## GPU Scheduling E5

GPUFlow adaptörü CPU ön kontrolü, Docling OCR ve deney için etkinleştirilen `multilingual-e5-small` embedding aşamasını bir iş grafiğinde çalıştırır. DocFlow REST paketleme akışı belgeyi hazırlayıp dışa aktarır. E5 deneyi, RAG tarafındaki embedding aşamasını da ölçüme katar.

- **Canlı koşu** sistem RAM’ini ve GPU belleğini işletim sisteminden ve `nvidia-smi` aracından okur.
- **Simülasyon** zamanlayıcıya 1.200 MiB VRAM bütçesi bildirir. Bu bütçe CUDA ayırıcısına uygulanan bir sınır değildir. Model geçişi sayıları zamanlayıcı telemetrisinden, PyTorch tepe ayırımı ise mevcut Python sürecinden gelir.

GPUFlow, CUDA destekli PyTorch ve model dosyalarının kurulu olduğu ortamda DocFlow’un `.[parsing,benchmark,dev]` eklerini yükleyin. Depo kökünden canlı koşuyu başlatabilirsiniz.

```powershell
python benchmarks/run_m4_e5_gpuflow.py --scenario host
```

`--policy` ile yalnızca seçilen politikayı çalıştırabilirsiniz. `--host-ram-safety-margin-mib 0` yalnızca deney süresince ek RAM rezervini kaldırır. Görevlerin RAM ve canlı VRAM kabul kontrolleri çalışmaya devam eder. Çıktı ayrı bir klasöre yazılır ve başarısız görevlerin nedenleri, başlangıç/bitiş kaynak değerleri ve tamamlanan embedding sayıları kaydedilir.

İlk E5 raporundaki **7 → 1 model geçişi** simüle edilmiş bütçede gözlendi. İlk canlı koşular `TEMPORARY_PRESSURE` ile yarıda kaldı. E5 embedding aşamasının model çıkarımı doğrulandıktan sonra simülasyon tekrarlandı. Üç politika da 12 görevi ve 34 CUDA embedding’ini tamamladı. Model geçişleri yine 7, 1 ve 1 olarak ölçüldü. [İlk rapor](../benchmarks/runs/m4_e5_gpuflow/summary.json) · [Simülasyon tekrarı](../benchmarks/runs/m4_e5_gpuflow_simulated/summary.json)

### Canlı RTX 5060 tekrar ölçümü

Üç politika, aynı dört PDF üzerinde ayrı Python süreçlerinde çalıştırıldı. Her politika 12 görevi tamamladı ve CUDA üzerinde 34 embedding üretti. Bu tekrarda ek RAM rezervi 0 MiB olarak ayarlandı ve varsayılan 512 MiB VRAM rezervi kullanıldı.

| Politika | Model geçişi | Süre | PyTorch tepe ayırımı | Örneklenen cihaz geneli tepe VRAM |
| --- | ---: | ---: | ---: | ---: |
| `sequential` | 7 | 57,30 sn | 1.109 MiB | 4.957 MiB |
| `stage_batching` | 1 | 40,23 sn | 933 MiB | 4.897 MiB |
| `resource_aware` | 1 | 38,21 sn | 933 MiB | 4.906 MiB |

Süreler politika başına bir koşudan geliyor. Cihaz geneli VRAM örnekleri diğer süreçlerin kullanımını da içeriyor. [Canlı ölçüm raporu ve telemetri](../benchmarks/runs/m4_e5_gpuflow_live/)

### Genişletilmiş canlı RTX 5060 ölçümü

M2 sentetik belge setinin **17 PDF’si** üzerinde iki politika ayrı Python süreçlerinde çalıştırıldı. Her koşu 51 görevi tamamladı ve 141 E5 embedding’ini CUDA üzerinde üretti. Docling CUDA kullandı. RapidOCR için ONNX CUDA sağlayıcısı kurulu olmadığından taranmış sayfalardaki OCR alt aşaması CPU kullandı.

| Politika | Model geçişi | Süre | PyTorch tepe ayırımı |
| --- | ---: | ---: | ---: |
| [`sequential`](../benchmarks/runs/m4_e5_gpuflow_live_17/sequential/summary.json) | 33 | 185,94 sn | 1.109,36 MiB |
| [`resource_aware`](../benchmarks/runs/m4_e5_gpuflow_live_17/resource_aware/summary.json) | 1 | 65,08 sn | 933,21 MiB |

Her politika bir kez çalıştırıldı. Sonuçlar bu iş yükündeki zamanlama ve model taşıma farkını gösterir. OCR doğruluğu için OCRTurk sonuçları ayrı değerlendirilir. Aynı belge sayısı ve farklı politikalar için aşağıdaki komutu ayrı süreçlerde çalıştırın.

```powershell
python benchmarks/run_m4_e5_gpuflow.py --scenario host --documents 17 --policy resource_aware --host-ram-safety-margin-mib 0
```
