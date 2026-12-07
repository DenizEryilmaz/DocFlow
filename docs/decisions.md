# DocFlow Mimari Karar Kayıtları (ADR) — M0 & M1

## ADR-001: Mevcut Odoo (Tahsilat) Projesinin Teknik Denetimi
- **Tarih:** 2026-12-06
- **Durum:** Kabul edildi.
- **Bağlam:** M0 kontrol listesi gereği çalışma alanındaki mevcut Odoo (`assistant_app/`) kaynak kodu incelendi.
- **Bulgu:** Mevcut `assistant_app/` yalnızca Odoo JSON-2 fatura sorgulama, OIDC girişi ve onaylı telefon aktivitesi oluşturma akışını içerir; herhangi bir PDF ayrıştırma, parçalama (chunking), gömme (embedding) veya RAG bileşeni barındırmaz.
- **Karar:** `docflow/` paketi `assistant_app/` üzerinden hiçbir modül import etmez. Yalnızca deterministik SHA-256 JSON kanonik imzalama, PostgreSQL `Idempotency-Key` + danışma kilidi (advisory lock), `Decimal` tabanlı sayısal doğrulama ve ayrı işçi (worker) süreç sınırı mimari desen olarak temiz biçimde yeniden uygulanır.

## ADR-002: GPUFlow (`v0.3.0`) Kaynak Kod Denetimi ve Yürütücü Sınırı
- **Tarih:** 2026-12-06
- **Durum:** Kabul edildi.
- **Bulgu:** `GPUFlow` (`v0.3.0`, Apache-2.0, sıfır çalışma zamanı bağımlılığı) kaynak kodundan doğrulandı. `ResourceManager` yerleşik model ağırlıkları (`model_vram_mb`) ile geçici çalışma alanını (`workspace_vram_mb`) ayırmakta, dış süreç VRAM kullanımını tahliye edilebilir saymamakta ve `StageCheckpointStore` SHA-256 özet doğrulaması yapmaktadır. Yerel makinede `nvidia-smi` probu `8151 MB VRAM` (RTX 5060) ve `15749 MB RAM` raporlamaktadır.
- **Karar:** M0–M3 boyunca varsayılan yürütücü bağımsız `SequentialExecutor` olarak çalışır (GPU ve `gpuflow` olmadan da %100 çalışabilir). M4 aşamasında gerçek OCR/embedding ve opsiyonel VLM (`qwen3-vl:8b-instruct` veya küçük yerel VLM) görevleri `gpuflow` `EngineAdapter` protokolüyle bağlanıp `SequentialPolicy`, `StageBatchingPolicy` ve `ResourceAwarePolicy` karşılaştırmalı ölçülecektir.

## ADR-003: Geçmiş Tarih (`as_of`) Doğrulaması için Değişmez Durum Olayları
- **Tarih:** 2026-12-06
- **Durum:** Kabul edildi.
- **Problem:** Tek bir değiştirilebilir `status` sütunu kullanıldığında, daha yeni bir revizyon yayınlandığında eski revizyonun o geçmiş tarihte onaylı mı yoksa güvenlik nedeniyle geriye dönük iptal (`retroactive_withdrawn`) mi edildiği kanıtlanamaz.
- **Karar:** Her revizyon geçişi `revision_status_events` tablosuna zaman damgalı ve değişmez (append-only) olarak yazılır. Olağan ikame (`superseded_by`) geçmiş tarihli (`as_of`) sorgularda geçerlilik penceresi `[valid_from, valid_to)` içinde olduğu sürece korunur; `withdrawn` + `retroactive_invalidate=True` ise geçmiş tarihli sorgularda da bloklanır.

## ADR-004: PostgreSQL + Qdrant Arasında O(1) Atomik Snapshot Yayınlama
- **Tarih:** 2026-12-06
- **Durum:** Kabul edildi.
- **Problem:** SQL ve vektör indeksi arasında dağıtık iki fazlı commit (2PC) yoktur; her revizyonda tüm külliyatı yeniden indekslemek ise maliyetlidir.
- **Karar:** İndeksleme çıktıları değişmez `ingestion_run_id` etiketiyle hazırlanır ve doğrulanır. Yeni `IndexSnapshot`, aktif `(revision_id, ingestion_run_id)` kümesini SQL'de atomik olarak kaydeder ve `tenant_active_snapshots` işaretçisini tek transaction içinde ilerletir. Sorgu anında aktif `snapshot_id` sabitlenir, PostgreSQL üzerinden anlık ACL + revizyon çözümleyici çalıştırılır ve izinli `ingestion_run_id` listesi vektör/arama katmanına zorunlu ön filtre olarak geçirilir.

## ADR-005: Teknik Tanımlayıcıların (`AX-200` vs `AX-200A`) Ayrıştırılması
- **Tarih:** 2026-12-06
- **Durum:** Kabul edildi.
- **Karar:** Standart BM25 ve yoğun (dense) gömmelerin yakın parça kodlarını karıştırmasını önlemek için sonek koruyucu deterministik `IdentifierExtractor` kullanılır; çıkarılan kodlar hem kanıt kaydında hem de arama indeksinde ayrı bir **Exact Identifier** kanalı olarak tutulur.
