# DocFlow Geliştirici Kılavuzu (M0, M1 ve M2 Doğrulanmış Referans)

**Sürüm:** `0.2.0` (M0 + M1 + M2 Tamamlandı ve Denetlendi)  
**Son Doğrulama Tarihi:** 6 Aralık 2026  
**Kapsam:** Temel ürün sözleşmesi, deterministik revizyon/kapsam çözümleyici, değişmez dosya deposu, lease/heartbeat iş kuyruğu, atomik snapshot yayınlama, ACL/dosya güvenliği, Docling + RapidOCR uyarlamalı ayrıştırma, yerleşim duyarlı parçalama (`LayoutAwareChunker`), canlı Qdrant hibrit arama (`Dense + Sparse BM25 IDF + Exact Identifier RRF`), çok dilli sinirsel gömme + cross-encoder reranker ve E1/E2/E3 benchmark sonuçları.

---

## 1. M0 ve M1 Denetim Matrisi (Kontrol Listesi Karşılıkları)

Aşağıdaki tablo, proje planındaki **M0** ve **M1** maddelerinin kaynak koddaki karşılıklarını ve bunları doğrulayan otomatik testleri listeler:

| Aşama | Plan Gereksinimi | Uygulama Modülü | Doğrulayan Test / Betik | Durum |
|---|---|---|---|---|
| **M0.1** | Eski Odoo projesinin izin/bağımlılık denetimi | `docs/decisions.md` (ADR-001) | Mimari denetim (hazır RAG kodu yok; sıfır kod paylaşımı) | Doğrulandı |
| **M0.2** | 3 belge ailesi, revizyon, taslak, çelişki ve taranmış PDF içeren TR/EN mini-corpus + elle doğrulanmış altın cevaplar | `fixtures/generate_mini_corpus.py`, `fixtures/manifest.json`, `fixtures/gold_m0.jsonl` | `benchmarks/run_m0_baseline.py`, `test_parsing_and_diff.py` | Doğrulandı |
| **M0.3** | Parser/embedding/model lisans kaydı, kilit dosyası ve CPU-only quickstart | `docs/licenses.md`, `pyproject.toml`, `requirements.lock.txt`, `README.md` | `mypy src` (`0` hata), çevrimdışı CPU koşusu | Doğrulandı |
| **M0.4** | Baseline parse → parçalama (chunking) → BM25/dense/hybrid → extractive kaynaklı yanıt ve ilk ölçüm | `parsing/pdf_backend.py`, `retrieval/hybrid.py`, `evidence/service.py` | `benchmarks/runs/m0_baseline/summary.json` (`10/10` doğruluk) | Doğrulandı |
| **M1.1** | Pydantic v2 ve PostgreSQL veri sözleşmeleri, değişmez artifact store, kanonik özetler, Alembic göçleri | `domain/models.py`, `core/canonical.py`, `ingestion/store.py`, `migrations/versions/001_docflow_core.py` | `test_resolver_and_contracts.py`, `test_acl_upload_and_purge.py` | Doğrulandı |
| **M1.2** | Revizyon metadata doğrulaması, `current` / `as_of` / `revision` / `compare` modları, kapsam ve otorite çatışması | `domain/resolver.py`, `evidence/service.py` | `test_resolver_and_contracts.py`, `test_parsing_and_diff.py` | Doğrulandı |
| **M1.3** | İş durum makinesi, transactional claim, idempotency, bounded retry, lease/heartbeat kurtarma, sahnelenen indeks ve atomik snapshot | `ingestion/jobs.py`, `persistence/repository.py`, `persistence/pg_repo.py` | `test_jobs_and_snapshots.py`, `test_postgres_repo.py` | Doğrulandı |
| **M1.4** | Kiracı/rol ACL, dosya güvenliği (magic byte, aktif PDF JS, görüntü bombası), bulut çıkış engeli ve tam silme (hard purge) | `domain/acl.py`, `security/upload_guard.py`, `api/app.py` | `test_acl_upload_and_purge.py` | Doğrulandı |

---

## 2. M0–M1 Teknik Denetiminde Yakalanan ve Kapatılan Kritik Bulgular

M0–M1 kod denetimi sırasında gerçek dünya teknik PDF'lerinde ve dağıtık durum geçişlerinde hata üretebilecek aşağıdaki **6 mühendislik kenar durumu** tespit edilerek düzeltilmiş ve regresyon testlerine bağlanmıştır:

1. **PDF Font Kodlamalarında Gizli `U+00AD` (Soft Hyphen) ve `U+00A0` (NBSP) Tuzağı:**
   - *Bulgu:* TrueType fontlarla (`arial.ttf` vb.) üretilen PDF'lerden metin ve tablo çıkarıldığında tire karakterleri sıklıkla ASCII `-` (`0x2D`) yerine `U+00AD` (soft hyphen), boşluklar ise `U+00A0` olarak döner (`'AX\xad200'`). Bu durum hem tam kod eşleşmesini (`AX-200`) hem de revizyon karşılaştırma (`compare`) satır anahtarlarını bozar.
   - *Çözüm:* `core/canonical.py` içindeki `normalize_unicode_punctuation()` fonksiyonu tüm tipografik/gizli tireleri `-` karakterine ve bölünmez boşlukları standart boşluğa indirger.
2. **İptal Edilmiş Ara Revizyon Üzerinden Geçişli İkame (`Transitive Supersession`):**
   - *Bulgu:* `R0 (onaylı) <- R1 (iptal/withdrawn) <- R2 (onaylı)` zincirinde `R1` ön elemede elendiği için yalnızca tek adımlı `supersedes` kontrolü yapılırsa eski `R0` revizyonu yeniden aktif görünebilir.
   - *Çözüm:* `RevisionApplicabilityResolver`, `supersedes_revision_id` grafını döngü korumalı (`visited` kümesiyle) kök revizyona kadar yürüyerek tüm ata revizyonları ikame edilmiş olarak işaretler (`test_transitive_supersession_across_intermediate_withdrawn_revision`).
3. **Sayfa İçi Dikey (`y0`) Okuma Sırasına Göre Başlık-Tablo Bağlamı:**
   - *Bulgu:* Sayfadaki tablolar metin bloklarından önce ayrıştırıldığında, tablonun hemen üstündeki bölüm başlığı (`y0 < table.y0`) tabloya `section_path` olarak aktarılamıyordu.
   - *Çözüm:* `BaselineDocumentParser` önce sayfadaki başlıkları dikey `y0` koordinatına göre indeksler ve her tabloya kendisinden önce gelen en yakın başlığı atar.
4. **Dosya Adından Revizyon Türetme Yasağının Şema Seviyesinde Zorlanması:**
   - *Çözüm:* `DocumentRevision.revision_label` doğrulayıcısı `.pdf`, `.png`, `.jpg`, `.jpeg` uzantılı ham dosya adlarını reddeder (`test_revision_label_cannot_be_filename`).
5. **Eşzamanlı Revizyon Silme (`DELETE`) Sırasında İşçi (Worker) Güvenliği:**
   - *Çözüm:* Bir işçi indeksleme yaparken yönetici ilgili revizyonu silerse (`purge_revision`), işçi bellekteki geçici vektörleri temizler ve silinmiş iş kaydını güncellemeye çalışırken çökmeden güvenli biçimde sonlanır.
6. **PostgreSQL Aile Sınırı ve Sıralı Manifest Özeti (`ordinal` + `manifest_digest`):**
   - *Çözüm:* `PostgresCatalogRepository.create_revision`, `supersedes_revision_id` değerinin aynı kiracı ve aynı belge ailesine ait olduğunu doğrular; `publish_revision_run` ise `evidence_elements` tablosundaki `ordinal` sırasına göre `source_hash` dizisinin SHA-256 özetini yeniden hesaplayıp doğrular.

---

## 3. Mimari ve Veri Akışı

### 3.1. Dizin Yapısı

```text
docflow/
  src/docflow/
    core/
      canonical.py       # Kanonik JSON SHA-256, Decimal birim dönüşümü, teknik kod çıkarımı
    domain/
      models.py          # StrictModel tabanlı tüm Pydantic v2 veri sözleşmeleri
      acl.py             # Kiracı izolasyonu, rol/sınıflandırma kontrolü, bulut çıkış engeli
      resolver.py        # Deterministik Revision & Applicability Resolver
    security/
      upload_guard.py    # Magic-byte, aktif PDF JS/Launch, boyut/sayfa/piksel bombası denetimi
    ingestion/
      store.py           # Atomik (fsync + os.replace) SHA-256 doğrulamalı dosya deposu
      jobs.py            # İş durum makinesi ve kira (lease/heartbeat) kuralları
      worker.py          # PostgreSQL destekli bağımsız arka plan işçisi giriş noktası
    parsing/
      pdf_backend.py     # Sayfa preflight, tablo/hücre çıkarımı, örtüşmeli chunker, sayfa PNG render
    persistence/
      repository.py      # CatalogRepository protokolü ve bellek içi (InMemory) referans uygulama
      pg_repo.py         # asyncpg + SKIP LOCKED + advisory lock PostgreSQL uygulaması
    retrieval/
      hybrid.py          # Türkçe duyarlı BM25 + Exact Identifier + Dense + RRF hibrit indeks
    evidence/
      service.py         # Arama, extractive yanıt, sayı/birim doğrulama, çatışma, compare ve silme
    api/
      app.py             # FastAPI REST v1 sunucusu
  migrations/            # Alembic şema göçleri (001_docflow_core.py)
  fixtures/              # Sentetik TR/EN PDF üretici, manifest.json ve gold_m0.jsonl
  benchmarks/            # M0 baseline ölçüm betiği ve kaydedilen JSON/JSONL çıktıları
  tests/                 # unit/, security/, integration/ test paketleri
```

### 3.2. İndeksleme İşi Durum Makinesi (`IngestionJob`)

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> CLAIMED: claim_next_job (attempts + 1, lease_until)
    CLAIMED --> PREFLIGHT: heartbeat_job
    PREFLIGHT --> PARSING: heartbeat_job
    PARSING --> EMBEDDING: heartbeat_job
    EMBEDDING --> STAGING: stage_ingestion_run
    STAGING --> PUBLISHED: publish_revision_run (atomic snapshot)
    CLAIMED --> PENDING: kira dolumu / geçici hata (attempts < max_attempts)
    PREFLIGHT --> PENDING: kira dolumu / geçici hata
    PARSING --> PENDING: kira dolumu / geçici hata
    EMBEDDING --> PENDING: kira dolumu / geçici hata
    STAGING --> PENDING: kira dolumu / geçici hata
    CLAIMED --> FAILED: kalıcı hata veya attempts >= max_attempts
    PREFLIGHT --> FAILED: kalıcı hata veya attempts >= max_attempts
    PARSING --> FAILED: kalıcı hata veya attempts >= max_attempts
    EMBEDDING --> FAILED: kalıcı hata veya attempts >= max_attempts
    STAGING --> FAILED: kalıcı hata veya attempts >= max_attempts
```

### 3.3. Sorgu Zamanı Kanıt Çözümleme Boru Hattı

1. **Aktif Snapshot Sabitleme:** İstek başında kiracının `published` durumundaki `IndexSnapshot` kaydı alınır. Henüz `STAGING` aşamasındaki hiçbir indeksleme çalışması sorgu tarafından görülmez.
2. **Arama Öncesi Deterministik Çözümleme (`RevisionApplicabilityResolver`):**
   - **ACL Kontrolü:** `Principal.tenant_id == family.tenant_id`, `data_classification` izni ve rol kesişimi denetlenir.
   - **Mod Kuralları:**
     - `current`: Yalnızca `status == "approved"`, `[valid_from, valid_to)` aralığında bulunan, geçişli olarak başka aktif revizyonca `supersede` edilmemiş ve `ApplicabilityScope` ile uyumlu revizyonlar seçilir. Aktif revizyonlar kullanıcının belirtmediği bir boyutta (ör. `variant`: `AX-200A` ve `AX-200B`) ayrışıyorsa arama yapılmadan `status="needs_context"` ve `missing_context_fields=["variant"]` döner.
     - `as_of`: `revision_status_events` zaman çizelgesinden o tarihte onaylanmış olma şartı aranır; `retroactive_withdrawn=True` olan güvenlik geri çağırmaları geçmiş tarihlerde de engellenir.
     - `revision` / `compare`: Açıkça istenen revizyon(lar) ACL ve snapshot kontrolünden geçer; `draft` veya `withdrawn` ise `operational_valid=False` ve uyarı üretilir.
3. **Ön Filtreli Hibrit Arama (`HybridSearchIndex`):**
   - Yalnızca çözümleyicinin onayladığı `eligible_ingestion_runs` kümesi taranır.
   - Üç kanal birleştirilir: **Exact Identifier** (`AX-200A != AX-200`, ağırlık `1.5`), **Türkçe duyarlı BM25** (`İ -> i`, `I -> ı` dönüşümü korunur) ve **Dense** kosinüs benzerliği.
4. **Kanıt Sözleşmesi ve Çatışma Kontrolü (`EvidenceService`):**
   - Aynı ailede eşit `authority_rank` değerine sahip birden fazla geçerli revizyon farklı sayısal/metinsel değer veriyorsa `status="conflict"` döner ve her iki kanıt birlikte sunulur.
   - Yanıttaki her `Claim`, yalnızca o sorgunun izinli `EvidenceAnchor` listesindeki `evidence_id` kimliklerini referanslayabilir; sayısal değerler `Decimal` ile doğrulanır.

---

## 4. REST API v1 Sözleşmesi

Tüm uç noktalar `Authorization: Bearer <token>` başlığı gerektirir. Durum değiştiren `POST` uç noktaları `Idempotency-Key` (8–128 karakter) zorunlu tutar; aynı anahtarla farklı gövde gönderilirse `409 Conflict` döner.

| Metot ve Yol | Başarı Kodu | Açıklama |
|---|---:|---|
| `GET /healthz`, `GET /readyz` | `200` | Servis canlılık ve disk hazırlık kontrolü |
| `GET /v1/documents` | `200` | Çağrıcının erişim yetkisi olan belge ailelerini listeler |
| `POST /v1/documents` | `201` | Yeni belge ailesi oluşturur (`Idempotency-Key` zorunlu) |
| `DELETE /v1/documents/{family_id}` | `200` | Belge ailesini ve tüm revizyon/indeks/dosyalarını kalıcı siler (`admin`) |
| `GET /v1/documents/{family_id}/revisions` | `200` | Belge ailesindeki revizyonları listeler |
| `POST /v1/documents/{family_id}/revisions` | `201` | Doğrulanmış dosya + revizyon manifesti yükler (`Idempotency-Key` zorunlu) |
| `DELETE /v1/revisions/{revision_id}` | `200` | Revizyonu SQL, vektör indeksi, dosya deposu ve önbellekten kalıcı siler (`admin`) |
| `POST /v1/revisions/{revision_id}/ingest` | `202` | İdempotent arka plan indeksleme işi başlatır |
| `GET /v1/jobs/{job_id}` | `200` | İş durumu (`PENDING..PUBLISHED/FAILED`), aşama ve deneme sayısını döndürür |
| `POST /v1/search` | `200` | Kapsam ve tarih çözümlemesi sonrası doğrulanmış `EvidenceAnchor` listesi döndürür |
| `POST /v1/answer` | `200` | Yapılandırılmış `claims[]`, `evidence[]`, `status` ve `operational_valid` döndürür |
| `POST /v1/compare` | `200` | İki revizyon arasındaki `added`, `removed`, `modified` tablo/metin farklarını döndürür |
| `GET /v1/evidence/{evidence_id}` | `200` | Aktif snapshot ve ACL kontrolünden geçen tekil kanıt elemanını döndürür |
| `GET /v1/revisions/{revision_id}/pages/{page}` | `200` | Yetki kontrollü `image/png` sayfa önizlemesi üretir |

### Geliştirme Jetonları (Yalnızca Yerel Test Ortamı)
`api/app.py` içindeki varsayılan yerel geliştirme jetonları:
- `dev-tenant-a-admin` (`tenant_a`, roller: `admin, engineer, reader`)
- `dev-tenant-a-reader` (`tenant_a`, roller: `reader`)
- `dev-tenant-b-admin` (`tenant_b`, roller: `admin, engineer, reader` — kiracı izolasyonu testi için)

---

## 5. Geliştirici İş Akışı ve Doğrulama Komutları

Komutları çalışma alanı kök dizininden (`c:\Users\deniz\OneDrive\Belgeler\Ai app`) çalıştırın:

```powershell
# 1. Ortam değişkenlerini ayarlayın
$env:PYTHONPATH="docflow/src;docflow;gpuflow/src"
$env:MYPYPATH="docflow/src;gpuflow/src"

# 2. Statik tip denetimi (24 kaynak dosya, 0 hata beklentisi)
python -m mypy docflow/src --ignore-missing-imports

# 3. Birim ve güvenlik testleri (18 test)
python -m pytest docflow/tests -v

# 4. Sentetik TR/EN mini-corpus üretimi ve M0 CPU baseline koşusu
python docflow/fixtures/generate_mini_corpus.py
python docflow/benchmarks/run_m0_baseline.py

# 5. Docker Desktop açıkken canlı PostgreSQL entegrasyon testi
docker compose -f docflow/compose.test.yaml up --build --exit-code-from tests tests
```

### Doğrulanmış M0 Baseline Sonuç Özeti (`benchmarks/runs/m0_baseline/summary.json`)
- **Külliyat:** 3 belge ailesi (`AX-200`, `QC-710`, `SB-404`), 9 PDF revizyonu, 10 altın soru (`G01–G10`).
- **İndeksleme Hızı (CPU):** `0.64 sn` toplam süre (`14.04 sayfa/sn`), tepe bellek artışı `+12.4 MB RSS`.
- **Karşılaştırma:**
  - *Filtresiz Naive RAG:* Operasyonel soruların **%44,4–%66,7**'sinde yanlış/taslak/iptal edilmiş revizyon döndürür.
  - *DocFlow (BM25 / Dense / Hybrid):* `status_accuracy = 1.00`, `revision_exact_match = 1.00`, `numeric_unit_exact_accuracy = 1.00`, `wrong_operational_revision_count = 0`, `claim_valid_evidence_id_rate = 1.00`, P50 sorgu gecikmesi `~1.1 ms`.

---

## 6. M2 Mimari Bileşenleri ve Canlı E1 / E2 / E3 Deney Sonuçları

M2 aşamasında eklenen üretim modülleri:
- **`parsing/docling_adapter.py` (`DoclingLayoutOCRAdapter` & `AdaptiveDocumentParser`):** Sayfa bazlı preflight ile temiz dijital sayfaları `native_fast` yolundan geçirir; `needs_ocr=True` (taranmış/hibrit PDF'ler) veya bozuk karakterli sayfaları `Docling` (layout + TableFormer + RapidOCR) hattına yükseltir (`escalate`). Docling'in `BOTTOMLEFT` koordinatlarını kanonik `pdf_points_top_left` sistemine dönüştürür.
- **`parsing/chunker.py` (`LayoutAwareChunker`):** Atomik `table_cell` kanıtlarını bölmeden korur; aynı sayfa ve bölümdeki çok kısa metin öğelerini birleştirir (`merge_bboxes`) ve uzun paragrafları cümle sınırlarından örtüşmeli parçalar.
- **`retrieval/embeddings.py` (`MultilingualNeuralEmbedder`):** `intfloat/multilingual-e5-small` (384 boyut, `query:` / `passage:` önek uyumlu, CUDA/CPU) sinirsel gömme adaptörü.
- **`retrieval/qdrant_index.py` (`QdrantHybridSearchIndex`):** Canlı Qdrant konteyneri (`http://127.0.0.1:16333`) veya gömülü yerel mod üzerinde `tenant_id` + `ingestion_run_id` zorunlu ön filtresiyle **Dense + Sparse BM25 (`Modifier.IDF`) + Exact Identifier `Prefetch` + `Fusion.RRF`** sorgusu ve anlık `FilterSelector` silme işlemi.
- **`retrieval/reranker.py` (`CrossEncoderReranker`) & `retrieval/context_assembler.py` (`EvidenceContextAssembler`):** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` yeniden sıralayıcı (uygun aday havuzu değişmezlik kontrolüyle) ve `max_context_tokens` bütçe/tekilleştirme birleştiricisi.

### Doğrulanmış M2 Deney Sonuçları (`benchmarks/runs/m2_experiments/summary.json`)
Donanım: Windows 11, RTX 5060 (`8151 MB VRAM`), 12 mantıksal CPU çekirdeği, canlı Docker `postgres:16-alpine` (`15432`) ve `qdrant:v1.13.4` (`16333`). Külliyat: 6 belge ailesi, 17 PDF revizyonu (18 sayfa: dijital, taranmış ve 2 sayfalı karma PDF), 22 TR/EN altın soru (`G01–G22`).

#### E1 — Ayrıştırma ve Uyarlamalı Yönlendirme
| Strateji | Sıcak Süre (sn) | Sayfa/sn | Anahtar Alan Doğruluğu | Taranmış Sayfa Doğruluğu | Escalation Oranı | PyTorch Tepe VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `native_only` | `1.44` | `12.54` | `0.8750` | `0.0000` | `0.0000` | — |
| `always_docling_ocr` | `21.17` | `0.85` | `1.0000` | `1.0000` | `1.0000` | `575.17 MB` |
| **`adaptive_router`** | **`6.82`** | **`2.64`** | **`1.0000`** | **`1.0000`** | **`0.1111` (2/18)** | **`575.17 MB`** |

- **Kabul Kapısı Sonucu:** Kalite kaybı `0.00` puan (`<= 2.0` puan kapısı **GEÇTİ**), makespan azalması **%67,77** (`>= %20` hızlanma kapısı **GEÇTİ**).

#### E2 — Canlı Qdrant Üzerinde Hibrit Arama ve Reranking
*(Tüm modeller yüklüyken ölçülen toplam PyTorch tepe VRAM: `1941.7 MB`, cihaz geneli kullanılan VRAM: `5631 / 8151 MB`)*

| Yapılandırma | Recall@1 | Recall@5 | MRR@10 | Exact-SKU Top-1 | Uçtan Uca Doğruluk | P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `qdrant_bm25` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `44.95 / 73.45` |
| `qdrant_neural_dense` (`multilingual-e5-small`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `40.68 / 58.01` |
| **`qdrant_hybrid_rrf`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`56.80 / 90.41`** |
| **`qdrant_hybrid_rrf_rerank`** (`mmarco-mMiniLMv2`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`68.10 / 91.14`** |

#### E3 — Revizyon ve Kapsam Çözümleyici Ablation
| Varyant | Operasyonel Soru | Yanlış Revizyon Sayısı | Yanlış Revizyon Oranı | Durum Doğruluğu | Conflict/Abstain F1 |
|---|---:|---:|---:|---:|---:|
| `unfiltered_rag` | `21` | `9` | `%42,86` | `0.7143` | `0.0000` |
| `metadata_approved_only_filter` *(yalnızca `status=approved`)* | `21` | `9` | `%42,86` | `0.7143` | `0.0000` |
| **`full_docflow_resolver`** | **`21`** | **`0`** | **`%0,00`** | **`1.0000`** | **`1.0000`** |

> **Önemli Bulgu (E3):** Basit `status == "approved"` metadata filtresi tek başına yanlış revizyon oranını düşürmez (`%42,86`), çünkü ikame edilmiş eski onaylı revizyonlar (`R1`), alt otorite belgeleri (`RN-1`), farklı bölge belgeleri (`EU` vs `NA`) ve yakın parça kodları (`PN-880X`) da onaylı durumdadır. Deterministik `RevisionApplicabilityResolver` bu hataların tamamını arama öncesinde sıfırlar.

---

## 7. M3 ve Sonraki Aşamalar İçin Uzantı Noktaları

1. **M3 — Kanıt İnceleme Arayüzü (React + TS) ve Typed AgentFlow İstemcisi:**
   - Belge/revizyon matrisi, sayfa üzerinde `bbox` vurgulu kaynak önizleme, çatışma/belirsizlik kartları, revizyon karşılaştırma ekranı ve `DocFlowClient` tüketici sözleşme testleri.
2. **M4 — Gerçek GPUFlow (`v0.3.0`) Orkestrasyonu:**
   - `Docling`, `MultilingualNeuralEmbedder`, `CrossEncoderReranker` ve opsiyonel VLM (`qwen3-vl:8b-instruct`) motorlarının `gpuflow` `EngineAdapter` protokolüyle `SequentialPolicy` vs `StageBatchingPolicy` vs `ResourceAwarePolicy` altında karşılaştırmalı ölçümü (E5).


---

## M2–M6 Modül Özeti (Güncel Mimari)

### M2 — Docling, Layout Chunker, Qdrant Hybrid RRF ve Reranker
- `src/docflow/parsing/docling_adapter.py`: `DoclingLayoutOCRAdapter`, `RapidOcrCallable`, `AdaptiveDocumentParser`.
- `src/docflow/parsing/chunker.py`: `LayoutAwareChunker` (başlık hiyerarşisi + atomik tablo hücreleri).
- `src/docflow/retrieval/{embeddings.py, qdrant_index.py, reranker.py, context_assembler.py}`: `intfloat/multilingual-e5-small`, Qdrant Dense + Sparse BM25 (`Modifier.IDF`) + Exact-ID `Prefetch` + `Fusion.RRF`, `CrossEncoderReranker` (`eligible_run_ids` değişmezi ile).

### M3 — İstemci, MCP, React Arayüzü ve E4/E7
- `src/docflow/integrations/{client.py, mcp_tools.py}`: Tipli `DocFlowClient` ve salt-okunur `ReadOnlyMCPTools`.
- `frontend/`: React 19 + TypeScript + Vite kanıt ve revizyon karşılaştırma arayüzü (`npm run build` -> `frontend/dist/`, FastAPI tarafından `/` altında sunulur).
- `scripts/seed_demo.py`: M2 sentetik korpusu ile tek komutluk yerel demo sunucusu.

### M4 — GPUFlow v0.3.0 Orkestrasyonu ve E5
- `src/docflow/integrations/gpuflow_adapter.py`: `DocFlowPreflightAdapter` (CPU, 0 VRAM), `DocFlowDoclingAdapter` (GPU/CPU `load`/`unload`), `DocFlowEmbedAdapter` (GPU/CPU `load`/`unload`) ve `GPUFlowIngestionOrchestrator` (`StageCheckpointStore` + `TelemetryRecorder`, `SequentialPolicy` / `StageBatchingPolicy` / `ResourceAwarePolicy`).
- E5 GPUFlow deneyi (`benchmarks/run_m4_e5_gpuflow.py`): İlk ölçümde 1.200 MiB **simüle edilmiş VRAM bütçesiyle** `resource_aware` model geçişlerini 7’den 1’e düşürdü. İlk canlı RTX 5060 koşuları görev kabulünde durdu. [Deney yöntemi ve sonuçlar](./benchmark-methodology.md#gpu-scheduling-e5)

### M5 — Yerel Ollama, Opt-In Ücretsiz Bulut Sağlayıcılar, Güvenlik ve Telemetri
- `src/docflow/providers/{base.py, cache.py, ollama.py, cloud.py}`: `OllamaAnswerProvider` (`gemma4:e4b-it-qat`), `GeminiFreeProvider`, `GroqFreeProvider` (ücretsiz model izin listesi, `cloud_opt_in=True` + gizli belge çıkış engeli, günlük kota, 429 üstel geri çekilme, tenant+snapshot izole önbellek, `verify_provider_claims()`).
- `src/docflow/integrations/telemetry.py`: Gizli anahtar ve ham belge metni sansürlü `DocFlowTracer` (OpenTelemetry uyumlu + JSONL).

### M6 — Yayın Hazırlığı
- `docs/openapi.v1.json` (`scripts/export_openapi.py`), `.github/workflows/ci.yml`, `README.md`, `CHANGELOG.md`.
