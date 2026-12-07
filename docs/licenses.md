# DocFlow Bağımlılık, Parser ve Model Lisans Manifesti

Son güncelleme: 2026-12-06 (M0 Başlangıç Kaydı)

## 1. Uygulama ve Altyapı Kütüphaneleri

| Bileşen | Paket / İmaj | Lisans | Kullanım Amacı ve Lisans Notu |
|---|---|---|---|
| Web Çatısı | `fastapi`, `starlette`, `uvicorn` | MIT / BSD-3-Clause | REST v1 kanıt servisi |
| Veri Doğrulama | `pydantic`, `pydantic-settings` | MIT | Veri sözleşmeleri ve ayar doğrulaması |
| Veritabanı & Göç | `sqlalchemy`, `asyncpg`, `alembic` | MIT / Apache-2.0 | PostgreSQL erişimi ve şema sürümleme |
| PDF Preflight & Render | `PyMuPDF` (`pymupdf`) | **AGPL-3.0** (veya ticari lisans) | **Dikkat:** Açık kaynak / kurum içi dağıtım uyumluluğu göz önünde bulundurulmalıdır; kapalı kaynak ticari dağıtım gerekirse `pypdfium2` (Apache-2.0 / BSD-3-Clause) adaptörü ile değiştirilebilir şekilde soyutlanmıştır. |
| Sentetik PDF Üretimi | `reportlab` | BSD-3-Clause | Yalnızca test ve sentetik mini-corpus üretimi (`dev`) |
| Yapılandırılmış Ayrıştırma | `docling`, `docling-core` | MIT (Kod) | Layout ve tablo ayrıştırma; alt model ağırlık lisansları ayrıca aşağıda listelenmiştir |
| Vektör Arama | `qdrant/qdrant`, `qdrant-client` | Apache-2.0 | Dense + Sparse/BM25 + Keyword filtreleme |
| GPU Orkestrasyonu | `gpuflow` (`v0.3.0`) | Apache-2.0 | Yerel VRAM/RAM bütçeli DAG yürütümü |
| Konteyner Veritabanı | `postgres:16-alpine` | PostgreSQL License | Metadata, iş kuyruğu, ACL ve snapshot durumu |

> **Mimari Not (`PyMuPDF` Lisans İzolasyonu):** `PyMuPDF` çağrıları yalnızca `docflow.parsing.pdf_backend` arkasında tutulur. Apache-2.0 saf dağıtım gerektiğinde `pypdf` (BSD-3-Clause) + `pypdfium2` (Apache-2.0) arka ucuna tek adaptörle geçiş yapılabilir.

## 2. Değerlendirilen / Opsiyonel Modeller ve Veri Setleri

| Kategori | Model / Veri Seti | Lisans | Durum |
|---|---|---|---|
| Yerel Dil Modeli (Ollama) | `gemma4:e4b-it-qat` | Gemma Terms of Use | Yerel önbellekte mevcut; opsiyonel iddia üretimi |
| Yerel Görsel-Dil Modeli (Ollama) | `qwen3-vl:8b-instruct` | Apache-2.0 | Yerel önbellekte mevcut; M4 VLM escalation adayı |
| Çok Dilli Embedding Modeli (M2 Aktif) | `intfloat/multilingual-e5-small` | MIT | M2 canlı Qdrant yoğun arama ve E2 deneylerinde doğrulandı (384 boyut, GPU/CPU) |
| Çok Dilli Cross-Encoder Reranker (M2 Aktif) | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | MIT / Apache-2.0 | M2 uygun aday havuzu içi yeniden sıralayıcı (E2 deneyinde doğrulandı) |
| Docling Layout / TableFormer + RapidOCR | `ds4sd/docling-models`, `rapidocr-onnxruntime` | Apache-2.0 | M2 taranmış ve karmaşık PDF tablo/OCR ayrıştırıcısı (`docling 2.156.0`) |
| MinerU (Kapsam Dışı / Karşılaştırma) | `opendatalab/MinerU` | AGPL-3.0 / Ek model koşulları | Varsayılan yığına dahil **edilmedi** |
| Sentetik Mini-Corpus (`fixtures/`) | Özgün DocFlow sentetik teknik belgeleri | Apache-2.0 / CC0 | Tamamen sentetik, gerçek şirket verisi içermez |
