# DocFlow Güvenlik Modeli ve Kontrolleri

Bu belge DocFlow'un çok kiracılı (multi-tenant) erişim kontrolü, yükleme güvenliği, veri sınıflandırma ve kalıcı silme kurallarını tanımlar.

## 1. Güvenilmeyen Girdi ve Dosya Güvenliği (`security/upload_guard.py`)
- **Magic-Byte Doğrulaması:** Dosya uzantısına veya `Content-Type` başlığına güvenilmez; yalnızca gerçek `%PDF-`, PNG (`\x89PNG\r\n\x1a\n`) ve JPEG (`\xff\xd8\xff`) bayt dizileri kabul edilir.
- **Aktif PDF İçeriği Engeli:** `/JavaScript`, `/JS`, `/Launch`, `/RichMedia` ve `/XFA` içeren PDF dosyaları ayrıştırıcıya girmeden `422 ACTIVE_PDF_CONTENT` ile reddedilir. Şifreli PDF'ler `ENCRYPTED_PDF` ile reddedilir.
- **Kaynak Sınırları ve Görüntü Bombası Koruması:** Maksimum dosya boyutu (`50 MB`), maksimum sayfa sayısı (`500`) ve maksimum görüntü pikseli (`40 MP`, `12000x12000`) sınırları uygulanır.
- **Dosya Sistemi İzolasyonu (`ingestion/store.py`):** Yol geçişi (`..`, `/`, `\`) ve sembolik bağlantılar (`symlink`) reddedilir. Kaynak dosyalar geçici dosyaya yazılıp `os.fsync` ve `os.replace` ile atomik kaydedilir; her okumada SHA-256 bütünlüğü yeniden doğrulanır.

## 2. Kiracı İzolasyonu ve Rol Tabanlı Erişim (`domain/acl.py`)
- Çağrıcı kimliği (`Principal`) hiçbir zaman istek gövdesinden okunmaz (`extra="forbid"`); sunucu tarafında kimlik doğrulama katmanından türetilir.
- ACL denetimi hem arama/yanıt (`POST /v1/search`, `/v1/answer`, `/v1/compare`) hem de doğrudan kaynak uç noktalarında (`GET /v1/evidence/{id}`, `GET /v1/revisions/{id}/pages/{page}`) zorunludur.
- Doğrudan kanıt okumalarında ayrıca ilgili `ingestion_run_id` kaydının kiracının **aktif yayınlanmış snapshot** kümesinde yer aldığı doğrulanır.

## 3. Bulut Veri Çıkış Kapısı (`assert_cloud_egress_allowed`)
- Varsayılan çalışma modu tamamen çevrimdışıdır (`cloud_opt_in=False`).
- `cloud_opt_in=True` istense dahi ilgili belge ailelerinden herhangi birinin `data_classification` değeri `internal` veya `confidential` ise istek dış sağlayıcıya çıkmadan `403 CLOUD_EGRESS_BLOCKED` ile durdurulur. Yalnızca `public` ve `synthetic` sınıflandırılmış veriler bulut adaptörüne iletilebilir.

## 4. Kalıcı Silme Garantisi (`delete_revision` / `delete_family`)
Bir revizyon veya belge ailesi silindiğinde dört katman birlikte temizlenir:
1. SQL tablolarından (`document_revisions`, `ingestion_runs`, `evidence_elements`, `revision_status_events`, `ingestion_jobs`) silinir ve bu revizyonu içermeyen yeni bir aktif `IndexSnapshot` yayınlanır.
2. Vektör/arama indeksindeki (`HybridSearchIndex`) tüm karşılıkları silinir.
3. Disk üzerindeki kaynak ikili dosya ve üretilmiş sayfa önizleme PNG dosyaları kalıcı olarak kaldırılır.
4. Kiracıya ait yanıt önbelleği (`_answer_cache`) geçersiz kılınır.
