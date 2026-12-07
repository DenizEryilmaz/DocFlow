"""File security validation: magic bytes, size/page/pixel bounds, path safety, and active PDF content checks."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image
from pypdf import PdfReader

AllowedMime = Literal["application/pdf", "image/png", "image/jpeg"]

PDF_MAGIC = b"%PDF-"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._\- ()\[\]çğıöşüÇĞİÖŞÜ]{1,200}$")
FORBIDDEN_PDF_TOKENS = (b"/JavaScript", b"/JS", b"/Launch", b"/RichMedia", b"/XFA")


class FileSecurityError(ValueError):
    """Raised when an uploaded file fails security validation."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SecurityLimits:
    max_file_bytes: int = 50 * 1024 * 1024  # 50 MB
    max_pdf_pages: int = 500
    max_image_pixels: int = 40_000_000  # 40 MP anti-decompression-bomb
    max_image_dimension: int = 12_000


@dataclass(frozen=True)
class ValidatedUpload:
    safe_filename: str
    mime_type: AllowedMime
    page_count: int
    byte_size: int


def sanitize_filename(filename: str) -> str:
    if not filename or "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise FileSecurityError("INVALID_FILENAME", "Geçersiz veya güvensiz dosya adı.")
    name = filename.strip()
    if name.startswith(".") or not SAFE_FILENAME_RE.match(name):
        raise FileSecurityError("INVALID_FILENAME", "Dosya adı izin verilmeyen karakterler içeriyor.")
    return name


def assert_not_symlink(path: Path) -> None:
    if path.is_symlink():
        raise FileSecurityError("SYMLINK_FORBIDDEN", "Sembolik bağlantılara izin verilmez.")


def detect_mime_from_magic(data: bytes) -> AllowedMime:
    if data.startswith(PDF_MAGIC):
        return "application/pdf"
    if data.startswith(PNG_MAGIC):
        return "image/png"
    if data.startswith(JPEG_MAGIC):
        return "image/jpeg"
    raise FileSecurityError(
        "UNSUPPORTED_MAGIC_BYTES",
        "Yalnızca gerçek PDF, PNG ve JPEG dosyaları kabul edilir.",
    )


def validate_upload_bytes(
    data: bytes,
    filename: str,
    *,
    declared_mime: str | None = None,
    limits: SecurityLimits = SecurityLimits(),
) -> ValidatedUpload:
    """Perform strict magic-byte, size, structure, decompression-bomb, and active-PDF checks."""
    safe_name = sanitize_filename(filename)
    if len(data) == 0:
        raise FileSecurityError("EMPTY_FILE", "Boş dosya yüklenemez.")
    if len(data) > limits.max_file_bytes:
        raise FileSecurityError("FILE_TOO_LARGE", f"Dosya boyutu sınırı ({limits.max_file_bytes} bayt) aşıldı.")

    detected_mime = detect_mime_from_magic(data)
    if declared_mime and declared_mime != detected_mime:
        raise FileSecurityError(
            "MIME_MISMATCH",
            f"Bildirilen MIME türü ({declared_mime}) dosya imzasıyla ({detected_mime}) uyuşmuyor.",
        )

    if detected_mime == "application/pdf":
        for token in FORBIDDEN_PDF_TOKENS:
            if token in data:
                raise FileSecurityError(
                    "ACTIVE_PDF_CONTENT",
                    f"Çalıştırılabilir veya aktif PDF içeriği ({token.decode('ascii')}) reddedildi.",
                )
        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
            if reader.is_encrypted:
                raise FileSecurityError("ENCRYPTED_PDF", "Şifreli PDF dosyaları işlenemez.")
            page_count = len(reader.pages)
        except FileSecurityError:
            raise
        except Exception as exc:
            raise FileSecurityError("CORRUPT_PDF", f"PDF yapısı doğrulanamadı: {type(exc).__name__}") from exc

        if page_count < 1:
            raise FileSecurityError("EMPTY_PDF", "PDF en az bir sayfa içermelidir.")
        if page_count > limits.max_pdf_pages:
            raise FileSecurityError("TOO_MANY_PAGES", f"Sayfa sınırı ({limits.max_pdf_pages}) aşıldı.")

        return ValidatedUpload(
            safe_filename=safe_name,
            mime_type=detected_mime,
            page_count=page_count,
            byte_size=len(data),
        )

    # PNG or JPEG validation with decompression-bomb guard
    old_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = limits.max_image_pixels
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise FileSecurityError("INVALID_IMAGE", "Geçersiz görüntü boyutu.")
            if width > limits.max_image_dimension or height > limits.max_image_dimension:
                raise FileSecurityError("IMAGE_DIMENSIONS_EXCEEDED", "Görüntü piksel boyut sınırı aşıldı.")
            if width * height > limits.max_image_pixels:
                raise FileSecurityError("IMAGE_BOMB", "Görüntü piksel sayısı sınırı aşıldı.")
            img.verify()
    except FileSecurityError:
        raise
    except Image.DecompressionBombError as exc:
        raise FileSecurityError("IMAGE_BOMB", "Decompression bomb tespit edildi.") from exc
    except Exception as exc:
        raise FileSecurityError("CORRUPT_IMAGE", f"Görüntü doğrulanamadı: {type(exc).__name__}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_max

    return ValidatedUpload(
        safe_filename=safe_name,
        mime_type=detected_mime,
        page_count=1,
        byte_size=len(data),
    )
