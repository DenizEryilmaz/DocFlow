"""Stage 1 RAG-ready document preparation & versioned package subsystem."""

from .models import (
    PackageChunk,
    PackageElement,
    PackageFileEntry,
    PackageManifest,
    PageRoutingRecord,
    ProblemDetail,
    ProcessingJobRecord,
    ProcessingProfile,
    SourceListResponse,
    SourceRecord,
)
from .service import PackageServiceError, SourcePackageService

__all__ = [
    "PackageChunk",
    "PackageElement",
    "PackageFileEntry",
    "PackageManifest",
    "PackageServiceError",
    "PageRoutingRecord",
    "ProblemDetail",
    "ProcessingJobRecord",
    "ProcessingProfile",
    "SourceListResponse",
    "SourcePackageService",
    "SourceRecord",
]
