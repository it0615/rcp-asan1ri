"""Classify evidence by its accession and owning collection, independently of the visitor's wording."""
from collections.abc import Mapping
from urllib.parse import urlsplit


_LOCAL = {
    "audio": "project_interview",
    "audio_asr": "project_interview",
    "audio_public_excerpt": "project_interview",
    "book": "village_book",
    "book_ocr": "village_book",
    "photo": "photo",
}
_WEB = {"public_catalog", "web", "web_capture"}
_REFERENCE_TYPES = {"heritage_reference", "catalog_or_reference_article", "historical_document"}


def family(row, catalog=None):
    """Return origin, not citation permission. Unreviewed and interviewer spans keep their original policy."""
    kind = row.get("source_kind") or row.get("kind")
    if kind in _LOCAL:
        return _LOCAL[kind]
    if kind not in _WEB:
        return "other"

    catalog = catalog or {}
    source = row.get("source_metadata") or {}
    metadata = catalog.get("metadata") or source
    medium = metadata.get("source_type") if metadata.get("collection") == "external_web" else None
    if medium == "archived_oral_performance":
        return "oral_archive"

    locator = row.get("locator")
    locator = locator if isinstance(locator, Mapping) else {}
    address = (catalog.get("url") or row.get("uri") or source.get("final_url") or
               source.get("url") or locator.get("final_url") or locator.get("url") or locator.get("uri"))
    try:
        url = urlsplit(address or "")
        host = (url.hostname or "").rstrip(".").lower() if url.scheme in {"https", "http"} else ""
    except ValueError:
        return "other"

    # One institute hosts both the oral-literature collection and an encyclopedia.
    if host == "kdp.aks.ac.kr" and url.path.rstrip("/") == "/inde/gubi":
        return "oral_archive"
    if host.endswith(".go.kr"):
        return "public_record"
    if medium in _REFERENCE_TYPES:
        return "reference"
    if host.endswith(".aks.ac.kr") or host in {"aks.ac.kr", "kyudb.snu.ac.kr", "asanhak.or.kr", "www.asanhak.or.kr"}:
        return "reference"
    return "other"
