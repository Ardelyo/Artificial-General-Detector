"""Magic-byte modality sniffing. The client-supplied MIME type is never trusted."""

from __future__ import annotations

from agd.core.evidence import Modality

_PREFIXES: tuple[tuple[bytes, Modality], ...] = (
    (b"\x89PNG\r\n\x1a\n", Modality.IMAGE),
    (b"\xff\xd8\xff", Modality.IMAGE),
    (b"GIF87a", Modality.IMAGE),
    (b"GIF89a", Modality.IMAGE),
    (b"ID3", Modality.AUDIO),
    (b"\xff\xfb", Modality.AUDIO),  # MP3 frame sync
    (b"\xff\xf3", Modality.AUDIO),
    (b"\xff\xf2", Modality.AUDIO),
    (b"OggS", Modality.AUDIO),
    (b"fLaC", Modality.AUDIO),
    (b"\x1a\x45\xdf\xa3", Modality.VIDEO),  # WebM / MKV (EBML)
    (b"%PDF-", Modality.DOCUMENT),
)


def sniff_modality(head: bytes) -> Modality:
    """Classify a file from its leading bytes. Total: never raises, short input is UNKNOWN."""
    if head.startswith(b"RIFF"):
        # Bytes 8-12 carry the RIFF form type; any other subtype (e.g. AVI) is unsupported.
        form = head[8:12]
        if form == b"WEBP":
            return Modality.IMAGE
        if form == b"WAVE":
            return Modality.AUDIO
        return Modality.UNKNOWN
    for prefix, modality in _PREFIXES:
        if head.startswith(prefix):
            return modality
    # Limitation: some ftyp files are audio-only (M4A) but are classified as VIDEO.
    if head[4:8] == b"ftyp":
        return Modality.VIDEO
    return Modality.UNKNOWN
