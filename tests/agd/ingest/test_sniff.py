import pytest

from agd.core.evidence import Modality
from agd.ingest.sniff import sniff_modality


@pytest.mark.parametrize(
    "head,mod",
    [
        (b"\x89PNG\r\n\x1a\n" + b"0" * 8, Modality.IMAGE),
        (b"\xff\xd8\xff\xe0", Modality.IMAGE),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", Modality.IMAGE),
        (b"GIF89a", Modality.IMAGE),
        (b"GIF87a", Modality.IMAGE),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", Modality.AUDIO),
        (b"ID3\x03", Modality.AUDIO),
        (b"\xff\xfb\x90\x00", Modality.AUDIO),
        (b"\xff\xf3\x90\x00", Modality.AUDIO),
        (b"\xff\xf2\x90\x00", Modality.AUDIO),
        (b"OggS\x00", Modality.AUDIO),
        (b"fLaC", Modality.AUDIO),
        (b"\x00\x00\x00\x18ftypmp42", Modality.VIDEO),
        (b"\x1a\x45\xdf\xa3", Modality.VIDEO),
        (b"%PDF-1.7", Modality.DOCUMENT),
        (b"", Modality.UNKNOWN),
        (b"hello", Modality.UNKNOWN),
    ],
)
def test_sniff(head, mod):
    assert sniff_modality(head) == mod


def test_riff_avi_is_unknown():
    assert sniff_modality(b"RIFF\x00\x00\x00\x00AVI LIST") == Modality.UNKNOWN


@pytest.mark.parametrize(
    "full",
    [
        b"RIFF\x00\x00\x00\x00WEBP",
        b"RIFF\x00\x00\x00\x00WAVE",
        b"\x00\x00\x00\x18ftyp",
    ],
)
def test_truncated_headers_never_raise(full):
    complete = len(full)
    for n in range(13):
        result = sniff_modality(full[:n])
        assert isinstance(result, Modality)
        if n < complete:
            assert result == Modality.UNKNOWN


@pytest.mark.parametrize(
    "head",
    [b"\xff", b"\x89PNG", b"GIF8", b"ID", b"Ogg", b"fLa", b"%PDF", b"\x1a\x45", b"\xff\xd8"],
)
def test_partial_signatures_are_unknown(head):
    assert sniff_modality(head) == Modality.UNKNOWN
