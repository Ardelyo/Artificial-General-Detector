import hashlib
import json

import pytest

from agd.eval.manifest import ManifestError, load_manifest


def write(tmp_path, rows):
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def row(i, text, label="human", sha=None):
    return {
        "id": str(i),
        "text": text,
        "label": label,
        "domain": "text:en:general",
        "source": "unit",
        "sha256": sha or hashlib.sha256(text.encode()).hexdigest(),
    }


def path_row(i, rel, data, label="human"):
    return {
        "id": str(i),
        "path": rel,
        "label": label,
        "domain": "d",
        "source": "s",
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def test_loads_valid(tmp_path):
    assert len(load_manifest(write(tmp_path, [row(1, "a"), row(2, "b", "ai")]))) == 2


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [row(1, "a", sha="0" * 64)],
        [row(1, "a"), row(1, "b")],
        [row(1, "a", label="maybe")],
        [row(1, "a"), row(2, "a")],  # same content under two ids would leak
    ],
)
def test_fails_loudly(tmp_path, rows):
    with pytest.raises(ManifestError):
        load_manifest(write(tmp_path, rows))


def test_missing_file_fails(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(
        json.dumps(
            {
                "id": "1",
                "path": "nope.txt",
                "label": "human",
                "domain": "d",
                "source": "s",
                "sha256": "0" * 64,
            }
        )
    )
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_missing_manifest_fails(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "absent.jsonl")


def test_malformed_json_reports_line(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(row(1, "a")) + "\n{not json\n")
    with pytest.raises(ManifestError, match="line 2"):
        load_manifest(p)


def test_blank_lines_ignored(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("\n" + json.dumps(row(1, "a")) + "\n\n" + json.dumps(row(2, "b")) + "\n\n")
    assert len(load_manifest(p)) == 2


def test_missing_key_and_both_text_and_path(tmp_path):
    bad = row(1, "a")
    del bad["source"]
    with pytest.raises(ManifestError):
        load_manifest(write(tmp_path, [bad]))
    both = row(1, "a")
    both["path"] = "x.txt"
    with pytest.raises(ManifestError):
        load_manifest(write(tmp_path, [both]))
    neither = row(1, "a")
    del neither["text"]
    with pytest.raises(ManifestError):
        load_manifest(write(tmp_path, [neither]))


def test_wrong_types_rejected(tmp_path):
    bad = row(1, "a")
    bad["id"] = 5
    with pytest.raises(ManifestError):
        load_manifest(write(tmp_path, [bad]))
    p = tmp_path / "m.jsonl"
    p.write_text("[1, 2]")
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_path_items_load_and_verify(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_bytes(b"hello")
    items = load_manifest(write(tmp_path, [path_row(1, "docs/a.txt", b"hello")]))
    assert items[0].text is None
    assert items[0].path == tmp_path / "docs" / "a.txt"
    assert items[0].read_bytes() == b"hello"
    assert items[0].payload() == b"hello"


def test_path_sha_mismatch_fails_and_verify_false_skips(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hello")
    p = write(tmp_path, [path_row(1, "a.txt", b"other")])
    with pytest.raises(ManifestError):
        load_manifest(p)
    assert len(load_manifest(p, verify=False)) == 1


def test_text_payload(tmp_path):
    assert load_manifest(write(tmp_path, [row(1, "abc")]))[0].payload() == "abc"


def test_path_traversal_rejected(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "secret.txt").write_bytes(b"x")
    p = sub / "m.jsonl"
    p.write_text(json.dumps(path_row(1, "../secret.txt", b"x")))
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_absolute_path_rejected(tmp_path):
    target = tmp_path / "a.txt"
    target.write_bytes(b"x")
    p = write(tmp_path, [path_row(1, str(target), b"x")])
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_unicode_line_separators_in_text_roundtrip(tmp_path):
    texts = ["a b", "a\x85b", "a\x0bb", "a\x0cb", "x y"]
    p = tmp_path / "m.jsonl"
    p.write_text(
        "\n".join(json.dumps(row(i, t), ensure_ascii=False) for i, t in enumerate(texts)),
        encoding="utf-8",
    )
    items = load_manifest(p)
    assert [i.text for i in items] == texts
    assert [i.sha256 for i in items] == [hashlib.sha256(t.encode()).hexdigest() for t in texts]


def test_crlf_manifest_loads(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_bytes(
        (json.dumps(row(1, "a")) + "\r\n" + json.dumps(row(2, "b")) + "\r\n").encode("utf-8")
    )
    assert len(load_manifest(p)) == 2


def test_malformed_line_number_ignores_unicode_separators(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(
        json.dumps(row(1, "a b"), ensure_ascii=False)
        + "\n"
        + json.dumps(row(2, "c\x85d"), ensure_ascii=False)
        + "\n{not json\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="line 3"):
        load_manifest(p)
