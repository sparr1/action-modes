"""Offline checks of the official TD-MPC2 weight inventory and download lifecycle."""
import hashlib
import io
import sys

import pytest

from slurm import tdmpc2_weights as weights


def test_pinned_release_inventory():
    tasks = {"dog-stand", "dog-walk", "dog-trot", "dog-run", "humanoid-stand", "humanoid-walk", "humanoid-run"}
    expected = {f"{task}-{replica}.pt" for task in tasks for replica in (1, 2, 3)}
    assert set(weights.MANIFEST) == expected
    assert sum(size for size, _ in weights.MANIFEST.values()) == 679374666
    assert len({bytes.fromhex(sha) for _, sha in weights.MANIFEST.values() if len(sha) == 64}) == 21
    assert weights.MANIFEST["humanoid-walk-1.pt"] == (
        31981474, "209a5342639e0d3bb9751251b314dfaed06fff60ee03f1b89728ab24ca0a5f5c"
    )


@pytest.mark.parametrize("task,replica", [("../dog-run", 1), ("dog-run", 0), ("dog-run", True), ("dog-run", 4)])
def test_reject_unknown_checkpoints(tmp_path, task, replica):
    with pytest.raises(ValueError, match="Unknown"):
        weights.checkpoint_path(tmp_path, task, replica)


@pytest.fixture
def destination(tmp_path, monkeypatch):
    path = tmp_path / "dog-run-1.pt"
    monkeypatch.setitem(weights.MANIFEST, path.name, (6, hashlib.sha256(b"abcdef").hexdigest()))
    monkeypatch.setattr(weights, "urlopen", lambda *a, **kw: pytest.fail("Unexpected network access"))
    return path


def response(data, status=200, content_range=None):
    stream = io.BytesIO(data)
    stream.status = status
    stream.headers = {"Content-Range": content_range}
    return stream


def test_local_check_does_not_download_or_replace(destination):
    with pytest.raises(FileNotFoundError):
        weights.checkpoint_path(destination.parent, "dog-run", 1)
    destination.write_bytes(b"wrong!")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.download(destination.parent, "dog-run", 1)
    assert destination.read_bytes() == b"wrong!"
    destination.write_bytes(b"abc")
    with pytest.raises(ValueError, match="byte count"):
        weights.checkpoint_path(destination.parent, "dog-run", 1)


@pytest.mark.parametrize("supports_range", [True, False])
def test_resume_after_short_response(destination, monkeypatch, supports_range):
    requests = []

    def fetch(request, timeout):
        assert not destination.exists()
        assert request.full_url == (
            "https://huggingface.co/nicklashansen/tdmpc2/resolve/"
            "8fb2a82efb3bae96941da440128fe1332e4394fd/dmcontrol/dog-run-1.pt"
        )
        requests.append(request.get_header("Range"))
        if len(requests) == 1:
            return response(b"abc")
        if supports_range:
            return response(b"def", 206, "bytes 3-5/6")
        return response(b"abcdef")

    monkeypatch.setattr(weights, "urlopen", fetch)
    with pytest.raises(OSError, match="Incomplete download"):
        weights.download(destination.parent, "dog-run", 1)
    assert not destination.exists()
    assert destination.with_suffix(".pt.part").read_bytes() == b"abc"
    assert weights.download(destination.parent, "dog-run", 1) == destination
    assert destination.read_bytes() == b"abcdef"
    assert not destination.with_suffix(".pt.part").exists()
    assert weights.download(destination.parent, "dog-run", 1) == destination
    assert requests == [None, "bytes=3-"]


@pytest.mark.parametrize("payload", [b"wrong!", b"oversized"])
def test_invalid_response_is_not_published(destination, monkeypatch, payload):
    monkeypatch.setattr(weights, "urlopen", lambda *a, **kw: response(payload))
    with pytest.raises(ValueError):
        weights.download(destination.parent, "dog-run", 1)
    assert not destination.exists()


def test_cli_verify_one_offline(destination, monkeypatch, capsys):
    destination.write_bytes(b"abcdef")
    monkeypatch.setattr(sys, "argv", [
        "tdmpc2_weights.py", "--root", str(destination.parent),
        "--task", "dog-run", "--replica", "1", "--verify-only",
    ])
    weights.main()
    assert capsys.readouterr().out.strip() == f"Verified {destination}"
