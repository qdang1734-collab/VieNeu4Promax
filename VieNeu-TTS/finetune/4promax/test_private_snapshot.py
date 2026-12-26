import pytest
from private_snapshot import save_snapshot, restore_snapshot
from import_recordings import ingest_recordings


def test_private_restore(tmp_path):
    src, dest = tmp_path/"data", tmp_path/"drive"
    src.mkdir()
    (src/"queue.json").write_text("[]")
    save_snapshot(src, dest)
    with pytest.raises(FileExistsError):
        restore_snapshot(dest, src)
    (src/"queue.json").unlink()
    restore_snapshot(dest, src)
    assert (src/"queue.json").read_text() == "[]"
    (src/"queue.json").unlink()
    next(dest.glob("*/queue.json")).write_text("changed")
    with pytest.raises(ValueError, match="corrupted"):
        restore_snapshot(dest, src)
    assert not (src/"queue.json").exists()


@pytest.mark.parametrize("name", ["decisions.json", "release.json"])
def test_ingest_refuses_reviewed(tmp_path, name):
    (tmp_path/name).write_text("{}")
    with pytest.raises(ValueError, match="frozen"):
        ingest_recordings([], data_dir=tmp_path, resume=True)


def test_resume_config_changed(tmp_path):
    (tmp_path/"ingest_state.json").write_text('{"contract":{}}')
    src = tmp_path/"example.wav"
    src.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="settings"):
        ingest_recordings([src], data_dir=tmp_path, resume=True, chunk_sec=42)
