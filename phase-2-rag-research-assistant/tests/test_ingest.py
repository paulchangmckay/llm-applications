from pipeline.ingest import build_meta


def test_build_meta_records_settings_and_utc_time():
    meta = build_meta(size=1000, overlap=200, n_chunks=358, embedding_model="m")
    assert meta["chunk_size"] == 1000 and meta["overlap"] == 200
    assert meta["n_chunks"] == 358 and meta["embedding_model"] == "m"
    assert meta["built_at"].endswith("+00:00")
