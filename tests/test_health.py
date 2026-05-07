from papersight.health import _model_exists


def test_model_exists_exact_match() -> None:
    assert _model_exists("gemma4:e4b", ["gemma4:e4b", "nomic-embed-text"])


def test_model_exists_latest_fallback() -> None:
    assert _model_exists("nomic-embed-text", ["nomic-embed-text:latest"])


def test_model_not_exists() -> None:
    assert not _model_exists("gemma4:e4b", ["gemma4:latest"])

