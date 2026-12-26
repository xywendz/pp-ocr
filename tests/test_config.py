import os

from app.config import Settings, _sanitize_ort_thread_env


def test_ort_thread_settings_default_and_coerce_negative():
    settings = Settings()
    assert settings.ort_intra_op_num_threads == 0
    assert settings.ort_inter_op_num_threads == 0

    coerced = Settings(ort_intra_op_num_threads=-1, ort_inter_op_num_threads=-5)
    assert coerced.ort_intra_op_num_threads == 0
    assert coerced.ort_inter_op_num_threads == 0


def test_sanitize_ort_thread_env(monkeypatch):
    monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", "-1")
    monkeypatch.setenv("ORT_INTER_OP_NUM_THREADS", "2")
    _sanitize_ort_thread_env()
    assert os.environ["ORT_INTRA_OP_NUM_THREADS"] == "0"
    assert os.environ["ORT_INTER_OP_NUM_THREADS"] == "2"


def test_models_load_after_sanitizing_negative_ort_env(monkeypatch):
    from app.services.model_manager import ModelManager

    monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", "-1")
    monkeypatch.setenv("ORT_INTER_OP_NUM_THREADS", "-1")
    _sanitize_ort_thread_env()
    manager = ModelManager(Settings(strict_model_load=True))
    manager.load()
    assert manager.ready
