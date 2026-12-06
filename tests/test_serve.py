import yaml
from fastapi.testclient import TestClient

from common.config import load_config
from serve import render
from serve.app import create_app


class FakeBackend:
    model_id = "fake-model"

    def __init__(self, fail=False):
        self.fail = fail

    def transcribe(self, audio: bytes):
        if self.fail:
            raise RuntimeError("boom")
        return "kal meeting hai", 2.5


def client(backend=None, **kw):
    return TestClient(create_app(backend or FakeBackend(), **kw))


def test_health_and_ready():
    c = client()
    assert c.get("/healthz").json() == {"status": "ok"}
    r = c.get("/readyz")
    assert r.status_code == 200 and r.json()["model"] == "fake-model"


def test_not_ready_without_model():
    app = create_app(None)  # startup not triggered by plain TestClient (no context manager)
    c = TestClient(app)
    assert c.get("/readyz").status_code == 503
    assert c.post("/transcribe", files={"file": ("a.wav", b"x")}).status_code == 503


def test_transcribe_returns_text_and_timing():
    c = client()
    r = c.post("/transcribe", files={"file": ("a.wav", b"RIFFxxxx", "audio/wav")})
    body = r.json()
    assert r.status_code == 200
    assert body["text"] == "kal meeting hai" and body["duration_s"] == 2.5 and body["model"] == "fake-model"
    assert body["latency_ms"] >= 0


def test_empty_and_oversized_rejected():
    c = client(max_audio_mb=0.001)
    assert c.post("/transcribe", files={"file": ("a.wav", b"")}).status_code == 400
    assert c.post("/transcribe", files={"file": ("a.wav", b"x" * 5000)}).status_code == 413


def test_backend_error_is_500_and_counted():
    c = client(FakeBackend(fail=True))
    assert c.post("/transcribe", files={"file": ("a.wav", b"abc")}).status_code == 500
    text = c.get("/metrics").text
    assert 'bolobench_errors_total{model="fake-model"} 1' in text
    assert 'bolobench_requests_total{model="fake-model"} 1' in text
    assert 'bolobench_inflight_requests{model="fake-model"} 0' in text


def test_metrics_histogram_and_audio_seconds():
    c = client()
    for _ in range(3):
        c.post("/transcribe", files={"file": ("a.wav", b"abc")})
    text = c.get("/metrics").text
    assert 'bolobench_requests_total{model="fake-model"} 3' in text
    assert 'bolobench_audio_seconds_total{model="fake-model"} 7.500' in text
    assert 'le="+Inf"} 3' in text and "bolobench_request_latency_seconds_count" in text


def test_k8s_and_cloudrun_manifests_render_and_parse():
    cfg = load_config()
    vals = render.default_values(cfg)
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "serve"
    for f in [*sorted((root / "k8s").glob("*.yaml")), root / "cloudrun" / "service.yaml"]:
        docs = list(yaml.safe_load_all(render.render(f.read_text(), vals)))
        assert docs and all(d.get("kind") for d in docs), f


def test_l4_gpu_requests_follow_autopilot_rules():
    from pathlib import Path

    f = Path(__file__).resolve().parent.parent / "serve" / "k8s" / "deployment.yaml"
    for d in yaml.safe_load_all(render.render(f.read_text(), render.default_values(load_config()))):
        spec = d["spec"]["template"]["spec"]
        assert spec["nodeSelector"]["cloud.google.com/gke-accelerator"] == "nvidia-l4"
        assert spec["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == 1


def test_cloud_run_gpu_config_follows_docs():
    from pathlib import Path

    f = Path(__file__).resolve().parent.parent / "serve" / "cloudrun" / "service.yaml"
    d = yaml.safe_load(render.render(f.read_text(), render.default_values(load_config())))
    t = d["spec"]["template"]
    assert t["spec"]["nodeSelector"]["run.googleapis.com/accelerator"] == "nvidia-l4"
    assert t["metadata"]["annotations"]["run.googleapis.com/cpu-throttling"] == "false"
    assert t["metadata"]["annotations"]["autoscaling.knative.dev/minScale"] == "0"
    lim = t["spec"]["containers"][0]["resources"]["limits"]
    assert lim["nvidia.com/gpu"] == "1" and int(lim["cpu"]) >= 4


def test_render_errors_on_unresolved_placeholder():
    import pytest

    with pytest.raises(KeyError):
        render.render("x: ${NOPE}", {})


def test_model_header_on_success_and_error():
    c = client()
    assert c.get("/healthz").headers["x-model-id"] == "fake-model"
    c2 = client(FakeBackend(fail=True))
    assert c2.post("/transcribe", files={"file": ("a.wav", b"abc")}).headers["x-model-id"] == "fake-model"


def test_chaos_error_rate_injects_500s(monkeypatch):
    monkeypatch.setenv("CHAOS_ERROR_RATE", "1")
    c = client()
    r = c.post("/transcribe", files={"file": ("a.wav", b"abc")})
    assert r.status_code == 500
    assert 'bolobench_errors_total{model="fake-model"} 1' in c.get("/metrics").text


def test_fetch_model_downloads_prefix(monkeypatch, tmp_path):
    import sys
    import types

    from serve.app import fetch_model

    class Blob:
        def __init__(self, name):
            self.name = name

        def download_to_filename(self, path):
            open(path, "w").write(self.name)

    class Client:
        def list_blobs(self, bucket, prefix):
            assert (bucket, prefix) == ("b", "m/int8/")
            return [Blob("m/int8/"), Blob("m/int8/model.bin"), Blob("m/int8/sub/vocab.json")]

    mod = types.ModuleType("google.cloud.storage")
    mod.Client = Client
    pkg = types.ModuleType("google.cloud")
    pkg.storage = mod
    monkeypatch.setitem(sys.modules, "google.cloud", pkg)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", mod)
    assert fetch_model("gs://b/m/int8", str(tmp_path / "d")) == 2
    assert (tmp_path / "d" / "sub" / "vocab.json").exists()
