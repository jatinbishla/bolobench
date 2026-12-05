import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["setup", "test", "lint", "data", "degrade", "bench", "train-colab", "train-vertex", "export-int8", "pipeline",
           "deploy", "serve-local", "loadtest", "leaderboard", "report"]


def test_makefile_has_all_targets():
    for t in TARGETS:
        r = subprocess.run(["make", "-n", t, "ADAPTER=a", "OUT=o"], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, f"make {t}: {r.stderr}"


def test_workflows_are_valid_yaml_and_use_wif_not_keys():
    for name in ("ci", "bench", "deploy"):
        text = (ROOT / ".github" / "workflows" / f"{name}.yml").read_text()
        doc = yaml.safe_load(text)
        assert doc["jobs"]
        assert "credentials_json" not in text
    for name in ("bench", "deploy"):
        text = (ROOT / ".github" / "workflows" / f"{name}.yml").read_text()
        assert "google-github-actions/auth" in text and "id-token: write" in text
    assert "ruff check" in (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "make bench" in (ROOT / ".github" / "workflows" / "bench.yml").read_text()


def test_license_apache_and_gitignore_covers_secrets_audio_weights():
    assert "Apache License" in (ROOT / "LICENSE").read_text()
    gi = (ROOT / ".gitignore").read_text()
    for pat in (".venv", ".env", "*.wav", "*.safetensors", "*.key", "data/heldout/"):
        assert pat in gi


def test_readme_findings_block_and_report_are_placeholders_until_results_exist():
    readme = (ROOT / "README.md").read_text()
    block = readme.split("<!-- FINDINGS:START -->")[1].split("<!-- FINDINGS:END -->")[0]
    if not [p for p in (ROOT / "results").rglob("*.json") if "_offline" not in p.parts]:
        assert block.count("pending first run") == 5
        assert "pending first run" in (ROOT / "REPORT.md").read_text()
