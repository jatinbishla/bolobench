import re
import shutil
import subprocess
from pathlib import Path

import pytest

from bench.results import BQ_SCHEMA

INFRA = Path(__file__).resolve().parent.parent / "infra"
MODULES = ["project_services", "network", "iam", "wif_github", "artifact_registry", "secrets", "storage", "bigquery",
           "gke_autopilot", "cloud_run_gpu", "monitoring", "budget"]


def test_all_modules_present_with_inputs_and_outputs():
    for m in MODULES:
        for f in ("main.tf", "variables.tf", "outputs.tf"):
            assert (INFRA / "modules" / m / f).exists(), f"{m}/{f}"
    assert (INFRA / "envs" / "dev" / "main.tf").exists()


def test_every_module_is_wired_in_dev_env():
    main = (INFRA / "envs" / "dev" / "main.tf").read_text()
    for m in MODULES:
        assert f"modules/{m}" in main, m


def test_bigquery_schema_matches_python_schema():
    tf = (INFRA / "modules" / "bigquery" / "main.tf").read_text()
    cols = re.findall(r'name = "(\w+)", type = "(\w+)"', tf)
    assert cols == [(n, t) for n, t in BQ_SCHEMA]


def test_no_long_lived_keys_or_hardcoded_project_in_terraform():
    for f in INFRA.rglob("*.tf"):
        txt = f.read_text()
        assert "google_service_account_key" not in txt, f
        assert not re.search(r'project\s*=\s*"[a-z][a-z0-9-]{4,}"', txt), f"hard-coded project in {f}"


def test_wif_is_restricted_to_one_repository():
    txt = (INFRA / "modules" / "wif_github" / "main.tf").read_text()
    assert "attribute_condition" in txt and "assertion.repository ==" in txt


def test_tfvars_example_has_no_real_values():
    t = (INFRA / "envs" / "dev" / "terraform.tfvars.example").read_text()
    assert "your-gcp-project-id" in t


@pytest.mark.skipif(shutil.which("tofu") is None and shutil.which("terraform") is None, reason="no terraform/tofu")
def test_terraform_fmt_check():
    exe = shutil.which("terraform") or shutil.which("tofu")
    r = subprocess.run([exe, "fmt", "-check", "-recursive", str(INFRA)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
