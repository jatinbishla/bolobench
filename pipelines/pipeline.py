"""Vertex AI Pipeline (KFP v2): train -> benchmark -> gate -> register -> canary.

Components are container components that run the repo's own CLIs inside one image, so no repo code is imported at
compile time and every step is reproducible with `python -m ...` locally.

    python -m pipelines.pipeline --compile build/pipeline.json     # compile only (no cloud call)
    python -m pipelines.pipeline --submit --execute ...             # submit (needs gcloud auth; cost-guarded)

Cost guard: submitting estimates GPU hours x configured L4 price and refuses above the limit without --approve.
"""


import argparse
from pathlib import Path

from kfp import compiler, dsl

from common import costguard
from common.config import get, load_config


def make_pipeline(image: str, serve_image: str):
    """Build the pipeline function. KFP needs a literal container image per component, so the images are baked in at
    compile time (from config.yaml) rather than passed as runtime parameters."""

    @dsl.container_component
    def train_op(train_manifest: str, hours: float, output_dir: str):
        return dsl.ContainerSpec(image=image, command=["python", "-m", "train.lora_whisper"],
                                 args=["--manifest", train_manifest, "--hours", hours, "--output", output_dir])

    @dsl.container_component
    def export_op(adapter_dir: str, output_dir: str):
        return dsl.ContainerSpec(image=image, command=["python", "-m", "train.export_int8"],
                                 args=["--adapter", adapter_dir, "--output", output_dir, "--execute"])

    @dsl.container_component
    def bench_op(manifest: str, endpoint: str, out_dir: str):
        return dsl.ContainerSpec(image=image, command=["python", "-m", "bench.run"],
                                 args=["--manifest", manifest, "--runners", "finetuned", "--out", out_dir])

    @dsl.container_component
    def gate_op(candidate_dir: str, baseline_dir: str):
        return dsl.ContainerSpec(image=image, command=["python", "-m", "pipelines.gate"],
                                 args=["--candidate", candidate_dir, "--baseline", baseline_dir])

    @dsl.container_component
    def register_op(model_dir: str, version: str):
        return dsl.ContainerSpec(image=image, command=["python", "-m", "pipelines.register"],
                                 args=["--model-dir", model_dir, "--version", version, "--image", serve_image, "--execute"])

    @dsl.container_component
    def canary_op(namespace: str):
        return dsl.ContainerSpec(image=image, command=["python", "-m", "serve.canary"],
                                 args=["rollout", "--namespace", namespace, "--execute"])

    @dsl.pipeline(name="bolobench-train-bench-gate-canary",
                  description="LoRA fine-tune Whisper-small, int8 export, benchmark, gate, register, canary")
    def bolobench_pipeline(train_manifest: str, bench_manifest: str, bucket: str, version: str, endpoint: str,
                           baseline_dir: str, hours: float = 20.0, namespace: str = "bolobench"):
        root = f"gs://{bucket}/runs/{version}"
        train = train_op(train_manifest=train_manifest, hours=hours, output_dir=f"{root}/adapter")
        train.set_accelerator_type("NVIDIA_L4").set_accelerator_limit(1).set_cpu_limit("8").set_memory_limit("32G")
        export = export_op(adapter_dir=f"{root}/adapter", output_dir=f"{root}/model-int8")
        export.after(train)
        bench = bench_op(manifest=bench_manifest, endpoint=endpoint, out_dir=f"{root}/results")
        bench.after(export)
        gate = gate_op(candidate_dir=f"{root}/results", baseline_dir=baseline_dir)
        gate.after(bench)
        reg = register_op(model_dir=f"{root}/model-int8", version=version)
        reg.after(gate)  # a failed gate fails the component and the run stops here
        canary = canary_op(namespace=namespace)
        canary.after(reg)

    return bolobench_pipeline


def image_refs(cfg: dict) -> tuple[str, str]:
    project, region = get(cfg, "gcp.project"), get(cfg, "gcp.region")
    base = f"{region}-docker.pkg.dev/{project}/{get(cfg, 'artifact_registry.repo')}"
    return f"{base}/train:latest", f"{base}/serve:latest"


def compile_pipeline(path: str | Path, cfg: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img, serve_img = image_refs(cfg or load_config())
    compiler.Compiler().compile(pipeline_func=make_pipeline(img, serve_img), package_path=str(path))
    return path


def estimate_pipeline_cost(cfg: dict, hours_of_audio: float) -> costguard.CostEstimate:
    # Rough rule used only for the guard: 1 GPU-hour of L4 per 10 h of training audio per epoch x 3 epochs, plus 1 h of bench.
    gpu_h = hours_of_audio / 10.0 * 3 + 1.0
    usd = costguard.gpu_hours_cost(gpu_h, get(cfg, "prices.vertex_l4_usd_per_hour"))
    return costguard.CostEstimate("Vertex pipeline run", usd, [f"~{gpu_h:.1f} L4 GPU-hours (rough guard heuristic, not a quote)"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compile", default=None, metavar="PATH")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--execute", action="store_true", help="actually call Vertex (otherwise print the plan)")
    ap.add_argument("--hours", type=float, default=20.0)
    ap.add_argument("--version", default="dev")
    ap.add_argument("--config", default=None)
    costguard.add_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)
    template = compile_pipeline(a.compile or "build/pipeline.json", cfg)
    print(f"compiled {template}")
    if a.submit:
        costguard.enforce(estimate_pipeline_cost(cfg, a.hours), a.approve, get(cfg, "cost.max_usd_without_approve"))
        project, region = get(cfg, "gcp.project"), get(cfg, "gcp.region")
        params = {"train_manifest": f"gs://{get(cfg, 'buckets.data')}/manifests/manifest.jsonl",
                  "bench_manifest": f"gs://{get(cfg, 'buckets.data')}/manifests/manifest.jsonl",
                  "bucket": get(cfg, "buckets.models"), "version": a.version,
                  "endpoint": get(cfg, "models.finetuned.endpoint"),
                  "baseline_dir": f"gs://{get(cfg, 'buckets.results')}/baseline", "hours": a.hours}
        if not a.execute:
            print("dry run: would submit", params)
            return
        from common.cloud import VertexClient

        print(VertexClient(project, region, get(cfg, "buckets.models")).submit_pipeline(
            f"bolobench-{a.version}", str(template), params))


if __name__ == "__main__":
    main()
