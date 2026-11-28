"""Builds and runs the full Mini GPU Inference Engine on a Modal GPU container
(real NVIDIA hardware, no local GPU needed), then pulls the correctness +
benchmark results back to this machine.

This runs the exact same CMake build + CTest + python training/correctness +
benchmark pipeline described in README.md, just on a rented container instead
of your own machine.

One-time setup (you do this yourself -- it needs your own browser login):
    pip install modal
    modal setup                 # opens a browser to link a free Modal account
                                 # (Starter plan: $30/month free compute credit,
                                 # no card required to start -- see modal.com/pricing)

Usage:
    modal run scripts/modal_run.py

Output:
    modal_results.zip in the project root. Unzip it to refresh data/ and
    results/ with what actually ran on a real GPU:
        unzip -o modal_results.zip
"""
import io
import zipfile
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REMOTE_ROOT = "/root/project"
BUILD_DIR = "build_modal"  # distinct from any local ./build (different platform/compiler)

# T4 is the cheapest GPU Modal offers and is plenty for this project; edit the
# string below (e.g. "A10G", "A100") if you want a bigger one.
GPU_TYPE = "T4"

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("cmake", "build-essential", "git")
    .pip_install("torch", "numpy", "pandas", "matplotlib")
    .add_local_dir(
        str(PROJECT_ROOT),
        remote_path=REMOTE_ROOT,
        ignore=["build", "build_modal", ".git", "__pycache__", "data/*.bin", "data/*.npy",
                "results/*.csv", "results/*.png"],
    )
)

app = modal.App("mini-gpu-inference-engine")


@app.function(gpu=GPU_TYPE, image=image, timeout=30 * 60)
def build_and_run() -> bytes:
    import subprocess

    def run(cmd, cwd=None):
        print(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, cwd=cwd, check=True)

    root = REMOTE_ROOT

    print("== GPU / toolchain info ==")
    run(["nvcc", "--version"])
    run(["nvidia-smi"])

    print("== configuring + building (CMake should now find nvcc) ==")
    run(["cmake", "-S", ".", "-B", BUILD_DIR, "-DCMAKE_BUILD_TYPE=Release"], cwd=root)
    run(["cmake", "--build", BUILD_DIR, "-j"], cwd=root)

    print("== CTest (CPU reference correctness) ==")
    run(["ctest", "--test-dir", BUILD_DIR, "--output-on-failure"], cwd=root)

    print("== training the reference model ==")
    run(["python3", "train_reference_model.py", "--epochs", "5", "--out", "../data/model_weights.bin"],
        cwd=f"{root}/python")
    run(["python3", "generate_test_vectors.py"], cwd=f"{root}/python")

    print("== correctness check: CUDA engine output vs. PyTorch reference ==")
    run([f"./{BUILD_DIR}/bin/run_inference", "data/model_weights.bin", "32",
         "data/test_vectors_actual.bin", "data/test_vectors_input.bin"], cwd=root)
    run(["python3", "python/compare_correctness.py",
         "--expected", "data/test_vectors_expected.npy",
         "--actual", "data/test_vectors_actual.bin"], cwd=root)

    print("== benchmarks (CPU vs GPU, naive/tiled/optimized, batching, streams) ==")
    run(["bash", "scripts/run_all_benchmarks.sh", BUILD_DIR], cwd=root)
    run(["python3", "benchmarks/plot_results.py"], cwd=root)

    print("== packaging results ==")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in ("results", "data"):
            d = Path(root) / sub
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.is_file() and p.name != ".gitkeep":
                    zf.write(p, arcname=str(p.relative_to(root)))
    return buf.getvalue()


@app.local_entrypoint()
def main():
    print(f"Launching build + correctness check + benchmarks on a Modal {GPU_TYPE} container...")
    data = build_and_run.remote()
    out_path = PROJECT_ROOT / "modal_results.zip"
    out_path.write_bytes(data)
    print(f"Done. Wrote {out_path}. Run `unzip -o modal_results.zip` in the project root "
          f"to refresh data/ and results/ with what actually ran on the GPU.")
