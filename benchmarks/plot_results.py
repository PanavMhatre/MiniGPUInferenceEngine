"""Turns the CSV files produced by bench_cpu / bench_matmul / bench_inference
into charts:
  - GFLOPS vs. matrix size for naive/tiled/optimized CUDA kernels
  - CPU-vs-GPU speedup vs. matrix size
  - Inference latency/throughput vs. batch size
  - Throughput scaling vs. number of concurrent CUDA streams

Run scripts/run_all_benchmarks.sh first to populate results/*.csv, then:
    python benchmarks/plot_results.py
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def plot_matmul(results_dir: str, out_dir: str):
    gpu_path = os.path.join(results_dir, "gpu_matmul.csv")
    if not os.path.exists(gpu_path):
        print(f"skip: {gpu_path} not found (build/run bench_matmul on a CUDA GPU first)")
        return
    gpu = pd.read_csv(gpu_path)

    fig, ax = plt.subplots()
    for kernel, group in gpu.groupby("kernel"):
        ax.plot(group["size"], group["gflops"], marker="o", label=kernel)
    ax.set_xlabel("matrix size (N x N)")
    ax.set_ylabel("GFLOPS")
    ax.set_title("CUDA matmul kernel performance")
    ax.legend()
    fig.savefig(os.path.join(out_dir, "matmul_gflops.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    cpu_path = os.path.join(results_dir, "cpu_matmul.csv")
    if os.path.exists(cpu_path):
        cpu = pd.read_csv(cpu_path)
        optimized = gpu[gpu.kernel == "optimized"][["size", "ms"]]
        merged = pd.merge(cpu[["size", "ms"]], optimized, on="size", suffixes=("_cpu", "_gpu_optimized"))
        merged["speedup"] = merged["ms_cpu"] / merged["ms_gpu_optimized"]

        fig, ax = plt.subplots()
        ax.plot(merged["size"], merged["speedup"], marker="o")
        ax.set_xlabel("matrix size (N x N)")
        ax.set_ylabel("CPU time / optimized-GPU time")
        ax.set_title("CPU vs. GPU speedup")
        fig.savefig(os.path.join(out_dir, "cpu_vs_gpu_speedup.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_inference(results_dir: str, out_dir: str):
    latency_path = os.path.join(results_dir, "latency_vs_batch.csv")
    if os.path.exists(latency_path):
        df = pd.read_csv(latency_path)
        fig, ax1 = plt.subplots()
        ax1.plot(df["batch"], df["total_ms"], marker="o", color="tab:blue")
        ax1.set_xlabel("batch size")
        ax1.set_ylabel("latency (ms)", color="tab:blue")
        ax1.set_xscale("log", base=2)

        ax2 = ax1.twinx()
        ax2.plot(df["batch"], df["throughput_samples_per_sec"], marker="s", color="tab:red")
        ax2.set_ylabel("throughput (samples/sec)", color="tab:red")

        fig.suptitle("Inference latency and throughput vs. batch size")
        fig.savefig(os.path.join(out_dir, "latency_vs_batch.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        print(f"skip: {latency_path} not found")

    stream_path = os.path.join(results_dir, "stream_scaling.csv")
    if os.path.exists(stream_path):
        df = pd.read_csv(stream_path)
        fig, ax = plt.subplots()
        ax.plot(df["num_streams"], df["throughput_samples_per_sec"], marker="o")
        ax.set_xlabel("concurrent CUDA streams")
        ax.set_ylabel("throughput (samples/sec)")
        ax.set_title("Throughput scaling with concurrent stream execution")
        fig.savefig(os.path.join(out_dir, "stream_scaling.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        print(f"skip: {stream_path} not found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    plot_matmul(args.results_dir, args.out_dir)
    plot_inference(args.results_dir, args.out_dir)
    print(f"Charts written to {args.out_dir}/")


if __name__ == "__main__":
    main()
