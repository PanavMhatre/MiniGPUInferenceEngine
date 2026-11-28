# Real-hardware verification of the stage 1-3 matmul kernels

[`compiler_explorer_matmul_check.cu`](compiler_explorer_matmul_check.cu) is a
self-contained copy of the naive, tiled, and optimized matmul kernels from
`src/cuda/matmul_naive.cu`, `matmul_tiled.cu`, and `matmul_optimized.cu`
(logic unchanged, just inlined into one file with no project headers), plus a
`main()` that runs all three against a CPU-computed reference across six
matrix sizes -- a mix of sizes divisible by the kernels' tile/block sizes
(256, 1024) and sizes that are **not** (17, 63, 129, 513), specifically to
exercise the zero-padding/bounds-check logic.

This was compiled and **executed on a real NVIDIA GPU** via [Compiler
Explorer's public REST API](https://godbolt.org/api/) (no local GPU needed --
NVIDIA added real-hardware execution support to Compiler Explorer in 2022),
using NVCC 13.4.2 targeting `sm_75`.

## Result (2026-11-27)

```
N=  17  naive_err=4.768e-07  tiled_err=4.768e-07  optimized_err=4.768e-07
N=  63  naive_err=2.146e-06  tiled_err=2.146e-06  optimized_err=2.146e-06
N= 129  naive_err=3.815e-06  tiled_err=3.815e-06  optimized_err=3.815e-06
N= 256  naive_err=6.199e-06  tiled_err=6.199e-06  optimized_err=6.199e-06
N= 513  naive_err=1.144e-05  tiled_err=1.144e-05  optimized_err=1.144e-05
N=1024  naive_err=2.670e-05  tiled_err=2.670e-05  optimized_err=2.670e-05
```

Compile/execute status: `code=0`, no compiler errors or warnings, `didExecute: true`.

All three kernels agree with the CPU reference (and with each other, bit for
bit) at every size, with error growing only as expected from float32
summation of more terms as N grows -- not from a boundary-handling bug at the
non-divisible sizes. This is real evidence the matmul math and the
bounds-checked tile loads are correct, independent of the hand-tracing in the
source comments.

**What this does *not* cover**: the engine (`src/cuda/engine.cu`), the
batched/stream version (`src/cuda/batch_engine.cu`), `softmax.cu`,
`elementwise.cu`, and `reduction.cu` are not exercised by this check -- they
depend on the project's CMake build and multiple translation units, which
don't fit into a single Compiler Explorer source file. Those still need a
real build on a CUDA machine (see the main README's "Remote GPU setup" /
`scripts/modal_run.py`) before they're verified the same way.

## Reproducing this

```bash
curl -s -H "Accept: application/json" "https://godbolt.org/api/compilers/cuda"   # list available nvcc versions

python3 - << 'EOF'
import json, urllib.request

with open("verification/compiler_explorer_matmul_check.cu") as f:
    source = f.read()

payload = {
    "source": source,
    "compiler": "nvcc134u2",
    "options": {
        "userArguments": "-std=c++17 -O2 -arch=sm_75",
        "compilerOptions": {"executorRequest": True},
        "filters": {"execute": True},
    },
}
req = urllib.request.Request(
    "https://godbolt.org/api/compiler/nvcc134u2/compile",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Accept": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    result = json.load(resp)

for item in result.get("stdout", []):
    print(item.get("text", ""))
EOF
```
