"""Checks that the machine is ready for the Lab 4 run. Takes ~10 seconds.

    python lab4/check_env.py
"""

import shutil
import sys
import time

print(f"Python {sys.version.split()[0]}")
try:
    import torch
    import torchvision
except ImportError as e:
    sys.exit(f"[FAIL] {e}. Install PyTorch first (README.md, step 3).")

import common as C

ok = True
info = C.hardware_info()
for k, v in info.items():
    print(f"  {k:<15} {v}")
print(f"  torchvision     {torchvision.__version__}")

for mod in ("sklearn", "pandas", "matplotlib", "torchinfo", "PIL"):
    try:
        __import__(mod)
    except ImportError:
        ok = False
        print(f"[FAIL] package '{mod}' missing -> pip install -r lab4/requirements.txt")

free_gb = shutil.disk_usage(C.LAB_DIR).free / 1024**3
print(f"  free disk       {free_gb:.0f} GB")
if free_gb < 8:
    ok = False
    print("[FAIL] less than 8 GB free disk space (dataset caches + saved models need ~5 GB)")

if not torch.cuda.is_available():
    ok = False
    print("[FAIL] PyTorch does not see a CUDA GPU. Usually the CPU-only wheel was installed: uninstall torch and "
          "install it again with the --index-url command from README.md. Also check that `nvidia-smi` works.")
else:
    dev = torch.device("cuda")
    a = torch.randn(4096, 4096, device=dev)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    tflops = 20 * 2 * 4096**3 / (time.perf_counter() - t) / 1e12
    model = C.build_model(C.Config()).to(dev)
    out = model(torch.randn(8, 3, 64, 64, device=dev))
    print(f"  GPU matmul      {tflops:.1f} TFLOPS (fp32)")
    print(f"  model test      baseline CNN forward pass OK, output {tuple(out.shape)}")

print("\nREADY - continue with the smoke test (README step 5)." if ok else "\nNOT READY - fix the [FAIL] lines above.")
sys.exit(0 if ok else 1)
