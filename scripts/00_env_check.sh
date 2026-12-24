#!/usr/bin/env bash
# ==============================================================================
# ModelScope Free Instance Preflight Check (Run BEFORE any GPU training!)
# Verifies: GPU visibility, ROCm/CUDA PyTorch device, disk quota, persistence
# ==============================================================================
set -uo pipefail

echo "========== 1. System & CPU / RAM =========="
uname -a
nproc
free -h || true

echo ""
echo "========== 2. Persistent Storage (/mnt/workspace) =========="
if [[ -d /mnt/workspace ]]; then
  df -h /mnt/workspace
  TEST_FILE="/mnt/workspace/.docguard_write_test_$$"
  if echo "ok" > "${TEST_FILE}" 2>/dev/null; then
    echo "[OK] /mnt/workspace is writable (persistent cloud disk)."
    rm -f "${TEST_FILE}"
  else
    echo "[WARN] /mnt/workspace is NOT writable! Check permissions or mount point."
  fi
else
  echo "[WARN] /mnt/workspace does not exist; will use current directory $(pwd)."
fi

echo ""
echo "========== 3. GPU Hardware / Driver =========="
if command -v rocm-smi >/dev/null 2>&1; then
  echo "[AMD ROCm detected]"
  rocm-smi --showproductname --showmeminfo vram 2>/dev/null || rocm-smi
elif command -v nvidia-smi >/dev/null 2>&1; then
  echo "[NVIDIA CUDA detected]"
  nvidia-smi
else
  echo "[INFO] No rocm-smi / nvidia-smi found (CPU instance or driver missing)."
fi

echo ""
echo "========== 4. PyTorch Accelerator Check =========="
python - <<'PY'
import sys
print("Python:", sys.version.split()[0])
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("HIP/ROCm available:", getattr(torch.version, "hip", None))
    print("CUDA available:", torch.cuda.is_available(), "| CUDA version:", torch.version.cuda)
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        print("Device count:", n)
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            print(f"  [{i}] {props.name} | {props.total_memory / (1024**3):.1f} GB")
        x = torch.randn(256, 256, device="cuda")
        y = x @ x.T
        print("Matmul smoke test: OK, shape =", tuple(y.shape))
    else:
        print("[WARN] torch.cuda.is_available() == False!")
except Exception as exc:
    print("[ERROR] Torch check failed:", repr(exc))
PY

echo ""
echo "========== 5. Optional Training Stack =========="
python - <<'PY'
for pkg in ("swift", "transformers", "modelscope", "datasets", "vllm", "swanlab", "docguard"):
    try:
        mod = __import__(pkg)
        print(f"  {pkg:14s}: {getattr(mod, '__version__', 'installed')}")
    except Exception:
        print(f"  {pkg:14s}: NOT INSTALLED")
PY

echo ""
echo "[Done] Preflight complete."
