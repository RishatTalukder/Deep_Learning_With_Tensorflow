# TensorFlow GPU Detection: Troubleshooting & Resolution Report

## 1. Environment & Hardware Summary
* **GPU:** NVIDIA GeForce RTX 3060
* **Environment Manager:** Miniforge3 / Conda (`ml_env`)
* **Python Version:** 3.12
* **Framework:** TensorFlow (installed via `pip install "tensorflow[and-cuda]"`)

---

## 2. Problem Statement
When initializing TensorFlow inside the `ml_env` Conda environment, TensorFlow fell back to CPU execution and failed to detect the NVIDIA RTX 3060 GPU:

```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
# Output: []
```

### Diagnostic Findings
1. **Driver & Hardware Check (`nvidia-smi`):** Successfully detected the RTX 3060, confirming the host NVIDIA display driver was functioning properly.
2. **CUDA Build Check (`tf.test.is_built_with_cuda()`):** Returned `True`, confirming the installed TensorFlow wheel was compiled with CUDA support.
3. **Verbose Runtime Logs (`TF_CPP_MIN_LOG_LEVEL=0`):** Revealed the exact runtime failure:
   ```text
   W0000 ... gpu_device.cc:2365] Cannot dlopen some GPU libraries. Please make sure the missing libraries mentioned above are installed properly if you would like to use GPU.
   Skipping registering GPU devices...
   ```

---

## 3. Root Cause Analysis
1. **Unexposed Shared Libraries (`LD_LIBRARY_PATH`):**  
   Installing `tensorflow[and-cuda]` via `pip` places the required CUDA and cuDNN shared libraries (`libcudart.so.12`, `libcudnn.so.9`, `libcublas.so.12`, etc.) inside nested `site-packages/nvidia/*/lib/` directories. Unlike system-wide CUDA installations, Conda does not automatically register these pip-installed directories with Linux's dynamic linker (`dlopen`), causing TensorFlow to miss them at runtime.
2. **Conda vs. `venv` Path Variables (`ptxas`):**  
   Standard TensorFlow Linux setup guides reference `$VIRTUAL_ENV/bin/ptxas` when linking the PTX assembler for XLA GPU compilation. Inside a Conda environment, `$VIRTUAL_ENV` is unset; paths must target `$CONDA_PREFIX` instead.

---

## 4. Resolution Steps

### Step 1: Symlink NVIDIA Libraries into TensorFlow's Directory
Inside the activated `ml_env` environment, symlink the pip-installed NVIDIA `.so` files into the TensorFlow package folder:

```bash
pushd $(dirname $(python -c 'print(__import__("tensorflow").__file__)'))
ln -svf ../nvidia/*/lib/*.so* .
popd
```

### Step 2: Link `ptxas` to the Conda Environment `bin/` Directory
Ensure XLA and CUDA kernel compilation can locate `ptxas` inside `$CONDA_PREFIX`:

```bash
ln -sf "$(find "$CONDA_PREFIX/lib" -name ptxas -print -quit)" "$CONDA_PREFIX/bin/ptxas"
```

### Step 3: Automate `LD_LIBRARY_PATH` via Conda Activation Hooks
Create an activation script inside `$CONDA_PREFIX/etc/conda/activate.d/` so that all `nvidia/*/lib` directories are automatically appended to `LD_LIBRARY_PATH` every time `conda activate ml_env` is run:

```bash
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"

cat << 'EOF' > "$CONDA_PREFIX/etc/conda/activate.d/env_vars.sh"
NVIDIA_LIBS=$(python -c 'import os, glob, site; print(":".join(glob.glob(os.path.join(site.getsitepackages()[0], "nvidia/*/lib"))))')
export LD_LIBRARY_PATH="$NVIDIA_LIBS:$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
EOF
```

### Step 4: Reload the Environment
Deactivate and reactivate the environment to trigger the new hook:

```bash
conda deactivate && conda activate ml_env
```

---

## 5. Verification
Confirm that the GPU is detected and capable of executing tensor operations:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU')); print(tf.reduce_sum(tf.random.normal([1000, 1000])))"
```

**Expected Output:**
```text
[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
tf.Tensor(..., shape=(), dtype=float32)
```

> **Note for Jupyter / VS Code Users:** Restart your IDE or Jupyter kernel after applying this fix so the active session inherits the updated `LD_LIBRARY_PATH` from `ml_env`.


> if the issue still percists go to 'https://github.com/tensorflow/tensorflow/issues/113541'