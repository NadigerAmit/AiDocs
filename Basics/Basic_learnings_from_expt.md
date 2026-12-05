### Why do AI projects need a separate virtual environment? 

-> They isolate dependencies so different projects don't conflict. 
Virtual environments isolate package versions per project. Without them, upgrading PyTorch for one project can break another that depends on an older version.

 ### What does CUDA provide for AI workloads?
 
 -> Parallel computing on NVIDIA GPUs for matrix operations.
 CUDA is NVIDIA's parallel computing platform that lets you run matrix operations on thousands of GPU cores simultaneously. 
 PyTorch and TensorFlow use it under the hood.

 ### In the four-layer environment stack, which layer must be installed first?
 
 You install bottom-up: system foundation first (OS, drivers), then package managers, then language runtimes, then AI libraries. Each layer depends on the one below.

### What is the purpose of uv in a Python AI project?

 An ultra-fast Python package installer and resolver.
 uv is a fast Python package installer written in Rust. It replaces pip with much faster dependency resolution and installation, often 10-100x faster.

 ### How do you verify that PyTorch can access your GPU?
 Below is program:
 ```
import torch

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.device_count())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

```

    

torch.cuda.is_available() returns True if PyTorch can access CUDA GPUs. On Apple Silicon, use torch.backends.mps.is_available() for Metal Performance Shaders.

### Why is a GPU faster than a CPU for training neural networks?

--> GPUs can perform thousands of parallel matrix operations simultaneously
GPUs have thousands of cores optimized for parallel computation, making them ideal for the matrix multiplications that dominate neural network training.

### What does VRAM refer to?

###  What does VRAM refer to?

Video RAM on the GPU, separate from system RAM.
VRAM (Video RAM) is the dedicated memory on a GPU. It limits the size of models and batch sizes you can use during training, separate from your system's main RAM.


The GPU wins because matmuls are thousands of independent multiply-adds, exactly what its cores parallelize. The same batch trickles through the CPU one chunk at a time but streams through the GPU, which is why a training run that takes 8 hours on CPU takes about 10 minutes on a T4. Verify the lane exists first: nvidia-smi, then torch.cuda.is_available().

### What command verifies that your NVIDIA GPU is detected and shows its current status?

nvidia-smi
nvidia-smi (NVIDIA System Management Interface) displays GPU utilization, memory usage, temperature, and running processes. It is the standard tool for verifying GPU availability.

 ```
ses11@ses11:~$ nvidia-smi
Sat Dec  5 10:13:22 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.196.07             Driver Version: 580.196.07     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Quadro P2000                   Off |   00000000:65:00.0 Off |                  N/A |
| 46%   32C    P8              4W /   75W |       3MiB /   5120MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
ses11@ses11:~$ 

 ```

# NVIDIA Driver Recovery on Ubuntu (Secure Boot Compatible)

## Problem

After installing or updating NVIDIA packages, the NVIDIA driver stopped working.

Running:

```bash
nvidia-smi
```

returned:

```text
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
Make sure that the latest NVIDIA driver is installed and running.
```

Further investigation showed that the NVIDIA kernel module was not loaded. This is commonly caused by Secure Boot restrictions or by installing NVIDIA userspace packages without the corresponding signed kernel modules.

---

# Root Cause

Ubuntu systems with **Secure Boot enabled** require all kernel modules to be digitally signed.

In this case:

- NVIDIA user-space packages were installed successfully.
- The NVIDIA kernel module was not loaded.
- Ubuntu already provided a pre-built and signed NVIDIA kernel module package for the running kernel.
- Installing the Ubuntu-signed kernel module resolved the issue without disabling Secure Boot or manually signing modules.

---

# Solution

## Step 1: Check Whether a Pre-Signed NVIDIA Module Exists

Update the package index:

```bash
sudo apt update
```

Search for a pre-signed NVIDIA kernel module matching the running kernel:

```bash
apt-cache search linux-modules-nvidia-580 | grep $(uname -r)
```

Example output:

```text
linux-modules-nvidia-580-7.0.0-44-generic
```

If a package matching your current kernel version is available, continue with the next steps.

---

## Step 2: Remove the DKMS NVIDIA Module

Remove the DKMS package to avoid conflicts with the pre-signed kernel module:

```bash
sudo apt remove -y nvidia-dkms-580
```

### Why?

The `nvidia-dkms-580` package builds NVIDIA kernel modules locally.

On systems with Secure Boot enabled:

- Locally built modules may fail to load.
- Additional manual signing may be required.
- Driver initialization can fail even though the NVIDIA packages appear installed.

Using Ubuntu's pre-signed modules avoids these problems.

---

## Step 3: Install Ubuntu's Pre-Signed NVIDIA Modules

Refresh package metadata:

```bash
sudo apt update
```

Install:

```bash
sudo apt install -y \
    linux-modules-nvidia-580-7.0.0-44-generic \
    linux-modules-nvidia-580-generic
```

---

## Why Install Both Packages?

### Exact Kernel Package

```bash
linux-modules-nvidia-580-7.0.0-44-generic
```

This package installs the NVIDIA kernel module specifically for the currently running kernel:

```text
7.0.0-44-generic
```

Without this package, the current kernel would not have the NVIDIA driver module available.

---

### Generic Meta Package

```bash
linux-modules-nvidia-580-generic
```

This package ensures that future kernel updates automatically install the matching NVIDIA modules.

Without the generic package:

- Future Ubuntu kernel updates may break the NVIDIA driver.
- Manual installation may be required after every kernel upgrade.

---

## Step 4: Reboot the System

Reboot the machine so the new NVIDIA kernel module can be loaded.

```bash
sudo reboot
```

---

## Step 5: Verify the Driver

After rebooting, verify that the driver is working correctly:

```bash
nvidia-smi
```

Expected output:

```text
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 580.xxx.xx                                                      |
| Driver Version: 580.xxx.xx                                                 |
| CUDA Version: xx.x                                                         |
+-----------------------------------------------------------------------------+
```

---

## Verify That the NVIDIA Kernel Module Is Loaded

Run:

```bash
lsmod | grep nvidia
```

Expected output:

```text
nvidia
nvidia_uvm
nvidia_modeset
nvidia_drm
```

This confirms that the NVIDIA kernel module has been loaded successfully.

---

# Additional Verification

## Check NVIDIA Driver Version

```bash
cat /proc/driver/nvidia/version
```

Example:

```text
NVRM version: NVIDIA UNIX x86_64 Kernel Module 580.x.x
```

---

## Verify CUDA Using PyTorch

```bash
python -c "
import torch
print('CUDA Available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
"
```

Example:

```text
CUDA Available: True
GPU: Quadro P2000
```

This confirms:

- NVIDIA driver is loaded.
- CUDA runtime is functioning.
- PyTorch can access the GPU.

---

# Key Takeaway

For Ubuntu systems with **Secure Boot enabled**, Ubuntu's pre-signed NVIDIA kernel modules are generally the most reliable option.

Prefer:

```text
linux-modules-nvidia-*
```

over:

```text
nvidia-dkms-*
```

Benefits include:

- Works seamlessly with Secure Boot.
- No manual key enrollment required.
- No module-signing process required.
- Automatically maintained through Ubuntu package updates.
- Less prone to driver failures after kernel upgrades.

---

# Commands Summary

## Check for Matching NVIDIA Kernel Module

```bash
sudo apt update
apt-cache search linux-modules-nvidia-580 | grep $(uname -r)
```

## Remove DKMS Driver

```bash
sudo apt remove -y nvidia-dkms-580
```

## Install Ubuntu-Signed NVIDIA Modules

```bash
sudo apt update

sudo apt install -y \
    linux-modules-nvidia-580-7.0.0-44-generic \
    linux-modules-nvidia-580-generic
```

## Reboot

```bash
sudo reboot
```

## Verify Driver

```bash
nvidia-smi
```

## Verify Kernel Module

```bash
lsmod | grep nvidia
```

## Verify CUDA with PyTorch

```bash
python -c "
import torch
print('CUDA Available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
"
```

---

# Tested Environment

| Component | Value |
|------------|--------|
| Operating System | Ubuntu 26.04 |
| Kernel | 7.0.0-44-generic |
| NVIDIA Driver Series | 580 |
| GPU | NVIDIA Quadro P2000 |
| Secure Boot | Enabled |
| CUDA | Working |
| PyTorch | 2.5.1 + CUDA 12.1 |

---

# Result

After installing Ubuntu's pre-signed NVIDIA kernel modules and rebooting:

✅ NVIDIA driver loaded successfully

✅ `nvidia-smi` worked correctly

✅ CUDA detected the GPU

✅ PyTorch successfully accessed the Quadro P2000

✅ Secure Boot remained enabled

✅ Future kernel updates will automatically receive matching NVIDIA modules
