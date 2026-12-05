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
