# Running NSA on Windows

NSA runs on native Windows; WSL is not needed. Checked on 2026-12-28 on Windows 11
with Python 3.11 and CPU PyTorch: the full test suite, the setup script, a real
Qwen2.5-0.5B model, and the server. The AMD GPU route below is **not tested yet**.

## Set up

From the repository, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
.venv-win\Scripts\python.exe -m pytest -q tests
```

Keep the checkout on a Windows drive. Working on WSL files from Windows is slow.

Start the server (`run.bat` still goes through WSL):

```powershell
.venv-win\Scripts\python.exe -m nsa.server.proxy --backend transformers --model Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1
```

If a program fails to print a symbol, set `$env:PYTHONUTF8 = "1"` first.

## AMD graphics

AMD publishes a PyTorch build for Windows 11 that covers Ryzen AI 300 and 400 chips
such as the HX 370 (Radeon 890M). For release 7.2.1 it requires **Python 3.12** and
graphics driver **26.2.2**. The download is about 2 GB.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -AmdGpu -Python C:\path\to\python3.12\python.exe
```

`LatentTransformersModel` uses the GPU when PyTorch reports one, in half precision;
pass `device="cpu"` to prevent it. Sources: [supported hardware](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html),
[install steps](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html).

## What fits in memory

Weights alone, by arithmetic (parameters times bytes each). Allow a few GB more for
running, and remember that an integrated GPU uses the same memory as everything else.

| Model size | CPU, 32-bit | GPU, 16-bit |
|---|---:|---:|
| 0.5B | 2 GB | 1 GB |
| 1.5B | 6 GB | 3 GB |
| 3B | 12 GB | 6 GB |
| 7B | 28 GB | 14 GB |

WSL keeps the memory it has taken. `wsl --shutdown` returns it, and ends every WSL
session. Ollama uses less because its models are compressed, but it does not
expose hidden states, so latent-state experiments cannot use it.

## Differences from Linux

- Checkpoint files are created with private permissions on Linux. On Windows they
  inherit the folder's permissions, so keep them in your user folder.
- Windows offers no way to inspect or drop the file cache, so the residency
  prefetcher cannot skip files already in memory, and cold-cache benchmarks do not
  measure a cold cache there.
