# Safe Local Inference Retry Procedure

## Purpose

This procedure documents how to safely retry local LLM preparation after the current memory blocker.

Current verified status:

- Available RAM: `0.918 GB`
- RAM usage: `87.3%`
- Free disk: `11.392 GB`
- CPU usage: `9.7%`
- `llama-cli` is installed.
- No text-generation GGUF model is installed.
- Real inference remains `BLOCKED`.
- The existing `2.0 GB` available RAM safety gate remains unchanged.

Do not lower the RAM threshold.  
Do not download a model.  
Do not run inference.  
Do not terminate processes.  
Do not modify existing modules.

## Procedure

### 1. Save work before closing applications

Save all open documents, code, browser forms, and other work before closing anything.

Do not force-close applications. Do not terminate processes from a script.

### 2. Close unused applications manually

Manually close applications you recognize and no longer need, especially unused browser tabs, heavy editor windows, and background apps opened by you.

Use Task Manager only for manual review if needed. This procedure does not authorize automatic process termination.

### 3. Restart Windows

Save work first, then restart Windows.

A restart is the safest way to reclaim memory held by long-running applications without terminating processes programmatically.

### 4. Run the read-only memory diagnostic

Open PowerShell and run:

```powershell
cd C:\Users\ELCOT\Documents\ElasticMind
python evidence/memory_diagnostic.py
```

The diagnostic is read-only. It reports:

- Available RAM
- Total RAM
- RAM usage percentage
- CPU usage
- Top memory-consuming process names and memory usage only
- Free disk space

It does not close processes, delete files, download models, or run inference.

### 5. Check available RAM

In the diagnostic JSON, check:

```text
memory.available_ram_gb
```

Continue only if:

```text
available_ram_gb >= 2.0
```

If available RAM is below `2.0 GB`, stop. Do not lower the gate. Close more unused applications manually or restart Windows again, then rerun the diagnostic.

### 6. Run the existing preflight gate

Run:

```powershell
python -m engine.inference.preflight
```

Read the `action` field in the JSON output.

Possible blocking actions include:

- `BLOCK_INFERENCE`
- `BLOCK_MODEL_DOWNLOAD`

### 7. Continue only if preflight explicitly allows the operation

Continue only if the preflight output explicitly contains one of these allowed actions:

- `ALLOW_INFERENCE`
- `ALLOW_MODEL_DOWNLOAD`

Do not treat `status: "READY"` alone as permission if `allowed` is not `true` or `action` is not explicitly `ALLOW_*`.

If preflight returns `BLOCK_INFERENCE` or `BLOCK_MODEL_DOWNLOAD`, stop and repeat the manual memory cleanup and restart steps.

### 8. Passing preflight is not a guarantee

Preflight is only a safety gate.

Passing preflight does **not** guarantee that:

- The model will download successfully.
- The model file will pass checksum verification.
- The model will load successfully.
- Inference will complete.
- Tokens/sec will be acceptable.
- Quality retention will be acceptable.
- Local CPU execution will match cloud execution.

After preflight allows the operation, any further step still requires explicit approval and must be performed separately.

## Current decision rule

Until the existing preflight explicitly allows the requested operation:

```text
BLOCKED — REAL LLM INFERENCE NOT EXECUTED
```
