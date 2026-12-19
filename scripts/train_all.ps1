# Full pipeline on a local NVIDIA GPU (Windows PowerShell). Run from the repo root inside the venv:
#   Set-ExecutionPolicy -Scope Process Bypass; .\scripts\train_all.ps1
# Stops at the first failing step (PowerShell does not do this for python.exe on its own).
#   .\scripts\train_all.ps1 -SkipVAE    # keep an existing weights\vae.pt and start at the DDPM
param([switch]$SkipVAE)
$ErrorActionPreference = "Stop"

function Step([string]$name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $name (exit code $LASTEXITCODE). Stopping." -ForegroundColor Red
        exit 1
    }
}

New-Item -ItemType Directory -Force -Path data | Out-Null
Step "Check CUDA"        { python -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" }
if (-not $SkipVAE) { Step "Train VAE" { python -m training.train_vae  --epochs 60 } }
Step "Train DDPM"        { python -m training.train_ddpm --iters 40000 --amp }
Step "Evaluate FID/IS"   { python -m training.evaluate   --n 5000 --ddpm-steps 1000 --bootstrap 200 }
Step "Sampling speed"    { python -m training.benchmark_speed --device cuda --steps 50,250,1000 }
Step "Sampling speed CPU"{ python -m training.benchmark_speed --device cpu  --steps 10,50,250 }
Step "CI reference (CPU)"{ python -m training.check_repro --write-reference }
Step "Tests"             { python -m pytest }
if ($env:SUPABASE_URL -and $env:SUPABASE_SERVICE_ROLE_KEY) { Step "Persist runs" { python -m training.persist_runs } }
Write-Host "`nDone. Commit weights/, artifacts/ and ui/examples/." -ForegroundColor Green
