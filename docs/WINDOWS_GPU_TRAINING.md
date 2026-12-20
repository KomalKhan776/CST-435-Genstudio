# Training on a Windows laptop GPU (RTX 3070 Ti Laptop, 8 GB)

Your driver (617.x, CUDA 13.4 user-mode driver) runs any current PyTorch CUDA 12.x or 13.x wheel. You do **not**
need to install the CUDA toolkit separately; the PyTorch wheel brings its own CUDA runtime.

## 1. Environment (PowerShell, from the repo folder)

```powershell
py -3.11 -m venv .venv          # 3.11 or 3.12 both fine
.\.venv\Scripts\Activate.ps1     # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip

# PyTorch with CUDA. If this index URL says "no matching distribution", open
# https://pytorch.org/get-started/locally/ , choose Stable / Windows / Pip / the newest CUDA,
# and paste the command it shows instead.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements-dev.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and your GPU's name. If it prints `False`, you installed the CPU wheel:
`pip uninstall -y torch torchvision` and repeat the CUDA install line.

## 2. Train, evaluate, check (about 1 hour in total, mostly unattended)

```powershell
python -m training.train_vae  --epochs 60                 # ~1-3 min. Early-stops on val ELBO.
python -m training.train_ddpm --iters 40000 --amp         # ~15-30 min. Batch 128 uses < 2 GB VRAM.
python -m training.evaluate   --n 5000 --ddpm-steps 1000 --bootstrap 200   # ~10 min, downloads Inception weights once
python -m training.check_repro --write-reference          # ~15-25 min on CPU on purpose, so it matches the CPU-only CI runner
python -m pytest                                          # all tests should pass with the real weights too
```

Or run everything at once: `.\scripts\train_all.ps1`.

Batch size 128 is plenty: both models are tiny and the 3070 Laptop will be under 25% memory. Raising
`--batch-size` to 256 speeds DDPM up a little; keep `--lr 2e-4`. Close Chrome/VS Code GPU tabs if you see
"CUDA out of memory" (you will not with these sizes).

Data is loaded once into GPU memory (15 MB), so there are no DataLoader worker processes to slow Windows down.

## 3. Persist runs to Supabase

```powershell
$env:SUPABASE_URL = "https://<ref>.supabase.co"
$env:SUPABASE_SERVICE_ROLE_KEY = "<service role key>"   # Supabase > Project Settings > API. Never commit it.
python -m training.persist_runs
```

## 4. Commit the results

```powershell
git add weights/ artifacts/ ui/examples/
git commit -m "Trained VAE and DDPM on PneumoniaMNIST, metrics and figures"
git push
```

Weights are ~2.5 MB and ~5 MB, small enough for git (Render loads them from the repo).

## What "converged" looks like
- VAE: validation ELBO flattens and early stopping fires (the plot in `artifacts/vae_elbo.png` goes flat).
- DDPM: noise-MSE drops fast in the first few thousand iterations and then creeps down slowly; samples at 20k vs 40k iterations look
  similar. Diffusion loss never goes to zero (predicting noise at small t is inherently hard), so judge by samples and FID.
