### Model card: GenStudio VAE and DDPM (PneumoniaMNIST-28)

| | VAE | DDPM |
|---|---|---|
| Architecture | Conv encoder 28→14→7, 16-d Gaussian latent, transposed-conv decoder, Bernoulli likelihood | U-Net 28→14→7, ResBlocks + sinusoidal time embedding, self-attention at 7×7, EMA weights |
| Parameters | ~0.58 M | ~1.3 M |
| Objective | negative ELBO (BCE + KL), early stopping on validation ELBO | simple ε-prediction MSE, T = 1000, linear β 1e-4 → 0.02 |
| Sampling | one decoder pass from z ~ N(0, I) | ancestral DDPM, 1000 steps (GPU) or respaced ≤ 100 steps (Render CPU) |
| Training data | PneumoniaMNIST train split, 4,708 pediatric chest X-rays, labels unused | same |
| Weights | `weights/vae.pt` (SHA-256 in `/version` and every manifest) | `weights/ddpm.pt` |

**Intended use.** Education: showing non-experts how two families of generative models trade off sharpness,
speed and stability, and how synthetic media can be disclosed and audited. Illustrative everyday clinical
*direction* (not a use of this model): synthetic X-rays for teaching sets, class-balancing augmentation in
research, and sharing data shapes without sharing patients.

**Out of scope, prohibited.** Diagnosis, triage, screening, or any decision about a patient. Training or
validating clinical models without expert review. Presenting outputs as real patient images.

**Limitations.**
- 28×28 resolution removes almost all diagnostic detail. "Looks like a lung" is not "is medically plausible".
- Trained on one hospital's pediatric population (ages 1–5). It does not represent adults, other scanners, or other countries.
- Unconditional and trained on an imbalanced set (~74% pneumonia), so most samples resemble the majority class.
- FID and IS use an ImageNet network; see the README section "Metric failure modes".
- No memorisation audit beyond nearest-neighbour inspection; with only 4,708 training images, a DDPM can reproduce near-copies.

**Ethical considerations.** Every output is labelled synthetic in a signed manifest (`digitalSourceType =
trainedAlgorithmicMedia`, `clinical_use = prohibited`). The manifest is detached and can be stripped; see the
provenance section for what that does and does not protect against.
