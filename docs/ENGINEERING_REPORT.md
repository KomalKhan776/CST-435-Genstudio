# GenStudio Engineering Report

**Author:** Komal Khan · **Course:** AIT-204, Topic 7 · **Video:** `<link>` · **Repository:** `<GitHub URL>`

> Draft prepared with AI assistance from the project's own results. Revise it into your own voice before you submit,
> and keep the AI-use disclosure that your course requires.

## 1. Engineering analysis and justification

GenStudio trains two generative models on PneumoniaMNIST, 4,708 pediatric chest X-rays at 28×28 pixels, and compares
them under one protocol. Each model generated 5,000 images, which were scored against the training split with
torch-fidelity's Inception-v3 features. The DDPM sampled with all 1,000 denoising steps. The 95% intervals are the
point estimate plus or minus 1.96 bootstrap standard errors over 200 resamples of the generated set. Both models were
trained with seed 42 on a Google Colab Tesla T4.

| | FID ↓ [95% CI] | Inception Score [95% CI] | Sampling, T4 | Sampling, one CPU thread |
|---|---|---|---|---|
| VAE | 162.33 [161.01, 163.66] | 2.162 [2.138, 2.186] | 0.09 ms/image | 0.77 ms/image |
| DDPM | 28.56 [27.29, 29.82] | 2.118 [2.090, 2.146] | 577 ms/image (1,000 steps) | 1,270 ms/image (250 steps) |
| Real test vs. train | 23.67 | 2.587 | n/a | n/a |

**(a) Sharpness.** The DDPM produced much sharper images. Its FID of 28.6 is close to the 23.7 that real held-out
X-rays score against the same reference, while the VAE sits at 162. The two intervals are more than 130 points apart,
so the gap is not sampling noise. The galleries show the same thing: DDPM samples have visible ribs, clavicles and a
heart shadow, while VAE samples and reconstructions are smooth, averaged chest outlines. This follows from the
objectives. The VAE decodes each latent once under a per-pixel Bernoulli likelihood, and maximising expected
log-likelihood rewards the decoder for predicting the average of all plausible images, which is blurry. The DDPM never
averages in pixel space. It learns to predict the noise at every level, and sampling applies a thousand small
corrections, each conditioned on the current image, so fine structure survives.

**(b) Speed.** The VAE was faster to sample by more than three orders of magnitude: 0.09 ms against 577 ms per image on
the T4, about 6,500 times. A VAE sample costs one decoder pass. A DDPM sample costs one U-Net pass per step, so its cost
grows with the number of steps (31 ms at 50 steps, 154 ms at 250, 577 ms at 1,000). On one CPU thread, which is roughly
what Render's free tier offers, 250 steps took 1.27 s per image. That measurement is why the deployed API caps DDPM
sampling at 100 steps and uses a respaced schedule, so fewer steps is still a valid sampler, just a coarser one. The
trade-off is visible in the app: 100-step samples are recognisably lung-like but rougher than the 1,000-step gallery.

**(c) Training stability.** Both models trained smoothly, but they behave differently. The VAE's validation ELBO rose
quickly and flattened, and early stopping ended training at epoch 26 of 60 after 13 seconds. The ELBO's KL term,
however, settled at only about 5 to 6 nats across 16 latent dimensions. That is partial posterior collapse: the
decoder explains most of each image and the latent code carries little information, which is why reconstructions of
very different X-rays look alike. Lowering β or warming the KL term up gradually would be the next experiment. The
DDPM's noise-prediction loss fell from 0.062 to 0.022 over 40,000 iterations without spikes. Its regression target is
fixed, so there is no adversarial game to destabilise it, and an exponential moving average of the weights gave
consistent samples late in training. Both models are reproducible: a fixed seed returns byte-identical images, which
the determinism test checks by comparing SHA-256 hashes.

**(d) What the FID and IS gap means here.** FID should be read against the real-data floor of 23.7, not against zero.
That floor is high because only 624 real images were compared and FID is biased upward at small sample sizes. Measured
that way, the DDPM is close to as good as this metric can show, and the VAE is far from it. The metric's limits matter
more for X-rays than for photographs. Inception-v3 was trained on ImageNet objects, and our images are upsampled from
28 pixels, so FID mostly responds to texture and blur. It is blind to clinically meaningful detail, and it would reward
a model that memorised training images. Inception Score fails outright: the VAE scores slightly higher than the DDPM
despite being much worse, and real X-rays reach only 2.59 out of a possible 1,000, because no chest X-ray is a confident
ImageNet class. The defensible claim is narrow. The DDPM's samples are statistically much closer to real X-rays at this
resolution. Neither metric says anything about medical plausibility.

## 2. Ethical reflection

**A realistic harm.** If this pipeline were scaled to full resolution and published, its most realistic harm is
fabricated medical images: a convincing chest X-ray showing pneumonia that a patient never had, used to support a
fraudulent insurance or disability claim, inserted into a medical record, or added to a public dataset that later
trains diagnostic AI. Each case damages trust in real imaging, and the last one spreads the damage to every model
trained on the poisoned data.

**How provenance and watermarking help, and where they stop.** A C2PA manifest attaches a signed statement to an
image saying which tool made it and declaring it `trainedAlgorithmicMedia`. If imaging viewers, insurers and journals
check manifests, honestly labelled synthetic images can be flagged automatically, before a person is misled. A
watermark is hidden in the pixels themselves, for example a key-seeded pattern in the DDPM's starting noise, so it can
survive the re-encoding and resizing that break a detached manifest. Both are partial. Manifests are opt-in and
trivially stripped. Watermarks can be removed by a determined adversary, and a 28×28 image has almost no room to hide
one. Neither can prove that an unlabelled image is real, which is exactly the claim a fraudster makes. Technical
measures therefore need governance alongside them: access-controlled weights, institutional review before release, and
rules that any synthetic image entering a clinical system must carry provenance.

**What our manifest proves.** Every image GenStudio returns comes with an Ed25519-signed, C2PA-style manifest stored in
the Supabase `provenance_manifests` table. A valid signature proves that whoever holds our private key signed this exact
claim and that no field has changed since. The manifest records the SHA-256 of the exact PNG returned, so a matching
file is byte-identical to what the service produced. It also records the model family, a hash of the weights file, the
seed and the sampling settings, and because sampling is seeded per image, anyone with the published weights can
regenerate the image and confirm the hash.

**What it does not prove.** It says nothing about images that carry no manifest. It cannot follow an image that has been
cropped, re-encoded or screenshotted, because the hash no longer matches and nothing in the pixels points back to the
record. Its timestamps are our own, not a trusted authority's. It does not prove the key is ours unless the verifier got
the public key from a channel they already trust. To verify a sample, a downstream consumer needs four things: the
trusted public key from the README or `/public_key`, the manifest looked up by `sample_id`, the exact PNG bytes, and,
for the strongest check, the weights named in the manifest to regenerate the image from its seed.

## 3. Worldview reflection

"Therefore, having put away falsehood, let each one of you speak the truth with his neighbor" (Ephesians 4:25, ESV).
A generative model makes it cheap to produce convincing images that are not true, so building one comes with a duty to
make truthfulness about those images the default rather than an afterthought. GenStudio's manifest lets a stranger
verify three things: that we signed the claim, that the claim and image were not altered afterwards, and what process
we say produced it, which they can check by regenerating the image. It cannot let them verify our honesty in making the
claim, the truth of any image that carries no manifest, or what someone intends to do with a synthetic X-ray once it
leaves our service. Cryptography can carry a truthful statement intact. It cannot make anyone tell the truth. That
remains a practice of people and institutions, which is why the project labels every output as synthetic, prohibits
clinical use, stores no patient images, and documents its limits openly rather than overstating what the signature
means.

## 4. Pytest tests

The suite in `test/` passes (25 passed, 1 skipped) against the trained weights. It covers: a shape test on
`/sample_vae` (batch sizes 1, 8 and 32 return 28×28 grayscale PNGs whose hashes match), a determinism test on
`/sample_ddpm` (the same seed gives identical hashes and any single sample can be regenerated from its manifest seed), a
schema test on the provenance manifest (including tamper and wrong-key detection), and a Supabase round trip (a sample's
manifest is retrieved by `sample_id` and verified). Additional tests cover a Supabase outage, the CPU step cap and the
hosted evaluator. GitHub Actions runs the suite on every push and re-checks FID and IS against a committed reference.
The live Supabase round trip runs when the database credentials are set as repository secrets.

## 5. Deployment

| Tier | Link |
|---|---|
| Streamlit Cloud (UI) | https://hksjmtbntf4qmdsisp2bfm.streamlit.app/ |
| Render.com (API) | https://genstudio-api-cemf.onrender.com |
| Supabase project reference | `svedkwsfjijvezahxknb` |
| Video walkthrough | `<link>` |

## AI assistance

Code scaffolding and this draft were produced with help from Claude (Anthropic) and reviewed, run and edited by the
author. All numbers come from the author's own training and evaluation runs.
