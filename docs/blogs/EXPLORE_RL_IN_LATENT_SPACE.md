# Explore RL in Latent Space

> **LatentLab Research Blog — Post #02** (2026-12-25) · [Interactive Web Post](../../posts/explore-rl-in-latent-space.html)

We started with a simple guess: moving GRPO from discrete text tokens into continuous latent vectors would just be a drop-in swap. Across **50+ controlled runs** spanning QA, image captioning, text-to-image generation, learned world models, and 3D robotics, almost every default intuition broke—revealing a much cleaner picture of what continuous latent space is actually good for, how it quietly fails, and how it scales.

---

## 1. First, Why Leave Token Space at All?

Discrete chain-of-thought acts like a noiseless digital register—great for exact arithmetic and code, but narrow and slow. On 2D visual reasoning, forcing a vision-language model to write 24 scratchpad tokens before answering actually *dropped* accuracy from **`47.3%` (direct) down to `32.1%`**.

Putting four task types side by side makes the boundary clear: **exact symbolic math still belongs to text (`64.3% vs 27.0%`), while dense vision (`24.0% vs 19.0%`), real COCO photos (`101.3 vs 99.7`), and 7B general QA (`21.3% vs 18.1%` at `3.05×` lower latency) flip to continuous latents.**

![Figure 1: Where Latent RL Helps vs. Token CoT](../../assets/rl_blog/fig_rl_01_latent_vs_standard.png)

---

## 2. Why Naive Continuous GRPO Failed—and the Three Fixes

Our first attempts—adding isotropic Gaussian noise to hidden states and running GRPO—stalled in single-digit greedy accuracy. Taking the pipeline apart exposed three things a discrete vocabulary used to handle for free:

1. **Stay on the pretrained manifold:** High-dimensional Gaussian noise lands off-manifold, so the model learns to ignore latent steps. Sampling continuous convex mixtures over the top-32 pretrained codebook vectors (`vMF simplex`) stays 100% on-manifold with exact KL and no σ tuning—jumping straight to **`44.2% Val / 24.0% OOD`**.
2. **Watch high-dimensional gradient & KL scales:** Averaging MSE across 2k–262k dimensions shrinks latent gradients 24×–2000× unless scaled by effective degrees of freedom. Dropping KL collapses `Pass@8` (`70.6% → 29.4%`), while anchoring exact variance KL to an uncalibrated high initial σ freezes learning (`22.3%`).
3. **Update both ends together:** Latent steps and the output head form a two-ended channel. Updating only latents leaves a `74.2%` `Pass@8` ceiling stranded at `23.3%` `Pass@1`; updating only the answer head stalls at `38.3%`.

![Figure 2: Action Space and Ablations](../../assets/rl_blog/fig_rl_02_geometry_and_attribution.png)

---

## 3. The Skeptic's Check: Catching Fake Latents

Once the scores led every baseline, a harder question came up: **unlike text CoT, latent vectors are unreadable—how do we know the model isn't faking it?**

At inference time, we compare the full rollout against **skipping latents (`K=0`)**, **zero vectors**, and **random vectors**, alongside attention maps:
- **A sobering catch (3D CLEVR):** Our top-ranked 3D CLEVR model (`31.7%`) scored identically under random vectors (`31.0% == 31.0%`), with attention parked on the empty gray border after step 2—pure attention sinks.
- **Confirmed causal reasoning (COCO & 2D Vision):** Under the same check, ablating latents drops 2D counting by **`−35%`** and real COCO captioning by **`−3.8 CIDEr`**, where attention spontaneously moves from *surfers (`z₁`) → surfboards (`z₂`) → waves & beach (`z₃–z₄`)*—with **no SFT warmup** (a 50-step SFT warmup actually hurt, pinning latents near `K=0` at `96.2` vs `101.3`).

![Figure 3: Causal Check and Attention Maps](../../assets/rl_blog/fig_rl_03_four_hidden_regimes_audit.png)

---

## 4. The Scaling Twist: Serial Depth Peaks Early, Parallel Search Keeps Climbing

With provably causal latents in hand, we tried scaling depth on COCO (`K = 0, 2, 4, 8, 12`). Unlike long text CoT, continuous states accumulate analog drift: accuracy peaks sharply at **`K=4` (`101.3 CIDEr`)**, then slides back to `98.2` at `K=12` as hallucinations rise (`7.0% → 9.2%`).

So instead of going deeper serially, we went **wider in parallel**. In a unified understanding-and-generation model, candidate image latents can be fed straight back into the **same model** to score prompt likelihood—acting as a free self-verifier with **no external reward model**. Scaling `N = 1 → 16` lifts compositional CLIPScore monotonically (`26.05 → 28.44`, 94% of Oracle win-rate), and jumps compositional win-rate from **`56.2%` to `72.9%`** at `N=8`. For online RL, updating backbone + flow head jointly (`68.8%`) again beats updating either alone (`58.3% / 56.2%`).

![Figure 4: Serial Depth vs. Parallel Search](../../assets/rl_blog/fig_rl_04_serial_vs_parallel_scaling.png)

![Figure 5: Text-to-Image Search vs. Online RL](../../assets/rl_blog/fig_rl_05_t2i_latent_steer_showcase.png)

---

## 5. The Same Story in World Models & 3D Robotics

The exact same lessons carry over into physical control:
- **Grounded scoring stops world-model illusions:** Ensembles that share one encoder make the same OOD mistakes together, so pessimism still falls into reward traps **`82.6%`** of the time. Independent encoders plus brief online calibration drop traps to **`0.0%`** across 3 seeds.
- **Parallel latent search transfers to 3D robotics:** Searching in the action flow's latent noise space (`LeWAM + noise steering`) lifts 10-task MuJoCo success to **`45.2%`** (**`+5.8% OOD`**)—the embodied mirror of our text-to-image search.

![Figure 6: World-Model Calibration & 3D Robotics](../../assets/rl_blog/fig_rl_06_world_model_dyna_and_robo.png)

---

## 6. The Mental Model We Wish We Had on Day One

Tokens and continuous latents are not competitors—they are two different compute media. Tokens act like digital registers built for long, exact symbolic chains; continuous latents act like high-bandwidth analog states that shine at short depth and scale best through grounded parallel search.

| Aspect | Token RL | Continuous Latent RL |
| :--- | :--- | :--- |
| **Exploration** | Tokens stay on-distribution automatically. | Isotropic noise lands off-manifold; stay inside a codebook simplex or controllable subspace. |
| **Gradients & KL** | Categorical log-probs and KL are dimension-free. | Scale losses by effective DoF; keep KL to prevent collapse without pinning high init σ. |
| **Verification** | Readable text exposes shortcuts immediately. | Always run `K=0 / Zero / Random` ablations; ground world models with independent ensembles + calibration. |
| **Scaling lever** | Longer serial chains; ideal for math and code. | Short depth (`K≈4`) + parallel self-scored search (`N=1→16`); ideal for vision, generation, and control. |
| **Co-adaptation** | Light SFT warmup is safe; single readout head. | Update latents and readout jointly; skip heavy SFT on native tasks, distill on new ones. |

```bash
# Reproduce world-model calibration ablation (CPU, 3 seeds)
python scripts/repro/run_v18_common_mode_dyna_ablation.py

# Re-render all 6 static figures in assets/rl_blog/
python scripts/figures/render_rl_latent_space_figs.py
```
