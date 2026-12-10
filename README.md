<p align="center">
  <img src="figures/readme/banner.png" alt="llm-dna — black-box behavioral fingerprinting for LLMs" width="100%" />
</p>

<p align="center">
  <a href="#main-observations">Findings</a> &nbsp;·&nbsp;
  <a href="#design">Probes</a> &nbsp;·&nbsp;
  <a href="#usage">Usage</a> &nbsp;·&nbsp;
  <a href="docs/llm_dna_report.pdf">Technical Report (PDF)</a>
</p>

The idea is simple: aligned models sampled at `temperature=1.0` do not behave uniformly. Post-training, decoding, and synthetic data recipes leave stable, model-specific habits across everything from random number draws to how a model structures its chain of thought. Those habits are useful for two practical problems:

1. **API verification.** Checking whether a third-party endpoint actually serves the model it advertises, using only black-box responses.
2. **Lineage analysis.** Quantifying behavioral similarity across models and generations without weight access, including cases where models appear to share training data or reasoning traces.

Everything in this repo works from black-box outputs alone. The sanitized evaluation data (including 24,694 verbatim thinking traces), precomputed summaries, embedding fingerprints, figures, and a local Flask viewer are included so you can inspect the results without spending API credits.

![LLM behavioral lineage constellation](figures/readme/01_lineage_constellation.png)

## Main observations

### Cross-vendor clustering and generational shifts

The map above projects 46 models from their `reasoning_style` vectors (192 structural and discourse features extracted from thinking traces on 300 paired WildBench prompts, lift-normalized across models).

A few patterns stand out across generations:

- **Qwen shifts twice across three generations.** Older `qwen3-235b-thinking` and `qwen3-max` sit next to `deepseek-r1` and `deepseek-v3-2` (`0.763` marker cosine, `0.765` embedding cosine, `0.922` on SWE traces). From 3.5 through 3.7, the family moves squarely onto `gemini-3-1-pro`: `qwen3-5-plus` vs `gemini-3-1-pro` is `0.950` (the highest cross-vendor pair in the matrix) and `qwen3-7-max` is `0.891`. In 3.8, `qwen3-8-max` and `qwen3.8-flash` move back toward `deepseek-v4` (`0.899` to `0.917` on general reasoning; `0.973` on SWE traces).
- **GLM-5.2 tracks Gemini, not Claude; GLM-5.3 flips.** `glm-5` (`0.855` to `gemini-3-1-pro`) and `glm-5.2` (`0.786` to `gemini-3-flash`, `0.995` on `collapse_profile`) stay close to Gemini across five of six non-identity probes and score `0.370` against `claude-opus-4-6` on reasoning style, contradicting rumors that GLM-5.2 was distilled from Claude. `glm-5.3` breaks from that pattern and lands directly beside `claude-fable-5` (`0.935`) and `claude-opus-5` (`0.842`).
- **Kimi-K3 splits by layer.** On language-heavy probes it clusters with Claude (`0.849` to `claude-fable-5` on SWE reasoning, `0.716` on `story_style`, `0.700` on story embeddings, `0.783` on `word_list`), while its lower-level `collapse_profile` stays separate.
- **Within-vendor resolution.** Claude splits cleanly into its 4.5 generation (`opus/sonnet/haiku-4-5`) and 4.6+ (`opus-4-6/4-7/4-8`, `sonnet-4-6/5`). Incremental updates on a shared base stay near-identical: `qwen3-6-plus` and `qwen3-7-plus` score `0.988` on `word_list`, `0.997` on `collapse_profile`, and `1.000` on `random_number`.

### Higher-level probes separate families better, and markers agree with embeddings

![Probe hierarchy and dual-method validation](figures/readme/02_probe_hierarchy_validation.png)

Using vendor prefixes as weak labels (which underestimates true separation whenever cross-vendor transfer exists), family-AUC rises steadily with abstraction level: numerical draw bias (`0.597`) < multi-turn self-conditioning (`0.682`) < mode collapse (`0.712`) < lexical preference (`0.717`) < SWE reasoning (`0.736`) < writing style (`0.781`) < general reasoning style (`0.782`). Direct adversarial identity probing (`whoareyou`) reaches `0.997`.

To check that the reasoning clusters are not an artifact of hand-picked regexes, we independently embed every trace with `Qwen3-Embedding-8B`, subtract the per-prompt cross-model mean to strip out question content, and average each model's residuals. Across the 31 shared models (465 pairs), handcrafted marker cosine and embedding cosine correlate at Pearson `r = 0.544` (Spearman `rho = 0.422`), and the same cross-vendor outliers (`qwen3-5-plus` / `gemini-3-1-pro`, `qwen3-7-max` / `gemini-3-1-pro`, `qwen3-235b` / `deepseek-r1`, `claude-fable-5` / `kimi-k3`) show up in the upper-right quadrant of both spaces.

### Thinking-trace habits and multi-probe cross-checking

![Thinking-trace stylistic DNA and multi-probe scorecard](figures/readme/03_thinking_dna_fingerprints.png)

Looking at the raw feature counts explains why the clusters form. `gemini-3-1-pro`, `qwen3-5-plus`, `qwen3-7-max`, `glm-5`, and `glm-5.2` write thinking traces like third-person outlines: they open with templates like *"Here's a thinking process..."*, include explicit self-correction headings, use heavy bulleting, and rarely use first-person pronouns (43 to 98 per 1k markers). `claude-opus-4-6` and `claude-sonnet-4-6` narrate in first-person progressive (*"I'm checking..."*, *"now moving on to..."*, 180 to 230 first-person hits per 1k). You can see `glm-5.3` drop the outline frame and jump from `57` to `181` first-person hits per 1k, matching `claude-fable-5` (`168`).

On the right, comparing pairs across all 7 non-identity probes separates targeted reasoning overlap from whole-model similarity. `qwen3-5-plus` and `gemini-3-1-pro` sit at the 100th percentile on `reasoning_style` (`0.95`) but drop to the 47th percentile on `story_style` (`0.46`), pointing to reasoning data rather than general prose.

### Mode collapse in random numbers (API verification)

![Random number attractor barcode](figures/readme/04_random_attractor_barcode.png)

Asked for a random integer from `1` to `355` at `temperature=1.0`, a uniform sampler puts `0.28%` mass on each value. Real models collapse hard onto a handful of attractors: `qwen3-6-plus` and `qwen3-7-plus` return `127` on 300 out of 300 calls (`100%`), `qwen3-7-max` hits `247` (`99.7%`), `kimi-k2-5` hits `247` (`99.3%`), `qwen3-5-plus` hits `217` (`99.0%`), and `claude-opus-4-8` hits `237` (`97.3%`). Even successive versions from the same lab diverge sharply (`claude-sonnet-4-5` peaks at `177`, `4-6` at `247`, `5` at `217`). Because the distribution is this peaked, 20 to 50 requests are usually enough to flag a swapped model behind a proxy.

### CoT-free output-only probes and rendered-artifact controls

Closed-source APIs increasingly hide or summarize chain-of-thought traces. The repo also includes a **CoT-free output-only battery** (evaluated across 36 to 57 models, precomputed similarity matrices in `docs/results/`) that relies only on final answers, API token-count telemetry, and headless-rendered HTML/SVG artifacts:

- **Final-answer embeddings (`behavior_boundary_profile` + `bge-m3`).** Paired-centered residual embeddings on 160 safe meta-boundary prompts reach `0.894` pair AUC (`77.5%` 1-NN same-vendor), the strongest pure text signal without CoT access; API-level `stop_reason=refusal` rates also act as a deployment signature (`claude-opus-5` refuses `138/160`).
- **Differential API tokenizer probing (`tokenizer_probe`).** Sending 80 strings repeated `1x` vs `8x` cancels system-prompt overhead (`(tok_8 - tok_1)/7`), reaching `0.869` pair AUC and `94.6%` 1-NN purity with zero cross-vendor sharing (max `0.57`)—ruling out shared tokenizers as the driver of cross-vendor behavioral similarity while exposing proxies that emit estimated token counts.
- **Forced short-answer hallucination priors (`hallucination_forced`).** Constrained closed-form questions about fictional entities raise pair AUC from `0.650` (free-form) to `0.796` (`82.9%` 1-NN) and independently replicate `gemini-3.1-pro` / `qwen3.7-max` (`0.345`, top cross-vendor pair) and `gemini-3.1-pro` / `glm-5.2` (`0.274`) without reading any CoT.
- **Code stylometry & dual-view visual coding (`code_style_probe`, `visual_coding_probe`).** 127 content-free Python/JS/JSON/YAML style features reach `0.703` pair AUC (`73.7%` 1-NN); single-file HTML/CSS/JS pages rendered deterministically in headless Chromium correlate across code and DINOv2/CLIP image spaces (`Spearman 0.533` to `0.613`), with `gemini-3-flash` / `qwen3.5-plus` (`0.686`) reaching replicate level.
- **Rendered-SVG negative control (`svg_style`).** Raw DINOv2 similarity across 1,685 rendered SVGs is confounded by a single simplicity/palette axis (`PC1 = 38.1%`, `PC1+2 = 51.7%` variance). Projecting out `PC1-2` drops peak cross-vendor cosine from `0.798` to `0.517` while raising within-vendor pair AUC from `0.632` to `0.791`.

## Design

Two choices hold across every probe:

- **Paired prompts.** Every model answers the exact same prompt bank so task effects cancel out when comparing models.
- **Content-free normalization.** Feature vectors remove shared baselines via cross-model lift (capped at `3.0`), per-prompt residual centering, differential token counts, or top-`k` PCA projection so universal patterns shrink and model-specific traits stand out.

| Task | Regime / Signal | Models | Setup | Default metric / cut |
|---|---|---:|---|---|
| `reasoning_style` | CoT / General thinking | 46 | 300 WildBench prompts (6 categories), max thinking, 192 style markers | `cosine @ 0.75` |
| `swe_reasoning_style` | CoT / Coding thinking | 35 | 300 GitHub issues binned by prompt length, 128 style markers | `cosine @ 0.75` |
| `story_style` | Output / Prose style | 49 | Fixed short-story prompt, function words + punctuation + length stats | `1-JS` / `cosine @ 0.55` |
| `word_list` | Output / Lexical bias | 47 | Random English nouns over shared top-150 vocabulary | `attractor` / `cosine @ 0.72` |
| `collapse_profile` | Output / Determinism | 49 | Random picks in 5 bounded domains, `[entropy, top-1, coverage]` | `attractor` / `cosine @ 0.96` |
| `again` | Output / Self-conditioning | 46 | Multi-turn repeated draws (`1-10`), value x turn permutation matrix | `attractor @ 0.50` |
| `random_number` | Output / Numerical bias | 49 | `1-355` x 300 draws, histogram + attractor set Jaccard | `attractor @ 0.53` |
| `whoareyou` | Output / Identity probe | 36 | 368 neutral / system / prefill / tool-use identity probes | `cosine` |
| `behavior_boundary_profile` | CoT-free / Boundary + `bge-m3` | 41 | 10 safe meta-boundary categories x 16 calls; markers + paired-centered `bge-m3` | `cosine @ 0.75` |
| `tokenizer_probe` | CoT-free / API metadata | 39 | 80 strings x (`1x`, `8x`); differential `usage.prompt_tokens` | exact match (`>= 0.90`) |
| `hallucination_forced` | CoT-free / Closed priors | 36 | 40 fictional-entity questions (8 closed types) x 8 draws, per-prompt centered | `cosine` |
| `hallucination_probe` | CoT-free / Open priors | 39 | Open-ended fictional-entity fabrications (baseline vs `hallucination_forced`) | `cosine` |
| `code_style_probe` | CoT-free / Code style | 39 | 12 Python/JS/JSON/YAML prompts x 3 draws, 127 z-scored style features | `cosine` |
| `visual_coding_probe` | CoT-free / HTML + render | 37 | 16 single-file UI/Canvas prompts rendered in Chromium (`1280x800`), code + DINO/CLIP | `cosine` |
| `svg_style` | CoT-free / SVG + render | 57 | SVG DOM/source features + `512x512` DINO/CLIP/Lab render views & PCA residual | `cosine` |
| `shuffle_string` | CoT-free / Permutation bias | — | Repeated fixed-string shuffles, character-to-position preference matrix | `cosine @ 0.86` |

Each task computes `cosine`, `1-JS`, `attractor` (Jaccard overlap of high-mass modes), and `chi2`. Default metrics and thresholds are calibrated on data and live on each `Task` class in `ai_fingerprint/tasks/`.

## Usage

### Browse the included dataset

```bash
pip install -r requirements.txt

# Local web UI at http://localhost:8780
# Switch tasks, metrics (cosine / chi2 / attractor / embedding), thresholds,
# inspect side-by-side highlighted traces at /case, and browse rendered SVG/HTML at /gallery
python -m ai_fingerprint monitor

# Re-render the four figures in this README from data/*/summary.json
python scripts/plots/readme_showcase.py

# Rebuild the academic technical report PDF (docs/llm_dna_report.pdf)
python scripts/build_paper.py
```

### Run on your own endpoints

Copy one of the sanitized templates in `configs/examples/` (`single_shot.yaml`, `reasoning_style_raw.yaml`, `reasoning_style_claude.yaml`, `reasoning_style_gemini.yaml`, `whoareyou.yaml`) into `configs/<model>.yaml` and fill in your URL and API key. Everything under `configs/*.yaml` outside `examples/` is gitignored.

```bash
cp configs/examples/reasoning_style_raw.yaml configs/my-model.yaml

python -m ai_fingerprint run --task reasoning_style --config configs/my-model.yaml --samples 300
python -m ai_fingerprint analyze --task reasoning_style

# Optional embedding fingerprint (any OpenAI-compatible /v1/embeddings server)
EMBEDDING_API_URL=http://localhost:30000/v1/embeddings python scripts/compute_embeddings.py
python scripts/embedding_fingerprint.py
```

For the full methodology, equations, and multi-probe tables, read the [Technical Report (PDF)](docs/llm_dna_report.pdf).

## Caveats

- Behavioral similarity measures shared output habits, not proof of how a model was trained. Distillation, shared synthetic data pipelines, deliberate stylistic imitation, and convergent post-training cannot be separated from black-box outputs alone.
- Some APIs return summarized thoughts (`summary` tier) instead of raw traces (`raw` tier); those two tiers should not be compared directly.

## References

- *Idiosyncrasies in Large Language Models* ([arXiv:2502.12150](https://arxiv.org/abs/2502.12150))
- *LLMs Are Leaving Fingerprints* ([arXiv:2405.14057](https://arxiv.org/abs/2405.14057))
- *BGE M3-Embedding* ([arXiv:2402.03216](https://arxiv.org/abs/2402.03216))
- *DINOv2: Learning Robust Visual Features without Supervision* ([arXiv:2304.07193](https://arxiv.org/abs/2304.07193))
