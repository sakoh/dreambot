# Pilot evaluation, November 30, 2026

**Selected adapter.** Step 24 at rank 16, trained on the distilled Q4 Klein 4B with Adam at 0.00004. Across two selection scenes, step 8 closely resembled the base, step 16 showed a mild simplification, step 24 grouped shadows into larger shapes, and step 32 lost facial and masonry detail in dark areas. The exported file contains all 30 trained matrices across 15 projections. [Checkpoint comparison](../evaluation/comparisons/pilot-v1-selection.png)

## Fixed-seed comparisons

The 11 prompts use seeds 91370 through 91380. Every arm uses the same text, including the trigger, the same 512 × 512 canvas, four denoising steps, guidance 1 and exact base revision. The images below came straight from Dreambot before any art-tool conversion. Columns A, B and C show the base, strength 1.0 and strength 0.5. [Full contact sheet](../evaluation/comparisons/pilot.png) · [Per-prompt diagnostics](../evaluation/comparisons/pilot.json)

| Median across 11 prompts | Base | Strength 1.0 | Strength 0.5 |
|---|---:|---:|---:|
| Distinct RGB colors | 60,108 | 43,970 | 60,229 |
| Pixels exactly in the 52-color master | 0.0168% | 0.0149% | 0.0317% |
| Aligned 4 × 4 blocks of one exact color | 2.14% | 4.88% | 2.00% |
| Mean absolute RGB difference from base at 128 × 128, on a 0–255 scale | 0 | 17.59 | 10.30 |
| Closest training image, mean absolute RGB difference at 32 × 32 | 24.39 | 20.97 | 22.81 |

Strength 1.0 simplifies the candle bodies, window frames, knight's armor and the forest's distant layers. The stronger dark outlines help the knight read at reduced size. The torch pair still frames the door and the cloth banner still reads as cloth. On the hunter and gargoyle the deepest shadows swallow parts of the figure. Strength 0.5 preserves more lit stone and cloth detail. Neither strength consistently produces a side elevation. The corridor still recedes toward a vanishing point.

The bat is the clearest adherence failure. At full strength it becomes a winged humanoid. All three arms fill the requested dry fountain with water. The full-strength skeleton changes pose and acquires an extra object. The tileset becomes more regular, but the grid still needs extraction, native-size redrawing and seam checks. Character identity across animation frames was not evaluated. The recurring moons, gates and dark central figures are plausible signs of a narrow reference distribution. The inexpensive thumbnail distance can surface composition or palette similarities. It cannot establish originality or rule out memorization.

**Influence control.** On e01, full-resolution RGB MAE from base was 1.74 at zero strength, 15.43 at half strength and 23.12 at full strength. mflux reported 30/30 matching keys and re-quantized the 15 touched Q4 layers to Q8 when baking. Its diagnostic reported 65% of the update retained at strength 1.0 and 37% at strength 0.5. This explains why the zero-strength load can perturb the base and why the slider is nonlinear. Use the bare base as arm A. A zero-strength render, key counts and the strength response together distinguish adapter influence from rounding.

## Unseen subjects and references

Six image/caption pairs were reserved before training. At new seeds the adapter reproduced the stag's lantern and simplified the woodland and arch, while the white-haired traveler remained on a light background. The violet effect gained a dark field and still looked smooth. The six pairs provide limited evidence for transfer to new subjects. The validation prompts contain less explicit art direction than the fixed suite, making the remaining dependence on prompt wording visible. [Held-out comparisons](../evaluation/comparisons/heldout.png)

A separate pre-training experiment compared a plain prompt, a fingerprint of the lantern bearer using `--sref @1 --sv 3`, and a three-reference Lookbook using `--p CODE --sv 3`. Each used seed 4291 and a 1024-square canvas. The reference treatments shift the color and framing. On the finalized reference set both produce an additional lantern and retain fine illustration detail. The experiment was repeated after the palette adjustment. The style descriptions come from a local VLM and the trial outputs stay outside the training set. [Reference comparison](../evaluation/comparisons/style-references.png)

## Performance on the M5 Ultra

| Measurement | Observed result |
|---|---:|
| 48 original renders, median request wall time | 0.802 s/image |
| Candidate generation peak MLX allocation | 5.26 GB |
| 32 training pairs, total encode time | 3.13 s |
| 32-update pilot, wall time inside instrumented runner | 28.29 s |
| Median interval between gradient updates | 0.565 s |
| Training peak MLX allocation | 16.25 GB |
| Trainer process peak RSS reported by macOS | 4.91 GB |
| Loss range, 32 updates | 0.126–1.812 |
| Pre-clipping gradient norm range | 0.0149–4.5855 |
| Step-24 checkpoint with optimizer and iterator | 16,384,771 bytes |
| Standalone adapter | 5,902,100 bytes |

Wall time covers model setup, cached encodings, previews and checkpoint writing within the runner. Process startup is additional. The RSS and MLX counters cover different allocations and should not be added. A linear extrapolation of the median update interval gives 4.7–14.1 minutes for 500–1,500 updates. With the observed training-loop average including periodic saves/previews (21.3 s for 32 updates), the estimate is about 5.6–16.7 minutes plus setup. These projections assume the same resolution, batch, targets and monitoring cadence. Saving every eight updates would also generate roughly 1–3 GB of archives at those lengths. A post-run `pmset -g therm` reported no recorded thermal or performance warning. Temperatures and sustained throttling were not sampled.

## Production and next experiment

A 24 × 32 scout derived from p46 has eight opaque colors and binary alpha after silhouette cleanup and native-pixel scarf and armor edits. An 8 × 8 wall tile derived from p27 has six colors and zero opposite-edge mismatches. These exercise the separate production path. The untouched generation suite remains far outside the master palette. [Native examples](../evaluation/comparisons/examples/preview.png) · [Validation measurements](../evaluation/comparisons/examples/validation.json)

After visual approval, test a balanced set of hand-corrected profile sprites, orthographic corridors and dark-on-midvalue silhouettes. Keep the current model, rank, prompts, seeds and checkpoint cadence fixed for that comparison. Review the bat silhouette, hunter/background separation and side-on geometry first. Extending this synthetic dataset for hundreds more steps without correcting those examples risks reinforcing its most frequent mistakes.
