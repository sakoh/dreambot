# Gothic 8-bit pixel art

A local Dreambot art pipeline for original gothic action-platformer concepts. The pilot LoRA is installed as **Gothic 8-bit pixel art** for **flux2-klein-4b**. It uses a 52-color reference palette, four-step Klein inference, and an independent native-size asset conversion and validation pass.

## Use the installed adapter

From the Dreambot checkout, try this prompt. The library ID is `gothic-8-bit-pixel-art`. Dreambot selects the registered base and inserts the original training trigger `gothic8plus` automatically.

```sh
uv run --frozen dreambot imagine --no-open "a lantern bearer under a stone arch, side-view gothic pixel art --lora gothic-8-bit-pixel-art:0.75 --raw --n 1 --seed 4291"
```

In the local web app, select **Gothic 8-bit pixel art** in the LoRA picker and adjust the strength on its chip. The prompt above also works in the web prompt bar. Start at 0.75. At 1.0, expect larger clusters and simpler backgrounds. The same prompt and seed rendered identical 1024 × 1024 RGB pixels through the CLI and the web app's authenticated generation endpoint during verification.

| Local file | Purpose |
|---|---|
| `~/Documents/work/open-source/loras/gothic-8-bit-pixel-art.safetensors` | User's persistent copy |
| `~/Library/Application Support/Dreambot/loras/gothic-8-bit-pixel-art.safetensors` | Dreambot library copy, with adjacent registration TOML |
| `exports/gothic-8-bit-pixel-art.safetensors` | Worktree export, with adjacent provenance JSON |
| `training/checkpoints/pilot-v1/results/checkpoints/0000024_checkpoint.zip` | Selected complete training state |

All three adapter copies have SHA-256 `059e5cf31615c31205f61cd613516d2f717c7cc9e16a576f5ba62ac6c5746ac0`. The selected checkpoint is step 24 from a 32-update pilot. No full training run has been committed to.

## Review the pilot

- [Art direction](specs/art-direction.md), [master palette](specs/palette.json) and [asset budgets](specs/asset-constraints.json)
- [Model selection](specs/model-selection.md) and [machine-readable run record](docs/run-record.json)
- [48 raw candidates](evaluation/comparisons/candidates.png), [38 curated references](evaluation/comparisons/references.png), [review decisions](dataset/review.json) and [dataset manifest](dataset/manifest.json)
- [Style-reference and Lookbook comparison](evaluation/comparisons/style-references.png), [checkpoint selection](evaluation/comparisons/pilot-v1-selection.png), [11-prompt strength comparison](evaluation/comparisons/pilot.png) and [held-out subjects](evaluation/comparisons/heldout.png)
- [Evaluation and benchmarks](docs/evaluation.md), [progress log](docs/progress.md) and [native sprite and repeat tile](evaluation/comparisons/examples/preview.png)

## Reproduce locally

Use the Dreambot repository containing this directory at base commit `3bf10784013a28851ec7474dd341a6229f9c74e9` and its `uv.lock`. The pilot integration lives on `worktree/silver-meadow-f1ef`. A fresh machine needs the locked Python packages and a complete local snapshot of `mflux-community/flux2-klein-4b-mflux-q4`, revision `794cd159538149ad9830848508c31f0ea7088e58`, in the standard Hugging Face cache. Dreambot's style-reference experiment also uses the locally cached Qwen2.5-VL-7B-Instruct-4bit. The generation and training scripts force offline model access.

These commands start at the repository root. Run them in the same shell. The names below assume a clean reproduction directory. On the existing checkout choose new training run names to keep the recorded checkpoints. Matching renders can be reused. A different adapter or recipe in an existing evaluation arm raises an error. Use a separate checkout for a new experiment.

```sh
uv sync --frozen --offline
uv run --frozen --offline dreambot doctor
source .venv/bin/activate
cd gothic-8-bit-pixel-art-lora
mkdir -p training/logs
python scripts/render.py candidates > training/logs/generate.log 2>&1
python scripts/review.py sheet
python scripts/review.py prepare
python scripts/web_check.py styles > training/logs/style-check.log 2>&1
```

**Curation.** Generation uses Dreambot's real MLX backend with explicit weights, seeds, dimensions and guidance. Each original has PNG metadata and a JSON sidecar. The tracked raw-file checksums include rejects. The accepted set contains 32 training and six held-out examples with distinct IDs and content hashes. Review the candidate sheet before updating decisions. In `dataset/review.json`, either give a reason for rejection or caption the actual visible subject. The preparer prepends the trigger, maps to the master palette and writes the logical grid at 4×. Three reviewed isolated assets use explicit matte replacement. These reference images allow 16 colors per concept. The asset validator enforces the tighter production budgets.

**Smoke test.** This stages four reviewed pairs and interrupts after a completed checkpoint. The second command restores the adapter, optimizer moments and iterator. The third is the uninterrupted control. Smoke validation requires finite losses, nonzero finite gradients, changed tensors, an advancing optimizer and visible inference response.

```sh
runs=training/checkpoints
python scripts/train.py smoke smoke-v1 --stop-after 4 > training/logs/smoke.log 2>&1
python scripts/train.py smoke smoke-v1 --resume "$runs/smoke-v1/results/checkpoints/0000004_checkpoint.zip" > training/logs/resume.log 2>&1
python scripts/train.py smoke smoke-continuous > training/logs/continuous.log 2>&1
python scripts/export.py "$runs/smoke-v1" 8 exports/smoke.safetensors
python scripts/render.py baseline
python scripts/render.py full --trial smoke --only e01 --adapter exports/smoke.safetensors
python scripts/compare.py smoke
```

**Bounded pilot.** The pronounced darkening in the smoke comparison motivated the lower pilot learning rate. The pilot configuration processes one epoch. Review the selection sheet before exporting. Step 24 is the choice for the recorded run.

```sh
python scripts/train.py pilot pilot-v1 > training/logs/pilot.log 2>&1
python scripts/shortlist.py "$runs/pilot-v1" 8 16 24 32
python scripts/export.py "$runs/pilot-v1" 24 exports/gothic-8-bit-pixel-art.safetensors
adapter=exports/gothic-8-bit-pixel-art.safetensors
python scripts/render.py full --adapter "$adapter"
python scripts/render.py half --adapter "$adapter"
python scripts/render.py zero --only e01 --adapter "$adapter"
python scripts/compare.py pilot
python scripts/heldout.py "$adapter"
python scripts/audit.py "$runs/smoke-v1" "$runs/smoke-continuous" "$runs/pilot-v1" "$adapter" docs/run-record.json
```

The wrapper materializes an mflux config in each run and copies only manifest-listed training pairs into its own data directory. It verifies the staged files before resuming. `preview.txt` carries an evaluation prompt and has no paired training image. mflux's periodic *batch loss* uses training examples. The six withheld subjects are evaluated separately. Edit `configs/pilot.json` for a new run's rank (each target), Adam learning rate, maximum resolution, epochs or batch size. The native trainer schema uses epochs and a separate denoising `steps` field. For 32 examples and batch size one, one epoch is 32 optimizer updates. The supplied configs use FP32 LoRA factors and frozen Q4 base weights.

For a config-only check after staging, run `mflux-train --config "$runs/pilot-v1/config.json" --dry-run`. For resuming after interruption, pass the latest complete ZIP to `scripts/train.py pilot RUN --resume PATH`. The wrapper adds local timing, gradient diagnostics and the optional checkpoint pause. Its scoped instrumentation runs only inside the training process. The Dreambot service uses its usual loader.

**Registration on a fresh installation.** The current Mac already has the following installation. From this directory, use the selected local file. The copy and registration commands preserve an existing named adapter. Check the hash before using a previously populated destination.

```sh
library="$HOME/Documents/work/open-source/loras"
mkdir -p "$library"
cp -n "$adapter" "$library/gothic-8-bit-pixel-art.safetensors"
cmp "$adapter" "$library/gothic-8-bit-pixel-art.safetensors" && dreambot loras add "$library/gothic-8-bit-pixel-art.safetensors" --name gothic-8-bit-pixel-art --title "Gothic 8-bit pixel art" --base flux2-klein-4b --trigger gothic8plus
dreambot loras list
python scripts/web_check.py adapter
```

The last command uses the installed library with a temporary Dreambot home. It submits the same prompt through the actual CLI and the local web application's ASGI routes, checks the trigger, model and strength, and compares both images. It requires no external web server or account.

## Produce and validate a native asset

```sh
python scripts/examples.py
python scripts/pixels.py sprite evaluation/comparisons/examples/sprite.png
python scripts/pixels.py tile evaluation/comparisons/examples/tile.png --repeat
python scripts/pixels.py sprite evaluation/comparisons/examples/sprite.png --output training/sprite-preview.png --scale 4
pytest -q scripts/test_pixels.py
```

For a new sprite, supply a cropped or masked RGBA cutout, then use `sprite INPUT --output OUTPUT`. For a tile or metatile, crop a square source first. A complete screen uses a 16:9 crop. Conversion uses nearest-neighbor sizing, hard alpha and weighted selection from the master palette. Validation checks logical dimensions, equal-color integer pixel blocks, alpha, palette membership, sprite colors and individual 8 × 8 tile budgets. The seam report measures opposite-edge mismatches. Use `--repeat` for an asset designed with identical opposite borders, then inspect a repeated field. For an 8 × 8 tile that needs matching seams, add `--match-borders --output OUTPUT` to carry its top and left edges across the repeat. A valid periodic texture can also cross the border with changing pixels. Character identity, material boundaries, lighting and unattractive joins still require an artist's eye.

Weights, runtime databases, generated datasets, checkpoints and individual evaluation runs are excluded from Git. Reproduction recipes, review decisions, captions, digests and small review sheets are tracked. A full training run requires visual approval of the proposed standard and references.
