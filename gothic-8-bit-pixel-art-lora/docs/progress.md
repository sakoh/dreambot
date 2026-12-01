# Progress log

Local investigation and pilot completed November 30, 2026 on branch `worktree/silver-meadow-f1ef`, based on Dreambot `3bf10784013a28851ec7474dd341a6229f9c74e9`. The machine is a Mac Studio Mac17,15 with Apple M5 Ultra, 30 CPU cores, 64 GPU cores and 96 GB unified memory. macOS 27.2.1 build 26B131. Free storage was 125 GiB at inspection. Python 3.12.13, Dreambot 0.1.0, mflux 0.24.0, MLX and mlx-metal 0.32.4, mlx-vlm 0.7.12, Pillow 13.0.0.

| Stage | Completed work and evidence |
|---|---|
| Inspect | Ran `uv run dreambot doctor`, `system_profiler SPHardwareDataType SPDisplaysDataType`, `sw_vers`, `git rev-parse HEAD` and `git worktree list`. Doctor reported ready. Installed registry IDs were z-image-turbo, z-image-turbo-controlnet-union-2.1, schnell, dev, flux2-klein-4b, qwen-image, qwen-image-2.1, ming-image-design, moss-image-sft and seedvr2-3b. Complete repo/revision/quant inventory is in run-record.json. |
| Select | Inspected registry, plan/worker protocol, MLX constructor, library management, CLI, style/Lookbook behavior and tests. Read the installed mflux training runner, adapter, target mapping and serializer. Selected the cached Apache-2.0 4B distilled Q4 conversion. |
| Generate | Rendered 42 originals with Dreambot, then six additional candidates for lamps, bat silhouettes, terrain and figures. Kept raw outputs and per-render recipes, seeds, checksums and timings. No borrowed assets or third-party style LoRA. |
| Curate | Manually reviewed candidate and gridded sheets. Retained 38, rejected ten. Captions describe visible subjects. Examples include correcting a requested ruby locket to match the violet result, and rejecting a frontal corridor and an owl with a disconnected pendulum. Added a near-black ink ramp and replaced three studio mattes before training. |
| Reference test | Used the real web API in-process and a local MLX worker. Compared a single reference with a three-image Lookbook and a plain prompt. Kept all outputs out of training. Re-rendered the comparison with the final palette. |
| Smoke | Trained four pairs for four steps, saved a ZIP, restarted the process and resumed to eight. The optimizer advanced 0 → 4 → 8. Loss and gradients stayed finite. Exported all 30 changed matrices and verified 15 matched layers in Dreambot. High LR darkened e01 severely. An independent uninterrupted eight-step run reproduced every loss and final tensor exactly on this Mac. |
| Pilot | Reduced LR tenfold, trained 32 reviewed pairs for one epoch and saved at steps 0, 8, 16, 24 and 32. Inspected steps 8/16/24/32 at two fixed seeds. Selected step 24. |
| Evaluate | Generated A/B/C renders for 11 fixed prompts, a zero-strength control and six reserved subjects at new seeds. Reviewed contact sheets and recorded exact-color, grid and thumbnail-distance diagnostics. Generated and validated two native-size asset examples. |
| Install | Copied the trained adapter to the user's open-source/loras directory. Registered it from that local file via Dreambot's standard library command. Verified identical SHA-256 for the export, persistent copy and registered copy. CLI and web generation selected Klein by LoRA name, applied trigger and scale 0.75, and produced identical pixels. |
| Test | Ran the default Dreambot suite plus the three pixel regression tests. 698 passed, 16 real-model tests deselected by the repository's default marker, one Discord dependency deprecation warning. Real MLX was exercised separately by the pilot. Ruff check and formatting passed. |

The restricted shell initially hid Metal, blocked the uv cache lock and denied loopback socket binds in tests. A final eight-step regression used same-volume atomic checkpoint publication, resumed successfully at step four and matched the uninterrupted run exactly. The authorized host runs used the physical GPU, local cache and loopback tests successfully. Dreambot's background service, existing models and configuration were preserved.

**Reproduction commands.** The [workspace README](../README.md) contains the command sequence for the named runs, export, installation, web verification and asset checks. From the Dreambot root, the regression and environment commands used for the report are below.

```sh
uv run dreambot doctor
.venv/bin/pytest -q tests gothic-8-bit-pixel-art-lora/scripts/test_pixels.py
.venv/bin/ruff check gothic-8-bit-pixel-art-lora/scripts
.venv/bin/ruff format --check gothic-8-bit-pixel-art-lora/scripts
.venv/bin/mflux-train --config gothic-8-bit-pixel-art-lora/training/checkpoints/pilot-v1/config.json --dry-run
.venv/bin/dreambot loras info gothic-8-bit-pixel-art
pmset -g therm
```

**Pending decision.** User visual approval of the proposed 50/50 style and reference set is outstanding. The adapter is available for local concept work. Animation consistency, sustained training thermals and reliability across more seeds remain unverified. The next experiment is described in the [evaluation report](evaluation.md).

The public style name is **Gothic 8-bit pixel art**, with Dreambot ID `gothic-8-bit-pixel-art`. The compatibility link at `gothic8plus-lora` resolves paths embedded in earlier local checkpoints. Recorded captions and prompts retain their training trigger.
