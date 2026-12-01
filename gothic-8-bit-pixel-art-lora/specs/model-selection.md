# Model selection on this Mac

| Dreambot base | Weight terms recorded locally | MLX training evidence in mflux 0.24.0 | Inference and practical tradeoff |
|---|---|---|---|
| **FLUX.2 Klein 4B, distilled Q4** | Apache-2.0 in the cached conversion card, tracing to the BFL 4B model | TrainingRunner dispatches to Flux2TrainingAdapter with an explicit local model_path. It can wrap quantized linear layers. | Installed. Four denoising steps. Good initial character silhouettes and side elevations in the contact sheet. The 4B base/non-distilled variant is a different checkpoint. |
| **Z-Image Turbo, alternative** | Apache-2.0 in Dreambot registry | ZImageTrainingAdapter plus mandatory ostris assistant weights. The assistant is absent from the local hub cache. | Installed Q4/Q8. Nine default steps in the registry. Dreambot documents real Z-Image LoRA tests. Acquiring and checking the assistant would be required for this recipe. |
| FLUX.2 Klein 9B | FLUX non-commercial weight terms in registry | Same Flux2 text-to-image training branch, different transformer dimensions and weights. | Absent. Larger model, same four-step distilled schedule. Lower priority for commercial reuse. |
| FLUX.1 dev | FLUX dev non-commercial weight terms | TrainingRunner raises an unsupported-model error for FLUX.1. | Installed, LoRA inference available. Slower multi-step schedule. Would need a separate trainer and conversion validation. |
| FLUX.1 schnell | Apache-2.0 in cached upstream card | Same FLUX.1 training limitation | Installed, fast inference. Permissive alternative for generation. |
| ERNIE-Image / Krea 2 | Apache-2.0 / Krea 2 community license | Dedicated adapters in TrainingRunner | No installed matching snapshots in doctor. Would add downloads and a new compatibility test. |
| Qwen-Image 2512 / MOSS-Image SFT | Apache-2.0 in registry | Neither has a matching training branch here | Installed for inference. No measured training or comparative pixel-art quality on this Mac. |

Dreambot exposes generation, references, LoRA selection and library management. It has no training subcommand or training request in its worker protocol. The separate training process uses the **already locked** mflux library. No second framework or PyTorch diffusion training stack is needed. Pixel quality comparisons between model families and training speed for the alternatives remain unmeasured.

Dreambot's documented LoRA-capable families include Z-Image, FLUX.1/2/3, Qwen-Image, Krea 2, Anima, ERNIE-Image, MOSS-Image, FIBO 2 and Ideogram 4. Capability depends on the chosen operation and constructor. The real loader rejects a constructor without lora_paths. Iris, Lens, Boogu, Ming-Image and first-generation FIBO are listed as unsupported. This pilot validates one exact 4B txt2img snapshot.

The Flux2 training adapter writes transposed matrices with keys such as `transformer.transformer_blocks.0.attn.to_q.lora_A.weight`. Its native safetensors member is accepted directly by Flux2LoRAMapping. The ZIP also holds optimizer, iterator, loss and config state for resuming training. Only its adapter member goes into Dreambot. Keep the default training multiplier of one (no custom alpha) with this exporter. No third-party style LoRA or game asset entered the dataset.

Local primary sources are Dreambot's registry, MLX backend, README and locked mflux code under `.venv/lib/python3.12/site-packages/mflux/models/{common/training,flux2/training_adapter}`. The cached 4B conversion card and original model are identified below. Licensing here records model metadata at the observed revision.

[Quantized model card at the tested revision](https://huggingface.co/mflux-community/flux2-klein-4b-mflux-q4/blob/794cd159538149ad9830848508c31f0ea7088e58/README.md) · [Upstream 4B model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
