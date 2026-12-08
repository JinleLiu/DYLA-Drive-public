# Model identities

Base model: [DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/tree/6e8885a6ff5c1dc5201574c8fd700323f23c25fa), revision 6e8885a6ff5c1dc5201574c8fd700323f23c25fa. Use its own tokenizer and chat template, right padding, and BF16 SDPA inference on a supported CUDA device.

The final project adapter was selected after training initialized from R36 seed 3601. R38 seed was 3801. The actual R38 adapter_model.safetensors SHA-256 is ad47ce43d751456031a961e45fdc7b3ad279b490a14e569b4e699ebbfad22d3b. The initialization adapter SHA-256 is 6099080cae8f55c6151a5f2dc77bf158b55761bbfdd7c18d49a51832455e6aff. This code release accepts a user-provided adapter; the project checkpoints and evaluation data are held in the private reproducibility archive.
