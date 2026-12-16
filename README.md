# Wan2.2-TI2V-5B image-to-video comparison on Ascend A3

Both files are **model-generated videos**. They share the same bytes, so the two links also serve as a check on the toggle comparison. Each is a silent H.264 MP4, 1280 x 704, 121 frames at 16 fps (7.5625 s).

[OFF output](off.mp4) · [ON output](on.mp4) · [Timings](timings.txt) · [Raw runs](runs.jsonl) · [Tensor hashes](tensor-sha256.csv)

The experiment used vLLM-Omni f9f402038c9eb0f029c32c3457cb78921bac214a with the Wan implementation loaded into both processes. The tested Wan source and test files match the Python syntax trees in proposed commit 9f9ed6b5d842b1bba481de52e732bbfb9d9fd34e based on 1cf3236a6728268fbe16de830b17f4eee8a8f723. The original test ran before the final commit. The final repository head was not benchmarked separately.

Use the matching deploy YAML in this branch. Set MODEL to a local copy of Wan-AI/Wan2.2-TI2V-5B-Diffusers. The example image is examples/i2v_input.JPG, SHA-256 077e3d965090c9028c69c00931675f42e1acc815c6eb450ab291b3b72d211a8e.

```bash
for mode in off on on off
do
    python -u examples/offline_inference/image_to_video/image_to_video.py \
        --model "$MODEL" --image "$MODEL/examples/i2v_input.JPG" \
        --prompt "A cat playing with yarn" --height 704 --width 1280 \
        --num-frames 121 --num-inference-steps 50 --guidance-scale 4.0 \
        --seed 42 --deploy-config "wan-$mode.yaml" --output "$mode.mp4"
done
```

One A3 NPU, batch 1, BF16, TP/PP/SP 1, eager, VAE tiling, default FLASH_ATTN, no quantization. Python 3.12.13, vLLM 0.35.0+empty, vllm-ascend 0.0.0, torch 2.13.0+cpu, torch_npu 2.13.0, diffusers 0.42.1, transformers 5.19.0, MindIE-SD 3.3.4, npu-smi 26.1.1.

The first two runs saved each scheduler output and the raw VAE result to CPU, checked shape, dtype, finiteness, torch.equal and SHA-256 of contiguous tensor bytes. Peak allocation was read with torch.npu.max_memory_allocated() after resetting peak statistics before denoising and synchronizing at the last step. These two runs are excluded from timing. The four timing runs used fresh processes, one generation each, no additional warmup and no tensor capture. The example timer measures omni.generate, excluding startup and video encoding. timings.txt contains selected original progress and timer lines. runs.jsonl gives full per-run results. Only this sample and configuration were measured.

AI assistance from OpenAI Codex covered implementation, test execution, evidence packaging and writing.
