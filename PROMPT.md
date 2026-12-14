# Original task prompt (verbatim, 2026-12-14)

> # KNIGHT 2D ASSET LAB — LOCAL CHARACTER DECOMPOSITION, RIGGING & ANIMATION
>
> You are the lead engineer responsible for researching, installing, optimizing, and testing an entirely local image-to-animated-character pipeline on HZKNIGHT.
>
> This is a hands-on implementation and benchmarking assignment, not merely a research assignment.
>
> Use available free agents for parallel research and independent review. Prefer Ember MAX reviewers if genuinely available; otherwise use the strongest authorized free alternative.
>
> Do not invoke paid APIs, premium Astra models, or change provider privacy consent settings.
>
> ## 1. Primary objective
>
> Given a single original character illustration, demonstrate the ability to:
>
> 1. Prepare the original image.
> 2. Separate it into meaningful transparent image layers.
> 3. Reconstruct hidden regions.
> 4. Export an editable layered PSD.
> 5. Construct an animation rig.
> 6. Animate the character in a local browser.
> 7. Demonstrate blinking, eye movement, head movement, mouth animation, and hair physics.
> 8. Test optional local webcam tracking.
> 9. Verify image fidelity and animation quality.
> 10. Preserve the complete workflow as a reproducible local asset-generation pipeline.
>
> Use existing open-source implementations rather than rebuilding everything from scratch.
>
> Prioritize fully local processing and zero additional API expenditure.
>
> ## 2. Research and source verification
>
> Inspect the latest official documentation, releases, commits, issues, licenses, dependencies, and reproducible examples for:
>
> PRIMARY PROJECTS:
>
> https://github.com/pengx17/live2d-forge
>
> https://live2d-forge.pages.dev/stage/
>
> https://github.com/shitagaki-lab/see-through
>
> https://arxiv.org/abs/2602.03749
>
> https://github.com/Misakago/langcore-live2d-studio
>
> COMFYUI INTEGRATION:
>
> https://github.com/jtydhr88/ComfyUI-See-through
>
> https://github.com/Comfy-Org/ComfyUI
>
> https://github.com/city96/ComfyUI-GGUF
>
> AMD COMPATIBILITY:
>
> https://github.com/eviscerations/comfyui-rinsei
>
> https://github.com/SuperFurias/see-through-windows
>
> GENERAL IMAGE DECOMPOSITION:
>
> https://github.com/QwenLM/Qwen-Image-Layered
>
> https://huggingface.co/Qwen/Qwen-Image-Layered
>
> https://huggingface.co/unsloth/Qwen-Image-Layered-GGUF
>
> https://docs.comfy.org/tutorials/image/qwen/qwen-image-layered
>
> ALTERNATIVE RIGGING:
>
> https://github.com/MangoLion/stretchystudio
>
> https://github.com/Wzhang3912/image2live2d
>
> SUPPORTING TOOLS:
>
> https://github.com/ZhengPeng7/BiRefNet
>
> https://github.com/xinntao/Real-ESRGAN
>
> https://github.com/google-ai-edge/mediapipe
>
> Search recent community reports for:
>
> - RX 6700 XT gfx1031 compatibility.
> - Windows PyTorch ROCm support.
> - See-through AMD execution.
> - Low-VRAM diffusion inference.
> - NF4 compatibility on AMD.
> - Group offloading and block swapping.
> - ComfyUI ROCm optimization.
> - Live2D Forge local compilation.
> - Automatic character rigging quality.
>
> Distinguish developer-reported results, community experiments, and independently verified local measurements.
>
> ## 3. Hardware discovery and resource protection
>
> Expected HZKNIGHT hardware, subject to live verification:
>
> - Intel Core i9-14900F.
> - 32GB DDR5 RAM.
> - AMD RX 6700 XT 12GB.
> - Windows 10.
> - Existing Vulkan and ROCm inference infrastructure.
> - Canonical model storage at G:\LocalLLM\models.
>
> Do not assume the planned RTX 2060 12GB has been installed.
>
> Inspect actual GPU availability, RAM, disk space, drivers, ROCm, HIP, Vulkan, Python, Node.js, existing ComfyUI installations, Blender, FLUX, and asset-generation services.
>
> Check which GPU jobs are currently running.
>
> Do not interrupt AgentWorld benchmarks, Roblox development, local inference, Sunshine/Moonlight, or other existing workloads.
>
> Coordinate GPU reservations through existing Fleet controls where available.
>
> Run lightweight browser and compiler tests independently of GPU-heavy inference.
>
> Use only authorized local hardware.
>
> ## 4. Isolated installation
>
> Use an existing appropriate asset-generation workspace if one exists.
>
> Otherwise create an isolated experimental workspace such as:
>
> D:\ChatGPT-Work\knight\knight-2d-lab
>
> Reuse canonical model storage and existing caches to avoid unnecessary downloads.
>
> Do not fill the C: drive.
>
> Use separate virtual environments and pinned repository revisions.
>
> Do not overwrite production ComfyUI installations, Python environments, GPU drivers, or inference runtimes.
>
> Inspect third-party installation scripts before execution.
>
> Do not disable antivirus, TLS certificate verification, sandboxing, or system security controls.
>
> Use localhost-only services.
>
> Record installed versions, source commits, dependency versions, and model checksums or published revisions.
>
> ## 5. Phase A — Test the animation runtime first
>
> Install Live2D Forge using its current documented Windows or compatible local build procedure.
>
> Verify its CLI works.
>
> Verify Node.js 22+ or the current documented runtime requirement.
>
> Check Chrome or Edge WebGPU support.
>
> Inspect the documented stage commands, currently including:
>
> ```
> node tools/fetch_stage_extras.mjs --models
> node scripts/site.mjs sync
> node scripts/site.mjs qa
> node scripts/site.mjs serve 8798
> ```
>
> Verify commands against the pinned repository revision before execution.
>
> Check that port 8798 is available; otherwise use an isolated free port.
>
> Load an existing permitted demonstration character.
>
> Test:
>
> - Browser rendering.
> - Mouse-following gaze.
> - Blinking.
> - Head rotation.
> - Body motion.
> - Mouth animation.
> - Hair and accessory physics.
> - WebGPU stability.
> - Frame rate and responsiveness.
>
> Optional webcam testing requires normal user permission. Do not silently enable or record the camera.
>
> Capture screenshots and a short demonstration video.
>
> Install and test LangCore Studio separately as a reference if appropriate.
>
> Do not incorporate its restricted original mascot artwork into our assets.
>
> ## 6. Phase B — Install See-through
>
> Use the official See-through repository and current V3 model pipeline.
>
> Inspect the actual dependency requirements before installation.
>
> The upstream project documents Python 3.12, PyTorch, LayerDiff 3D, Marigold depth estimation, optional segmentation dependencies, and ROCm wheel alternatives.
>
> First validate whether the installed AMD runtime supports the required PyTorch operations.
>
> Test:
>
> - GPU detection.
> - Tensor allocation.
> - Matrix multiplication.
> - Convolution.
> - Attention.
> - BF16 and FP16 numerical support.
> - Required diffusion operations.
>
> Do not assume working llama.cpp ROCm proves working PyTorch ROCm.
>
> Prefer the existing stable AMD-compatible environment.
>
> Investigate native Windows ROCm, supported WSL2 execution, or an isolated compatible implementation if necessary.
>
> Do not blindly run the unofficial NVIDIA-only Windows installer on HZKNIGHT.
>
> If a compatibility issue is found, isolate and document the exact failing dependency, kernel, or operation.
>
> ## 7. Phase C — First local decomposition
>
> Use an upstream permitted sample image for the initial smoke test.
>
> Then create or select an original, fully clothed adult science-fiction character using existing local image-generation tools.
>
> Preferred original test character:
>
> A futuristic female AI operator representing KNIGHT, with:
>
> - Distinct front and back hair.
> - Readable eyes and facial features.
> - Dark futuristic uniform.
> - Graphite and scarlet design language.
> - Subtle technological accessories.
> - Front-facing neutral pose.
> - Clean silhouette.
> - Clearly visible facial features.
> - Transparent or simple background.
>
> This is a provisional test character, not an approved final Lilith design.
>
> Use another original character with different hair, clothing, and body proportions to test generalization.
>
> Begin with a conservative resolution and group offloading.
>
> Upstream documents the following basic invocation:
>
> ```
> python inference/scripts/inference_psd.py \
>   --srcp assets/test_image.png \
>   --save_to_psd \
>   --group_offload
> ```
>
> Adapt shell syntax and supported parameters to Windows or the selected environment.
>
> Check the actual CLI help.
>
> Preserve:
>
> - Original artwork.
> - Prepared RGBA image.
> - Individual transparent layers.
> - Layer names.
> - Z-order.
> - Depth maps.
> - Segmentation masks.
> - Inpainting results.
> - Layered PSD.
> - Inference logs.
> - Seed and model metadata.
>
> Verify the PSD opens correctly in a compatible local image editor or parser.
>
> Verify that separated layers genuinely contain independently editable pixel data.
>
> Do not report an ordinary flattened image as successful decomposition.
>
> ## 8. Phase D — Optimize See-through
>
> Use the initial successful configuration as the baseline.
>
> Developer-reported memory targets at 1280 resolution:
>
> - Full BF16: approximately 12–16GB VRAM.
> - Group offloading: approximately 10GB VRAM.
> - NF4 quantization: approximately 8GB VRAM.
>
> These are not guaranteed AMD results.
>
> Test supported configurations progressively:
>
> FAST SMOKE:
> - Resolution 512 or 768.
> - Reduced inference steps.
> - Conservative memory allocation.
>
> BALANCED:
> - Resolution 1024.
> - Approximately 30 inference steps.
> - Group offloading.
> - Reduced depth resolution where supported.
>
> QUALITY:
> - Resolution 1280.
> - Official recommended inference settings.
> - Highest stable precision.
>
> EXPERIMENTAL:
> - NF4 quantization, only if bitsandbytes and required kernels work correctly on the actual GPU.
> - Alternative attention implementations.
> - CPU offloading.
> - Block swapping.
> - Higher-resolution passes.
> - Cached model embeddings.
> - Mixed precision.
>
> Measure actual peak allocated and reserved VRAM, whole-device memory use, system RAM, paging, temperatures, total processing time, and output quality.
>
> Use identical source images and seeds for meaningful comparisons.
>
> Do not select a profile solely because it is fastest.
>
> Avoid repeatedly retrying configurations that crash or exhaust available memory.
>
> ## 9. Phase E — ComfyUI integration
>
> Inspect existing ComfyUI installations and AMD-compatible runtimes.
>
> Install ComfyUI-See-through in an isolated compatible environment.
>
> Inspect its packaged workflows and dependency requirements.
>
> Test the documented optimization candidates:
>
> - cache_tag_embeds=true
> - resolution_depth=720
> - resolution=1024
> - group_offload=true when needed
> - left/right body-part separation
>
> Compare native upstream inference against ComfyUI execution.
>
> Verify output equivalence at the semantic level.
>
> Save reproducible workflow JSON files.
>
> Do not assume a workflow succeeded merely because nodes executed. Inspect the generated layers and PSD.
>
> Investigate ComfyUI Rinsei if the existing environment cannot execute required AMD operations.
>
> Do not replace a working production runtime.
>
> ## 10. Phase F — Live2D Forge rig construction
>
> Use the locally generated See-through outputs with Live2D Forge.
>
> Inspect the current pipeline's required output directory structure.
>
> Forge's documented See-through workflow may require both body and higher-resolution head decomposition directories rather than an arbitrary PSD alone.
>
> Use the supported preparation, assembly, build, probe, and verification commands.
>
> Example documented command pattern:
>
> ```
> live2d-forge run clean.png -o avatar.k2d \
>   --backend seethrough \
>   --skip-prep \
>   --seethrough-dir ./seethrough_out \
>   --seethrough-head-dir ./seethrough_head \
>   --vlm off
> ```
>
> Use --vlm off for the initial fully local run.
>
> Do not use automatic hosted VLM discovery unless the provider, privacy policy, entitlement, and zero additional cost have been verified.
>
> Test the generated original character in the local WebGPU stage.
>
> Validate:
>
> - Correct layer order.
> - Facial symmetry.
> - Independent eyes and eyelids.
> - Eye clipping.
> - Mouth deformation.
> - Head movement.
> - Hair deformation.
> - Clothing continuity.
> - Accessory attachment.
> - Natural idle motion.
> - Physics stability.
> - No excessive stretching.
> - No exposed transparency holes.
>
> Inspect actual animated output.
>
> Do not claim professional-quality Live2D rigging solely because the compiler or automated verifier passes.
>
> Distinguish .k2d bundles from native Cubism .moc3 models.
>
> ## 11. Phase G — Qwen-Image-Layered
>
> Set up the actual Qwen-Image-Layered model, not ordinary Qwen-Image or Qwen-Image-2.1.
>
> Use the official ComfyUI workflow as the starting point.
>
> Inspect compatible GGUF loaders, text encoder, VAE, and latent-layer requirements.
>
> Candidate model sizes:
>
> - Q2_K: approximately 7.74GB.
> - Q3_K_M: approximately 9.01GB.
> - Q4_K_M: approximately 12.8GB.
>
> Start with Q3_K_M if runtime support and available memory permit.
>
> Use CPU offloading where necessary.
>
> Start at the official 640px resolution bucket and a small layer count of 3–4.
>
> Then test 6–8 layers and the 1024px bucket if practical.
>
> Use staged downloads. Do not download every quantization.
>
> Test three input categories:
>
> 1. Original character artwork.
> 2. Original science-fiction mech illustration.
> 3. Original industrial environment or game interface artwork.
>
> Evaluate whether the model preserves source appearance, isolates objects, reconstructs hidden regions, and produces usable transparency.
>
> Compare its character-decomposition quality with See-through.
>
> Do not assume general-purpose Qwen layers can be directly fed into Forge without semantic naming, alignment, and rigging preparation.
>
> ## 12. Benchmarking and visual QA
>
> Create a reproducible benchmark report.
>
> Collect:
>
> - Installation success.
> - Source and model versions.
> - Hardware configuration.
> - Backend.
> - Resolution.
> - Model precision.
> - Inference steps.
> - Layer count requested.
> - Layer count actually produced.
> - Decomposition time.
> - Rig compilation time.
> - Total end-to-end time.
> - Peak VRAM.
> - Peak system RAM.
> - Disk usage.
> - Rendering frame rate.
> - Inference stability.
> - Static reconstruction fidelity.
> - Motion quality.
>
> Measure static reconstruction using suitable alpha-compositing and pixel/perceptual metrics.
>
> Also perform independent visual inspection because numerical reconstruction metrics cannot establish animation quality.
>
> Compare original artwork, reconstructed artwork, and animated extreme poses.
>
> Run multiple repetitions on shortlisted profiles where practical.
>
> Use independent reviewers to identify:
>
> - Incorrect segmentation.
> - Missing image regions.
> - Unnatural facial motion.
> - Layer-order errors.
> - Texture degradation.
> - Occlusion reconstruction failures.
> - Broken physics.
> - Color changes.
> - Unsupported claims.
>
> Retain failed examples and do not manipulate expectations to obtain passing results.
>
> ## 13. Demonstration deliverables
>
> Produce at least:
>
> A. A working local animation demo using an existing permitted model.
>
> B. One original character decomposed locally into editable image layers.
>
> C. A layered PSD and a working animated rig generated from that character, if successful.
>
> D. A second original character demonstrating generalization.
>
> E. A Qwen-Image-Layered general-asset decomposition experiment, if hardware permits.
>
> F. Screenshots of original, decomposed, reconstructed, and animated outputs.
>
> G. Short local MP4 or WebM demonstrations.
>
> H. Reproducible launch scripts and workflow files.
>
> I. An engineering report containing measured performance and exact blockers.
>
> Leave the best working original character open in the local browser stage for direct user testing.
>
> ## 14. Future KNIGHT integration
>
> After the standalone pipeline is verified, inspect existing KNIGHT Fleet, OS, Cortex, Sculta, Blender, image-generation workflows, and authorized shared asset registries.
>
> Identify how to expose the new capability through existing infrastructure.
>
> Potential capabilities:
>
> - image.decompose.character
> - image.decompose.general
> - character.rig
> - character.animate
> - character.verify
> - asset.export.psd
> - asset.export.k2d
>
> Use existing resource arbitration and model lifecycle controls.
>
> Store verified technical results and model provenance in Cortex.
>
> Keep generated artwork separate from verified engineering knowledge.
>
> Preserve independent human artistic approval.
>
> Do not automatically publish assets or insert them into Mech Onslaught.
>
> Do not merge external project code into KNIGHT without reviewing license compatibility.
>
> The immediate priority is a functioning experimental asset laboratory, not a full production ecosystem redesign.
>
> ## 15. Failure handling
>
> If AMD compatibility blocks local See-through inference:
>
> 1. Preserve the working animation runtime.
> 2. Identify the exact compatibility blocker.
> 3. Test a documented lower-memory or compatible backend.
> 4. Investigate the existing ROCm-compatible ComfyUI environment.
> 5. Attempt a bounded alternative local implementation.
> 6. Document any remaining blocker.
>
> Only investigate ALONSO's authorized CUDA worker as a separate fallback if HZKNIGHT cannot complete the decomposition.
>
> Do not silently move private artwork to cloud inference services.
>
> Do not claim successful local generation if only a prebuilt demonstration model works.
>
> ## 16. Final report
>
> Report:
>
> - What was installed.
> - What genuinely runs locally.
> - What remains incompatible.
> - Exact launch instructions.
> - Local browser URL.
> - Output file paths.
> - Hardware utilization.
> - Benchmark comparisons.
> - Visual QA results.
> - Recommended FAST, BALANCED, and QUALITY profiles.
> - Repository commits and model revisions.
> - Remaining limitations.
> - Integration recommendations.
> - Rollback procedure.
>
> Preserve tested work in an isolated version-controlled checkpoint.
>
> Do not modify unrelated repositories.
>
> Begin by verifying the local animation runtime, then establish AMD-compatible character decomposition, construct an original animated character, optimize it, and test general-purpose image decomposition.
>
> Complete actual experiments rather than stopping after a plan.
