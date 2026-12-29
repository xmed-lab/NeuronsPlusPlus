# Setup

[Quick start](../README.md#quick-start) · [Stage guide](reproduction.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Environments

Use Bash, Python 3.11 and Linux with an NVIDIA GPU for reconstruction. The examples use PyTorch 2.5.1 and torchvision 0.20.1. Choose a compatible CUDA build for your driver. Linux dependency resolution and local CPU import checks passed. End-to-end GPU training and inference remain unverified.

For a CPU-only smoke test, run `python -m unittest discover -s tests` from the repository root. This uses only the Python standard library and Bash.

From the repository root, create the **core** environment for all stages except video synthesis.

```bash
python3.11 -m venv .venv/core
source .venv/core/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch, diffusers; print(torch.cuda.device_count(), diffusers.__version__)'
```

For **video stage 4**, keep core active and set a second interpreter. The launcher uses this interpreter only for synthesis.

```bash
python3.11 -m venv .venv/video
export NPP_VIDEO_PYTHON="$PWD/.venv/video/bin/python"
"$NPP_VIDEO_PYTHON" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$NPP_VIDEO_PYTHON" -m pip install -r requirements/video.txt
"$NPP_VIDEO_PYTHON" -m pip check
```

- Core uses Diffusers 0.23.0. The AnimateDiff pipeline needs 0.11.0. Both pin Hugging Face Hub 0.25.2 for compatibility. The launchers never install packages or change CUDA visibility. Use `CUDA_VISIBLE_DEVICES` to select GPUs. Set `MASTER_PORT` to an available port for concurrent Accelerate jobs (default 29500).
- The launchers expose the bundled SGM source on `PYTHONPATH`. For direct Python commands, run `export PYTHONPATH="$PWD:$PWD/generative_models${PYTHONPATH:+:$PYTHONPATH}"` in the repository root. The bundled SGM example requirements are separate.
- Raw preprocessing needs FFmpeg and a fresh environment with [requirements/preprocess.txt](../requirements/preprocess.txt). Legacy BLIP-2 caption generation additionally needs [LAVIS](https://github.com/salesforce/LAVIS) in a compatible environment. Use core for embedding generation. These optional steps are unnecessary with complete prepared annotations.
- SwanLab is off by default. Enable it only for authorized runs with the optional package, local credentials and `--use_swanlab` on the training script. Video logging can include images.

## Paths

Launcher flags override environment variables, which override defaults relative to the checkout. The launcher resolves explicit relative paths from the caller's working directory.

| Flag | Environment variable | Default | Contents |
|---|---|---|---|
| `--data-root` | `NPP_DATA_ROOT` | `data` | `NSD`, `cc2017_dataset`, `HCP_preprocessed` |
| `--weights-root` | `NPP_WEIGHTS_ROOT` | `pretrained_weights` | Shared weights and model caches |
| `--output-root` | `NPP_OUTPUT_ROOT` | `EXP` | Experiment checkpoints, outputs and logs |

Set the variables in the calling shell to use other locations. A preprocessing script's `--data-root` or annotation script's `--data-dir` selects a **single dataset directory**. Check each script's `--help` for raw input and output overrides.

## First reconstruction on NSD

Request [Neurons++ checkpoint access](https://huggingface.co/McGregorW/NeuronsPlusPlus) and [NSD annotation access](https://huggingface.co/datasets/McGregorW/NSD) separately. Use your approved account. Authenticate locally with `huggingface-cli login` or set `HF_TOKEN` outside the repository. Only load trusted checkpoints and data. Some files use Python object serialization.

Download the needed checkpoint only. Map its experiment directory under the output root as follows. Keep the suffix `subj_N/checkpoints/brain_model_last.pth` unchanged.

| Dataset | Hugging Face directory | Local directory under the output root |
|---|---|---|
| NSD | `exp_nsd_image` | `exp_image` |
| CC2017 | `exp_cc2017_video` | `exp_cc2017_video` |
| HCP | `exp_hcp_video` | `exp_hcp_video` |

For subject 1, the following commands download the checkpoint and selected data into the configured roots. The image and fMRI arrays are large. Check available disk space first.

```bash
python - <<'PY'
from shutil import copy2
from huggingface_hub import hf_hub_download
from npp_paths import output_root

name = "subj_1/checkpoints/brain_model_last.pth"
source = hf_hub_download("McGregorW/NeuronsPlusPlus", "exp_nsd_image/" + name)
target = output_root() / "exp_image" / name
target.parent.mkdir(parents=True, exist_ok=True)
if target.exists():
    raise SystemExit(f"Checkpoint already present at {target}")
copy2(source, target)
PY
python -m tasks_construction.download_NSD --include \
  betas_all_subj01_fp32_renorm.hdf5 coco_images_224_float16.hdf5 \
  unclip6_epoch0_step110000.ckpt sd_image_var_autoenc.pth bigG_to_L_epoch8.pth
python -m tasks_construction.download_NSD_ours --include \
  subj01_behav0_test.pt coco_labels_224_float16.hdf5 \
  coco_image_caption.pt coco_image_caption_emb.pt masks.tar.gz
tar -xzf "${NPP_DATA_ROOT:-data}/NSD/masks.tar.gz" -C "${NPP_DATA_ROOT:-data}/NSD"
bash scripts/run_image.sh 3 enhance 1
```

Check that `NSD/masks/` contains `key_objects_info_with_emb.json` and `key_objects_masks.pt`. The helper for [MindEye2 resources](https://huggingface.co/datasets/pscotti/mindeyev2) places shared weights in `NSD`. The launcher searches the weights root first, then this legacy location. To refine images, also download `zavychromaxl_v30.safetensors` from MindEye2. For training, add `convnext_xlarge_alpha0.75_fullckpt.pth` from MindEye2 and `coco_tokens_avg_proj.pth` from the NSD annotations.

**Model caches.** First use can fetch GPT-2, Microsoft GIT large COCO, OpenCLIP ViT-bigG-14, Stable Diffusion v1.5 and, for captions, Salesforce BLIP-2 OPT-2.7B. Metrics also use pretrained vision classifiers, CLIP and Torch Hub. The launcher honors existing `HF_HOME` and `TORCH_HOME`. Defaults are `huggingface` and `torch` under the weights root. Some libraries have their own caches. For offline operation, populate all required caches first. A dry run only prints commands.

## Video resources

Use [CC2017](https://huggingface.co/datasets/gongzx/cc2017_dataset) or request access to [preprocessed HCP](https://huggingface.co/datasets/McGregorW/HCP_preprocessed). The [stage guide](reproduction.md) lists the frame preparation step and extra training annotations.

Video synthesis uses [control.yaml](../configs/NeuroClips/control.yaml) and Stable Diffusion v1.5. Place the following four files under the weights root. A legacy checkout with the same subdirectories under root-level `models` also works. The table lists upstream SHA-256 identifiers from public file metadata. Verify your copies locally with `sha256sum` before loading.

| Source | Relative path | SHA-256 |
|---|---|---|
| [animatediff @ fdfe36af](https://huggingface.co/guoyww/animatediff/blob/fdfe36afa161e51b3e9c24022b0e368d59e7345e/v3_sd15_adapter.ckpt) | `Motion_Module/v3_sd15_adapter.ckpt` | `fd2d8e26480f6ab013c1e6af86fdf1dedbb1ed5baf850ccd5f365f39d6c3472c` |
| [animatediff @ fdfe36af](https://huggingface.co/guoyww/animatediff/blob/fdfe36afa161e51b3e9c24022b0e368d59e7345e/v3_sd15_mm.ckpt) | `Motion_Module/v3_sd15_mm.ckpt` | `2412711886f61091846f53204aabc38aa6e09356d62a9808abe4daa802168343` |
| [animatediff @ fdfe36af](https://huggingface.co/guoyww/animatediff/blob/fdfe36afa161e51b3e9c24022b0e368d59e7345e/v3_sd15_sparsectrl_rgb.ckpt) | `SparseCtrl/v3_sd15_sparsectrl_rgb.ckpt` | `c93f27a3cd15edf99bbddf4522509f2e831f515cc7db9c820d955037ddafbe45` |
| [animatediff_t2i_backups @ 32da2bfe](https://huggingface.co/guoyww/animatediff_t2i_backups/blob/32da2bfe2e4ede607dc4017a353a8c7f0822b4d0/realisticVisionV60B1_v51VAE.safetensors) | `DreamBooth_LoRA/realisticVisionV60B1_v51VAE.safetensors` | `15012c538f503ce2ebfc2c8547b268c75ccdaff7a281db55399940ff1d70e21d` |
