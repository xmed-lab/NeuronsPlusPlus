<div align="center">

# Neurons++

**A Unified Visual-Stream Framework for Image and Video Reconstruction from fMRI with Model-Level Neural-to-Visual Interpretability**

Haonan Wang, Yuchen Wang, Jingyu Lu, Qixiang Zhang, Lehan Wang, Xuanqi Huang, and Xiaomeng Li

[![arXiv preprint](https://img.shields.io/badge/arXiv-2610.13763-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2610.13763)
[![Request access to checkpoints](https://img.shields.io/badge/Hugging%20Face-Request%20access-ffcc4d?style=flat-square&logo=huggingface)](https://huggingface.co/McGregorW/NeuronsPlusPlus)

</div>

Neurons++ reconstructs images and videos from fMRI with a shared decoder. An image is a single frame in the same visual stream used for video.

[Quick start](#quick-start) · [Setup](docs/setup.md) · [Training and evaluation](docs/reproduction.md)

[![Overview of the visual stream, four decoding tasks, model probes and cued imagery](assets/overview.png)](assets/overview.png)

Building on [Neurons (ICCV 2025)](https://github.com/xmed-lab/NEURONS), the **Serial Visual Decoupler** organizes four tasks in sequence. It predicts an object mask, recognizes concepts, describes the scene and reconstructs a coarse visual stream.

## Selected results

The revised manuscript reports the scores below. The [public preprint](https://arxiv.org/abs/2610.13763) has a shorter title and covers earlier experiments. Local checks covered code and configuration only. We have not rerun the benchmarks for this release.

| Benchmark | Metric ↑ | Neurons++ | Reference from Table I |
|---|---|---:|---|
| CC2017 · video | 2-way | 87.1% | Neurons 86.3% ± 3% |
| | 50-way | 27.9% | Neurons 26.2% ± 1% |
| HCP · video | 2-way | 85.0% | Splits differ |
| | 50-way | 19.9% | Splits differ |
| NSD · image | PixCorr | 0.366 | BrainIT 0.386 |
| | Inception-v3 | 96.2% | BrainIT 97.3% |

Video scores average three participants per dataset. HCP uses 355 unique clips per participant. NSD scores average S1, S2, S5 and S7 on 1,000 shared test images. The NSD evaluation uses mask enhancement and a blend of 60% refined and 40% coarse reconstruction.

### What does each stage represent?

[![Stage-to-target similarity, agreement across decoder stages and sensitivity to input ablations](assets/decoupling.png)](assets/decoupling.png)

On 998 valid NSD images, each target showed its highest representational similarity at its designated stage for all four participants (**16/16** comparisons). Mean off-diagonal CKA was 0.487 across stages and 1.000 for shared inputs. These measurements describe how the decoder represents each task.

### Zero-shot transfer to cued mental imagery

With the perception decoders frozen, Neurons++ achieved **62.52%** pairwise CLIP identification on NSD-Imagery, compared with 55.72% for BrainIT Enhanced and 50% chance. This is the shapes-and-scenes reference-query condition in Table V, with 11 distractors, 16 trials averaged per target and four participants. Performance varies by query type. The test measures agreement with instructed targets.

<details>
<summary>View cued imagery examples</summary>

[![Complex scenes from four participants and two word-only examples from S1](assets/imagery.png)](assets/imagery.png)

The scene examples have visual references. The two word-only examples have no reference images.

</details>

## Quick start

Preview the NSD subject 1 command with Python 3.10+ and Bash. The preview needs no data, model downloads or GPU.

```bash
git clone https://github.com/xmed-lab/NeuronsPlusPlus.git
cd NeuronsPlusPlus
bash scripts/run_image.sh 3 enhance 1 --dry-run
```

To reconstruct images with a checkpoint, use a CUDA machine and follow these steps.

1. Request [checkpoint access](https://huggingface.co/McGregorW/NeuronsPlusPlus) and access to the [NSD annotations](https://huggingface.co/datasets/McGregorW/NSD). Each request requires approval.
2. Follow the [setup guide](docs/setup.md) to create the core environment, prepare the [image and fMRI files](https://huggingface.co/datasets/pscotti/mindeyev2) and cache the required models.
3. Place `exp_nsd_image/subj_1/checkpoints/brain_model_last.pth` from the model repository at `EXP/exp_image/subj_1/checkpoints/brain_model_last.pth`. From the repository root in the core environment, run

```bash
bash scripts/run_image.sh 3 enhance 1
```

Look for `image_subj01_recons.pt` in `EXP/exp_image/subj_1/inference_results-enhance/frames_generated/`. This step produces initial reconstructions. See the [reproduction guide](docs/reproduction.md) for refinement and evaluation.

## Training and evaluation

After preparing the resources for your dataset, run the stages you need. Video synthesis uses a separate environment described in the setup guide.

```bash
# NSD subject 1 · train and adapt
bash scripts/run_image.sh 12 enhance 1

# NSD subject 1 · reconstruct, caption, refine and evaluate
bash scripts/run_image.sh 3567 enhance 1 --blend-weight 0.6

# CC2017 training also needs object masks and category annotations
bash scripts/run_video.sh 1 enhance 1 cc2017

# CC2017 subject 1 · run inference and evaluate from a checkpoint
bash scripts/run_video.sh 2345 enhance 1 cc2017
```

NSD supports subjects 1, 2, 5 and 7. CC2017 and HCP use subjects 1, 2 and 3. See the [stage guide](docs/reproduction.md) for HCP splits and the legacy image blend default. The representation and imagery analyses are separate from these reconstruction commands.

## Citation

To cite the public preprint, use the following entry.

```bibtex
@misc{wang2026neuronsplusplus,
  title = {{Neurons++}: A Unified Visual-Stream Framework for Image and Video Reconstruction from {fMRI} with Neural-to-Visual Interpretability},
  author = {Haonan Wang and Yuchen Wang and Jingyu Lu and Qixiang Zhang and Lehan Wang and Xuanqi Huang and Xiaomeng Li},
  year = {2026},
  eprint = {2610.13763},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2610.13763}
}
```

## Acknowledgements

We thank the participants and teams behind NSD, NSD-Imagery, CC2017 and HCP. This implementation builds on Neurons, MindEye2, NeuroClips, AnimateDiff, Stability AI's generative models and BrainCaptioning. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and usage terms.
