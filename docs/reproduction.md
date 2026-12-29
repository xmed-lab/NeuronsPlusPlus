# Training and evaluation

[Setup and weights](setup.md) · [Selected results](../README.md#selected-results)

The commands below cover image and video reconstruction. The manuscript's stage analyses and cued imagery experiments require separate evaluation code and data. The table in the README reports manuscript values. Matching a command or blending coefficient alone does not reproduce those values.

## Running stages

Use the core environment. Select one stage or combine distinct digits in ascending order. Use `base` for standard reconstruction and `enhance` for mask enhancement. Existing mode names containing `enhance` also select the enhanced scripts. Append `--dry-run` to inspect commands for one device without loading models or creating outputs.

```bash
bash scripts/run_image.sh 3 enhance 1 --dry-run
bash scripts/run_video.sh 2345 enhance 1 hcp --dry-run
```

The default experiment directories are `EXP/exp_image/subj_N`, `EXP/exp_cc2017_video/subj_N` and `EXP/exp_hcp_video/subj_N`. Under each directory, training writes to `checkpoints/` and evaluation writes to `inference_results-MODE/`. Keep logs, images, GIFs, generated captions and participant data private. Use a distinct `--exp` or output root to avoid mixing runs. Video training resumes from an existing last checkpoint by default.

## NSD images

| Stage | Action | Key input or output |
|---|---|---|
| 1 | Train across subjects 1–8 | Produces `brain_model_multi_subject_last.pth` |
| 2 | Adapt to subject 1, 2, 5 or 7 | Produces `brain_model_last.pth` |
| 3 | Reconstruct from the subject checkpoint | Writes `*_gts.pt`, `*_recons.pt` and `*_blurryrecons.pt` under `frames_generated/` |
| 4 | Score initial reconstructions | Reads the stage 3 tensors |
| 5 | Generate captions from reconstructions | Writes `pred_test_caption.pt` |
| 6 | Refine images | Uses stages 3 and 5 and the SDXL refinement weights |
| 7 | Score refined reconstructions | Uses `*_recons_i2i_refine.pt` and coarse reconstructions |

Stage 1 needs all eight `betas_all_subj0N_fp32_renorm.hdf5` and `subj0N_behav0.pt` pairs plus the validation subject's `subj0N_behav0_test.pt`. Stage 2 needs the target subject's pair and test indices. Both use the shared NSD image, label, mask, caption and weight files in [setup](setup.md). Stage 2 uses stage 1 in the same experiment directory. When running stage 2 alone without a local initialization, it falls back to the shared `exp_image/subj_1/checkpoints/brain_model_multi_subject_last.pth` from the model repository. Use `--multi-subject-ckpt PATH` to select a different file.

```bash
bash scripts/run_image.sh 12 enhance 1
bash scripts/run_image.sh 3567 enhance 1 --blend-weight 0.6
```

Image metrics keep the legacy default of 70% current output and 30% coarse output. Stage 7 with `--blend-weight 0.6` uses **60% refined and 40% coarse**, matching the reported NSD blend. Stage 4 evaluates the initial reconstruction and cannot substitute for stage 7. The manuscript averages S1, S2, S5 and S7 on 1,000 shared images. The representation analysis uses 998 valid images.

## Video

CC2017 and HCP use project subject numbers 1, 2 and 3. Omit the dataset argument for CC2017. Stage 4 requires `NPP_VIDEO_PYTHON` and the four external weight files listed in [setup](setup.md).

| Stage | Action | Key input or output |
|---|---|---|
| 1 | Train the video decoder | Initializes from `exp_image/subj_1/checkpoints/brain_model_multi_subject.pth` or `--multi-subject-ckpt PATH` |
| 2 | Reconstruct keyframes | Reads the video checkpoint, test fMRI, frames and caption embeddings |
| 3 | Run the shared caption utility | Reads `video_subj0N_recons.pt` and writes `pred_test_caption.pt` |
| 4 | Synthesize videos | Reads keyframes, coarse frames, `pred_test_caption.pt` and test frames. Writes paired GIFs to `gen_videos/` |
| 5 | Evaluate videos | Uses the test frame count to check indexed GIFs, then scores the paired halves |

The keyframe decoder also saves `*_predcaptions.pt`. Keep this file separate from the stage 3 output. Both synthesis scripts read `pred_test_caption.pt`.

```bash
bash scripts/run_video.sh 2345 enhance 1 cc2017
bash scripts/run_video.sh 2345 enhance 1 hcp
```

**Common inputs.** Inference needs `subj0N_test_fmri.pt`, `GT_test_3fps.pt`, the dataset-specific caption embeddings below and the same unCLIP, VAE and bigG projection files used for NSD. Training additionally needs train fMRI and frames, train and test captions, embeddings, category IDs, `masks/key_objects_info_train.json`, `masks/key_objects_masks_train.pt` and ConvNeXt weights. Do not interchange annotation orders.

### CC2017

Use `python -m tasks_construction.download_dataset --include subj01_test_fmri.pt GT_test_3fps.pt GT_test_caption_emb.pt` for subject 1 inference. Clips contain six frames. Training uses a 51-class head and files in `qwen_annotation/` named `GT_{train,test}_caption_qwen.pt`, `GT_{train,test}_caption_qwen_emb.pt` and `qwen_{train,test}_caption_tag_category_id.json`.

The public CC2017 listing lacks the complete training annotations and masks. Running `python -m tasks_construction.gen_GT_clip_embeds` in core encodes the bundled Qwen captions. Category IDs and object masks still require aligned, authorized sources. The raw CC2017 scripts produce intermediate clips, arrays and captions. They do not generate the full training bundle. The frame extraction default covers clips 1–240. Use `--start-clip 239` only to process the final two.

### HCP

For the approved prepared bundle, place `GT_all_frames.pt`, `hcp_{train,test}_ids.npy`, the split metadata, subject tensors, `blip2_annotation/` and `masks/` in `HCP_preprocessed/` under the data root. Generate only the missing frame tensors in the released index order. This step writes both split tensors and can replace existing copies.

```bash
python Data_preprocess/HCP_v3/step6_split_dataset.py --frames-only
python Data_preprocess/HCP_v3/diagnose_split_leakage.py --dry-run
```

HCP uses eight frames and `blip2_annotation/GT_test_caption_blip2_emb.pt` for keyframe reconstruction. Training uses the corresponding BLIP-2 captions, embeddings and `blip2_{train,test}_caption_tag_category_id.json`. Keep the 576 annotation categories and final empty class in the 577-output head in their original order.

For raw data, see each numbered script's `--help`. Set `--raw-root` separately. Step 5 reads an untracked JSON file via `--subject-map`, `NPP_HCP_SUBJECT_MAP` or `hcp_subjects.local.json` in the prepared dataset directory. Map project numbers to local folder names, for example `{"1":"LOCALID1","2":"LOCALID2","3":"LOCALID3"}`. Keep this file private. After assembling full tensors and frames, run step 6b **before** step 6. Never mix outputs from different splits.

```bash
python Data_preprocess/HCP_v3/step6b_group_aware_split.py --dry-run
```

The bundled timeline and default split parameters (seed 42, 30-second blocks, four-second embargo) yield 2,597 training clips, 355 test clips and 88 excluded clips. Remove `--dry-run` only when preparing a new split. The manuscript counts 355 unique test clips per participant. Comparisons to results from other splits require care.

## Reading metrics and diagnosing failures

- Video identification uses 100 candidate draws. VideoMAE supplies the top three reference classes. The candidate test uses top-1 within each draw. The default NumPy seed is 42. Adjacent-frame CLIP cosine and mean cosine across all distinct frame pairs are separate outputs.
- A missing input message lists expected local paths. Check the dataset root, HF-to-local experiment mapping and active environment before rerunning. No CUDA devices usually means a CPU build or an empty visibility mask.
- Keep one indexed GIF per test example. Use a clean output location when rerunning synthesis. Missing or duplicate indices invalidate the evaluation.
- For a repeatable comparison, record the revision, package versions, hardware, checkpoint hashes, mode, split IDs, seeds and blend weight with your run. Keep private identifiers and outputs outside version control.

## Earlier commands

`bash run_neuronsv2_image.sh image 3 enhance 1` and `bash run_neuronsv2_video.sh video 2 enhance 1 cc2017` forward to the new launchers. The first legacy argument sets the experiment name. It never selects a Python filename. The retired prompt and training examples are in the [original configuration snapshot](https://github.com/xmed-lab/NeuronsPlusPlus/tree/c730299e4bfd44218bcc33eca49509f346076087/configs).
