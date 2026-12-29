"""Stage routing and input checks for the image and video entry points."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import npp_paths as paths


def parse_args(modality, argv):
    video = modality == "video"
    stages = ("1 train, 2 keyframes, 3 captions, 4 synthesis, 5 metrics" if video else
              "1 multi-subject, 2 adaptation, 3 reconstruction, 4 metrics, 5 captions, 6 refinement, 7 refined metrics")
    parser = argparse.ArgumentParser(prog=f"scripts/run_{modality}.sh", description=stages)
    parser.add_argument("stages", help="one or more stage numbers in increasing order")
    parser.add_argument("mode", help="base or enhance (mode names containing 'enhance' select mask enhancement)")
    parser.add_argument("subject", type=int, choices=[1, 2, 3] if video else [1, 2, 5, 7])
    parser.add_argument("--exp", default=modality, help="experiment name without exp_ or dataset prefix")
    if video:
        parser.add_argument("dataset", choices=["cc2017", "hcp"], nargs="?", default="cc2017")
        parser.add_argument("--video-python", default=os.getenv("NPP_VIDEO_PYTHON"),
                            help="Python from the separate synthesis environment (stage 4)")
    else:
        parser.set_defaults(dataset="nsd")
        parser.add_argument("--blend-weight", type=paths.blend_fraction, default=0.7,
                            help="weight of the reconstruction in metrics (legacy 0.7, manuscript 0.6)")
    parser.add_argument("--data-root", type=Path, default=paths.data_root())
    parser.add_argument("--weights-root", type=Path, default=paths.weights_root())
    parser.add_argument("--output-root", type=Path, default=paths.output_root())
    parser.add_argument("--multi-subject-ckpt", type=Path, help="initial weights for adaptation or video training")
    parser.add_argument("--dry-run", action="store_true", help="print commands for one device without loading data or models")
    args = parser.parse_args(argv)
    allowed = "12345" if video else "1234567"
    if not args.stages or args.stages != "".join(stage for stage in allowed if stage in args.stages):
        parser.error(f"expected distinct increasing stages from {allowed}")
    for value in (args.mode, args.exp):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
            parser.error("invalid mode or experiment name")
    for key in ("data_root", "weights_root", "output_root", "multi_subject_ckpt"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).expanduser().resolve())
    if video and args.video_python:
        args.video_python = os.path.abspath(os.path.expanduser(args.video_python))
    return args


def plan(args, stage, devices):
    video = args.dataset != "nsd"
    subject = args.subject
    hcp = args.dataset == "hcp"
    exp = f"{args.dataset}_{args.exp}" if video else args.exp
    nsd = args.data_root / paths.DATASETS["nsd"]
    data = args.data_root / paths.DATASETS[args.dataset]
    run = args.output_root / f"exp_{exp}/subj_{subject}"
    result = run / f"inference_results-{args.mode}"
    frames = result / "frames_generated"
    prefix = ("video" if video else "image") + f"_subj0{subject}"
    recon = frames / f"{prefix}_recons.pt"
    blurry = frames / f"{prefix}_blurryrecons.pt"
    caption = frames / "pred_test_caption.pt"
    gt = frames / f"{prefix}_gts.pt"
    suffix = "_enhance" if "enhance" in args.mode else ""
    shared = ["--exp", exp, "--mode", args.mode, "--subj", str(subject), "--root_dir", str(args.output_root)]
    if video:
        shared += ["--dataset", args.dataset]
    weights = ["--weights_dir", str(args.weights_root)]
    python = sys.executable
    if video and stage == "4":
        python = args.video_python or "<NPP_VIDEO_PYTHON>"
    launch = [python, "-m", "accelerate.commands.launch", "--num_processes", str(devices),
              "--num_machines", "1", "--gpu_ids", "all",
              "--main_process_port", os.environ.get("MASTER_PORT") or "29500"]
    if devices > 1:
        launch.append("--multi_gpu")
    needed = []

    def require_weight(name):
        needed.append(paths.resource(name, args.weights_root, nsd))

    if stage == "1" or (not video and stage == "2"):
        multi = not video and stage == "1"
        cmd = launch + ["train_video.py" if video else "train_image.py", "--subj", str(subject),
                        "--batch_size", "6" if video else "16", "--num_epochs", "50" if multi else "150",
                        "--mixup_pct", "0.33", "--hidden_dim", "1024", "--max_lr", "1e-4" if multi else "5e-5",
                        "--root_dir", str(data), "--exp_dir", str(run), *weights]
        if multi:
            cmd.append("--multi_subject")
        else:
            shared_init = args.output_root / "exp_image/subj_1/checkpoints"
            initial = args.multi_subject_ckpt
            if initial is None:
                if video:
                    initial = shared_init / "brain_model_multi_subject.pth"
                else:
                    initial = run / "checkpoints/brain_model_multi_subject_last.pth"
                    # HF publishes the shared image initialization under subject 1 only.
                    if "1" not in args.stages and not initial.is_file():
                        initial = shared_init / initial.name
            needed.append(initial)
            cmd += ["--multi_subject_ckpt", str(initial)]
        if video:
            cmd += ["--dataset", args.dataset, "--pretrained_dir", str(nsd), "--n_frames", "8" if hcp else "6",
                    "--num_classes", "577" if hcp else "51"]
            tag = "blip2" if hcp else "qwen"
            ann = data / f"{tag}_annotation"
            for part in ("train", "test"):
                needed += [data / f"subj0{subject}_{part}_fmri.pt", data / f"GT_{part}_3fps.pt",
                           ann / f"GT_{part}_caption_{tag}.pt", ann / f"GT_{part}_caption_{tag}_emb.pt",
                           ann / f"{tag}_{part}_caption_tag_category_id.json"]
            needed += [data / "masks/key_objects_info_train.json", data / "masks/key_objects_masks_train.pt"]
            if hcp and not (data / "hcp_train_test_split_used.json").is_file():
                needed += [data / "hcp_train_ids.npy", data / "hcp_test_ids.npy"]
        else:
            for s in range(1, 9) if multi else [subject]:
                needed += [data / f"subj0{s}_behav0.pt", data / f"betas_all_subj0{s}_fp32_renorm.hdf5"]
            require_weight("coco_tokens_avg_proj.pth")
        require_weight("sd_image_var_autoenc.pth")
        require_weight("convnext_xlarge_alpha0.75_fullckpt.pth")
    elif stage == ("2" if video else "3"):
        task = "keyframe_video" if video else "image"
        cmd = [python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(devices),
               f"eval/recon_{task}{suffix}.py", *shared, "--data_dir", str(data), *weights]
        if video:
            needed += [data / f"subj0{subject}_test_fmri.pt", data / "GT_test_3fps.pt",
                       data / ("blip2_annotation/GT_test_caption_blip2_emb.pt" if hcp else "GT_test_caption_emb.pt")]
        else:
            needed.append(data / f"betas_all_subj0{subject}_fp32_renorm.hdf5")
        needed.append(run / "checkpoints/brain_model_last.pth")
        for name in ("unclip6_epoch0_step110000.ckpt", "sd_image_var_autoenc.pth", "bigG_to_L_epoch8.pth"):
            require_weight(name)
    elif stage == ("3" if video else "5"):
        cmd = [python, "eval/caption_image.py", *shared, *weights]
        needed.append(recon)
    elif video and stage == "4":
        cmd = launch + [f"eval/neuroclips_video{suffix}.py", "--dataset", args.dataset,
                        "--exp", str(result), "--subj", str(subject), "--root_dir", str(data),
                        "--cache_dir", str(args.weights_root)]
        needed += [recon, blurry, caption, data / "GT_test_3fps.pt"]
        for name in ("Motion_Module/v3_sd15_adapter.ckpt", "Motion_Module/v3_sd15_mm.ckpt",
                     "DreamBooth_LoRA/realisticVisionV60B1_v51VAE.safetensors",
                     "SparseCtrl/v3_sd15_sparsectrl_rgb.ckpt"):
            needed.append(paths.resource(name, args.weights_root, paths.REPO_ROOT / "models"))
    elif video:
        reference = data / "GT_test_3fps.pt"
        cmd = [python, "eval/run_metrics_video.py", *shared, "--reference", str(reference)]
        needed.append(reference)
        if not any((result / "gen_videos").glob("*.gif")):
            needed.append(result / "gen_videos/*.gif")
    elif stage == "6":
        cmd = [python, "eval/recon_i2i_refine.py", *shared, "--data_dir", str(nsd), *weights]
        needed += [gt, recon, caption]
        require_weight("zavychromaxl_v30.safetensors")
    else:
        cmd = [python, "eval/run_metrics_image.py", *shared, "--blend-weight", str(args.blend_weight)]
        needed += [gt, blurry]
        if stage == "7":
            cmd.append("--i2i_refine")
            needed.append(frames / f"{prefix}_recons_i2i_refine.pt")
        else:
            needed.append(recon)
    if not video and stage in "123":
        needed += [data / f"subj0{subject}_behav0_test.pt", data / "coco_images_224_float16.hdf5",
                   data / "coco_labels_224_float16.hdf5", data / "coco_image_caption.pt",
                   data / "coco_image_caption_emb.pt", data / "masks/key_objects_info_with_emb.json",
                   data / "masks/key_objects_masks.pt"]
    return cmd, needed, result


def check_runtime(python, version):
    code = ("from importlib.metadata import version; import torch; "
            "print(version('diffusers'), torch.cuda.device_count())")
    try:
        build, count = subprocess.check_output([python, "-c", code], text=True).strip().split()
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise SystemExit(f"Cannot inspect {python}. See docs/setup.md ({exc})") from exc
    if build != version:
        raise SystemExit(f"Expected diffusers=={version} in {python}, found {build}. See docs/setup.md.")
    if int(count) < 1:
        raise SystemExit("No visible CUDA GPU. Check CUDA_VISIBLE_DEVICES or use --dry-run.")
    return int(count)


def main(modality, argv):
    args = parse_args(modality, argv)
    env = os.environ.copy()
    for key in ("data_root", "weights_root", "output_root"):
        env["NPP_" + key.upper()] = str(getattr(args, key))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [
        str(paths.REPO_ROOT), str(paths.REPO_ROOT / "generative_models"), env.get("PYTHONPATH")]))
    env.setdefault("HF_HOME", str(args.weights_root / "huggingface"))
    env.setdefault("TORCH_HOME", str(args.weights_root / "torch"))
    for stage in args.stages:
        synthesis = modality == "video" and stage == "4"
        cmd, files, result = plan(args, stage, 1)
        if args.dry_run:
            print(f"[{stage}] {shlex.join(cmd)}")
            continue
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise SystemExit(f"Stage {stage}: missing input(s). See docs/setup.md\n  " + "\n  ".join(missing))
        if synthesis and not args.video_python:
            raise SystemExit("Set NPP_VIDEO_PYTHON to the video environment's Python. See docs/setup.md.")
        devices = check_runtime(cmd[0], "0.11.0" if synthesis else "0.23.0")
        cmd, _, _ = plan(args, stage, devices)
        result.mkdir(parents=True, exist_ok=True)
        log = result / f"stage_{stage}_{datetime.now():%Y%m%d_%H%M%S}.log"
        print(f"[{stage}] {shlex.join(cmd)}", flush=True)
        with log.open("w") as stream, subprocess.Popen(
            cmd, cwd=paths.REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            if process.wait():
                raise SystemExit(process.returncode)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
