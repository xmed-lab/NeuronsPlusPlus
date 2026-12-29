import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import npp_paths as paths

import os
import numpy as np
from eval.eval_metrics_image import (cal_clip,
                              cal_ssim,
                              cal_alexnet,
                              cal_pixcorr,
                              cal_efficientnet,
                              cal_inceptionv3,
                              cal_swav
                              )

import argparse

import torch
from accelerate import Accelerator, DeepSpeedPlugin
# tf32 data type is faster than standard float32
torch.backends.cuda.matmul.allow_tf32 = True
import warnings
warnings.filterwarnings("ignore")

from torchvision import transforms



def main(data_path, model_name, mode):

    accelerator = Accelerator(split_batches=False, mixed_precision="fp16")
    device = accelerator.device
    print("device:",device)

    all_images = torch.load(f"{data_path}/{model_name}_gts.pt")
    print(f"all_images {all_images.shape, all_images.max(), all_images.min()}")

    if args.i2i_refine:
        all_recons = torch.load(f"{data_path}/{model_name}_recons_i2i_refine.pt")
    else:
        all_recons = torch.load(f"{data_path}/{model_name}_recons.pt")
    print(f"all_recons {all_recons.shape, all_recons.max(), all_recons.min()}")


    imsize = 256
    if all_images.shape[-1] != imsize:
        all_images = transforms.Resize((imsize, imsize))(all_images).float()
    if all_recons.shape[-1] != imsize:
        all_recons = transforms.Resize((imsize, imsize))(all_recons).float()

    if args.use_blur:
        print(f"\033[94m Use blurry recons to enhance \033[0m")
        all_blurryrecons = torch.load(f"{data_path}/{model_name}_blurryrecons.pt")
        if all_blurryrecons.shape[-1] != imsize:
            all_blurryrecons = transforms.Resize((imsize, imsize))(all_blurryrecons).float()
        print(f"Reconstruction weight: {args.blend_weight:g}")
        all_recons = all_recons * args.blend_weight + all_blurryrecons * (1 - args.blend_weight)


    print(f"\033[92m-------- Low-level -------- \033[0m")
    ##### PixCorr
    pixcorr_score = cal_pixcorr(all_recons, all_images)
    print(f'\033[92m  {"PixCorr":<15}: {pixcorr_score:.4f} \033[0m')

    #### SSIM
    ssim_score = cal_ssim(all_recons, all_images)
    print(f'\033[92m  {"SSIM":<15}: {ssim_score:.4f} \033[0m')

    #### AlexNet
    alexnet_2_score, alexnet_5_score = cal_alexnet(all_recons, all_images)
    print(f'\033[92m  {"Alex(2)":<15}: {alexnet_2_score * 100:.2f} \033[0m')
    print(f'\033[92m  {"Alex(5)":<15}: {alexnet_5_score * 100:.2f} \033[0m')




    print(f"\033[92m-------- High-level -------- \033[0m")
    #### InceptionV3
    inceptionv3_score = cal_inceptionv3(all_recons, all_images)
    print(f'\033[92m  {"InceptionV3":<15}: {inceptionv3_score * 100:.2f} \033[0m')

    #### CLIP
    clip_score = cal_clip(all_recons, all_images)
    print(f'\033[92m  {"CLIP":<15}: {clip_score * 100:.2f} \033[0m')

    #### Efficient Net
    efficientnet_score = cal_efficientnet(all_recons, all_images)
    print(f'\033[92m  {"EfficientNet":<15}: {efficientnet_score:.3f} \033[0m')

    #### SwAV
    swav_score = cal_swav(all_recons, all_images)
    print(f'\033[92m  {"SwAV":<15}: {swav_score:.3f} \033[0m')




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained-model-path", type=str, default="runwayml/stable-diffusion-v1-5", )
    parser.add_argument("--inference-config", type=str, default=str(paths.REPO_ROOT / "configs/inference/inference-v1.yaml"))
    parser.add_argument(
        "--root_dir", type=str, default=str(paths.output_root()),
    )
    parser.add_argument(
        "--exp", type=str, default='', required=True
    )
    paths.add_switch(parser, "use_blur", default=True)
    parser.add_argument("--blend-weight", type=paths.blend_fraction, default=0.7,
                        help="Weight on reconstruction (legacy 0.7, revised refined output 0.6).")
    parser.add_argument(
        "--mode", type=str, default='', required=False
    )
    parser.add_argument(
        "--i2i_refine", default=False, action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--subj", type=int, default=1,
        help="Validate on which subject?",
    )
    args = parser.parse_args()


    model_name = f'image_subj0{args.subj}'

    data_path = f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/frames_generated"


    print(f"\033[92m Evaluating results from: {data_path} \033[0m")

    main(data_path=data_path, model_name=model_name, mode=args.mode)
