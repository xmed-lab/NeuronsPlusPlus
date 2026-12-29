import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import npp_paths as paths

# SGM config targets use the top-level sgm package.
sys.path.insert(0, str(paths.REPO_ROOT / "generative_models"))

import os

import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import transforms
from accelerate import Accelerator
import torchvision
import imageio
import cv2

# SDXL unCLIP requires code from https://github.com/Stability-AI/generative-models/tree/main

from generative_models.sgm.models.diffusion import DiffusionEngine
from omegaconf import OmegaConf
from animatediff.data.dataset import NSD_Dataset
import h5py
from tqdm import tqdm
import json
# tf32 data type is faster than standard float32
torch.backends.cuda.matmul.allow_tf32 = True
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPImageEmbedder, FrozenOpenCLIPEmbedder2 # bigG embedder from OpenCLIP
from transformers import GPT2Tokenizer
from clip.simple_tokenizer import SimpleTokenizer
from functools import lru_cache


from einops import rearrange
# custom functions #
import utils
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from model_variants.NeuronsV2_model import (Neurons, BrainModel, PriorNetwork, BrainDiffusionPrior,
                                                RidgeRegression, CLIPProj, VisualCortex, MotionProj,
                                                TextDecoder, TextDrivenDecoder, MultiLabelClassifier)
import warnings

warnings.filterwarnings('ignore')


@lru_cache(maxsize=1)
def _clip_tokenizer():
    return SimpleTokenizer()


def parse_arg():
    parser = argparse.ArgumentParser(description="Model Training Configuration")
    parser.add_argument(
        "--model_name", type=str, default="testing",
    )
    parser.add_argument(
        "--data_dir", type=str, default=str(paths.dataset_dir("nsd")),
    )
    parser.add_argument(
        "--root_dir", type=str, default=str(paths.output_root()),
    )
    paths.add_switch(parser, "save_images", default=True)
    parser.add_argument(
        "--weights_dir", type=str, default=str(paths.weights_root()),
    )
    parser.add_argument(
        "--exp", type=str, default="image",
    )
    parser.add_argument(
        "--subj", type=int, default=1, choices=[1, 2, 5, 7],
        help="Validate on which subject?",
    )
    parser.add_argument(
        "--mode", type=str, default='enhance',
    )
    parser.add_argument(
        "--blurry_recon", action=argparse.BooleanOptionalAction, default=False,
    )
    parser.add_argument(
        "--n_blocks", type=int, default=4,
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=1024,
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )

    args = parser.parse_args()
    return args






CLS_DICT= {
 1: 'person',
 2: 'bicycle',
 3: 'car',
 4: 'motorcycle',
 5: 'airplane',
 6: 'bus',
 7: 'train',
 8: 'truck',
 9: 'boat',
 10: 'traffic light',
 11: 'fire hydrant',
 12: 'stop sign',
 13: 'parking meter',
 14: 'bench',
 15: 'bird',
 16: 'cat',
 17: 'dog',
 18: 'horse',
 19: 'sheep',
 20: 'cow',
 21: 'elephant',
 22: 'bear',
 23: 'zebra',
 24: 'giraffe',
 25: 'backpack',
 26: 'umbrella',
 27: 'handbag',
 28: 'tie',
 29: 'suitcase',
 30: 'frisbee',
 31: 'skis',
 32: 'snowboard',
 33: 'sports ball',
 34: 'kite',
 35: 'baseball bat',
 36: 'baseball glove',
 37: 'skateboard',
 38: 'surfboard',
 39: 'tennis racket',
 40: 'bottle',
 41: 'wine glass',
 42: 'cup',
 43: 'fork',
 44: 'knife',
 45: 'spoon',
 46: 'bowl',
 47: 'banana',
 48: 'apple',
 49: 'sandwich',
 50: 'orange',
 51: 'broccoli',
 52: 'carrot',
 53: 'hot dog',
 54: 'pizza',
 55: 'donut',
 56: 'cake',
 57: 'chair',
 58: 'couch',
 59: 'potted plant',
 60: 'bed',
 61: 'dining table',
 62: 'toilet',
 63: 'tv',
 64: 'laptop',
 65: 'mouse',
 66: 'remote',
 67: 'keyboard',
 68: 'cell phone',
 69: 'microwave',
 70: 'oven',
 71: 'toaster',
 72: 'sink',
 73: 'refrigerator',
 74: 'book',
 75: 'clock',
 76: 'vase',
 77: 'scissors',
 78: 'teddy bear',
 79: 'hair drier',
 80: 'toothbrush'
           }




def prepare_data(args, rank=0, world_size=1):
    test_subj = args.subj

    subj_list = np.arange(1, 9)
    subj_list = subj_list[subj_list != args.subj]



    train_data = {}
    train_dl = {}
    num_voxels = []
    voxel_train = {}
    behav0_train = {}

    voxel_test = {}
    behav0_test = {}


    # for s in subj_list:
    #     f_betas = h5py.File(f'{args.data_dir}/betas_all_subj0{s}_fp32_renorm.hdf5', 'r')
    #     f_behav = torch.load(f'{args.data_dir}/subj0{s}_behav0.pt', 'cpu')
    #     betas = f_betas['betas'][:]
    #     betas = torch.Tensor(betas).to("cpu")
    #     num_voxels.append(betas[0].shape[-1])
    #     voxel_train[f'subj0{s}'] = betas
    #     behav0_train[f'subj0{s}'] = f_behav


    # ==============================================================================================
    # Load Testing data
    # ==============================================================================================
    f_betas_test = h5py.File(f'{args.data_dir}/betas_all_subj0{test_subj}_fp32_renorm.hdf5', 'r')
    betas_test = f_betas_test['betas'][:]
    betas_test = torch.Tensor(betas_test).to("cpu")
    behav_test = torch.load(f'{args.data_dir}/subj0{test_subj}_behav0_test.pt', 'cpu')
    voxel_test[f'subj0{test_subj}'] = betas_test
    behav0_test[f'subj0{test_subj}'] = behav_test
    num_voxels = betas_test[0].shape[-1]

    print(f"\033[92m num_voxels_test {num_voxels} \033[0m")

    # Load 73k NSD images
    f = h5py.File(f'{args.data_dir}/coco_images_224_float16.hdf5', 'r')
    images = f['images']
    print(f"\033[92m Loaded all 73k possible NSD images to cpu! {images.shape} \033[0m")


    f = h5py.File(f'{args.data_dir}/coco_labels_224_float16.hdf5', 'r')
    labels = f['labels'][:]
    num_classes = f.attrs['num_classes']
    print(f"\033[92m Loaded all labels to cpu! {labels.shape}, total classes {num_classes} \033[0m")


    text = torch.load(f'{args.data_dir}/coco_image_caption.pt', map_location='cpu', weights_only=False)
    text_emb = torch.load(f'{args.data_dir}/coco_image_caption_emb.pt', map_location='cpu', weights_only=False)


    print(f"\033[92m Loaded all captions to cpu! {text.shape} \033[0m")
    print(f"\033[92m Loaded all captions embeddings to cpu! {text_emb.shape} \033[0m")


    key_objects_categories = json.load(open(f'{args.data_dir}/masks/key_objects_info_with_emb.json'))
    print("Loaded all key_objects_categories to cpu!", len(key_objects_categories))
    key_objects_masks = torch.load(f'{args.data_dir}/masks/key_objects_masks.pt', map_location='cpu', weights_only=False)
    print("Loaded all key_objects_masks to cpu!", key_objects_masks.shape)


    test_dataset = NSD_Dataset([test_subj], voxel_test, images, behav0_test, text, text_emb, cls_id=labels, is_val=True)

    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
    test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False, sampler=sampler)

    return test_dl, num_voxels, num_classes



def prepare_vae():
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5",
                                        cache_dir=args.weights_dir, subfolder="vae")
    vae.eval().requires_grad_(False).to(device)
    print(f"\033[92m vae loaded \033[0m")
    return vae


def prepare_unclip():
    # prep unCLIP
    config = OmegaConf.load(paths.REPO_ROOT / "generative_models/configs/unclip6.yaml")
    config = OmegaConf.to_container(config, resolve=True)
    unclip_params = config["model"]["params"]
    network_config = unclip_params["network_config"]
    denoiser_config = unclip_params["denoiser_config"]
    first_stage_config = unclip_params["first_stage_config"]
    conditioner_config = unclip_params["conditioner_config"]
    sampler_config = unclip_params["sampler_config"]
    scale_factor = unclip_params["scale_factor"]
    disable_first_stage_autocast = unclip_params["disable_first_stage_autocast"]

    first_stage_config['target'] = 'sgm.models.autoencoder.AutoencoderKL'
    sampler_config['params']['num_steps'] = 38

    diffusion_engine = DiffusionEngine(network_config=network_config,
                                       denoiser_config=denoiser_config,
                                       first_stage_config=first_stage_config,
                                       conditioner_config=conditioner_config,
                                       sampler_config=sampler_config,
                                       scale_factor=scale_factor,
                                       disable_first_stage_autocast=disable_first_stage_autocast)
    # set to inference
    diffusion_engine.eval().requires_grad_(False)
    diffusion_engine.to(device)

    ckpt_path = paths.resource("unclip6_epoch0_step110000.ckpt", args.weights_dir, args.data_dir)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    diffusion_engine.load_state_dict(ckpt['state_dict'])
    del ckpt
    return diffusion_engine



def prepare_autoenc():
    from diffusers import AutoencoderKL
    autoenc = AutoencoderKL(
        down_block_types=['DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D'],
        up_block_types=['UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D'],
        block_out_channels=[128, 256, 512, 512],
        layers_per_block=2,
        sample_size=256,
    )
    ckpt = torch.load(paths.resource("sd_image_var_autoenc.pth", args.weights_dir, args.data_dir))
    autoenc.load_state_dict(ckpt)
    autoenc.eval()
    autoenc.requires_grad_(False)
    autoenc.to(device)
    return autoenc

def prepare_caption_network():
    from transformers import AutoProcessor, AutoModelForCausalLM
    from modeling_git import GitForCausalLMClipEmb
    processor = AutoProcessor.from_pretrained("microsoft/git-large-coco")
    clip_text_model = GitForCausalLMClipEmb.from_pretrained("microsoft/git-large-coco")
    clip_text_model.to(
        device)  # if you get OOM running this script, you can switch this to cpu and lower minibatch_size to 4
    clip_text_model.eval().requires_grad_(False)
    clip_text_seq_dim = 257
    clip_text_emb_dim = 1024
    clip_seq_dim = 256
    clip_emb_dim = 1664


    class CLIPConverter(torch.nn.Module):
        def __init__(self):
            super(CLIPConverter, self).__init__()
            self.linear1 = nn.Linear(clip_seq_dim, clip_text_seq_dim)
            self.linear2 = nn.Linear(clip_emb_dim, clip_text_emb_dim)

        def forward(self, x):
            x = x.permute(0, 2, 1)
            x = self.linear1(x)
            x = self.linear2(x.permute(0, 2, 1))
            return x

    clip_convert = CLIPConverter()
    state_dict = torch.load(paths.resource("bigG_to_L_epoch8.pth", args.weights_dir, args.data_dir), map_location='cpu')['model_state_dict']
    clip_convert.load_state_dict(state_dict, strict=True)
    clip_convert.to(
        device)  # if you get OOM running this script, you can switch this to cpu and lower minibatch_size to 4
    del state_dict

    clip_txt_embedder = FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        layer="last",
        legacy=False,
        always_return_pooled=True,
        cache_dir=args.weights_dir

    )
    clip_txt_embedder.to(device)

    return clip_convert, processor, clip_text_model, clip_txt_embedder







def Decoding(model,clip_features):
    model.eval()
    embedding_cat = model.clip_project(clip_features).reshape(1,1,-1)
    entry_length = 60
    temperature = 1
    tokens = None
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    for i in range(entry_length):
        # print(location_token.shape)
        outputs = model.decoder(inputs_embeds=embedding_cat)

        logits = outputs.logits
        logits = logits[:, -1, :] / (temperature if temperature > 0 else 1.0)
        logits_max = logits.max()
        logits = torch.nn.functional.softmax(logits)
        next_token = torch.argmax(logits, -1).unsqueeze(0)
        next_token_embed = model.decoder.transformer.wte(next_token)

        if tokens is None:
            tokens = next_token

        else:
            tokens = torch.cat((tokens, next_token), dim=1)
        if next_token.item()==49407:
            break
        embedding_cat = torch.cat((embedding_cat, next_token_embed), dim=1)
    # try:
    output_list = list(tokens.squeeze().cpu().numpy())
    output = _clip_tokenizer().decode(output_list)
        # output = tokenizer.decode(output_list, skip_special_tokens=True)
    # except:
    #     output = 'None'
    return output




def prepare_models(args, num_voxels, num_classes):
    clip_seq_dim    = 256
    clip_emb_dim    = 1664
    clip_txt_emb_dim = 1280
    seq_len  = 1
    n_frames = 1

    model = Neurons()
    model.backbone = BrainModel(h=args.hidden_dim, in_dim=args.hidden_dim, seq_len=seq_len,
                                n_blocks=args.n_blocks, clip_size=clip_emb_dim,
                                out_dim=clip_emb_dim * clip_seq_dim,
                                blurry_recon=True, clip_scale=1)
    model.ridge = RidgeRegression([num_voxels], out_features=args.hidden_dim, seq_len=seq_len)

    prior_network = PriorNetwork(
        dim=clip_emb_dim, depth=8, dim_head=52, heads=clip_emb_dim // 52,
        causal=True, num_tokens=clip_seq_dim, learned_query_mode="pos_emb",
    )
    model.diffusion_prior = BrainDiffusionPrior(
        net=prior_network, image_embed_dim=clip_emb_dim,
        condition_on_text_encodings=False, timesteps=100,
        cond_drop_prob=0.2, image_embed_scale=None,
    )
    model.clipproj    = CLIPProj()
    model.visual_cortex = VisualCortex(clip_emb_dim)
    model.motion_proj = MotionProj(n_frames=n_frames, clip_size=clip_emb_dim)
    model.text_seg_dec = TextDrivenDecoder(clip_emb_dim, clip_txt_emb_dim)
    model.classifier  = MultiLabelClassifier(in_channel_img=clip_emb_dim,
                                                  in_channel_text=clip_txt_emb_dim,
                                                  seq_len=clip_seq_dim, class_num=num_classes)
    model.text_dec    = TextDecoder(clip_txt_emb_dim)

    ckpt_file = "brain_model_last.pth"
    ckpt_path = os.path.join(args.root_dir, f"exp_{args.exp}", f"subj_{args.subj}", "checkpoints", ckpt_file)
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    print(f"\033[92m Pretrained brain_model loaded from {ckpt_path} \033[0m")
    del checkpoint

    return model


def inference(args, model, clip_txt_embedder, diffusion_engine, vae, test_dl, rank=0, world_size=1):
    batch = {"jpg": torch.randn(1, 3, 1, 1).to(device),
             "original_size_as_tuple": torch.ones(1, 2).to(device) * 768,
             "crop_coords_top_left": torch.zeros(1, 2).to(device)}
    vector_suffix = diffusion_engine.conditioner(batch)["vector"].to(device)
    print("vector_suffix", vector_suffix.shape)

    model.to(device).eval().requires_grad_(False)

    num_samples_per_image = 1
    local_step = 0
    results = []

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        for batch in tqdm(test_dl, disable=(rank != 0)):
            test_voxel, test_image, test_text = batch['voxel'], batch['pixel_values'], batch['text']

            test_voxel = test_voxel.float().to(device)
            test_image = test_image.to(device)
            test_text  = test_text.to(device)

            # Average 3 repetitions → [b, 1, num_voxels]
            test_voxel_input = test_voxel.mean(dim=1, keepdim=True)

            # ── Unified infer forward ─────────────────────────────────────────
            out = model(test_voxel_input, subj_idx=0, mode='infer')

            prior_out       = out['prior_out']       # [b, 256, 1664]
            vae_embeds      = out['vae_embeds']      # [b, 4, h, w]  (n_frames=1 → b*1=b)
            cls_pred_logits = out['cls_pred']        # [b, num_classes]
            vc_outputs      = out['vc_outputs']      # tuple of 4, each [b, 1, n, c]
            vc3_proj        = out['vc3_proj']        # [b, dim] normalized
            blurry_image_enc= out['blurry_image_enc'][0]      # [b, 4, h, w]  (n_frames=1 → b*1=b)


            # ── Top-1 class → text embed for seg ─────────────────────────────
            cls_pred_prob = torch.sigmoid(cls_pred_logits)
            top1_cls = torch.argmax(cls_pred_prob, dim=1)  # [b], values 0~(num_classes-1)
            best_class_names = [CLS_DICT[cls.item() + 1] for cls in top1_cls]
            print(f"predicted classes: {best_class_names}")

            _, key_obj_text_embed = clip_txt_embedder(best_class_names)

            # ── Seg mask ──────────────────────────────────────────────────────
            seg_masks = model.text_seg_dec(
                rearrange(vc_outputs[0], "b f n c -> (b f) n c"),
                key_obj_text_embed,
                time=1)

            seg_masks      = torch.sigmoid(seg_masks)
            seg_masks_bin  = (seg_masks > 0.5).float()
            seg_masks_soft = (seg_masks_bin + 1) / 2   # [0.5, 1.0]

            # ── VAE decode with soft mask fusion ──────────────────────────────
            seg_masks_28  = F.interpolate(seg_masks_soft, (28, 28), mode="nearest")
            seg_masks_224 = F.interpolate(seg_masks_soft, (224, 224), mode="nearest")
            vae_embeds_28 = F.interpolate(vae_embeds, (28, 28), mode="bilinear", align_corners=False)

            alpha = 0.3
            fused = blurry_image_enc * (1 - alpha) + blurry_image_enc * seg_masks_28 * alpha
            fused_vc = vae_embeds_28 * (1 - alpha) + vae_embeds_28 * seg_masks_28 * alpha

            # blurry_image = (vae.decode(fused / 0.18215).sample / 2 + 0.5).clamp(0, 1)
            # blurred_image_vc = (autoenc.decode(vae_embeds * seg_masks / 0.18215).sample / 2 + 0.5).clamp(0, 1)

            blurry_image = (vae.decode(fused / 0.18215).sample / 2 + 0.5).clamp(0, 1)
            blurry_image_vc = (vae.decode(fused_vc / 0.18215).sample / 2 + 0.5).clamp(0, 1)

            # shape: [b, 3, h, w]

            for i in range(len(test_voxel)):
                global_index = local_step * world_size + rank
                index = global_index + 1
                local_step += 1
                gt = test_image[i].unsqueeze(0)

                # Text decoding
                generated_text = Decoding(model.text_dec, vc3_proj[i])
                generated_text = generated_text.replace('<|startoftext|>', '').replace('<|endoftext|>', '')
                print(f"{index}: {generated_text}")

                # ── Mask-weighted prior → unCLIP ────────────────────────────────
                # image_mask = seg_masks_28[i].unsqueeze(0)                          # [1, 1, 28, 28]
                # image_mask = F.interpolate(image_mask, (16, 16), mode="nearest")
                # image_mask_emb = rearrange(image_mask, "b c h w -> b (h w) c")    # [1, 256, 1]

                # masked_prior = prior_out[[i]] * image_mask_emb

                torch.manual_seed(args.seed + global_index)
                samples = utils.unclip_recon(prior_out[[i]], diffusion_engine, vector_suffix,
                                             num_samples=num_samples_per_image, device=device)

                if args.save_images:
                    image_save = (samples[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
                    image_save = cv2.cvtColor(image_save, cv2.COLOR_RGB2BGR)

                    gt_image = gt[0].permute(1, 2, 0).cpu().numpy()
                    gt_image = (gt_image * 255).astype('uint8')
                    gt_image = cv2.resize(gt_image, (768, 768), interpolation=cv2.INTER_LINEAR)
                    gt_image = cv2.cvtColor(gt_image, cv2.COLOR_RGB2BGR)

                    cv2.imwrite(
                        f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/vis_img/frame_{index}.jpg",
                        np.concatenate((image_save, gt_image), axis=0))

                im = blurry_image[i]   # [3, h, w]
                im_vc = blurry_image_vc[i]
                results.append((global_index, samples.cpu(), gt.cpu(), im[None].cpu(), im_vc[None].cpu(), generated_text))

    return results


if __name__ == "__main__":
    args = parse_arg()

    # seed all random functions
    utils.seed_everything(args.seed)

    rank = int(os.getenv('RANK', 0))
    local_rank = int(os.getenv('LOCAL_RANK', 0))
    world_size = int(os.getenv('WORLD_SIZE', 1))
    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    device = f'cuda:{local_rank}'
    print(f"rank={rank}, local_rank={local_rank}, world_size={world_size}, device={device}")


    os.makedirs(f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/frames_generated", exist_ok=True)
    os.makedirs(f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/vis_img", exist_ok=True)

    model_name = f'image_subj0{args.subj}'

    test_dl, num_voxels, num_classes = prepare_data(args, rank=rank, world_size=world_size)
    dataset_len = len(test_dl.dataset)

    diffusion_engine = prepare_unclip()
    autoenc = prepare_autoenc()
    clip_convert, processor, clip_text_model, clip_text_embedder = prepare_caption_network()


    model = prepare_models(args, num_voxels, num_classes)


    vae = prepare_vae()
    results = inference(args, model, clip_text_embedder, diffusion_engine, vae, test_dl, rank=rank, world_size=world_size)

    save_dir = f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/frames_generated"

    # 多卡：各 rank 保存 partial 结果，rank 0 汇总
    if world_size > 1:
        partial_path = f"{save_dir}/.partial_rank{rank}.pt"
        torch.save(results, partial_path)
        dist.barrier()

        if rank == 0:
            all_results = []
            for r in range(world_size):
                partial = torch.load(f"{save_dir}/.partial_rank{r}.pt")
                all_results.extend(partial)
            all_results.sort(key=lambda x: x[0])
            all_results = [r for r in all_results if r[0] < dataset_len]
            for r in range(world_size):
                os.remove(f"{save_dir}/.partial_rank{r}.pt")
    else:
        all_results = sorted(results, key=lambda x: x[0])

    if rank == 0:
        all_recons       = torch.cat([r[1] for r in all_results], dim=0)
        all_gts          = torch.cat([r[2] for r in all_results], dim=0)
        all_blurryrecons = torch.cat([r[3] for r in all_results], dim=0)
        all_blurryrecons_vc = torch.cat([r[4] for r in all_results], dim=0)
        all_predcaptions    = np.array([r[5] for r in all_results])


        # resize outputs before saving
        imsize = 256
        all_recons = transforms.Resize((imsize, imsize))(all_recons).float()
        all_gts = transforms.Resize((imsize, imsize))(all_gts).float()
        all_blurryrecons = transforms.Resize((imsize, imsize))(all_blurryrecons).float()

        # saving
        print(f"\033[92m all_recons {all_recons.shape} \033[0m")
        print(f"\033[92m all_gts {all_gts.shape} \033[0m")
        print(f"\033[92m all_blurryrecons {all_blurryrecons.shape} \033[0m")
        if all_blurryrecons_vc is not None:
            print(f"\033[92m all_blurryrecons_vc {all_blurryrecons_vc.shape} \033[0m")

        torch.save(all_recons, f"{save_dir}/{model_name}_recons.pt")
        torch.save(all_gts, f"{save_dir}/{model_name}_gts.pt")
        torch.save(all_blurryrecons, f"{save_dir}/{model_name}_blurryrecons.pt")
        if all_blurryrecons_vc is not None:
            torch.save(all_blurryrecons_vc, f"{save_dir}/{model_name}_blurryrecons_vc.pt")
        torch.save(all_predcaptions, f"{save_dir}/{model_name}_predcaptions.pt")

    if world_size > 1:
        dist.destroy_process_group()

    if not utils.is_interactive():
        sys.exit(0)
