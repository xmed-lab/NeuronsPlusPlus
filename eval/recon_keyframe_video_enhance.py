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
from animatediff.utils.util import save_videos_grid
from generative_models.sgm.modules.diffusionmodules import model
import imageio
import cv2
from diffusers import AutoencoderKL
from transformers import GPT2Tokenizer
from clip.simple_tokenizer import SimpleTokenizer
from functools import lru_cache


from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPEmbedder2


from generative_models.sgm.models.diffusion import DiffusionEngine
from omegaconf import OmegaConf
from animatediff.data.dataset import CC2017_Dataset, NSD_Dataset
import h5py
from tqdm import tqdm
import json
torch.backends.cuda.matmul.allow_tf32 = True
from einops import rearrange, repeat
import utils
import torch.nn.functional as F

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

import warnings
warnings.filterwarnings('ignore')


@lru_cache(maxsize=1)
def _clip_tokenizer():
    return SimpleTokenizer()


def parse_arg():
    parser = argparse.ArgumentParser(description="Model Training Configuration")
    parser.add_argument("--model_name", type=str, default="testing")
    parser.add_argument("--dataset", type=str, default="cc2017", choices=["cc2017", "hcp"],
                        help="Dataset: cc2017 or hcp")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--root_dir", type=str, default=str(paths.output_root()))
    paths.add_switch(parser, "save_images", default=True)
    parser.add_argument("--weights_dir", type=str, default=str(paths.weights_root()))
    parser.add_argument("--exp", type=str, default="video")
    parser.add_argument("--subj", type=int, default=1)
    parser.add_argument("--mode", type=str, default='enhance')
    parser.add_argument("--blurry_recon", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--n_frames", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained_dir", default=str(paths.dataset_dir("nsd")))
    args = parser.parse_args()

    if args.exp == "video":
        args.exp = f"{args.dataset}_video"
    if args.data_dir is None:
        args.data_dir = str(paths.dataset_dir(args.dataset))
    if args.n_frames is None:
        args.n_frames = 8 if args.dataset == 'hcp' else 6

    return args


def prepare_data(args, rank=0, world_size=1):
    # 加载 voxel 数据，根据维度判断是 CC2017 (3D) 还是 HCP (2D)
    voxel_test = torch.load(f'{args.data_dir}/subj0{args.subj}_test_fmri.pt', map_location='cpu')
    if voxel_test.dim() == 3:
        # CC2017: [N, repeats, V] → mean across repeats
        voxel_test = torch.mean(voxel_test, dim=1).unsqueeze(1)
    elif voxel_test.dim() == 2:
        # HCP: [N, V] → add time dim
        voxel_test = voxel_test.unsqueeze(1)
    print("Loaded all fmri test frames to cpu!", voxel_test.shape)

    # 加载 GT 图像和 caption embeddings
    test_images = torch.load(f'{args.data_dir}/GT_test_3fps.pt', map_location='cpu')

    # Caption 路径根据 dataset 不同
    if args.dataset == 'hcp':
        test_text = torch.load(f'{args.data_dir}/blip2_annotation/GT_test_caption_blip2_emb.pt', map_location='cpu')
    else:
        test_text = torch.load(f'{args.data_dir}/GT_test_caption_emb.pt', map_location='cpu')

    print("Loaded all crucial test frames to cpu!", test_images.shape)
    test_dataset = CC2017_Dataset(voxel_test, test_images, test_text)
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
    test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False, sampler=sampler)
    return test_dl, voxel_test


def prepare_models(args, num_voxels):
    clip_seq_dim    = 256
    clip_emb_dim    = 1664
    clip_txt_emb_dim = 1280
    seq_len = 1

    # 根据 dataset 设置 class_num
    class_num = utils.get_num_classes(args.dataset)

    model = Neurons()
    model.backbone = BrainModel(h=args.hidden_dim, in_dim=args.hidden_dim, seq_len=seq_len,
                                n_blocks=args.n_blocks, clip_size=clip_emb_dim,
                                out_dim=clip_emb_dim * clip_seq_dim)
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
    model.text_seg_dec = TextDrivenDecoder(clip_emb_dim, clip_txt_emb_dim)
    model.classifier  = MultiLabelClassifier(in_channel_img=clip_emb_dim,
                                                  in_channel_text=clip_txt_emb_dim,
                                                  seq_len=clip_seq_dim, class_num=class_num)
    model.text_dec    = TextDecoder(clip_txt_emb_dim)
    model.visual_cortex = VisualCortex(clip_emb_dim)
    model.motion_proj = MotionProj(n_frames=args.n_frames, clip_size=clip_emb_dim)

    ckpt_path = os.path.join(args.root_dir, f"exp_{args.exp}", f"subj_{args.subj}", "checkpoints", "brain_model_last.pth")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    print(f"\033[92m Pretrained brain_model loaded from {ckpt_path} \033[0m")
    del checkpoint

    return model


def prepare_unclip():
    config = OmegaConf.load(paths.REPO_ROOT / "generative_models/configs/unclip6.yaml")
    config = OmegaConf.to_container(config, resolve=True)
    unclip_params = config["model"]["params"]
    unclip_params["first_stage_config"]['target'] = 'sgm.models.autoencoder.AutoencoderKL'
    unclip_params["sampler_config"]['params']['num_steps'] = 38

    diffusion_engine = DiffusionEngine(
        network_config=unclip_params["network_config"],
        denoiser_config=unclip_params["denoiser_config"],
        first_stage_config=unclip_params["first_stage_config"],
        conditioner_config=unclip_params["conditioner_config"],
        sampler_config=unclip_params["sampler_config"],
        scale_factor=unclip_params["scale_factor"],
        disable_first_stage_autocast=unclip_params["disable_first_stage_autocast"],
    )
    diffusion_engine.eval().requires_grad_(False).to(device)
    ckpt = torch.load(paths.resource("unclip6_epoch0_step110000.ckpt", args.weights_dir, args.pretrained_dir), map_location='cpu')
    diffusion_engine.load_state_dict(ckpt['state_dict'])
    del ckpt
    return diffusion_engine


def prepare_autoenc():
    autoenc = AutoencoderKL(
        down_block_types=['DownEncoderBlock2D'] * 4,
        up_block_types=['UpDecoderBlock2D'] * 4,
        block_out_channels=[128, 256, 512, 512],
        layers_per_block=2, sample_size=256,
    )
    ckpt = torch.load(paths.resource("sd_image_var_autoenc.pth", args.weights_dir, args.pretrained_dir))
    autoenc.load_state_dict(ckpt)
    autoenc.eval().requires_grad_(False).to(device)
    return autoenc


def prepare_vae():
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5",
                                        cache_dir=args.weights_dir, subfolder="vae").to(device)
    print(f"\033[92m vae loaded \033[0m")
    vae.eval().requires_grad_(False)
    return vae


def prepare_caption_network():
    from transformers import AutoProcessor, AutoModelForCausalLM
    from modeling_git import GitForCausalLMClipEmb
    processor = AutoProcessor.from_pretrained("microsoft/git-large-coco")
    clip_text_model = GitForCausalLMClipEmb.from_pretrained("microsoft/git-large-coco")
    clip_text_model.to(device).eval().requires_grad_(False)

    clip_seq_dim, clip_emb_dim = 256, 1664
    clip_text_seq_dim, clip_text_emb_dim = 257, 1024

    class CLIPConverter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(clip_seq_dim, clip_text_seq_dim)
            self.linear2 = nn.Linear(clip_emb_dim, clip_text_emb_dim)
        def forward(self, x):
            x = self.linear2(self.linear1(x.permute(0, 2, 1)).permute(0, 2, 1))
            return x

    clip_convert = CLIPConverter()
    state_dict = torch.load(paths.resource("bigG_to_L_epoch8.pth", args.weights_dir, args.pretrained_dir),
                            map_location='cpu')['model_state_dict']
    clip_convert.load_state_dict(state_dict, strict=True)
    clip_convert.to(device)
    del state_dict

    clip_txt_embedder = FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14", version="laion2b_s39b_b160k",
        layer="last", legacy=False, always_return_pooled=True,
        cache_dir=args.weights_dir,
    )
    clip_txt_embedder.to(device)
    return clip_convert, processor, clip_text_model, clip_txt_embedder


def Decoding(model, clip_features):
    model.eval()
    embedding_cat = model.clip_project(clip_features).reshape(1, 1, -1)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokens = None
    for _ in range(60):
        outputs = model.decoder(inputs_embeds=embedding_cat)
        logits = outputs.logits[:, -1, :]
        logits = torch.nn.functional.softmax(logits)
        next_token = torch.argmax(logits, -1).unsqueeze(0)
        next_token_embed = model.decoder.transformer.wte(next_token)
        tokens = next_token if tokens is None else torch.cat((tokens, next_token), dim=1)
        if next_token.item() == 49407:
            break
        embedding_cat = torch.cat((embedding_cat, next_token_embed), dim=1)
    try:
        output = _clip_tokenizer().decode(list(tokens.squeeze().cpu().numpy()))
    except:
        output = 'None'
    return output


def inference(args, model, diffusion_engine, clip_txt_embedder, autoenc, vae, test_dl, rank=0, world_size=1):
    batch = {"jpg": torch.randn(1, 3, 1, 1).to(device),
             "original_size_as_tuple": torch.ones(1, 2).to(device) * 768,
             "crop_coords_top_left": torch.zeros(1, 2).to(device)}
    vector_suffix = diffusion_engine.conditioner(batch)["vector"].to(device)
    print("vector_suffix", vector_suffix.shape)

    model.to(device).eval().requires_grad_(False)

    # 获取当前 dataset 的 CLS_DICT
    CLS_DICT = utils.get_cls_dict(args.dataset)
    # HCP 577 类太多，用 top-1；CC2017 51 类用 top-1（原代码也是 k=1）
    topk = 1

    all_recons      = None
    all_gts         = None
    all_blurryrecons = None
    all_predcaptions = None
    num_samples_per_image = 1
    local_step = 0
    results = []  # list of (global_index, recon, gt, blurry, caption)

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        for batch in tqdm(test_dl, disable=(rank != 0)):
            test_voxel, video, test_text = batch['voxel'], batch['pixel_values'], batch['text']

            test_voxel = test_voxel.float().to(device)
            video      = video.to(device)
            test_text  = test_text.to(device)

            # ── Step 1: unified infer forward ────────────────────────────────
            # mode='infer' runs p_sample_loop with cond_scale=5.0, timesteps=50
            # key_obj_text_embed omitted → seg_masks=None (computed in Step 3)
            out = model(test_voxel, subj_idx=0, mode='infer')

            prior_out        = out['prior_out']          # [b, 256, 1664]
            vae_embeds       = out['vae_embeds']         # [(b f), 4, h, w]
            cls_pred_logits  = out['cls_pred']           # [b, num_classes]
            vc_outputs       = out['vc_outputs']         # tuple (v0, v1, v2, v3)
            vc3_proj         = out['vc3_proj']           # [b, dim] normalized

            # ── Step 2: top-k class weighted text embed ───────────────────────
            cls_pred_prob = torch.sigmoid(cls_pred_logits)
            topk_vals, topk_cls = torch.topk(cls_pred_prob, k=topk, dim=1)   # [B, topk]
            topk_weights  = F.softmax(topk_vals, dim=-1)                      # [B, topk]
            topk_names    = [[CLS_DICT[c.item()] for c in row] for row in topk_cls]
            print(f"predicted classes: {topk_names}")

            # weighted average of text embeddings for top-k classes
            emb_list = []
            for k in range(topk):
                names_k = [row[k] for row in topk_names]                    # length = B
                emb_k = clip_txt_embedder(names_k)[1]                       # [B, D]
                emb_list.append(emb_k)

            emb_stack = torch.stack(emb_list, dim=1)                        # [B, topk, D]
            key_obj_text_embed = (topk_weights.unsqueeze(-1) * emb_stack).sum(dim=1)  # [B, D]



            # ── Step 3: seg mask (v1 + text embed) ───────────────────────────
            # single text_seg_dec call — acceptable in single-GPU inference
            seg_masks = model.text_seg_dec(
                rearrange(vc_outputs[0], "b f n c -> (b f) n c"),
                key_obj_text_embed,
                time=args.n_frames,
                is_seg=True)

            seg_masks      = torch.sigmoid(seg_masks)
            seg_masks_bin  = (seg_masks > 0.5).float()
            seg_masks_soft = (seg_masks_bin + 1) / 2   # [0.5, 1.0] soft

            # ── Step 4: VAE decode with soft mask fusion ──────────────────────
            seg_masks_28  = F.interpolate(seg_masks_soft, (28, 28), mode="nearest")
            seg_masks_224 = F.interpolate(seg_masks_soft, (224, 224), mode="nearest")
            vae_embeds_28 = F.interpolate(vae_embeds, (28, 28), mode="bilinear", align_corners=False)

            # soft fusion: avoid hard-zeroing latent (prevents block artifacts)
            alpha = 0.3
            fused = vae_embeds_28 * (1 - alpha) + vae_embeds_28 * seg_masks_28 * alpha

            blurry_recon_images = (vae.decode(fused / 0.18215).sample / 2 + 0.5).clamp(0, 1)
            blurry_recon_images = rearrange(blurry_recon_images, "(b f) c h w -> b f c h w", f=args.n_frames)
            seg_masks_video     = rearrange(seg_masks_28, "(b f) c h w -> b f c h w", f=args.n_frames)
            seg_masks_video_224 = rearrange(seg_masks_224, "(b f) c h w -> b f c h w", f=args.n_frames)

            for i in range(len(test_voxel)):
                global_index = local_step * world_size + rank
                index = global_index + 1  # 1-based，与原始命名一致
                local_step += 1

                # save blurry video + GT + seg comparison
                video_save = rearrange(blurry_recon_images, "b f c h w -> b c f h w")[i].cpu()
                seg_save   = repeat(seg_masks_video_224, "b f c h w -> b f (r c) h w", r=3)
                seg_save   = rearrange(seg_save, "b f c h w -> b c f h w")[i].cpu()
                save_videos_grid(
                    torch.cat([video_save.unsqueeze(0),
                               video.permute(0, 2, 1, 3, 4)[i].unsqueeze(0).cpu(),
                               seg_save.unsqueeze(0)]),
                    f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/vis_blurry_videos/video_{index}.gif")

                # text decoding
                generated_text = Decoding(model.text_dec, vc3_proj[i])
                generated_text = generated_text.replace('<|startoftext|>', '').replace('<|endoftext|>', '')
                print(f"{index}: {generated_text}")

                # ── Step 5: mask-weighted prior for unCLIP ───────────────────
                # project seg mask to prior token space [1, 256, 1]
                image_mask = seg_masks_video[i].mean(0)                          # [1, h, w]
                image_mask = F.interpolate(image_mask.unsqueeze(0), (16, 16), mode="nearest")
                image_mask_emb = rearrange(image_mask, "b c h w -> b (h w) c")  # [1, 256, 1]

                # foreground-mean infilling: background tokens get fg mean instead of zero
                # zero-valued tokens are OOD for unCLIP cross-attention
                masked_prior = prior_out[[i]] * image_mask_emb
                gt = video[i]
                torch.manual_seed(args.seed + global_index)
                samples = utils.unclip_recon(masked_prior, diffusion_engine, vector_suffix,
                                             num_samples=num_samples_per_image, device=device)

                if args.save_images:
                    image_save = (samples[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
                    image_save = cv2.cvtColor(image_save, cv2.COLOR_RGB2BGR)
                    gt_image   = cv2.resize(
                        cv2.cvtColor((gt[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8'),
                                     cv2.COLOR_RGB2BGR), (768, 768), interpolation=cv2.INTER_LINEAR)
                    cv2.imwrite(
                        f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/vis_img/frame_{index}.jpg",
                        np.concatenate((image_save, gt_image), axis=0))

                im = blurry_recon_images[i]
                results.append((global_index, samples.cpu(), gt.cpu(), im[None].cpu(), generated_text))

    return results


if __name__ == "__main__":
    args = parse_arg()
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
    os.makedirs(f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/vis_blurry_videos", exist_ok=True)

    model_name = f'video_subj0{args.subj}'
    test_dl, voxel_test = prepare_data(args, rank=rank, world_size=world_size)
    dataset_len = len(test_dl.dataset)

    diffusion_engine = prepare_unclip()
    autoenc          = prepare_autoenc()
    vae              = prepare_vae()
    clip_convert, processor, clip_text_model, clip_txt_embedder = prepare_caption_network()

   

    from model_variants.NeuronsV2_model import (Neurons, BrainModel, PriorNetwork, BrainDiffusionPrior,
                                                RidgeRegression, CLIPProj, MotionProj, VisualCortex,
                                                TextDecoder, TextDrivenDecoder, MultiLabelClassifier)
    model = prepare_models(args, voxel_test.shape[-1])

    results = inference(
        args, model, diffusion_engine, clip_txt_embedder, autoenc, vae, test_dl,
        rank=rank, world_size=world_size)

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
        all_predcaptions = np.array([r[4] for r in all_results])

        imsize = 256
        all_recons = transforms.Resize((imsize, imsize))(all_recons).float()
        all_gts    = transforms.Resize((imsize, imsize))(all_gts).float()

        print(f"\033[92m all_recons {all_recons.shape} \033[0m")
        print(f"\033[92m all_gts {all_gts.shape} \033[0m")
        print(f"\033[92m all_blurryrecons {all_blurryrecons.shape} \033[0m")
        print(f"\033[92m all_predcaptions {all_predcaptions.shape} \033[0m")

        torch.save(all_recons,       f"{save_dir}/{model_name}_recons.pt")
        torch.save(all_gts,          f"{save_dir}/{model_name}_gts.pt")
        torch.save(all_blurryrecons, f"{save_dir}/{model_name}_blurryrecons.pt")
        torch.save(all_predcaptions, f"{save_dir}/{model_name}_predcaptions.pt")

    if world_size > 1:
        dist.destroy_process_group()

    if not utils.is_interactive():
        sys.exit(0)
