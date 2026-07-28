import os
import sys

from generative_models.sgm.modules.diffusionmodules import model

sys.path.append('generative_models/')
import argparse
import numpy as np
from tqdm import tqdm
import gc
import swanlab
import inspect
import open_clip
import torch
import torch.nn as nn
from accelerate import Accelerator, DistributedDataParallelKwargs
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPImageEmbedder, \
    FrozenOpenCLIPEmbedder2  # bigG embedder from OpenCLIP
from model_variants.NeuronsV2_model import (Neurons, BrainModel, PriorNetwork, BrainDiffusionPrior, RidgeRegression,
                                          CLIPProj, VisualCortex,
                                          TextDecoder, TextDrivenDecoder, MotionProj, MultiLabelClassifier)

# tf32 data type is faster than standard float32
torch.backends.cuda.matmul.allow_tf32 = True
import torch.nn.functional as F
import utils
import json
from einops import rearrange
from diffusers import AutoencoderKL
from animatediff.data.dataset import CC2017_Dataset
import h5py
from functools import partial
import kornia
from kornia.augmentation.container import AugmentationSequential
import lpips

img_augment = AugmentationSequential(
    kornia.augmentation.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.3),
    same_on_batch=False,
    data_keys=["input"],
)


def log_weight(epoch, batch, batches_per_epoch, start_epoch, period):
    total_batches = period * batches_per_epoch
    current_batch = (epoch - start_epoch) * batches_per_epoch + batch
    x = current_batch / total_batches * np.pi
    weight = 1 + 9 * np.abs(np.sin(x))
    return weight

def get_loss_weights(total_epochs, epoch, batch, batches_per_epoch):
    period = total_epochs // 5 * 2
    start_epochs = [i * period//2 for i in range(4)]
    weights = []
    for start_epoch in start_epochs:
        if start_epoch <= epoch < start_epoch + period:
            weight = log_weight(epoch, batch, batches_per_epoch, start_epoch, period)
        else:
            weight = 1
        weights.append(weight)
    return weights




def save_ckpt(tag, epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs):
    ckpt_path = outdir + f'/{tag}.pth'
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        torch.save({
            'epoch': epoch,
            'model_state_dict': unwrapped_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'train_losses': losses,
            'test_losses': test_losses,
            'lrs': lrs,
        }, ckpt_path)
    print(f"---saved {outdir}/{tag} ckpt!---")


def prepare_data(args):
    seq_len = 1

    # 根据数据集设置配置
    if args.dataset == 'cc2017':
        caption_dir = 'qwen_annotation'
        caption_prefix = 'qwen'
    elif args.dataset == 'hcp':
        caption_dir = 'blip2_annotation'
        caption_prefix = 'blip2'
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    voxel_train = torch.load(f'{args.root_dir}/subj0{args.subj}_train_fmri.pt', map_location='cpu')
    voxel_test = torch.load(f'{args.root_dir}/subj0{args.subj}_test_fmri.pt', map_location='cpu')
    # CC2017 test voxel 有多次重复观测 (shape: [N, repeats, voxels])，需要 mean 后 unsqueeze
    # HCP test voxel 已经是 [N, voxels]，直接 unsqueeze(1) 即可
    if voxel_test.dim() == 3:
        voxel_test = torch.mean(voxel_test, dim=1).unsqueeze(1)
    elif voxel_test.dim() == 2:
        voxel_test = voxel_test.unsqueeze(1)
    num_voxels_list = [voxel_train.shape[-1]]

    train_images = torch.load(f'{args.root_dir}/GT_train_3fps.pt', map_location='cpu')
    test_images = torch.load(f'{args.root_dir}/GT_test_3fps.pt', map_location='cpu')

    # 从数据自动推断帧数，避免 --n_frames 传错导致 reshape 崩溃
    args.n_frames = train_images.shape[1]
    print(f"Auto-detected n_frames={args.n_frames} from GT_train_3fps.pt")

    train_text = torch.load(f'{args.root_dir}/{caption_dir}/GT_train_caption_{caption_prefix}.pt', map_location='cpu', weights_only=False)
    train_text_emb = torch.load(f'{args.root_dir}/{caption_dir}/GT_train_caption_{caption_prefix}_emb.pt', map_location='cpu')
    test_text = torch.load(f'{args.root_dir}/{caption_dir}/GT_test_caption_{caption_prefix}.pt', map_location='cpu', weights_only=False)
    test_text_emb = torch.load(f'{args.root_dir}/{caption_dir}/GT_test_caption_{caption_prefix}_emb.pt', map_location='cpu')

    print("Loaded all crucial train voxels to cpu!", voxel_train.shape, voxel_train.max(), voxel_train.min())
    print("Loaded all crucial test voxels to cpu!", voxel_test.shape, voxel_test.max(), voxel_test.min())
    print("Loaded all crucial train frames to cpu!", train_images.shape)
    print("Loaded all crucial test frames to cpu!", test_images.shape)
    print("Loaded all crucial train captions to cpu!", len(train_text))
    print("Loaded all crucial test captions to cpu!", len(test_text))

    key_objects_categories = json.load(open(f'{args.root_dir}/masks/key_objects_info_train.json'))
    print("Loaded all key_objects_categories to cpu!", len(key_objects_categories))
    key_objects_masks = torch.load(f'{args.root_dir}/masks/key_objects_masks_train.pt', map_location='cpu')
    print("Loaded all key_objects_masks to cpu!", key_objects_masks.shape)

    cls_id_json = json.load(open(f'{args.root_dir}/{caption_dir}/{caption_prefix}_train_caption_tag_category_id.json'))
    print("Loaded all train class_labels_json to cpu!", len(cls_id_json))
    test_cls_id_json = json.load(open(f'{args.root_dir}/{caption_dir}/{caption_prefix}_test_caption_tag_category_id.json'))
    print("Loaded all test class_labels_json to cpu!", len(test_cls_id_json))

    # HCP: cls_id/key_obj_cls 以 video_id 为 key，需要传入 train/test 的 video_id 列表做 idx->key 映射
    # CC2017: cls_id 是 list，video_ids=None 时直接用 sequential idx
    if args.dataset == 'hcp':
        # 必须使用 step6 实际切分时所用的 ids（hcp_train_ids.npy/hcp_test_ids.npy 由
        # step6_split_dataset.py 覆盖写入，顺序与 voxel/image/text 张量的行顺序完全一致）。
        # 不能再读旧的 hcp_train_test_split.json——那是已废弃、存在时间泄漏的随机划分，
        # 与 group-aware 重切后的张量行顺序不匹配，会导致 cls_label / key_obj mask 错位。
        train_ids_npy = f'{args.root_dir}/hcp_train_ids.npy'
        test_ids_npy  = f'{args.root_dir}/hcp_test_ids.npy'
        if os.path.exists(train_ids_npy) and os.path.exists(test_ids_npy):
            train_video_ids = np.load(train_ids_npy).tolist()
            test_video_ids  = np.load(test_ids_npy).tolist()
            print(f"Loaded HCP split ids from npy: train={len(train_video_ids)}, test={len(test_video_ids)}")
        else:
            # 回退：读 step6 记录的“实际使用划分”
            used_json = f'{args.root_dir}/hcp_train_test_split_used.json'
            split_path = used_json if os.path.exists(used_json) else f'{args.root_dir}/hcp_train_test_split.json'
            split_info = json.load(open(split_path))
            train_video_ids = sorted(split_info['train'])
            test_video_ids  = sorted(split_info['test'])
            print(f"Loaded HCP split ids from {os.path.basename(split_path)}: "
                  f"train={len(train_video_ids)}, test={len(test_video_ids)}")
        # 一致性检查：video_ids 数量必须与切分后的张量行数一致，否则 idx->key 映射错位
        assert len(train_video_ids) == len(voxel_train), \
            f"HCP train video_ids ({len(train_video_ids)}) != voxel_train rows ({len(voxel_train)}); split/tensor mismatch"
        assert len(test_video_ids) == len(voxel_test), \
            f"HCP test video_ids ({len(test_video_ids)}) != voxel_test rows ({len(voxel_test)}); split/tensor mismatch"
    else:
        train_video_ids = None
        test_video_ids  = None

    train_dataset = CC2017_Dataset(voxel_train, train_images, train_text_emb, train_text, mask=key_objects_masks,
                                   cls_id=cls_id_json, key_obj_cls=key_objects_categories, is_train=True,
                                   num_classes=args.num_classes, video_ids=train_video_ids)
    test_dataset = CC2017_Dataset(voxel_test, test_images, test_text_emb, test_text, cls_id=test_cls_id_json, is_val=True,
                                  num_classes=args.num_classes, video_ids=test_video_ids)

    train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                                           drop_last=True)
    test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=20, shuffle=False, num_workers=0, drop_last=False)

    return seq_len, num_voxels_list, train_dl, test_dl


def prepare_models(args, seq_len, num_voxels_list, num_classes=51):
    from diffusers import AutoencoderKL

    autoenc = AutoencoderKL(
        down_block_types=['DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D'],
        up_block_types=['UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D'],
        block_out_channels=[128, 256, 512, 512],
        layers_per_block=2,
        sample_size=256,
    )
    ckpt = torch.load(f"{args.pretrained_dir}/sd_image_var_autoenc.pth")
    autoenc.load_state_dict(ckpt)
    autoenc.eval()
    autoenc.requires_grad_(False)
    autoenc.to(device)

    from autoencoder.convnext import ConvnextXL
    cnx = ConvnextXL(f"{args.pretrained_dir}/convnext_xlarge_alpha0.75_fullckpt.pth")
    cnx.requires_grad_(False)
    cnx.eval()
    cnx.to(device)

    clip_img_embedder = FrozenOpenCLIPImageEmbedder(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        output_tokens=True,
        only_tokens=True,
        cache_dir=args.weights_dir
    )
    clip_img_embedder.to(device)

    clip_txt_embedder = FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        layer="last",
        legacy=False,
        always_return_pooled=True,
        cache_dir=args.weights_dir
    )
    clip_txt_embedder.to(device)

    clip_seq_dim = 256
    clip_emb_dim = 1664
    clip_txt_emb_dim = 1280

    model = Neurons()
    model.ridge = RidgeRegression(num_voxels_list, out_features=args.hidden_dim, seq_len=seq_len)
    model.backbone = BrainModel(h=args.hidden_dim, in_dim=args.hidden_dim, seq_len=seq_len, n_blocks=args.n_blocks,
                                clip_size=clip_emb_dim, out_dim=clip_emb_dim * clip_seq_dim,
                                blurry_recon=True, clip_scale=1)
    model.clipproj = CLIPProj()

    out_dim = clip_emb_dim
    depth = 8
    dim_head = 52
    heads = clip_emb_dim // 52
    timesteps = 100

    prior_network = PriorNetwork(
        dim=out_dim,
        depth=depth,
        dim_head=dim_head,
        heads=heads,
        causal=True,
        num_tokens=clip_seq_dim,
        learned_query_mode="pos_emb",
    )
    model.diffusion_prior = BrainDiffusionPrior(
        net=prior_network,
        image_embed_dim=out_dim,
        condition_on_text_encodings=False,
        timesteps=timesteps,
        cond_drop_prob=0.2,
        image_embed_scale=None,
    )
    model.visual_cortex = VisualCortex(clip_emb_dim)

    
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_path, cache_dir=args.weights_dir,
                                        subfolder="vae").to(device)
    print(f"\033[92m autoenc loaded \033[0m")
    vae.eval()
    vae.requires_grad_(False)
    vae.to(device)

    model.text_seg_dec = TextDrivenDecoder(clip_emb_dim, clip_txt_emb_dim)
    model.classifier = MultiLabelClassifier(in_channel_img=clip_emb_dim, in_channel_text=clip_txt_emb_dim,
                                                 seq_len=clip_seq_dim, class_num=num_classes)
    model.text_dec = TextDecoder(clip_txt_emb_dim)
    model.motion_proj = MotionProj(n_frames=args.n_frames, clip_size=clip_emb_dim)

    print(f"\033[92m ---resuming from multi-subject pretrained ckpt--- \033[0m")
    # Bug fix: map_location='cpu' prevents all ranks from loading onto cuda:0
    checkpoint = torch.load(
        f"/mnt/afs/250010218/HN_Projs/NeuronsV2/EXP/exp_image/subj_1/checkpoints/brain_model_multi_subject.pth",
        map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    for i in range(8):
        state_dict.pop(f'ridge.linears.{i}.bias', None)
        state_dict.pop(f'ridge.linears.{i}.weight', None)
    state_dict.pop(f'classifier.classifier.weight', None)
    state_dict.pop(f'classifier.classifier.bias', None)
    state_dict.pop(f'motion_proj.motion_proj.weight', None)
    state_dict.pop(f'motion_proj.motion_proj.bias', None)
    model.load_state_dict(state_dict, strict=False)
    del checkpoint


    for param in model.parameters():
        param.requires_grad_(True)
    # model.clipproj.requires_grad_(False)

    return model, clip_img_embedder, clip_txt_embedder, vae, autoenc, cnx


def trainable_modules_check(is_main_process, model):
    if is_main_process:
        print(f"\033[92m================================== \033[0m")
        print(f"\033[92m Checking ... \033[0m")
        print(f"\033[92m================================== \033[0m")
        for name, param in model.named_parameters():
            if param.requires_grad == False:
                print(f"\033[94m Frozen: {name} \033[0m")
            else:
                print(f"\033[91m Trainable: {name} \033[0m")


def get_video_targets(video_tensor, clip_img_embedder):
    b, f, c, h, w = video_tensor.shape
    video_tensor = video_tensor.view(b * f, c, h, w)
    with torch.no_grad():
        frame_features = clip_img_embedder(video_tensor)
    B, N, C = frame_features.shape
    frame_features = frame_features.view(b, f, N, C)
    return frame_features


def train(args):
    seq_len, num_voxels_list, train_dl, test_dl = prepare_data(args)
    model, clip_img_embedder, clip_txt_embedder, vae, autoenc, cnx = prepare_models(args, seq_len, num_voxels_list, num_classes=args.num_classes)

    mean = torch.tensor([0.485, 0.456, 0.406]).to(device).reshape(1, 3, 1, 1)
    std = torch.tensor([0.228, 0.224, 0.225]).to(device).reshape(1, 3, 1, 1)

    blur_augs = AugmentationSequential(
        kornia.augmentation.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
        kornia.augmentation.RandomGrayscale(p=0.1),
        kornia.augmentation.RandomSolarize(p=0.1),
        kornia.augmentation.RandomResizedCrop((224, 224), scale=(.9, .9), ratio=(1, 1), p=1.0),
        data_keys=["input"],
    )

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.max_lr)

    num_iterations_per_epoch = len(train_dl)
    print(f"\033[91m num_iterations_per_epoch {num_iterations_per_epoch} \033[0m")

    if args.lr_scheduler_type == 'linear':
        lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            total_iters=int(np.floor(args.num_epochs * num_iterations_per_epoch)),
            last_epoch=-1
        )
    elif args.lr_scheduler_type == 'cycle':
        total_steps = int(np.floor(args.num_epochs * num_iterations_per_epoch))
        print("total_steps", total_steps)
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.max_lr,
            total_steps=total_steps,
            final_div_factor=1000,
            last_epoch=-1, pct_start=2 / args.num_epochs
        )
    else:
        total_steps = int(np.floor(args.num_epochs * num_iterations_per_epoch))
        print("total_steps", total_steps)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=2, T_mult=2
        )

    epoch = 0
    losses, test_losses, lrs = [], [], []
    best_metric = 0
    best_epoch = 0
    torch.cuda.empty_cache()

    model, optimizer, train_dl, lr_scheduler = accelerator.prepare(model, optimizer, train_dl, lr_scheduler)

    # Bug fix: use accelerator.device instead of hard-coded .cuda()
    DiceLoss = utils.DiceLoss().to(device)
    loss_ce = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    loss_cls = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    soft_loss_temps = utils.cosine_anneal(0.004, 0.0075, args.num_epochs - int(args.mixup_pct * args.num_epochs))
    global_step = 0

    # LPIPS for perceptual recon loss — frozen, no grad
    lpips_fn = lpips.LPIPS(net='vgg').to(device)
    lpips_fn.requires_grad_(False)

    # Bug fix: pass unwrapped model to trainable_modules_check, not DDP wrapper
    trainable_modules_check(accelerator.is_main_process, accelerator.unwrap_model(model))

    # Resume 逻辑：
    #   1. 显式传入 --resume_from_ckpt <path> 时，优先使用该路径（最高优先级）。
    #   2. 否则若开启 --auto_resume（默认开启），自动探测上次训练保存的
    #      {exp_dir}/checkpoints/brain_model_last.pth 并续训；找不到则从头训。
    resume_path = args.resume_from_ckpt
    if resume_path is None and args.auto_resume:
        auto_path = os.path.join(args.exp_dir, 'checkpoints', 'brain_model_last.pth')
        if os.path.exists(auto_path):
            resume_path = auto_path
            if accelerator.is_main_process:
                print(f"\033[92m [auto-resume] found {auto_path} \033[0m")
        else:
            if accelerator.is_main_process:
                print(f"\033[93m [auto-resume] no checkpoint at {auto_path}; training from scratch \033[0m")

    if resume_path is not None:
        # Bug fix: map to cpu first so all ranks don't pile onto cuda:0
        checkpoint = torch.load(resume_path, map_location='cpu')
        accelerator.unwrap_model(model).load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        epoch = checkpoint['epoch'] + 1
        print(f"\033[92m ************ Load from checkpoint at epoch {epoch} \033[0m")
        del checkpoint

    for epoch in tqdm(range(epoch, args.num_epochs), disable=(local_rank != 0)):
        model.train()

        train_acc_text_gen = []
        test_acc_text_gen = []

        for iter, batch in enumerate(tqdm(train_dl, disable=(local_rank != 0))):
            with torch.amp.autocast('cuda', dtype=data_type):
                optimizer.zero_grad(set_to_none=True)

                voxel, video, text, cls_labels = batch['voxel'], batch['pixel_values'], batch['text'], batch['cls_label']
                clip_tokens = batch['clip_tokens']
                if epoch < int(args.mixup_pct * args.num_epochs):
                    image = video[:, 2 + epoch % 2, :, :, :].float()
                    if voxel.dim() == 3:
                        # CC2017: [B, repeats, V]，取当前 epoch 对应的重复观测
                        voxel = voxel[:, epoch % 2, :].half().unsqueeze(1)
                    else:
                        # HCP: [B, V]，无重复观测，直接 unsqueeze
                        voxel = voxel.half().unsqueeze(1)
                else:
                    image = video[:, 2, :, :, :].float()
                    if voxel.dim() == 3:
                        voxel = voxel[:, 0, :].half().unsqueeze(1)
                    else:
                        voxel = voxel.half().unsqueeze(1)
                key_obj_masks = batch['key_obj_masks'].detach()
                key_obj_cls   = batch['key_obj_cls']
                voxel        = voxel.to(device)
                image        = image.to(device)
                video        = video.to(device)
                text         = text.to(device)
                key_obj_masks = key_obj_masks.to(device)
                clip_tokens  = clip_tokens.to(device)
                cls_labels   = cls_labels.to(device)

                if epoch < int(args.mixup_pct * args.num_epochs):
                    voxel, perm, betas, select = utils.mixco(voxel)

                # ── frozen teacher targets (all in one no_grad block) ─────────
                with torch.no_grad():
                    clip_vision_target    = clip_img_embedder(image)
                    _, key_obj_text_embed = clip_txt_embedder(key_obj_cls)
                    image_enc             = autoenc.encode(2 * image - 1).latent_dist.mode() * 0.18215
                    image_norm            = (image - mean) / std
                    image_aug             = (blur_augs(image) - mean) / std
                    _, cnx_embeds         = cnx(image_norm)
                    _, cnx_aug_embeds     = cnx(image_aug)
                    clip_video_target     = get_video_targets(video, clip_img_embedder)
                    video_vae             = video.reshape(len(video) * args.n_frames, 3, 224, 224).float()
                    voxel_enc             = vae.encode(2 * video_vae - 1).latent_dist.mode() * 0.18215

                # ── unified forward ───────────────────────────────────────────
                # Bug fix: call model() directly — avoids DDP submodule attribute
                # access error ('DistributedDataParallel' has no attribute 'ridge')
                out = model(voxel,
                            subj_idx=0,
                            clip_vision_target=clip_vision_target,
                            key_obj_text_embed=key_obj_text_embed.detach(),
                            clip_tokens=clip_tokens,
                            mode='train')

                clip_voxels                       = out['clip_voxels']
                image_enc_pred, transformer_feats = out['blurry_image_enc']
                loss_prior                        = out['loss_prior']
                motion_embeds_token               = out['motion_embeds_token']
                clip_voxels_proj                  = out['clip_voxels_proj']
                vc3_proj                          = out['vc3_proj']
                text_logits                       = out['text_logits']
                vae_embeds                        = out['vae_embeds']
                low_res_masks                     = out['seg_masks']
                cls_pred                          = out['cls_pred']

                '''============ Blurry Recon ============'''
                loss_blurry = l1(image_enc_pred, image_enc)

                '''============ Contrastive (cnx) ============'''
                cont_loss = utils.soft_cont_loss(
                    nn.functional.normalize(transformer_feats.reshape(-1, transformer_feats.shape[-1]), dim=-1),
                    nn.functional.normalize(cnx_embeds.reshape(-1, cnx_embeds.shape[-1]), dim=-1),
                    nn.functional.normalize(cnx_aug_embeds.reshape(-1, cnx_embeds.shape[-1]), dim=-1),
                    temp=0.2)

                '''============ Vision Embeds Align (backbone) ============'''
                clip_vision_target_norm = nn.functional.normalize(clip_vision_target.flatten(1), dim=-1)
                clip_vision_embeds_norm = nn.functional.normalize(clip_voxels.squeeze(1).flatten(1), dim=-1)
                if epoch < int(args.mixup_pct * args.num_epochs):
                    loss_clip_vision_backbone = utils.mixco_nce(
                        clip_vision_embeds_norm, clip_vision_target_norm,
                        perm=perm, betas=betas, select=select, temp=.006)
                else:
                    epoch_temp = soft_loss_temps[epoch - int(args.mixup_pct * args.num_epochs)]
                    loss_clip_vision_backbone = utils.soft_clip_loss(
                        clip_vision_embeds_norm, clip_vision_target_norm, temp=epoch_temp)
                utils.check_loss(loss_clip_vision_backbone)

                '''============ Text Embeds Align (backbone) ============'''
                target_text_norm = nn.functional.normalize(text.flatten(1), dim=-1)
                loss_clip_txt_backbone = utils.mixco_nce(clip_voxels_proj, target_text_norm)
                # utils.check_loss(loss_clip_txt_backbone)

                # utils.check_loss(loss_prior)

                '''============ Temporal Vision Embeds Align ============'''
                clip_video_target_norm = nn.functional.normalize(clip_video_target.flatten(2, 3), dim=-1)
                motion_embeds_norm     = nn.functional.normalize(motion_embeds_token.flatten(2, 3), dim=-1)
                motion_embeds_norm     = rearrange(motion_embeds_norm, "b f c -> (b f) c")
                clip_video_target_norm = rearrange(clip_video_target_norm, "b f c -> (b f) c")
                loss_clip_vision = utils.soft_clip_loss(motion_embeds_norm, clip_video_target_norm)


                '''============ Key Obj Seg ============'''
                key_obj_masks = F.interpolate(key_obj_masks, low_res_masks.shape[-2:], mode="nearest")
                key_obj_masks = rearrange(key_obj_masks, "b f h w -> (b f) h w").unsqueeze(1)
                loss_key_obj_seg = DiceLoss(low_res_masks.float(), key_obj_masks.long())
                utils.check_loss(loss_key_obj_seg)

                if iter % 200 == 0 and args.use_swanlab and accelerator.is_main_process:
                    frames = []
                    vis_masks  = torch.sigmoid(low_res_masks)
                    video_save = rearrange(video, "b f c h w -> (b f) c h w")
                    video_save = F.interpolate(video_save, (64, 64), mode="bilinear", align_corners=False)
                    for idx_img in range(args.n_frames):
                        img_show = video_save.permute(0, 2, 3, 1).cpu().numpy()[idx_img]
                        pred     = (vis_masks > 0.5).permute(0, 2, 3, 1).cpu().detach().numpy()[idx_img]
                        gt       = key_obj_masks.permute(0, 2, 3, 1).cpu().numpy()[idx_img]
                        pred = np.repeat(pred, 3, axis=2)
                        gt   = np.repeat(gt,   3, axis=2)
                        show_img = np.concatenate([img_show * 255, gt * 255, pred * 255], axis=1)
                        frames.append(swanlab.Image(show_img, caption=key_obj_cls[idx_img // args.n_frames]))
                    swanlab.log({'key obj seg results': frames})

                '''============ Multi Label Classification ============'''
                loss_multi_cls = loss_cls(cls_pred.float(), cls_labels.float())

                '''============ Text Generation ============'''
                clip_tokens_flat = clip_tokens.flatten()
                logits           = text_logits.reshape(-1, text_logits.shape[-1])
                loss_text_gen    = loss_ce(logits, clip_tokens_flat)

                acc_text_gen = ((logits.argmax(1) == clip_tokens_flat) * (clip_tokens_flat > 0)).sum() / (
                    clip_tokens_flat > 0).sum().cpu()
                train_acc_text_gen.append(acc_text_gen.cpu().numpy())

                '''============ Text Embeds Align (VC) ============'''
                loss_clip_txt = utils.mixco_nce(vc3_proj, target_text_norm, perm=None, betas=None, select=None)
                utils.check_loss(loss_clip_txt)


                '''============ Motion Recon (L1 + LPIPS) ============'''
                vae_embeds = F.interpolate(vae_embeds, voxel_enc.shape[-2:], mode="nearest")
                # with torch.no_grad():
                    # recon_pixel = vae.decode(vae_embeds / 0.18215).sample
                    # gt_pixel    = vae.decode(voxel_enc / 0.18215).sample
                loss_recon_video = l1(vae_embeds.float(), voxel_enc.float())

                '''============ Overall Loss ============'''
                # weights = get_loss_weights(args.num_epochs, epoch, iter, num_iterations_per_epoch)

                loss = (1.0  * loss_clip_vision_backbone
                      + 1.0 * loss_clip_txt_backbone
                      + 1.0  * loss_blurry
                      + 0.5  * cont_loss
                      + 30.0 * loss_prior.mean()
                      + 1.0  * loss_clip_vision
                      + 1.0 * loss_clip_txt
                      + 1.0  * loss_multi_cls.mean()
                      + 1.0  * loss_key_obj_seg.mean()
                      + 1.0  * loss_text_gen.mean()
                      + 10.0 * loss_recon_video.mean())
                        

                utils.check_loss(loss)
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                losses.append(loss.item())
                lrs.append(optimizer.param_groups[0]['lr'])

                if args.lr_scheduler_type is not None:
                    lr_scheduler.step()
                global_step += 1

                if args.use_swanlab and accelerator.is_main_process:
                    swanlab.log({"loss": loss.item()}, step=global_step)
                    swanlab.log({"lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                    swanlab.log({"loss_clip_vision_backbone": loss_clip_vision_backbone.item()}, step=global_step)
                    swanlab.log({"loss_clip_txt_backbone": loss_clip_txt_backbone.item()}, step=global_step)
                    swanlab.log({"loss_blurry": loss_blurry.item()}, step=global_step)
                    swanlab.log({"cont_loss": cont_loss.item()}, step=global_step)
                    swanlab.log({"loss_img_soft_clip": loss_clip_vision.item()}, step=global_step)
                    swanlab.log({"loss_txt_soft_clip": loss_clip_txt.item()}, step=global_step)
                    swanlab.log({"loss_prior": loss_prior.mean().item()}, step=global_step)
                    swanlab.log({"loss_key_obj_seg": loss_key_obj_seg.mean().item()}, step=global_step)
                    swanlab.log({"loss_text_gen": loss_text_gen.mean().item()}, step=global_step)
                    swanlab.log({"loss_multi_cls": loss_multi_cls.mean().item()}, step=global_step)
                    swanlab.log({"loss_recon_video": loss_recon_video.mean().item()}, step=global_step)
                    swanlab.log({"train_acc_text_gen": np.mean(train_acc_text_gen)}, step=global_step)

        # ======================================================================
        # Eval
        # ======================================================================
        model.eval()
        eval_model = accelerator.unwrap_model(model)  # ← 加这一行，绕开 DDP
        test_fwd_percent_correct = []
        test_bwd_percent_correct = []
        text_fwd_percent_correct = []

        if accelerator.is_main_process:
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=data_type):
                for test_i, batch in enumerate(test_dl):
                    test_voxel, test_video, test_text = batch['voxel'], batch['pixel_values'], batch['text']
                    test_clip_tokens = batch['clip_tokens']

                    test_voxel       = test_voxel.float().to(device)
                    test_image       = test_video[:, 2, :, :, :].to(device)
                    test_text        = test_text.to(device)
                    test_clip_tokens = test_clip_tokens.to(device)

                    clip_vision_target      = clip_img_embedder(test_image.float())
                    clip_vision_target_norm = nn.functional.normalize(clip_vision_target.flatten(1), dim=-1)

                    # ── unified eval forward ──────────────────────────────────
                    out = eval_model(test_voxel,
                                    subj_idx=0,
                                    clip_vision_target=clip_vision_target,
                                    clip_tokens=test_clip_tokens,
                                    mode='eval_metric')

                    prior_out       = out['prior_out']
                    prior_text_proj = out['prior_text_proj']
                    vc3_proj        = out['vc3_proj']
                    text_logits     = out['text_logits']

                    # text generation accuracy
                    test_clip_tokens_flat = test_clip_tokens.flatten()
                    logits = text_logits.reshape(-1, text_logits.shape[-1])
                    acc_text_gen = ((logits.argmax(1) == test_clip_tokens_flat) * (test_clip_tokens_flat > 0)).sum() / (
                        test_clip_tokens_flat > 0).sum()
                    test_acc_text_gen.append(acc_text_gen.cpu().numpy())

                    # retrieval metrics
                    clip_vision_embeds_norm = nn.functional.normalize(prior_out.flatten(1), dim=-1)
                    target_text_norm        = nn.functional.normalize(test_text.flatten(1), dim=-1)

                    labels = torch.arange(len(prior_text_proj)).to(prior_text_proj.device)
                    text_fwd_percent_correct.append(
                        utils.topk(utils.batchwise_cosine_similarity(prior_text_proj, target_text_norm),
                                   labels, k=5).item())

                    labels = torch.arange(len(clip_vision_embeds_norm)).to(clip_vision_embeds_norm.device)
                    test_fwd_percent_correct.append(
                        utils.topk(utils.batchwise_cosine_similarity(clip_vision_embeds_norm, clip_vision_target_norm),
                                   labels, k=1).item())
                    test_bwd_percent_correct.append(
                        utils.topk(utils.batchwise_cosine_similarity(clip_vision_target_norm, clip_vision_embeds_norm),
                                   labels, k=1).item())

                print(f'\033[92m Evaluating Epoch {epoch} ... \033[0m')
                print(f'\033[92m \ttest_fwd_percent_correct: {np.mean(test_fwd_percent_correct)} \033[0m')
                print(f'\033[92m \ttest_bwd_percent_correct: {np.mean(test_bwd_percent_correct)} \033[0m')
                print(f'\033[92m \ttext_fwd_percent_correct: {np.mean(text_fwd_percent_correct)} \033[0m')
                print(f'\033[92m \ttest_acc_text_gen       : {np.mean(test_acc_text_gen)} \033[0m')
                if args.use_swanlab and accelerator.is_main_process:
                    swanlab.log({"test_fwd_percent_correct": np.mean(test_fwd_percent_correct)}, step=global_step)
                    swanlab.log({"test_bwd_percent_correct": np.mean(test_bwd_percent_correct)}, step=global_step)
                    swanlab.log({"text_fwd_percent_correct": np.mean(text_fwd_percent_correct)}, step=global_step)
                    swanlab.log({"test_acc_text_gen": np.mean(test_acc_text_gen)}, step=global_step)

        # Bug fix: initialise metric on ALL ranks before the guarded compute block
        # so non-main processes don't hit NameError at `if metric > best_metric`
        metric = 0.0
        if accelerator.is_main_process:
            metric = (np.mean(test_fwd_percent_correct)
                      + np.mean(test_bwd_percent_correct)
                      + np.mean(text_fwd_percent_correct)
                      + np.mean(test_acc_text_gen))
        # Broadcast metric from rank-0 to all ranks
        metric_tensor = torch.tensor(metric, device=device)
        metric_tensor = accelerator.reduce(metric_tensor, reduction="mean")
        metric = metric_tensor.item()

        if metric > best_metric:
            best_metric = metric
            best_epoch  = epoch
            print(f"\033[92m New best test metric: {best_metric} \033[0m")
            save_ckpt('brain_model', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)

        else:
            print(f"\033[91m Current metric: {metric}, best metric loss is {best_metric} in Epoch {best_epoch} \033[0m")

        # 每个 epoch 结束都覆盖保存 last，使 auto-resume 能从任意中断点续训
        # （含完整 optimizer/lr_scheduler/epoch 状态）。best ckpt 单独保存为 brain_model。
        if args.ckpt_saving:
            save_ckpt('brain_model_last', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)

        # wait for other GPUs to catch up if needed
        accelerator.wait_for_everyone()
        torch.cuda.empty_cache()
        gc.collect()

    print("\n===Finished!===\n")


if __name__ == "__main__":
    ### Multi-GPU config ###
    local_rank = os.getenv('RANK')
    if local_rank is None:
        local_rank = 0
    else:
        local_rank = int(local_rank)
    print("LOCAL RANK ", local_rank)

    data_type = torch.float16
    num_devices = torch.cuda.device_count()
    if num_devices == 0: num_devices = 1
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    accelerator = Accelerator(
        mixed_precision="fp16",
        split_batches=False,
        kwargs_handlers=[ddp_kwargs]
    )

    print("PID of this process =", os.getpid())
    device = accelerator.device
    print("device:", device)
    world_size = accelerator.state.num_processes
    distributed = not accelerator.state.distributed_type == 'NO'
    num_devices = torch.cuda.device_count()
    if num_devices == 0 or not distributed: num_devices = 1
    num_workers = num_devices
    print(accelerator.state)

    print("distributed =", distributed, "num_devices =", num_devices, "local rank =", local_rank,
          "world size =", world_size, "data_type =", data_type)
    print = accelerator.print  # only print if local_rank=0

    parser = argparse.ArgumentParser(description="Model Training Configuration")
    parser.add_argument("--model_name", type=str, default="testing")
    parser.add_argument("--dataset", type=str, default="cc2017", choices=["cc2017", "hcp"],
                        help="数据集: cc2017 或 hcp")
    parser.add_argument("--subj", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--mixup_pct", type=float, default=.33)
    parser.add_argument("--prior_scale", type=float, default=30)
    parser.add_argument("--num_epochs", type=int, default=150)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--n_frames", type=int, default=6,
                        help="每个视频的帧数 (cc2017: 6, hcp: 8)")
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--lr_scheduler_type", type=str, default='cycle', choices=['cycle', 'linear', 'cosine'])
    parser.add_argument("--root_dir", type=str, default='/mnt/afs/share/HN_Projs/DATASETS/cc2017_dataset')
    parser.add_argument("--weights_dir", type=str, default='./pretrained_weights')
    parser.add_argument("--exp_dir", type=str, default='./saved_weights_ours')
    parser.add_argument("--ckpt_saving", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pretrained-model-path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--pretrained_dir", type=str,
                        default='/mnt/afs/share/HN_Projs/DATASETS/NSD',
                        help="包含 sd_image_var_autoenc.pth 和 convnext_xlarge_alpha0.75_fullckpt.pth 的目录")
    parser.add_argument("--resume_from_ckpt", type=str, default=None)
    parser.add_argument("--auto_resume", action="store_true", default=True,
                        help="自动从 {exp_dir}/checkpoints/brain_model_last.pth 续训（默认开启）")
    parser.add_argument("--no_auto_resume", dest="auto_resume", action="store_false",
                        help="关闭自动续训，强制从头训练")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--use_swanlab", default=True)
    parser.add_argument("--multi_subject", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--num_classes", type=int, default=51,
                        help="分类头类别数 (cc2017: 51, hcp: 577)")
    args = parser.parse_args()

    utils.seed_everything(args.seed)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    os.makedirs(f'{args.exp_dir}/checkpoints/', exist_ok=True)
    outdir = os.path.abspath(f'{args.exp_dir}/checkpoints')

    if args.use_swanlab and accelerator.is_main_process:
        swanlab.login(api_key=os.environ.get("SWANLAB_API_KEY"))
        swanlab_config = vars(args).copy()
        run_name = f"{'video_backbone'}--exp_{args.exp_dir.split('exp_')[-1]}"
        swanlab.init(
            project="NeuronsV2",
            name=run_name,
            config=swanlab_config,
        )

    train(args)