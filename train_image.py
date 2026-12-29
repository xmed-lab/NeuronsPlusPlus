import os
import npp_paths as paths

import argparse
import numpy as np
from tqdm import tqdm
import gc
import inspect
import open_clip
import torch
import torch.nn as nn
from accelerate import Accelerator, DistributedDataParallelKwargs
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPImageEmbedder, FrozenOpenCLIPEmbedder2
from model_variants.NeuronsV2_model import (MultiLabelClassifier, Neurons, BrainModel, PriorNetwork, BrainDiffusionPrior, RidgeRegression,
                                          CLIPProj, VisualCortex,
                                          TextDecoder, TextDrivenDecoder, MotionProj)

torch.backends.cuda.matmul.allow_tf32 = True
import torch.nn.functional as F
import utils
import json
from einops import rearrange
from diffusers import AutoencoderKL
from animatediff.data.dataset import NSD_Dataset, nsd_collate_random_subj
import h5py
from functools import partial
import kornia
from kornia.augmentation.container import AugmentationSequential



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

    if args.multi_subject:
        subj_list = np.arange(1, 9).tolist()
        print(f"\033[92m Train with multi-subjects {subj_list} \033[0m")
        test_subj = args.subj
    else:
        subj_list = [args.subj]
        test_subj = args.subj

    num_voxels = []
    voxel_train = {}
    behav0_train = {}
    voxel_test = {}
    behav0_test = {}

    for s in subj_list:
        f_betas = h5py.File(f'{args.root_dir}/betas_all_subj0{s}_fp32_renorm.hdf5', 'r')
        f_behav = torch.load(f'{args.root_dir}/subj0{s}_behav0.pt', 'cpu')
        betas = f_betas['betas'][:]
        betas = torch.Tensor(betas).to("cpu").to(data_type)
        num_voxels.append(betas[0].shape[-1])
        voxel_train[f'subj0{s}'] = betas
        behav0_train[f'subj0{s}'] = f_behav

    f_betas_test = h5py.File(f'{args.root_dir}/betas_all_subj0{test_subj}_fp32_renorm.hdf5', 'r')
    betas_test = f_betas_test['betas'][:]
    betas_test = torch.Tensor(betas_test).to("cpu").to(data_type)
    behav_test = torch.load(f'{args.root_dir}/subj0{test_subj}_behav0_test.pt', 'cpu')
    voxel_test[f'subj0{test_subj}'] = betas_test
    behav0_test[f'subj0{test_subj}'] = behav_test

    f = h5py.File(f'{args.root_dir}/coco_images_224_float16.hdf5', 'r')
    images = f['images']
    print(f"\033[92m Loaded all 73k possible NSD images to cpu! {images.shape} \033[0m")

    f = h5py.File(f'{args.root_dir}/coco_labels_224_float16.hdf5', 'r')
    labels = f['labels'][:]
    num_classes = f.attrs['num_classes']
    print(f"\033[92m Loaded all labels to cpu! {labels.shape}, total classes {num_classes} \033[0m")

    text = torch.load(f'{args.root_dir}/coco_image_caption.pt', map_location='cpu', weights_only=False)
    text_emb = torch.load(f'{args.root_dir}/coco_image_caption_emb.pt', map_location='cpu', weights_only=False)
    print(f"\033[92m Loaded all captions to cpu! {text.shape} \033[0m")
    print(f"\033[92m Loaded all captions embeddings to cpu! {text_emb.shape} \033[0m")

    key_objects_categories = json.load(open(f'{args.root_dir}/masks/key_objects_info_with_emb.json'))
    print("Loaded all key_objects_categories to cpu!", len(key_objects_categories))
    key_objects_masks = torch.load(f'{args.root_dir}/masks/key_objects_masks.pt', map_location='cpu', weights_only=False)
    print("Loaded all key_objects_masks to cpu!", key_objects_masks.shape)

    train_dataset = NSD_Dataset(subj_list, voxel_train, images, behav0_train, text, text_emb, mask=key_objects_masks,
                                cls_id=labels, key_obj_cls=key_objects_categories, is_train=True)
    test_dataset = NSD_Dataset([test_subj], voxel_test, images, behav0_test, text, text_emb, cls_id=labels, is_val=True)

    if args.multi_subject:
        train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, num_workers=0, shuffle=True,
                                               collate_fn=partial(nsd_collate_random_subj, dataset=train_dataset))
    else:
        train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                                               drop_last=True)

    test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=0, drop_last=False)

    return seq_len, num_voxels, subj_list, train_dl, test_dl, num_classes


def prepare_models(args, seq_len, num_voxels_list, num_classes):
    from diffusers import AutoencoderKL

    autoenc = AutoencoderKL(
        down_block_types=['DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D'],
        up_block_types=['UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D'],
        block_out_channels=[128, 256, 512, 512],
        layers_per_block=2,
        sample_size=256,
    )
    ckpt = torch.load(paths.resource("sd_image_var_autoenc.pth", args.weights_dir, args.root_dir))
    autoenc.load_state_dict(ckpt)
    autoenc.eval()
    autoenc.requires_grad_(False)
    autoenc.to(device)

    from autoencoder.convnext import ConvnextXL
    cnx = ConvnextXL(paths.resource("convnext_xlarge_alpha0.75_fullckpt.pth", args.weights_dir, args.root_dir))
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
    model.backbone = BrainModel(h=args.hidden_dim, in_dim=args.hidden_dim, seq_len=1, n_blocks=args.n_blocks,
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

    if not args.multi_subject:
        print(f"\033[92m ---resuming from multi-subject pretrained ckpt--- \033[0m")
        checkpoint = torch.load(args.multi_subject_ckpt, map_location='cpu')
        state_dict = checkpoint['model_state_dict']
        state_dict.pop(f'ridge.linears.0.weight', None)
        model.load_state_dict(state_dict, strict=False)
        del checkpoint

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

    checkpoint = torch.load(paths.resource("coco_tokens_avg_proj.pth", args.weights_dir, args.root_dir))
    model.clipproj.load_state_dict(checkpoint)

    for param in model.parameters():
        param.requires_grad_(True)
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


def train(args):
    seq_len, num_voxels_list, subj_list, train_dl, test_dl, num_classes = prepare_data(args)
    model, clip_img_embedder, clip_txt_embedder, vae, autoenc, cnx = prepare_models(args, seq_len, num_voxels_list, num_classes)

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

    DiceLoss = utils.DiceLoss().to(device)
    loss_ce = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    loss_cls = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    soft_loss_temps = utils.cosine_anneal(0.004, 0.0075, args.num_epochs - int(args.mixup_pct * args.num_epochs))
    global_step = 0

    trainable_modules_check(accelerator.is_main_process, accelerator.unwrap_model(model))

    if args.resume_from_ckpt is not None:
        checkpoint = torch.load(args.resume_from_ckpt, map_location='cpu')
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

                voxels, image = batch['voxel'], batch['pixel_values']
                text, clip_tokens = batch['text'], batch['clip_tokens']
                key_obj_masks = batch['key_obj_masks'].detach().unsqueeze(1)
                key_obj_cls = batch['key_obj_cls']
                cls_label = batch['cls_label']

                image = image.float().to(device)
                text = text.to(device)
                key_obj_masks = key_obj_masks.to(device)
                clip_tokens = clip_tokens.to(device)
                cls_label = cls_label.to(device)

                # ── frozen teacher targets (all in one no_grad block) ─────────
                with torch.no_grad():
                    clip_vision_target = clip_img_embedder(image)
                    _, key_obj_text_embed = clip_txt_embedder(key_obj_cls)
                    image_enc = autoenc.encode(2 * image - 1).latent_dist.mode() * 0.18215
                    image_norm = (image - mean) / std
                    image_aug = (blur_augs(image) - mean) / std
                    _, cnx_embeds = cnx(image_norm)
                    _, cnx_aug_embeds = cnx(image_aug)
                    image_vae = image.reshape(len(image), 3, 224, 224)
                    voxel_enc = vae.encode(2 * image_vae - 1).latent_dist.mode() * 0.18215

                # ── unified forward ───────────────────────────────────────────
                if args.multi_subject:
                    batch_subj_list = batch["subj_list"]
                    voxels_grouped = voxels

                    out = model(voxels_grouped,
                                subj_idx=0,
                                clip_vision_target=clip_vision_target,
                                key_obj_text_embed=key_obj_text_embed.detach(),
                                clip_tokens=clip_tokens,
                                mode='train',
                                batch_subj_list=batch_subj_list,
                                subj_list=subj_list)
                else:
                    out = model(voxels.to(device),
                                subj_idx=list(subj_list).index(args.subj),
                                clip_vision_target=clip_vision_target,
                                key_obj_text_embed=key_obj_text_embed.detach(),
                                clip_tokens=clip_tokens,
                                mode='train')

                clip_voxels = out['clip_voxels']
                image_enc_pred, transformer_feats = out['blurry_image_enc']
                loss_prior = out['loss_prior']
                motion_embeds_token = out['motion_embeds_token']
                clip_voxels_proj = out['clip_voxels_proj']
                vc3_proj = out['vc3_proj']
                text_logits = out['text_logits']
                vae_embeds = out['vae_embeds']
                low_res_masks = out['seg_masks']
                cls_pred = out['cls_pred']
                # vc_outputs = out['vc_outputs']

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
                        clip_vision_embeds_norm, clip_vision_target_norm, temp=.006)
                else:
                    epoch_temp = soft_loss_temps[epoch - int(args.mixup_pct * args.num_epochs)]
                    loss_clip_vision_backbone = utils.soft_clip_loss(
                        clip_vision_embeds_norm, clip_vision_target_norm, temp=epoch_temp)
                utils.check_loss(loss_clip_vision_backbone)

                '''============ Text Embeds Align (backbone) ============'''
                target_text_norm = nn.functional.normalize(text.flatten(1), dim=-1)
                loss_clip_txt_backbone = utils.mixco_nce(clip_voxels_proj, target_text_norm)
                utils.check_loss(loss_clip_txt_backbone)

                utils.check_loss(loss_prior)

                '''============ Temporal Vision Embeds Align ============'''
                motion_embeds_norm = nn.functional.normalize(motion_embeds_token.flatten(2, 3), dim=-1)
                motion_embeds_norm = rearrange(motion_embeds_norm, "b f c -> (b f) c")
                loss_clip_vision = utils.soft_clip_loss(motion_embeds_norm, clip_vision_target_norm)

                '''============ Key Obj Seg ============'''
                key_obj_masks = F.interpolate(key_obj_masks, low_res_masks.shape[-2:], mode="nearest")
                key_obj_masks = rearrange(key_obj_masks, "b f h w -> (b f) h w").unsqueeze(1)
                loss_key_obj_seg = DiceLoss(low_res_masks.float(), key_obj_masks.long())
                utils.check_loss(loss_key_obj_seg)

                if iter % 200 == 0 and args.use_swanlab and accelerator.is_main_process:
                    frames = []
                    vis_masks = torch.sigmoid(low_res_masks)
                    video_save = F.interpolate(image, (64, 64), mode="bilinear", align_corners=False)
                    img_show = video_save.permute(0, 2, 3, 1).cpu().numpy()[0]
                    pred = (vis_masks > 0.5).permute(0, 2, 3, 1).cpu().detach().numpy()[0]
                    gt = key_obj_masks.permute(0, 2, 3, 1).cpu().numpy()[0]
                    pred = np.repeat(pred, 3, axis=2)
                    gt = np.repeat(gt, 3, axis=2)
                    show_img = np.concatenate([img_show * 255, gt * 255, pred * 255], axis=1)
                    frames.append(swanlab.Image(show_img, caption=key_obj_cls[0]))
                    swanlab.log({'key obj seg results': frames})

                '''============ Multi Label Classification ============'''
                loss_multi_cls = loss_cls(cls_pred.float(), cls_label.float())

                '''============ Text Generation ============'''
                clip_tokens_flat = clip_tokens.flatten()
                logits = text_logits.reshape(-1, text_logits.shape[-1])
                loss_text_gen = loss_ce(logits, clip_tokens_flat)

                acc_text_gen = ((logits.argmax(1) == clip_tokens_flat) * (clip_tokens_flat > 0)).sum() / (
                    clip_tokens_flat > 0).sum().cpu()
                train_acc_text_gen.append(acc_text_gen.cpu().numpy())

                '''============ Text Embeds Align (VC) ============'''
                loss_clip_txt = utils.mixco_nce(vc3_proj, target_text_norm, perm=None, betas=None, select=None)
                utils.check_loss(loss_clip_txt)

                '''============ Motion Recon (L1) ============'''
                vae_embeds = F.interpolate(vae_embeds, voxel_enc.shape[-2:], mode="nearest")
                loss_recon_video = l1(vae_embeds.float(), voxel_enc.float())

                '''============ Overall Loss ============'''
                loss = (1.0  * loss_clip_vision_backbone
                      + 0.25 * loss_clip_txt_backbone
                      + 1.0  * loss_blurry
                      + 0.5  * cont_loss
                      + 30.0 * loss_prior.mean()
                      + 1.0  * loss_multi_cls.mean()
                      + 1.0  * loss_key_obj_seg.mean()
                      + 1.0  * loss_text_gen.mean()
                      + 1.0  * loss_clip_vision
                      + 0.25 * loss_clip_txt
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
                    test_voxel, test_image, test_text = batch['voxel'], batch['pixel_values'], batch['text']
                    test_clip_tokens = batch['clip_tokens']
                    test_subj_idxs = batch['subj_idx']

                    test_voxel = test_voxel.float().to(device)
                    test_image = test_image.to(device)
                    test_text = test_text.to(device)
                    test_clip_tokens = test_clip_tokens.to(device)

                    clip_vision_target = clip_img_embedder(test_image.float())
                    clip_vision_target_norm = nn.functional.normalize(clip_vision_target.flatten(1), dim=-1)

                    # ── unified eval forward ──────────────────────────────────
                    out = eval_model(test_voxel,
                                    subj_idx=list(subj_list).index(test_subj_idxs[0]),
                                    clip_vision_target=clip_vision_target,
                                    clip_tokens=test_clip_tokens,
                                    mode='eval_metric')

                    prior_out = out['prior_out']
                    prior_text_proj = out['prior_text_proj']
                    # vc3_proj = out['vc3_proj']
                    text_logits = out['text_logits']

                    # text generation accuracy
                    test_clip_tokens_flat = test_clip_tokens.flatten()
                    logits = text_logits.reshape(-1, text_logits.shape[-1])
                    acc_text_gen = ((logits.argmax(1) == test_clip_tokens_flat) * (test_clip_tokens_flat > 0)).sum() / (
                        test_clip_tokens_flat > 0).sum()
                    test_acc_text_gen.append(acc_text_gen.cpu().numpy())

                    # retrieval metrics
                    clip_vision_embeds_norm = nn.functional.normalize(prior_out.flatten(1), dim=-1)
                    target_text_norm = nn.functional.normalize(test_text.flatten(1), dim=-1)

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

        metric = 0.0
        if accelerator.is_main_process:
            metric = (np.mean(test_fwd_percent_correct)
                      + np.mean(test_bwd_percent_correct)
                      + np.mean(text_fwd_percent_correct)
                      + np.mean(test_acc_text_gen))
        metric_tensor = torch.tensor(metric, device=device)
        metric_tensor = accelerator.reduce(metric_tensor, reduction="mean")
        metric = metric_tensor.item()

        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            print(f"\033[92m New best test metric: {best_metric} \033[0m")
            if args.multi_subject:
                save_ckpt('brain_model_multi_subject', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)
            else:
                save_ckpt('brain_model', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)
        else:
            print(f"\033[91m Current metric: {metric}, best metric loss is {best_metric} in Epoch {best_epoch} \033[0m")

        accelerator.wait_for_everyone()
        torch.cuda.empty_cache()
        gc.collect()

    if args.ckpt_saving:
        if args.multi_subject:
            save_ckpt('brain_model_multi_subject_last', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)
        else:
            save_ckpt('brain_model_last', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)

    print("\n===Finished!===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Training Configuration")
    parser.add_argument("--model_name", type=str, default="testing")
    parser.add_argument("--subj", type=int, default=1, choices=[1, 2, 5, 7])
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--mixup_pct", type=float, default=.33)
    parser.add_argument("--prior_scale", type=float, default=30)
    parser.add_argument("--num_epochs", type=int, default=150)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--n_frames", type=int, default=1)
    parser.add_argument("--hidden_dim", type=int, default=4096)
    parser.add_argument("--lr_scheduler_type", type=str, default='cycle', choices=['cycle', 'linear', 'cosine'])
    parser.add_argument("--root_dir", type=str, default=str(paths.dataset_dir("nsd")))
    parser.add_argument("--weights_dir", type=str, default=str(paths.weights_root()))
    parser.add_argument("--exp_dir", type=str, default=None)
    parser.add_argument("--ckpt_saving", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pretrained-model-path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--resume_from_ckpt", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_lr", type=float, default=3e-4)
    paths.add_switch(parser, "use_swanlab")
    parser.add_argument("--multi_subject", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--multi_subject_ckpt", default=str(
        paths.output_root() / "exp_image/subj_1/checkpoints/brain_model_multi_subject_last.pth"))
    args = parser.parse_args()

    if args.exp_dir is None:
        args.exp_dir = str(paths.output_root() / f"exp_image/subj_{args.subj}")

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
    print = accelerator.print

    utils.seed_everything(args.seed)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    os.makedirs(f'{args.exp_dir}/checkpoints/', exist_ok=True)
    outdir = os.path.abspath(f'{args.exp_dir}/checkpoints')

    if args.use_swanlab and accelerator.is_main_process:
        import swanlab

        swanlab.login(api_key=os.environ.get("SWANLAB_API_KEY"))
        swanlab_config = {k: v for k, v in vars(args).items() if not isinstance(v, str)}
        if args.multi_subject:
            run_name = f"pretrain--exp_{args.exp_dir.split('exp_')[-1]}"
        else:
            run_name = f"finetune--exp_{args.exp_dir.split('exp_')[-1]}"
        swanlab.init(
            project="NeuronsPlusPlus",
            name=run_name,
            config=swanlab_config,
        )

    train(args)
