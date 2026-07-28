import numpy as np
from torchvision import transforms
import torch
import torch.nn as nn
import clip
import random
from tqdm import tqdm
import math
import torch.nn.functional as F
from transformers import GPT2LMHeadModel
# from animatediff.models.motion_module import TemporalTransformer3DModel
from .video_decoder import DecoderVideo
from animatediff.models.motion_module_new import TemporalTransformerBlock
from diffusers.models.vae import Decoder
from typing import Optional, Tuple, Union

""" MLP Backbone from MindEyev2 (ICML 2024),  https://arxiv.org/abs/2403.11207 """



# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa




class MultiLabelClassifier(nn.Module):
    def __init__(self, in_channel_img, in_channel_text, seq_len, class_num):
        super().__init__()
        # self.vision_proj_seq = nn.Linear(seq_len, 1)
        self.vision_proj_channel = nn.Linear(in_channel_img, in_channel_text)
        self.classifier = nn.Linear(in_channel_text, class_num)

    def forward(self, x_i):
        x_i = self.vision_proj_channel(x_i)
        x = self.classifier(x_i)
        return x


class VisualCortex(nn.Module):
    def __init__(self,
                 in_channels,
                 num_attention_heads=8,
                 num_layers=4,
                 attention_block_types=("Temporal_Self", "Temporal_Self",),
                 dropout=0.2,
                 norm_num_groups=32,
                 cross_attention_dim=768,
                 activation_fn="geglu",
                 attention_bias=False,
                 upcast_attention=False,

                 cross_frame_attention_mode=None,
                 temporal_position_encoding=True,
                 temporal_position_encoding_max_len=24,
                 ):
        super().__init__()

        attention_head_dim = in_channels // 8 // 1

        inner_dim = num_attention_heads * attention_head_dim

        self.norm = torch.nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)
        self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(
                    dim=inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    attention_block_types=attention_block_types,
                    dropout=dropout,
                    norm_num_groups=norm_num_groups,
                    cross_attention_dim=cross_attention_dim,
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    upcast_attention=upcast_attention,
                    cross_frame_attention_mode=cross_frame_attention_mode,
                    temporal_position_encoding=temporal_position_encoding,
                    temporal_position_encoding_max_len=temporal_position_encoding_max_len,
                )
                for d in range(num_layers)
            ]
        )
        self.proj_out_v0 = nn.Linear(inner_dim, in_channels)
        self.proj_out_v1 = nn.Linear(inner_dim, in_channels)
        self.proj_out_v2 = nn.Linear(inner_dim, in_channels)
        self.proj_out_v3 = nn.Linear(inner_dim, in_channels)


        self.norm_v0 = torch.nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)
        self.norm_v1 = torch.nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)
        self.norm_v2 = torch.nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)
        self.norm_v3 = torch.nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)



        self.proj_out_v0 = zero_module(self.proj_out_v0)
        self.proj_out_v1 = zero_module(self.proj_out_v1)
        self.proj_out_v2 = zero_module(self.proj_out_v2)
        self.proj_out_v3 = zero_module(self.proj_out_v3)




    def forward(self, motion_embeds):
        # B, C, F, H, W = motion_embeds.shape

        assert motion_embeds.dim() == 5, f"Expected hidden_states to have ndim=5, but got ndim={motion_embeds.dim()}."
        video_length = motion_embeds.shape[2]
        hidden_states = rearrange(motion_embeds, "b c f h w -> (b f) c h w")

        batch, channel, height, weight = hidden_states.shape
        residual = hidden_states

        hidden_states = self.norm(hidden_states)
        inner_dim = hidden_states.shape[1]
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * weight, inner_dim)
        hidden_states = self.proj_in(hidden_states)

        # Transformer Blocks
        hidden_states_v0 = self.transformer_blocks[0](hidden_states, video_length=video_length)
        hidden_states_v1 = self.transformer_blocks[1](hidden_states_v0, video_length=video_length)
        hidden_states_v2 = self.transformer_blocks[2](hidden_states_v1, video_length=video_length)
        hidden_states_v3 = self.transformer_blocks[3](hidden_states_v2, video_length=video_length)

        # output
        hidden_states_v0 = self.proj_out_v0(hidden_states_v0)
        hidden_states_v1 = self.proj_out_v1(hidden_states_v1)
        hidden_states_v2 = self.proj_out_v2(hidden_states_v2)
        hidden_states_v3 = self.proj_out_v3(hidden_states_v3)

        hidden_states_v0 = hidden_states_v0.reshape(batch, height, weight, inner_dim).permute(0, 3, 1, 2).contiguous()
        hidden_states_v1 = hidden_states_v1.reshape(batch, height, weight, inner_dim).permute(0, 3, 1, 2).contiguous()
        hidden_states_v2 = hidden_states_v2.reshape(batch, height, weight, inner_dim).permute(0, 3, 1, 2).contiguous()
        hidden_states_v3 = hidden_states_v3.reshape(batch, height, weight, inner_dim).permute(0, 3, 1, 2).contiguous()

        output_v0 = hidden_states_v0 + residual
        output_v1 = hidden_states_v1 + residual
        output_v2 = hidden_states_v2 + residual
        output_v3 = hidden_states_v3 + residual

        output_v0 = self.norm_v0(output_v0)
        output_v1 = self.norm_v1(output_v1)
        output_v2 = self.norm_v2(output_v2)
        output_v3 = self.norm_v3(output_v3)

        output_v0 = rearrange(output_v0, "(b f) c h w -> b f (h w) c", f=video_length)
        output_v1 = rearrange(output_v1, "(b f) c h w -> b f (h w) c", f=video_length)
        output_v2 = rearrange(output_v2, "(b f) c h w -> b f (h w) c", f=video_length)
        output_v3 = rearrange(output_v3, "(b f) c h w -> b f (h w) c", f=video_length)

        return output_v0, output_v1, output_v2, output_v3



class TextDrivenDecoder(nn.Module):
    """
    Cross-attention based decoder that fuses vision features with optional
    text guidance, then decodes into segmentation / reconstruction outputs.

    Key design:
    - Multi-head cross-attention (vision query, text key/value)
    - Gated residual fusion: vision_residual + gate * text_attn
      prevents text from overwriting vision when frames differ
    - Pre-Norm on Q and KV, Post-Norm after fusion
    - F.scaled_dot_product_attention: dropout only active during training,
      avoiding the train/test distribution shift that caused attention collapse

    Args:
        clip_vision_emb_dim : channel dim of input vision tokens
        clip_txt_emb_dim    : channel dim of text tokens (also inner dim)
        num_heads           : number of attention heads (must divide clip_txt_emb_dim)
        attention_dropout   : dropout rate inside attention & projection
    """

    def __init__(
        self,
        clip_vision_emb_dim: int,
        clip_txt_emb_dim: int,
        num_heads: int = 8,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        assert clip_txt_emb_dim % num_heads == 0, (
            f"clip_txt_emb_dim ({clip_txt_emb_dim}) must be divisible by "
            f"num_heads ({num_heads})"
        )

        self.num_heads = num_heads
        self.head_dim  = clip_txt_emb_dim // num_heads
        self.attn_drop = attention_dropout

        # ── Cross-attention projections ──────────────────────────────────────
        self.q_proj   = nn.Linear(clip_vision_emb_dim, clip_txt_emb_dim, bias=False)
        self.k_proj   = nn.Linear(clip_txt_emb_dim,    clip_txt_emb_dim, bias=False)
        self.v_proj   = nn.Linear(clip_txt_emb_dim,    clip_txt_emb_dim, bias=False)
        self.out_proj = nn.Linear(clip_txt_emb_dim,    clip_txt_emb_dim, bias=False)

        # Pre-norm (applied before Q / KV projections)
        self.norm_vision = nn.LayerNorm(clip_vision_emb_dim)
        self.norm_text   = nn.LayerNorm(clip_txt_emb_dim)

        # Post-norm (applied after gated residual fusion)
        self.norm_fusion = nn.LayerNorm(clip_txt_emb_dim)

        # Gated fusion: model learns how much text should contribute per token
        # gate ∈ (0,1)  →  fused = vision_residual + gate * attn_out
        self.fusion_gate = nn.Sequential(
            nn.Linear(clip_txt_emb_dim * 2, clip_txt_emb_dim),
            nn.Sigmoid(),
        )

        self.proj_dropout = nn.Dropout(attention_dropout)
        self.feat_dropout = nn.Dropout(0.3)

        # ── Spatial projection (token map → conv feature map) ────────────────
        self.maps_projector = nn.Sequential(
            nn.Conv2d(clip_txt_emb_dim, 512, 1, bias=False),
            nn.GroupNorm(1, 512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 128, 1, bias=False),
            nn.GroupNorm(1, 128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 1, bias=True),
        )
        self.spatial_norm = nn.GroupNorm(1, 64)

        # ── Video decoder ────────────────────────────────────────────────────
        self.video_decoder = DecoderVideo(
            in_channels=64,
            up_block_types=["AttnUpDecoderBlock2D"] * 3,
            block_out_channels=[32, 64, 128],
            layers_per_block=1,
        )

        # ── Output heads ─────────────────────────────────────────────────────
        self.seg_head   = nn.Conv2d(32, 1, 3, padding=1)
        self.recon_head = nn.Conv2d(32, 4, 3, padding=1)

        self._init_weights()

    # ── Weight initialisation ────────────────────────────────────────────────
    def _init_weights(self):
        for m in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(self.maps_projector[-1].bias)
        # Init gate bias negative so it starts conservative (less text influence)
        nn.init.constant_(self.fusion_gate[0].bias, -1.0)

    # ── Cross-attention block ────────────────────────────────────────────────

    def _cross_attention(
        self,
        vision_feat: torch.Tensor,  # (B, N, D_vision)  e.g. (24, 256, 1280)
        text_feat:   torch.Tensor,  # (B, D_text) or (B, L, D_text)  e.g. (4, 1280)
    ) -> torch.Tensor:

        B, N, _ = vision_feat.shape

        # ── 修复1：2D → 3D ───────────────────────────────────────────
        if text_feat.dim() == 2:
            text_feat = text_feat.unsqueeze(1)  # (4, 1280) → (4, 1, 1280)

        # ── 修复2：batch 不匹配时 repeat（4 texts → 24 frames）────────
        if text_feat.shape[0] != B:
            assert B % text_feat.shape[0] == 0, (
                f"vision batch {B} is not divisible by text batch {text_feat.shape[0]}"
            )
            repeat_factor = B // text_feat.shape[0]
            text_feat = text_feat.repeat_interleave(repeat_factor, dim=0)
            # (4, 1, 1280) → (24, 1, 1280)

        # 后续不变
        q = self.q_proj(self.norm_vision(vision_feat))
        k = self.k_proj(self.norm_text(text_feat))
        v = self.v_proj(text_feat)

        def split_heads(x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            return x.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, -1)
        attn_out = self.proj_dropout(self.out_proj(attn_out))

        vision_residual = self.q_proj(self.norm_vision(vision_feat))
        gate = self.fusion_gate(torch.cat([vision_residual, attn_out], dim=-1))
        fused = vision_residual + gate * attn_out
        return self.norm_fusion(fused)


    # ── Spatial decode ───────────────────────────────────────────────────────
    def _decode_spatial(
        self,
        feat: torch.Tensor,  # (B, N, C)
        time: int,
    ) -> torch.Tensor:       # (B, 32, H_out, W_out)

        B, N, C = feat.shape
        H = W = int(math.sqrt(N))
        assert H * W == N, f"Token count {N} is not a perfect square."

        x = rearrange(feat, "b (h w) c -> b c h w", h=H, w=W)
        x = self.maps_projector(x)       # (B, 64, H, W)
        x = self.feat_dropout(x)
        x = self.spatial_norm(x.contiguous())
        return self.video_decoder(x, time=time)  # (B, 32, H_out, W_out)

    # ── Forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        vision_feat: torch.Tensor,
        text_feat:   Optional[torch.Tensor] = None,
        time:        int  = 1,
        is_seg:      bool = True,
        return_all:  bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            vision_feat : (B, N, clip_vision_emb_dim) — patch tokens from CLIP vision encoder
            text_feat   : (B, L, clip_txt_emb_dim)    — token embeddings from CLIP text encoder
            time        : temporal step passed to video decoder
            is_seg      : if True return segmentation map only
            return_all  : if True return (seg_map, recon_map)

        Returns:
            seg_map              (B, 1, H, W)  when is_seg=True
            recon_map            (B, 4, H, W)  when is_seg=False
            (seg_map, recon_map)               when return_all=True
        """
        if text_feat is not None:
            feat = self._cross_attention(vision_feat, text_feat)
        else:
            # Vision-only path: project to text embedding space without attention
            feat = self.q_proj(self.norm_vision(vision_feat))

        decoded = self._decode_spatial(feat, time=time)

        if return_all:
            return self.seg_head(decoded), self.recon_head(decoded)
        if is_seg:
            return self.seg_head(decoded)
        return self.recon_head(decoded)



def zero_module(module):
    # Zero out the parameters of a module and return it.
    for p in module.parameters():
        p.detach().zero_()
    return module





class MotionProj(nn.Module):
    def __init__(self, n_frames=6, clip_size=768):
        super().__init__()
        self.n_frames = n_frames
        self.clip_size = clip_size
        self.motion_proj = nn.Linear(clip_size, clip_size * n_frames, bias=True)


    def forward(self, x):
        # x: [b, 256, 1664]
        motion_embeds = self.motion_proj(x)
        motion_embeds = rearrange(motion_embeds, 'b n (c f) -> b c f n', f=self.n_frames)

        B, C, F, N = motion_embeds.shape

        # print(f"\033[91m motion_embeds {motion_embeds.shape} \033[0m")

        motion_embeds = motion_embeds.view(B, C, F, int(math.sqrt(N)), int(math.sqrt(N)))

        # print(f"\033[92m {motion_embeds.shape} \033[0m")

        # motion_embeds = rearrange(motion_embeds, 'b c f h w -> b f (h w) c')

        # print(f"\033[93m {motion_embeds.shape} \033[0m")

        return motion_embeds



class text_MLP(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def __init__(self, sizes, bias=True, act=nn.GELU):
        super(text_MLP, self).__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
            if i < len(sizes) - 2:
                layers.append(act())
        self.model = nn.Sequential(*layers)


class TextDecoder(nn.Module):

    def __init__(self, prefix_size: int = 1280):
        super(TextDecoder, self).__init__()

        # decoder: 4 layers transformer with 4 attention heads
        # the decoder is not pretrained
        # with open('./decoder_config.pkl', 'rb') as f:
        #     config = pickle.load(f)
        self.decoder = GPT2LMHeadModel.from_pretrained("gpt2")
        self.embedding_size = self.decoder.transformer.wte.weight.shape[1]
        self.clip_project = text_MLP((prefix_size, self.embedding_size))

    def forward(self, clip_features, gpt_tokens):
        embedding_text = self.decoder.transformer.wte(gpt_tokens)
        # print(f"\033[92m == embedding_text {embedding_text.shape} \033[0m")
        embedding_clip = self.clip_project(clip_features)
        # print(f"\033[92m == embedding_clip {embedding_clip.shape} \033[0m")

        embedding_clip = embedding_clip.reshape(-1, 1, self.embedding_size)
        # print(f"\033[92m == embedding_clip2 {embedding_clip.shape} \033[0m")
        embedding_cat = torch.cat([embedding_clip, embedding_text], dim=1)
        out = self.decoder(inputs_embeds=embedding_cat)
        # print(f"\033[92m out {out.shape} \033[0m")
        return out



class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x








class CLIPProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Parameter(torch.randn(1664, 1280))

    def forward(self, x):
        x = torch.mean(x, dim=1)
        x = x @ self.proj
        # print(f"\033[92m x @ self.proj {x.shape} \033[0m")
        return x


class Neurons(nn.Module):
    def __init__(self):
        super(Neurons, self).__init__()

    def forward(self, voxel, subj_idx=0, clip_vision_target=None,
                key_obj_text_embed=None, clip_tokens=None, mode='train',
                batch_subj_list=None, subj_list=None):

        # ── 1. voxel → ridge → backbone ──────────────────────────────────
        # 处理 multi_subject 情况
        if batch_subj_list is not None and subj_list is not None:
            # multi_subject: voxel 是 list，每个元素对应一个 subject
            voxel_ridge_all = []
            for gi, sid in enumerate(batch_subj_list):
                ridge_idx = subj_list.index(sid)
                voxel_ridge_all.append(self.ridge(voxel[gi], ridge_idx))
            voxel_ridge = torch.cat(voxel_ridge_all, dim=0)
        else:
            # 单 subject
            voxel_ridge = self.ridge(voxel, subj_idx)

        _, clip_voxels, blurry_image_enc_ = self.backbone(voxel_ridge)

        # ── 2. diffusion prior ────────────────────────────────────────────
        if mode == 'train':
            loss_prior, prior_out = self.diffusion_prior(
                text_embed=clip_voxels, image_embed=clip_vision_target)
        elif mode == 'eval_metric':
            # 只跑 teacher-forced denoising，拿 prior_out 做 retrieval metric
            _, prior_out = self.diffusion_prior(
                text_embed=clip_voxels, image_embed=clip_vision_target)
            loss_prior = None
        else:  # 'infer'
            prior_out = self.diffusion_prior.p_sample_loop(
                clip_voxels.shape,
                text_cond=dict(text_embed=clip_voxels),
                cond_scale=1.0, timesteps=50)  # DDIM: 50 steps (< num_timesteps=100)
            loss_prior = None

        # ── 3. shared projections（所有 mode 都需要）─────────────────────
        clip_voxels_proj = F.normalize(self.clipproj(clip_voxels).flatten(1), dim=-1)
        prior_text_proj  = F.normalize(self.clipproj(prior_out).flatten(1),   dim=-1)

        # ── eval_metric: 只需要 prior_out + 两个 proj + text_logits ──────
        if mode == 'eval_metric':
            # vc3_proj 需要跑 motion_proj + visual_cortex，但 eval 也要算
            # text generation accuracy，所以还是要跑
            motion_embeds   = self.motion_proj(prior_out)
            vc_outputs      = self.visual_cortex(motion_embeds)
            vc3_proj        = F.normalize(self.clipproj(vc_outputs[3].mean(1)).flatten(1), dim=-1)
            text_logits = None
            if clip_tokens is not None:
                text_logits = self.text_dec(vc3_proj.float(), clip_tokens).logits[:, :-1]
            # 不算 vae_embeds / seg_masks / cls_pred，直接返回
            return dict(
                prior_out       = prior_out,
                prior_text_proj = prior_text_proj,
                vc3_proj        = vc3_proj,
                text_logits     = text_logits,
            )

        # ── train / infer 继续跑完整路径 ──────────────────────────────────
        motion_embeds       = self.motion_proj(prior_out)
        motion_embeds_token = rearrange(motion_embeds, "b c f h w -> b f (h w) c")
        vc_outputs          = self.visual_cortex(motion_embeds)

        b, f    = vc_outputs[0].shape[0], vc_outputs[0].shape[1]
        time_bf = b * f

        seg_masks = None
        if key_obj_text_embed is not None:
            seg_masks = self.text_seg_dec(
                rearrange(vc_outputs[0], "b f n c -> (b f) n c"),
                key_obj_text_embed, time=time_bf)

        cls_pred = self.classifier(vc_outputs[1].mean(1).mean(1))

        vc3_proj    = F.normalize(self.clipproj(vc_outputs[2].mean(1)).flatten(1), dim=-1)
        text_logits = None
        if clip_tokens is not None:
            text_logits = self.text_dec(vc3_proj.float(), clip_tokens).logits[:, :-1]


        vae_embeds = self.text_seg_dec(
            rearrange(vc_outputs[3], "b f n c -> (b f) n c"), time=time_bf, is_seg=False)

        return dict(
            clip_voxels         = clip_voxels,
            blurry_image_enc    = blurry_image_enc_,
            loss_prior          = loss_prior,
            prior_out           = prior_out,
            motion_embeds_token = motion_embeds_token,
            vc_outputs          = vc_outputs,
            clip_voxels_proj    = clip_voxels_proj,
            prior_text_proj     = prior_text_proj,
            vc3_proj            = vc3_proj,
            text_logits         = text_logits,
            vae_embeds          = vae_embeds,
            seg_masks           = seg_masks,
            cls_pred            = cls_pred,
        )


class RidgeRegression(torch.nn.Module):
    # make sure to add weight_decay when initializing optimizer
    def __init__(self, input_sizes, out_features, seq_len):
        super(RidgeRegression, self).__init__()
        self.out_features = out_features
        self.seq_len = seq_len
        self.linears = torch.nn.ModuleList([
                torch.nn.Linear(input_size, out_features) for input_size in input_sizes
            ])
    def forward(self, x, subj_idx):
        out = torch.cat([self.linears[subj_idx](x[:,seq]).unsqueeze(1) for seq in range(self.seq_len)], dim=1)
        return out



class BrainModel(nn.Module):
    def __init__(self, h=4096, in_dim=15724, out_dim=768, seq_len=2, n_blocks=4, drop=.1, clip_size=768,
                 blurry_recon=True, clip_scale=1):
        super().__init__()
        self.seq_len = seq_len
        self.h = h
        self.clip_size = clip_size
        self.blurry_recon = blurry_recon
        self.clip_scale = clip_scale
        self.mixer_blocks1 = nn.ModuleList([
            self.mixer_block1(h, drop) for _ in range(n_blocks)
        ])
        self.mixer_blocks2 = nn.ModuleList([
            self.mixer_block2(seq_len, drop) for _ in range(n_blocks)
        ])

        # Output linear layer
        self.backbone_linear = nn.Linear(h * seq_len, out_dim, bias=True)
        self.clip_proj = self.projector(clip_size, clip_size, h=clip_size)

        if self.blurry_recon:
            self.blin1 = nn.Linear(h * seq_len, 4 * 28 * 28, bias=True)
            self.bdropout = nn.Dropout(.1)
            self.bnorm = nn.GroupNorm(1, 64)
            self.bupsampler = Decoder(
                in_channels=64,
                out_channels=4,
                up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
                block_out_channels=[32, 64, 128],
                layers_per_block=1,
            )
            self.b_maps_projector = nn.Sequential(
                nn.Conv2d(64, 512, 1, bias=False),
                nn.GroupNorm(1, 512),
                nn.ReLU(True),
                nn.Conv2d(512, 512, 1, bias=False),
                nn.GroupNorm(1, 512),
                nn.ReLU(True),
                nn.Conv2d(512, 512, 1, bias=True),
            )

    def projector(self, in_dim, out_dim, h=2048):
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Linear(in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, out_dim)
        )

    def mlp(self, in_dim, out_dim, drop):
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(out_dim, out_dim),
        )

    def mixer_block1(self, h, drop):
        return nn.Sequential(
            nn.LayerNorm(h),
            self.mlp(h, h, drop),  # Token mixing
        )

    def mixer_block2(self, seq_len, drop):
        return nn.Sequential(
            nn.LayerNorm(seq_len),
            self.mlp(seq_len, seq_len, drop)  # Channel mixing
        )

    def forward(self, x):
        # make empty tensors
        c, b = torch.Tensor([0.]), torch.Tensor([[0.], [0.]])

        # Mixer blocks
        residual1 = x
        residual2 = x.permute(0, 2, 1)
        for block1, block2 in zip(self.mixer_blocks1, self.mixer_blocks2):
            x = block1(x) + residual1
            residual1 = x
            x = x.permute(0, 2, 1)

            x = block2(x) + residual2
            residual2 = x
            x = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        backbone = self.backbone_linear(x).reshape(len(x), -1, self.clip_size)
        if self.clip_scale > 0:
            c = self.clip_proj(backbone)

        if self.blurry_recon:
            b = self.blin1(x)
            b = self.bdropout(b)
            b = b.reshape(b.shape[0], -1, 7, 7).contiguous()
            b = self.bnorm(b)
            b_aux = self.b_maps_projector(b).flatten(2).permute(0, 2, 1)
            b_aux = b_aux.view(len(b_aux), 49, 512)
            b = (self.bupsampler(b), b_aux)

        return backbone, c, b


class Clipper(torch.nn.Module):
    def __init__(self, clip_variant, clamp_embs=False, norm_embs=False,
                 hidden_state=False, device=torch.device('cpu')):
        super().__init__()
        assert clip_variant in ("RN50", "ViT-L/14", "ViT-B/32", "RN50x64"), \
            "clip_variant must be one of RN50, ViT-L/14, ViT-B/32, RN50x64"
        print(clip_variant, device)

        if clip_variant == "ViT-L/14" and hidden_state:
            # from transformers import CLIPVisionModelWithProjection
            # image_encoder = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14",cache_dir="/fsx/proj-medarc/fmri/cache")
            from transformers import CLIPVisionModelWithProjection
            sd_cache_dir = '/fsx/proj-fmri/shared/cache/models--shi-labs--versatile-diffusion/snapshots/2926f8e11ea526b562cd592b099fcf9c2985d0b7'
            image_encoder = CLIPVisionModelWithProjection.from_pretrained(sd_cache_dir,
                                                                          subfolder='image_encoder').eval()
            image_encoder = image_encoder.to(device)
            for param in image_encoder.parameters():
                param.requires_grad = False  # dont need to calculate gradients
            self.image_encoder = image_encoder
        elif hidden_state:
            raise Exception("hidden_state embeddings only works with ViT-L/14 right now")

        clip_model, preprocess = clip.load(clip_variant, device=device)
        clip_model.eval()  # dont want to train model
        for param in clip_model.parameters():
            param.requires_grad = False  # dont need to calculate gradients

        self.clip = clip_model
        self.clip_variant = clip_variant
        if clip_variant == "RN50x64":
            self.clip_size = (448, 448)
        else:
            self.clip_size = (224, 224)

        preproc = transforms.Compose([
            transforms.Resize(size=self.clip_size[0], interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size=self.clip_size),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])
        self.preprocess = preproc
        self.hidden_state = hidden_state
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073])
        self.std = np.array([0.26862954, 0.26130258, 0.27577711])
        self.normalize = transforms.Normalize(self.mean, self.std)
        self.denormalize = transforms.Normalize((-self.mean / self.std).tolist(), (1.0 / self.std).tolist())
        self.clamp_embs = clamp_embs
        self.norm_embs = norm_embs
        self.device = device

        def versatile_normalize_embeddings(encoder_output):
            embeds = encoder_output.last_hidden_state
            embeds = image_encoder.vision_model.post_layernorm(embeds)
            embeds = image_encoder.visual_projection(embeds)
            return embeds

        self.versatile_normalize_embeddings = versatile_normalize_embeddings

    def resize_image(self, image):
        # note: antialias should be False if planning to use Pinkney's Image Variation SD model
        return transforms.Resize(self.clip_size)(image.to(self.device))

    def embed_image(self, image):
        """Expects images in -1 to 1 range"""
        if self.hidden_state:
            # clip_emb = self.preprocess((image/1.5+.25).to(self.device)) # for some reason the /1.5+.25 prevents oversaturation
            clip_emb = self.preprocess((image).to(self.device))
            clip_emb = self.image_encoder(clip_emb)
            clip_emb = self.versatile_normalize_embeddings(clip_emb)
        else:
            clip_emb = self.preprocess(image.to(self.device))
            clip_emb = self.clip.encode_image(clip_emb)
        # input is now in CLIP space, but mind-reader preprint further processes embeddings:
        if self.clamp_embs:
            clip_emb = torch.clamp(clip_emb, -1.5, 1.5)
        if self.norm_embs:
            if self.hidden_state:
                # normalize all tokens by cls token's norm
                clip_emb = clip_emb / torch.norm(clip_emb[:, 0], dim=-1).reshape(-1, 1, 1)
            else:
                clip_emb = nn.functional.normalize(clip_emb, dim=-1)
        return clip_emb

    def embed_text(self, text_samples):
        clip_text = clip.tokenize(text_samples).to(self.device)
        clip_text = self.clip.encode_text(clip_text)
        if self.clamp_embs:
            clip_text = torch.clamp(clip_text, -1.5, 1.5)
        if self.norm_embs:
            clip_text = nn.functional.normalize(clip_text, dim=-1)
        return clip_text

    def embed_curated_annotations(self, annots):
        for i, b in enumerate(annots):
            t = ''
            while t == '':
                rand = torch.randint(5, (1, 1))[0][0]
                t = b[0, rand]
            if i == 0:
                txt = np.array(t)
            else:
                txt = np.vstack((txt, t))
        txt = txt.flatten()
        return self.embed_text(txt)


# for prior
from dalle2_pytorch import DiffusionPrior
from dalle2_pytorch.dalle2_pytorch import l2norm, default, exists
from dalle2_pytorch.dalle2_pytorch import RotaryEmbedding, SinusoidalPosEmb, MLP, Rearrange, repeat, rearrange, \
    prob_mask_like, LayerNorm, RelPosBias, Attention, FeedForward


class BrainDiffusionPrior(DiffusionPrior):
    """
    Differences from original:
    - Allow for passing of generators to torch random functions
    - Option to include the voxel2clip model and pass voxels into forward method
    - Return predictions when computing loss
    - Load pretrained model from @nousr trained on LAION aesthetics
    """

    def __init__(self, *args, **kwargs):
        voxel2clip = kwargs.pop('voxel2clip', None)
        super().__init__(*args, **kwargs)
        self.voxel2clip = voxel2clip

    @torch.no_grad()
    def p_sample(self, x, t, text_cond=None, self_cond=None, clip_denoised=True, cond_scale=1.,
                 generator=None):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x=x, t=t, text_cond=text_cond,
                                                                          self_cond=self_cond,
                                                                          clip_denoised=clip_denoised,
                                                                          cond_scale=cond_scale)
        if generator is None:
            noise = torch.randn_like(x)
        else:
            noise = torch.randn_like(x)
            # noise = torch.randn(x.size(), device=x.device, dtype=x.dtype, generator=generator)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        pred = model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
        return pred, x_start

    @torch.no_grad()
    def p_sample_loop(self, *args, timesteps=None, **kwargs):
        timesteps = default(timesteps, self.noise_scheduler.num_timesteps)
        assert timesteps <= self.noise_scheduler.num_timesteps
        is_ddim = timesteps < self.noise_scheduler.num_timesteps

        if not is_ddim:
            normalized_image_embed = self.p_sample_loop_ddpm(*args, **kwargs)
        else:
            normalized_image_embed = self.p_sample_loop_ddim(*args, **kwargs, timesteps=timesteps)

        # print("PS removed all image_embed_scale instances!")
        image_embed = normalized_image_embed  # / self.image_embed_scale
        return image_embed
    
    @torch.no_grad()
    def p_sample_loop_ddim(self, shape, text_cond, *, timesteps, eta=1., cond_scale=1.):
        batch, device, alphas, total_timesteps = shape[
            0], self.device, self.noise_scheduler.alphas_cumprod_prev, self.noise_scheduler.num_timesteps

        times = torch.linspace(-1., total_timesteps, steps=timesteps + 1)[:-1]

        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        image_embed = torch.randn(shape, device=device)

        x_start = None  # for self-conditioning

        if self.init_image_embed_l2norm:
            image_embed = l2norm(image_embed) * self.image_embed_scale

        for time, time_next in time_pairs:
            alpha = alphas[time]
            alpha_next = alphas[time_next]

            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)

            self_cond = x_start if self.net.self_cond else None

            pred = self.net.forward_with_cond_scale(image_embed, time_cond, self_cond=self_cond, cond_scale=cond_scale,
                                                    **text_cond)

            # derive x0

            if self.predict_v:
                x_start = self.noise_scheduler.predict_start_from_v(image_embed, t=time_cond, v=pred)
            elif self.predict_x_start:
                x_start = pred
            else:
                x_start = self.noise_scheduler.predict_start_from_noise(image_embed, t=time_cond, noise=pred)

            # clip x0 before maybe predicting noise

            if not self.predict_x_start:
                x_start.clamp_(-1., 1.)

            if self.predict_x_start and self.sampling_clamp_l2norm:
                x_start = self.l2norm_clamp_embed(x_start)

            # predict noise

            pred_noise = self.noise_scheduler.predict_noise_from_start(image_embed, t=time_cond, x0=x_start)

            if time_next < 0:
                image_embed = x_start
                continue

            c1 = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c2 = ((1 - alpha_next) - torch.square(c1)).sqrt()
            noise = torch.randn_like(image_embed) if time_next > 0 else 0.

            image_embed = x_start * alpha_next.sqrt() + \
                          c1 * noise + \
                          c2 * pred_noise

        if self.predict_x_start and self.sampling_final_clamp_l2norm:
            image_embed = self.l2norm_clamp_embed(image_embed)

        return image_embed

    @torch.no_grad()
    def p_sample_loop_ddpm(self, shape, text_cond, cond_scale=1., generator=None):
        batch, device = shape[0], self.device

        if generator is None:
            image_embed = torch.randn(shape, device=device)
        else:
            image_embed = torch.randn(shape, device=device, generator=generator)
        x_start = None  # for self-conditioning

        if self.init_image_embed_l2norm:
            image_embed = l2norm(image_embed) * self.image_embed_scale

        for i in tqdm(reversed(range(0, self.noise_scheduler.num_timesteps)), desc='sampling loop time step',
                      total=self.noise_scheduler.num_timesteps, disable=True):
            times = torch.full((batch,), i, device=device, dtype=torch.long)

            self_cond = x_start if self.net.self_cond else None
            image_embed, x_start = self.p_sample(image_embed, times, text_cond=text_cond, self_cond=self_cond,
                                                 cond_scale=cond_scale,
                                                 generator=generator)

        if self.sampling_final_clamp_l2norm and self.predict_x_start:
            image_embed = self.l2norm_clamp_embed(image_embed)

        return image_embed

    def p_losses(self, image_embed, times, text_cond, noise=None):
        noise = default(noise, lambda: torch.randn_like(image_embed))

        image_embed_noisy = self.noise_scheduler.q_sample(x_start=image_embed, t=times, noise=noise)

        self_cond = None
        if self.net.self_cond and random.random() < 0.5:
            with torch.no_grad():
                self_cond = self.net(image_embed_noisy, times, **text_cond).detach()

        pred = self.net(
            image_embed_noisy,
            times,
            self_cond=self_cond,
            text_cond_drop_prob=self.text_cond_drop_prob,
            image_cond_drop_prob=self.image_cond_drop_prob,
            **text_cond
        )

        if self.predict_x_start and self.training_clamp_l2norm:
            pred = self.l2norm_clamp_embed(pred)

        if self.predict_v:
            target = self.noise_scheduler.calculate_v(image_embed, times, noise)
        elif self.predict_x_start:
            target = image_embed
        else:
            target = noise

        loss = nn.functional.mse_loss(pred, target)  # mse
        # print("1", loss)
        # loss += (1 - nn.functional.cosine_similarity(pred, target).mean())
        # print("2", (1 - nn.functional.cosine_similarity(pred, target).mean()))
        return loss, pred

    def forward(
            self,
            text=None,
            image=None,
            voxel=None,
            text_embed=None,  # allow for training on preprocessed CLIP text and image embeddings
            image_embed=None,
            text_encodings=None,  # as well as CLIP text encodings
            *args,
            **kwargs
    ):
        assert exists(text) ^ exists(text_embed) ^ exists(
            voxel), 'either text, text embedding, or voxel must be supplied'
        assert exists(image) ^ exists(image_embed), 'either image or image embedding must be supplied'
        assert not (self.condition_on_text_encodings and (not exists(text_encodings) and not exists(
            text))), 'text encodings must be present if you specified you wish to condition on it on initialization'

        if exists(voxel):
            assert exists(self.voxel2clip), 'voxel2clip must be trained if you wish to pass in voxels'
            assert not exists(text_embed), 'cannot pass in both text and voxels'
            if self.voxel2clip.use_projector:
                clip_voxels_mse, clip_voxels = self.voxel2clip(voxel)
                text_embed = clip_voxels_mse
            else:
                clip_voxels = self.voxel2clip(voxel)
                text_embed = clip_voxels_mse = clip_voxels
            # text_embed = self.voxel2clip(voxel)

        if exists(image):
            image_embed, _ = self.clip.embed_image(image)

        # calculate text conditionings, based on what is passed in

        if exists(text):
            text_embed, text_encodings = self.clip.embed_text(text)

        text_cond = dict(text_embed=text_embed)

        if self.condition_on_text_encodings:
            assert exists(text_encodings), 'text encodings must be present for diffusion prior if specified'
            text_cond = {**text_cond, 'text_encodings': text_encodings}

        # timestep conditioning from ddpm

        batch, device = image_embed.shape[0], image_embed.device
        times = self.noise_scheduler.sample_random_times(batch)

        # PS: I dont think we need this? also if uncommented this does in-place global variable change
        # scale image embed (Katherine)
        # image_embed *= self.image_embed_scale

        # calculate forward loss

        loss, pred = self.p_losses(image_embed, times, text_cond=text_cond, *args, **kwargs)

        # undo the scaling so we can directly use it for real mse loss and reconstruction
        return loss, pred


class PriorNetwork(nn.Module):
    def __init__(
            self,
            dim,
            num_timesteps=None,
            num_time_embeds=1,
            # num_image_embeds = 1,
            # num_brain_embeds = 1,
            num_tokens=257,
            causal=True,
            learned_query_mode='none',
            **kwargs
    ):
        super().__init__()
        self.dim = dim
        self.num_time_embeds = num_time_embeds
        self.continuous_embedded_time = not exists(num_timesteps)
        self.learned_query_mode = learned_query_mode

        self.to_time_embeds = nn.Sequential(
            nn.Embedding(num_timesteps, dim * num_time_embeds) if exists(num_timesteps) else nn.Sequential(
                SinusoidalPosEmb(dim), MLP(dim, dim * num_time_embeds)),
            # also offer a continuous version of timestep embeddings, with a 2 layer MLP
            Rearrange('b (n d) -> b n d', n=num_time_embeds)
        )

        if self.learned_query_mode == 'token':
            self.learned_query = nn.Parameter(torch.randn(num_tokens, dim))
        if self.learned_query_mode == 'pos_emb':
            scale = dim ** -0.5
            self.learned_query = nn.Parameter(torch.randn(num_tokens, dim) * scale)
        if self.learned_query_mode == 'all_pos_emb':
            scale = dim ** -0.5
            self.learned_query = nn.Parameter(torch.randn(num_tokens * 2 + 1, dim) * scale)
        self.causal_transformer = FlaggedCausalTransformer(dim=dim, causal=causal, **kwargs)

        self.null_brain_embeds = nn.Parameter(torch.randn(num_tokens, dim))
        self.null_image_embed = nn.Parameter(torch.randn(num_tokens, dim))

        self.num_tokens = num_tokens
        self.self_cond = False

    def forward_with_cond_scale(
            self,
            *args,
            cond_scale=1.,
            **kwargs
    ):
        logits = self.forward(*args, **kwargs)

        if cond_scale == 1:
            return logits

        null_logits = self.forward(*args, brain_cond_drop_prob=1., image_cond_drop_prob=1, **kwargs)
        return null_logits + (logits - null_logits) * cond_scale

    def forward(
            self,
            image_embed,
            diffusion_timesteps,
            *,
            self_cond=None,
            brain_embed=None,
            text_embed=None,
            brain_cond_drop_prob=0.,
            text_cond_drop_prob=None,
            image_cond_drop_prob=0.
    ):
        if text_embed is not None:
            brain_embed = text_embed
        if text_cond_drop_prob is not None:
            brain_cond_drop_prob = text_cond_drop_prob


        # print(f"\033[92m ==== image_embed {image_embed.shape} \033[0m")
        # print(f"\033[92m ==== brain_embed {brain_embed.shape} \033[0m")

        # image_embed = image_embed.view(len(image_embed),-1,16*16)
        # text_embed = text_embed.view(len(text_embed),-1,768)
        # brain_embed = brain_embed.view(len(brain_embed),-1,16*16)
        # print(*image_embed.shape)
        # print(*image_embed.shape, image_embed.device, image_embed.dtype)

        batch, _, dim, device, dtype = *image_embed.shape, image_embed.device, image_embed.dtype
        # num_time_embeds, num_image_embeds, num_brain_embeds = self.num_time_embeds, self.num_image_embeds, self.num_brain_embeds

        # classifier free guidance masks
        brain_keep_mask = prob_mask_like((batch,), 1 - brain_cond_drop_prob, device=device)
        brain_keep_mask = rearrange(brain_keep_mask, 'b -> b 1 1')

        image_keep_mask = prob_mask_like((batch,), 1 - image_cond_drop_prob, device=device)
        image_keep_mask = rearrange(image_keep_mask, 'b -> b 1 1')

        # mask out brain embeddings with null brain embeddings

        # import pdb; pdb.set_trace()
        null_brain_embeds = self.null_brain_embeds.to(brain_embed.dtype)
        brain_embed = torch.where(
            brain_keep_mask,
            brain_embed,
            null_brain_embeds[None]
        )

        # print(f"\033[92m ==== after brain_embed {brain_embed.shape} \033[0m")


        # mask out image embeddings with null image embeddings
        null_image_embed = self.null_image_embed.to(image_embed.dtype)
        image_embed = torch.where(
            image_keep_mask,
            image_embed,
            null_image_embed[None]
        )

        # whether brain embedding is used for conditioning depends on whether brain encodings are available for attention
        # (for classifier free guidance, even though it seems from the paper it was not used in the prior ddpm, as the objective is different)
        # but let's just do it right
        if self.continuous_embedded_time:
            # if continuous cast to flat, else keep int for indexing embeddings
            diffusion_timesteps = diffusion_timesteps.type(dtype)
        time_embed = self.to_time_embeds(diffusion_timesteps)

        if self.learned_query_mode == 'token':
            learned_queries = repeat(self.learned_query, 'n d -> b n d', b=batch)
        elif self.learned_query_mode == 'pos_emb':
            pos_embs = repeat(self.learned_query, 'n d -> b n d', b=batch)
            image_embed = image_embed + pos_embs
            learned_queries = torch.empty((batch, 0, dim), device=brain_embed.device)
        elif self.learned_query_mode == 'all_pos_emb':
            pos_embs = repeat(self.learned_query, 'n d -> b n d', b=batch)
            learned_queries = torch.empty((batch, 0, dim), device=brain_embed.device)
        else:
            learned_queries = torch.empty((batch, 0, dim), device=brain_embed.device)

        tokens = torch.cat((
            brain_embed,  # 257
            time_embed,  # 1
            image_embed,  # 257
            learned_queries  # 257
        ), dim=-2)
        if self.learned_query_mode == 'all_pos_emb':
            tokens = tokens + pos_embs

        # attend
        tokens = self.causal_transformer(tokens)

        # get learned query, which should predict the image embedding (per DDPM timestep)
        pred_image_embed = tokens[..., -self.num_tokens:, :]

        return pred_image_embed


class FlaggedCausalTransformer(nn.Module):
    def __init__(
            self,
            *,
            dim,
            depth,
            dim_head=64,
            heads=8,
            ff_mult=4,
            norm_in=False,
            norm_out=True,
            attn_dropout=0.,
            ff_dropout=0.,
            final_proj=True,
            normformer=False,
            rotary_emb=True,
            causal=True
    ):
        super().__init__()
        self.init_norm = LayerNorm(dim) if norm_in else nn.Identity()  # from latest BLOOM model and Yandex's YaLM

        self.rel_pos_bias = RelPosBias(heads=heads)

        rotary_emb = RotaryEmbedding(dim=min(32, dim_head)) if rotary_emb else None

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim=dim, causal=causal, dim_head=dim_head, heads=heads, dropout=attn_dropout,
                          rotary_emb=rotary_emb),
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout, post_activation_norm=normformer)
            ]))

        self.norm = LayerNorm(dim,
                              stable=True) if norm_out else nn.Identity()  # unclear in paper whether they projected after the classic layer norm for the final denoised image embedding, or just had the transformer output it directly: plan on offering both options
        self.project_out = nn.Linear(dim, dim, bias=False) if final_proj else nn.Identity()

    def forward(self, x):
        n, device = x.shape[1], x.device

        x = self.init_norm(x)

        attn_bias = self.rel_pos_bias(n, n + 1, device=device)

        for attn, ff in self.layers:
            x = attn(x, attn_bias=attn_bias) + x
            x = ff(x) + x

        out = self.norm(x)
        return self.project_out(out)