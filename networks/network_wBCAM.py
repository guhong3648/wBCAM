import timm

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba
from mamba_ssm.utils.generation import InferenceParams


def printt(text, do_print=False):
    if do_print:
        print(text)

class TF_Block(nn.Module):
    def __init__(self, dim, num_heads=8, expansion=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.att = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim*expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim*expansion, dim),
            nn.Dropout(dropout))

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.att(h, h, h)
        x = x + h
        h = self.norm2(x)
        h = self.ffn(h)
        x = x + h
        return x

class Parallel_Encoder(nn.Module):
    def __init__(self, dim_in=1, dim_base=64, encoder='ViT', img_size=256, pretrained=True, 
                 skip_connection=False, seq_att=False): 
        super().__init__()
        self.encoder = encoder
        self.skip_connection = skip_connection
        self.seq_att = seq_att
        self.dim_out = dim_base*8

        if encoder == 'ResNet':
            if skip_connection:
                self.backbone = timm.create_model('resnet18', pretrained=pretrained, in_chans=dim_in*2, features_only=True, out_indices=(1, 2, 3, 4))
                chs = self.backbone.feature_info.channels()
                self.proj_list = nn.ModuleList([nn.Linear(ch, dim_base*8) if ch != dim_base*8 else nn.Identity() for ch in chs])
            else:
                self.backbone = timm.create_model('resnet18', pretrained=pretrained, in_chans=dim_in*2, num_classes=0, global_pool='avg')
                feat_dim = getattr(self.backbone, 'num_features', None)
                if feat_dim != dim_base*8:
                    self.proj = nn.Linear(feat_dim, dim_base*8)
                else:
                    self.proj = nn.Identity()

        elif encoder == 'ViT':
            self.backbone = timm.create_model('vit_small_patch16_224', pretrained=pretrained, in_chans=dim_in*2, num_classes=0, global_pool='', img_size=img_size)
            if skip_connection:
                n_blocks = len(self.backbone.blocks)
                self.vit_idx = [n_blocks//4 - 1, n_blocks//2 - 1, (3*n_blocks)//4 - 1, n_blocks - 1]
                self.proj_list = nn.ModuleList([nn.Linear(self.backbone.embed_dim, dim_base*8) if self.backbone.embed_dim != dim_base*8 else nn.Identity() for _ in range(4)])
            else:
                feat_dim = getattr(self.backbone, 'embed_dim', None)
                if feat_dim != dim_base*8:
                    self.proj = nn.Linear(feat_dim, dim_base*8)
                else:
                    self.proj = nn.Identity()
        else:
            raise ValueError('encoder must be either "ResNet" or "ViT"')

        if self.seq_att and self.skip_connection:
            self.seq_block = nn.ModuleList([TF_Block(self.dim_out) for _ in range(4)])

    def forward(self, x):
        B, S, _, H, W = x.shape
        S = S-1
        x0 = x[:, :-1]
        x1 = x[:,  1:]
        x = torch.concat([x0, x1], dim=2)
        x = x.reshape(B*S, 2, H, W)

        if self.encoder == 'ResNet':
            if self.skip_connection:
                feats = self.backbone(x)
                v_raw_list = []
                for i, f in enumerate(feats):
                    vi = F.adaptive_avg_pool2d(f, 1).flatten(1)
                    vi = self.proj_list[i](vi)
                    vi = vi.reshape(B, S, -1)
                    v_raw_list.append(vi)

                if self.seq_att:
                    v_seq_list = [self.seq_block[i](v_raw_list[i]) for i in range(4)]
                    x = v_raw_list[3] + v_seq_list[3] + v_seq_list[2] + v_seq_list[1] + v_seq_list[0]
                else:
                    x = v_raw_list[3] + v_raw_list[2] + v_raw_list[1] + v_raw_list[0]
            else:
                x = self.backbone(x)
                x = self.proj(x)
                x = x.reshape(B, S, -1)

        else:
            if self.skip_connection:
                x = self.backbone.patch_embed(x)
                x = self.backbone._pos_embed(x)
                x = self.backbone.pos_drop(x)
                outs = []
                for i, blk in enumerate(self.backbone.blocks):
                    x = blk(x)
                    if i in self.vit_idx:
                        outs.append(x)
                x = self.backbone.norm(x)

                v_raw_list = []
                for i, xo in enumerate(outs):
                    vi = xo.mean(dim=1) # (Patch+CLS GAP)
                    vi = self.proj_list[i](vi)
                    vi = vi.reshape(B, S, -1)
                    v_raw_list.append(vi)

                if self.seq_att:
                    v_seq_list = [self.seq_block[i](v_raw_list[i]) for i in range(4)]
                    x = v_raw_list[3] + v_seq_list[3] + v_seq_list[2] + v_seq_list[1] + v_seq_list[0]
                else:
                    x = v_raw_list[3] + v_raw_list[2] + v_raw_list[1] + v_raw_list[0]
            else:
                x = self.backbone.forward_features(x)
                x = x.mean(dim=1)
                x = self.proj(x)
                x = x.reshape(B, S, -1)

        return x

class Cross_Att_Block(nn.Module):
    def __init__(self, dim_base, num_heads=8, expansion=4, dropout=0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim_base)
        self.norm_kv = nn.LayerNorm(dim_base)
        self.att = nn.MultiheadAttention(embed_dim=dim_base, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.drop_att = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim_base)
        self.ffn = nn.Sequential(
            nn.Linear(dim_base, dim_base*expansion),
            nn.GELU(),
            nn.Dropout(dropout), 
            nn.Linear(dim_base*expansion, dim_base), 
            nn.Dropout(dropout))

    def forward(self, q, kv):
        hq = self.norm_q(q)
        hkv = self.norm_kv(kv)
        h, _ = self.att(hq, hkv, hkv)
        h = self.drop_att(h)
        q = q + h
        h = self.norm2(q)
        h = self.ffn(h)
        q = q + h

        return q

# windowed Bi-directional Cross-Attention with Mamba
class wBCAM(nn.Module):
    def __init__(self, dim_in=1, dim_base=64, K=16, window=16, n_layers=1, 
                 max_T=128, max_Wn=128, encoder='ViT', img_size=256, 
                 skip_connection=True, pretrained=True, seq_att=True, shape=False):
        super().__init__()
        self.shape = shape
        self.window = window
        self.stride = window//2
        self.n_layers = n_layers

        self.tokens_G = nn.Parameter(torch.randn(1, K, dim_base*8)*1)
        self.encoder = Parallel_Encoder(dim_in=dim_in, dim_base=dim_base, encoder=encoder, img_size=img_size, 
                                        skip_connection=skip_connection, pretrained=pretrained, seq_att=seq_att)

        self.block_L2G = nn.ModuleList([Cross_Att_Block(dim_base=dim_base*8, num_heads=8, expansion=4) for _ in range(n_layers)])
        self.block_G2L = nn.ModuleList([Cross_Att_Block(dim_base=dim_base*8, num_heads=8, expansion=4) for _ in range(n_layers)])

        self.norm_mamba = nn.ModuleList([nn.LayerNorm(dim_base*8) for _ in range(n_layers)])
        self.mamba = nn.ModuleList([Mamba(d_model=dim_base*8, layer_idx=i) for i in range(n_layers)])

        self.norm_G = nn.LayerNorm(dim_base*8)
        self.head_rel = nn.Linear(dim_base*8, 6)
        self.head_abs = nn.Linear(dim_base*8, 6)
        self.head_fin = nn.Linear(dim_base*8, 6)
        self.gate_K = nn.Linear(dim_base*8, 1)
        self.gate_W = nn.Linear(6, 1)

        self.pos_L = nn.Parameter(torch.randn(1, max_T, dim_base*8)*0.02)
        self.pos_W = nn.Parameter(torch.randn(1, max_Wn, 1, dim_base*8)*0.02)

    def forward(self, x):
        B, S, _, H, W = x.shape
        S = S-1

        tokens_L = self.encoder(x)
        B, T, C = tokens_L.shape
        tokens_L = tokens_L + self.pos_L[:, :T]

        printt(f'{"tokens_L":<40}: {tokens_L.shape}', self.shape)
        printt(f'{"self.tokens_G":<40}: {self.tokens_G.shape}', self.shape)
        printt(f'{"--"*40}', self.shape)

        tokens_G = self.tokens_G.expand(B, -1, -1)
        K = tokens_G.shape[1]

        tokens_L_out = torch.zeros_like(tokens_L)
        count = torch.zeros(B, T, 1, device=tokens_L.device, dtype=tokens_L.dtype)

        Wn = (T + self.stride - 1) // self.stride
        inference_params = InferenceParams(max_seqlen=Wn, max_batch_size=B*K)

        for i in range(self.n_layers):
            inference_params.key_value_memory_dict[i] = self.mamba[i].allocate_inference_cache(batch_size=B*K, max_seqlen=Wn, dtype=tokens_L.dtype)

        list_tokens_G = []
        start = 0
        while start < T:
            end = min(start + self.window, T)
            Lw = tokens_L[:, start:end]

            for i in range(self.n_layers):
                tokens_G = self.block_L2G[i](tokens_G, Lw)

                G_step = tokens_G.reshape(B*K, 1, C)
                G_step = self.mamba[i](self.norm_mamba[i](G_step), inference_params=inference_params)
                tokens_G = G_step[:, 0].reshape(B, K, C)

                Lw = self.block_G2L[i](Lw, tokens_G)

            inference_params.seqlen_offset += 1
            list_tokens_G.append(tokens_G)

            tokens_L_out[:, start:end] += Lw
            count[:, start:end] += 1
            start = start + self.stride

        tokens_L = tokens_L_out / count

        tokens_G_steps = torch.stack(list_tokens_G, dim=1)
        tokens_G_steps = self.norm_G(tokens_G_steps)
        # tokens_G_steps = tokens_G_steps + self.pos_W[:, :tokens_G_steps.shape[1]]

        y_rel = self.head_rel(tokens_L)

        Wn = tokens_G_steps.shape[1]
        tokens_G_steps_ = tokens_G_steps.reshape(B*Wn, K, C)

        w_abs = self.gate_K(tokens_G_steps_)
        w_abs = torch.softmax(w_abs, dim=1)
        y_abs_k = self.head_abs(tokens_G_steps_)
        y_abs = (w_abs * y_abs_k).sum(dim=1)
        y_abs = y_abs.reshape(B, Wn, 6)

        w_fin = self.gate_K(tokens_G_steps_)
        w_fin = torch.softmax(w_fin, dim=1)
        y_fin_k = self.head_fin(tokens_G_steps_)
        y_fin = (w_fin * y_fin_k).sum(dim=1)
        y_fin = y_fin.reshape(B, Wn, 6)
        
        w_win = self.gate_W(y_fin)
        w_win = torch.softmax(w_win, dim=1)
        y_fin = (w_win * y_fin).sum(dim=1, keepdim=True)

        printt(f'{"tokens_L":<40}: {tokens_L.shape}', self.shape)
        printt(f'{"tokens_G_steps":<40}: {tokens_G_steps.shape}', self.shape)
        printt(f'{"--"*40}', self.shape)

        printt(f'{"y_rel":<40}: {y_rel.shape}', self.shape)
        printt(f'{"y_abs":<40}: {y_abs.shape}', self.shape)
        printt(f'{"y_fin":<40}: {y_fin.shape}', self.shape)

        return y_rel, y_abs, y_fin, tokens_G_steps