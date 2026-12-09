import torch
import torch.nn as nn
from src.utils.embedding_conv_patch_xatt_project import HybridPatchEmbedding3D
from src.utils.positional_encoding_spatiotemporal_li_slice import PositionalEncoding_SLin_TSlice
from src.utils.positional_encoding_spatiotemporal_bilinear import PositionalEncoding_STBilinear
from src.utils.transformer_encoder_axialattention_3dspacetime_lora import EncoderBlock
from src.utils.simple_decoder import SimpleDecoder

import numpy as np


class ViT3DRegression(nn.Module):
    def __init__(self,
                 patch_size,
                 dim, depth,
                 heads, heads_xa, mlp_dim,
                 max_components = 3,
                 conv_filter = 32,
                 max_ar = 5,
                 max_patches = 512,
                 max_fields = 3,
                 dropout = 0.1,
                 emb_dropout = 0.1,
                 lora_r_attn = 0,
                 lora_r_mlp = 0,
                 lora_alpha = None,
                 lora_p = 0.0,
                 model_size = 'Ti',
                 activated_ar1k = False,
                 verbose = False):
        super().__init__()
        
        # patch_size to be int or tuple
        if isinstance(patch_size, (tuple, list)):
            pD, pH, pW = patch_size
        else:
            pD = pH = pW = patch_size
               
        self.patch_size = (pD, pH, pW)
        self.max_ar      = max_ar
        self.max_components  = max_components
        self.max_patches = max_patches
        self.max_fields = max_fields
        max_patch_vol = pW**3
        max_decoder_out_ch = max_fields * max_components * max_patch_vol
        
        # Patch embedding on conv layers
        self.patch_embedding = HybridPatchEmbedding3D(patch_size=self.patch_size,
                               max_components = max_components,
                               conv_filter=conv_filter,
                               embed_dim=dim, heads_xa=heads_xa, verbose=verbose)

        # Positional embedding (time slices, spatial linear interpolation)
        if model_size == 'L' and max_ar > 1:
            self.pos_encoding = PositionalEncoding_STBilinear(max_ar = self.max_ar,
                                max_patches = self.max_patches, dim = dim, 
                                emb_dropout = emb_dropout)
        
        else:
            self.pos_encoding = PositionalEncoding_SLin_TSlice(max_ar = self.max_ar,
                                max_patches = self.max_patches, dim = dim, 
                                emb_dropout = emb_dropout)
            
        self.dropout   = nn.Dropout(emb_dropout)

        # Transformer backbone with correct grid
        self.transformer_blocks = nn.ModuleList([
                                  EncoderBlock(dim, heads, mlp_dim, dropout,
                                               lora_r_attn = lora_r_attn, # PRETRAIN: keep 0 (dormant)
                                               lora_r_mlp = lora_r_mlp, # PRETRAIN: keep 0 (dormant)
                                               lora_alpha = lora_alpha, # PRETRAIN: keep None
                                               lora_p = lora_p,         # PRETRAIN: dropout
                                               activated_ar1k = activated_ar1k)         
                                  for _ in range(depth)
                                  ])
        
        # Decoder back to fields*components*patch_vol
        self.decoder = SimpleDecoder(dim, max_decoder_out_ch)

        # Final Linear layer to average over patch
        self.learn_to_average = False

    def get_patch_info(self, volume):
        D, H, W = volume
        (pD, pH, pW) = self.patch_size
        # if any axis size == 1, use patch size 1 on that axis;
        # otherwise keep the original hyperparam
        pD = 1 if D == 1 else pD
        pH = 1 if H == 1 else pH
        pW = 1 if W == 1 else pW
        patch_sizes = (pD, pH, pW)
        
        # ensure divisibility per axis
        assert D % pD == 0 and H % pH == 0 and W % pW == 0, \
               "Each axis must be divisible by its patch_size"
               
        D_patches = D // pD
        H_patches = H // pH
        W_patches = W // pW
        n_patches = (D_patches, H_patches, W_patches)
        return patch_sizes, n_patches
 
    def add_gfm_average(self):
        print(f" + Add a Linear layer to reshape GFM predictions ({self.patch_size} on {next(self.decoder.parameters()).device})")
        self.learn_to_average = True
        self.gfm_average = nn.Linear(self.patch_size[0],1).to(next(self.decoder.parameters()).device)
        nn.init.constant_(self.gfm_average.weight, 1.0/self.patch_size[0])
        nn.init.constant_(self.gfm_average.bias, 0.0)

    def reshape_data(self, outputs, vol):
        num_queries_p = (vol[0,0,4,0,:,0] == 1).sum().item()
        num_queries = num_queries_p / self.patch_size[0]
        # only query points => [:num_queries_p]
        # no flags => [0:4]
        original_shape = outputs.shape
        if outputs.shape[2] > 1:
            # also, removing mu = (Fx,Fy,Fz, mass)
            # and only keeping (x,y,z, sdf)
            outputs = outputs[:,0:4,0,:num_queries_p,:,:]
        else:
            outputs = outputs[:,0:4,0,:num_queries_p,:,:]
        if self.patch_size[0] > 1:
            batched_shape = list(outputs.shape)
            if self.learn_to_average:
                print(f" + average over patch using learned Linear weights with original shape {outputs.shape} and {num_queries_p} query points")
                #with np.printoptions(formatter={'float': '{:0.2e}'.format}):
                #    for i in range(25):
                #        for j in range(outputs.shape[1]):
                #            print(f"{outputs[0,j,i,0,0].item()} ",end="")
                #        print("")
                # permute D of [N, C, D, W, H] to end  (e.g., [32, 4, 12000, 1, 1] -> [32, 4, 1, 1, 12000])
                permuted_outputs = outputs.permute(0, 1, 3, 4, 2)
                permuted_shape = list(permuted_outputs.shape)
                # split D into patch-by-1 (e.g. (e.g., [32, 4, 1, 1, 12000] -> [32, 4, 1, 1, 1500, 8])
                batched_outputs = permuted_outputs.reshape(*permuted_shape[:-1], -1, self.patch_size[0])
                # apply Linear-layer to average over the patch (e.g., [32, 4, 1, 1, 1500, 8] -> [32, 4, 1, 1, 1500, 1])
                average_outputs = self.gfm_average(batched_outputs)
                # remove the last dimension (e.g. [32, 4, 1, 1, 1500, 1] -> [32, 4, 1, 1, 1500]))
                average_outputs = average_outputs.squeeze(-1)
                # permute back (e.g., [32, 4, 1, 1, 1500] -> [32, 4, 1500, 1, 1])
                outputs = average_outputs.permute(0, 1, 4, 2, 3)
                #with np.printoptions(formatter={'float': '{:0.2e}'.format}):
                #    print(f" {self.gfm_average}")
                #    print(f"\n  -- >{self.gfm_average.weight}\n")
                #    print(f"\n  -- >{self.gfm_average.bias}\n")
                #    for i in range(5):
                #        for j in range(outputs.shape[1]):
                #            print(f"{outputs[0,j,i,0,0].item()} ",end="")
                #        print("")
            else:
                print(f" + average over patch with original shape {outputs.shape} and {num_queries_p} query points")
                # average over patch
                batched_shape[2] = batched_shape[2] // self.patch_size[0]
                batched_shape.insert(3, self.patch_size[0])
                #with np.printoptions(formatter={'float': '{:0.2e}'.format}):
                #    print(f"\n  ** >\n{outputs[0,:, 0:10, 0,0]}\n")
                batched_outputs = outputs.view(*batched_shape)
                outputs = batched_outputs.mean(dim=3)
        #with np.printoptions(formatter={'float': '{:0.2e}'.format}):
        #    print(f"\n     >\n{outputs[0,:, 0:10, 0,0]}\n")
        print(f"   ---> keeping only {num_queries} query points => {outputs.shape}")
        return outputs

    def forward(self, vol):
        # vol: (B, t, F, C, D, H, W)
        B, t, F, C, D, H, W = vol.shape
        #print(f"[ViT] input vol shape: {vol.shape}")
        
        #assert C == self.components, "expected C equal to your model’s components"
        
        # 1) patch-embed → (B, t, n, dim)
        x = self.patch_embedding(vol)
        enc = x # save encoder output
        #print(f"[ViT] patch embedding: {x.shape}")

        # 2) add time-slice pos-emb
        x = x + self.pos_encoding(x)  # (1, t, n, dim)
        #print(f"[ViT] after pos embedding: {x.shape}")
        x = self.dropout(x)

        # 3) transformer → (B, t, n, dim)
        ''' Adapt transformer to new grid (axial attentions) '''
        (pD, pH, pW), (D_patches, H_patches, W_patches) = self.get_patch_info((D, H, W))
        grid_size = (D_patches, H_patches, W_patches)
        patch_vol = pD * pH * pW
        for blk in self.transformer_blocks:
            x = blk(x, grid_size)
        z = x   # save transformer output
        # print(f"[ViT] after transformer: {x.shape}")
        
        # 4) decode → (B, t, n, out_ch*patch³)
        x = self.decoder(x, F, C, patch_vol)
        # print(f"[ViT] after decoder: {x.shape}")
        #print(f"decoder:{self.decoder} {self.decoder.linear.weight}")

        # 5) Reshape into component + field volume
        b, t, n, cpd = x.shape
        assert cpd == F * C * patch_vol, \
                f"expected {F*C*patch_vol}, got {cpd}"

        x_last = x[:, -1, :, :]
        
        # (b, n, fields, components, pD, pH, pW)
        x_last = x_last.view(b, n, F, C, pD, pH, pW)
        
        # reshape to patch grid
        x_last = x_last.reshape(b, D_patches, H_patches, W_patches, F, C, pD, pH, pW)
        #print(f"[ViT] Reshape to patch grid: {x_last.shape}")
        
        # reorder to (B, fields, components, D_p, p, H_p, p, W_p, p)
        x_last = x_last.permute(0, 4, 5, 1, 6, 2, 7, 3, 8).contiguous()
        
        # final reshape to (B, fields, components, D, H, W)
        x_last = x_last.view(b, F, C, D, H, W)
        
        if self.learn_to_average:
            # average over the patch
            x_last = self.reshape_data(x_last, vol)

        # print(f"forward: [ViT] Final shape: {enc.shape} {z.shape} {x_last.shape}")
        return enc, z, x_last
