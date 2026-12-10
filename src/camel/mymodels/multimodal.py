import torch
import torch.nn as nn
from typing import Optional, List

from camel.mymodels.encoders import MLP



class MMSNet(nn.Module):
    """MultiModal Survival Network.
    RNA + WSI encoders with a survival prediction head and pluggable fusion.

    Fusion modes:
      - 'concat'        : [h_rna ; h_wsi]
      - 'tensor_fusion' : vec( [1 ; h_rna] ⊗ [1 ; h_wsi] )  (a.k.a. TFN)
    """

    def __init__(self, 
                 # Encoders 
                 rna_encoder: nn.Module = None, 
                 wsi_encoder: nn.Module = None, 
                 # Fusion method
                 fusion:str = 'concat',
                 # Prediction head params
                 head_layer_sizes: Optional[List[int]] = None,
                 head_out_dim:int = 1,
                 head_activation:str = 'relu',
                 head_dropout:float = 0.0,
                 head_weight_init:str = 'xavier_normal'

                 ):
        
        super(MMSNet, self).__init__()
        
        if rna_encoder is None and wsi_encoder is None:
            raise ValueError("At least one of rna_encoder or wsi_encoder must be provided.")

        self.rna_encoder = rna_encoder
        self.wsi_encoder = wsi_encoder
        self.has_rna = rna_encoder is not None
        self.has_wsi = wsi_encoder is not None

        # Modality specific dimensions in output after encoder
        self._get_output_dim_by_modality()
        
        # if multimodal → use fusion
        self._set_fusion_info(fusion)
        
        # Prediction head params
        self.head_layer_sizes = [512] if head_layer_sizes is None else head_layer_sizes
        self.head_activation = head_activation
        self.head_out_dim = head_out_dim
        self.head_dropout = head_dropout
        self.head_weight_init = head_weight_init
        self._init_pred_head()

    def _set_fusion_info(self, fusion):
        if self.has_rna and self.has_wsi:
            # Fusion method
            self.fusion = fusion.lower()
            if self.fusion not in {"concat", "tensor_fusion", "tfn"}:
                raise ValueError(f"Unsupported fusion='{fusion}'. Use 'concat' or 'tensor_fusion'.")
            # Output dimension after fusion
            self.fused_dim = self._get_fused_dim(self.d_rna, self.d_wsi, self.fusion)
            # Optional sanity check for TFN blowup
            if self.fused_dim > 131072:  # 128k features; adjust to taste
                raise ValueError(
                    f"Fused dimension is very large ({self.fused_dim}). "
                    "Consider using 'concat' or a low-rank fusion."
                )
        else:
            # single-modality → no fusion, just use that dim
            self.fusion = None
            self.fused_dim = self.d_rna or self.d_wsi

    def _get_output_dim_by_modality(self):
        self.d_rna = 0
        self.d_wsi = 0
        if self.has_rna:
            if not hasattr(self.rna_encoder, "output_dim"):
                raise AttributeError("rna_encoder must define `output_dim`.")
            self.d_rna = int(self.rna_encoder.output_dim)
        if self.has_wsi:
            if not hasattr(self.wsi_encoder, "output_dim"):
                raise AttributeError("wsi_encoder must define `output_dim`.")
            self.d_wsi = int(self.wsi_encoder.output_dim)


    def _init_pred_head(self)-> None: 
        # Survivakl prediction head using fused features
        self.surv_head = MLP(in_dim=self.fused_dim,
                             layer_sizes=self.head_layer_sizes,
                             out_dim=self.head_out_dim,
                             activation=self.head_activation,
                             dropout=self.head_dropout,
                             weight_init=self.head_weight_init,
                             return_embeds=False)
        
    

    @staticmethod
    def _get_fused_dim(d_rna: int, d_wsi: int, fusion: str = "concat") -> int:
        """Utility to compute the expected input dim for surv_head given encoder output dims."""
        fusion = fusion.lower()
        if fusion == "concat":
            return d_rna + d_wsi
        if fusion in {"tensor_fusion", "tfn"}:
            # vec( [1;h_rna] ⊗ [1;h_wsi] )
            return (d_rna + 1) * (d_wsi + 1)
        raise ValueError(f"Unsupported fusion='{fusion}'.")


    def encode_rna(self, x_rna):
        return self.rna_encoder(x_rna)              # shape: [B, d_rna]
    


    def encode_wsi(self, 
                   x_wsi, 
                   loss_fn: nn.Module = None, 
                   label: torch.LongTensor = None, 
                   attn_mask=None, 
                   return_wsi_attention:bool=False, 
                   return_slide_feats:bool=False):
        
        wsi_res_dict, wsi_log_dict = self.wsi_encoder(x_wsi, 
                                                      loss_fn, 
                                                      label, 
                                                      attn_mask, 
                                                      return_wsi_attention, 
                                                      return_slide_feats)    # shape: [B, d_wsi]
        return wsi_res_dict, wsi_log_dict
    


    def fuse_modalities(
        self,
        rna_feat: Optional[torch.Tensor],
        wsi_feat: Optional[torch.Tensor],
        method: Optional[str] = None,
    ) -> torch.Tensor:
        """Fuse the two modality feature tensors according to the selected method."""
        
        # single-modality cases → no fusion
        if self.has_rna and not self.has_wsi:
            return rna_feat
        if self.has_wsi and not self.has_rna:
            return wsi_feat
        
        # both present → apply chosen fusion
        method = (method or self.fusion).lower()
        if method == "concat":
            # [B, d_rna + d_wsi]
            return torch.cat((rna_feat, wsi_feat), dim=1)
        elif method in {"tensor_fusion", "tfn"}:
            # Classic Tensor Fusion (Zadeh et al., 2017): augment with 1 then outer product, then flatten.
            # Shapes: rna_aug=[B, d_rna+1], wsi_aug=[B, d_wsi+1], outer=[B, d_rna+1, d_wsi+1]
            B = rna_feat.size(0)
            ones_r = torch.ones(B, 1, dtype=rna_feat.dtype, device=rna_feat.device)
            ones_w = torch.ones(B, 1, dtype=wsi_feat.dtype, device=wsi_feat.device)
            rna_aug = torch.cat([ones_r, rna_feat], dim=1)
            wsi_aug = torch.cat([ones_w, wsi_feat], dim=1)
            # Efficient batch outer product: einsum over batch
            outer = torch.einsum("bi,bj->bij", rna_aug, wsi_aug)  # [B, d_rna+1, d_wsi+1]
            fused = outer.reshape(B, -1)                          # [B, (d_rna+1)*(d_wsi+1)]
            return fused
        else:
            raise ValueError(f"Unsupported fusion='{method}'.")



    def predict_survival(self, rna_feat: torch.Tensor, wsi_feat: torch.Tensor) -> torch.Tensor:
        fused = self.fuse_modalities(rna_feat, wsi_feat)
        logits = self.surv_head(fused)
        return logits
    


    def forward(
        self,
        x_rna: Optional[torch.Tensor] = None,
        x_wsi: Optional[torch.Tensor] = None,
        return_embeds: bool = True):

        rna_feat = None
        wsi_feat = None

        # ------ Ecnode Features ----------
        if self.has_rna:
            if x_rna is None:
                raise ValueError("x_rna must be provided because rna_encoder is set.")
            rna_feat = self.encode_rna(x_rna)
        
        if self.has_wsi:
            if x_wsi is None:
                raise ValueError("x_wsi must be provided because wsi_encoder is set.")
            _, wsi_log_dict = self.encode_wsi(
                x_wsi,
                loss_fn=None,
                label=None,
                attn_mask=None,
                return_wsi_attention=True,
                return_slide_feats=True,
            )
            if "slide_feats" not in wsi_log_dict:
                raise KeyError(f"MIL encoder did not return 'slide_feats'. Got keys: {list(wsi_log_dict.keys())}")
            
            wsi_feat = wsi_log_dict["slide_feats"]

        logits = self.predict_survival(rna_feat, wsi_feat)
        if not return_embeds:
            return logits

        embeds = {}
        if rna_feat is not None:
            embeds["rna"] = rna_feat
        if wsi_feat is not None:
            embeds["wsi"] = wsi_feat
        
        return logits, embeds  
    
     
    

