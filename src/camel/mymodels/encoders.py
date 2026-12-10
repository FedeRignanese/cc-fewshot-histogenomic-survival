#encodrs.py

# NEW:
# MLP.layer_blocks() (any parameterised layer, so LoRA-wrapped layers keep their depth), MILEncoder.
# layer_blocks() (+17 lines, no behaviour change)

import torch
from torch import nn
import math
from typing import Optional, Any, Tuple, Union



class HighwayNet(nn.Module):
    """Encoder for RNAseq"""

    def __init__(self, dim, num_layers, f=torch.relu):
        super(HighwayNet, self).__init__()

        self.num_layers = num_layers
        self.linear = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.gate = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.f = f
        # initialize the gate bias to negative values (e.g. -1 or -2) so the network initially favors 
        # carrying the input (1 - gate) early in training
        # for g in self.gate:
        #     g.bias.data.fill_(-1.0)

    def forward(self, x):
        for layer in range(self.num_layers):
            gate = torch.sigmoid(self.gate[layer](x))
            nonlinear = self.f(self.linear[layer](x))
            #linear = self.linear[layer](x)
            x = gate * nonlinear + (1 - gate) * x
        return x



class MILEncoder(nn.Module):
    """Encoder for WSI using CLAM-MIL model from MIL-Lab."""
    def __init__(self, 
                 mil_name:str = 'clam.base.conch.none',
                 num_classes:int = None,
                 mil_pretrained:bool = False,       
                 freeze_backbone:bool = False):
        
        super(MILEncoder, self).__init__()
        
        # MIL-Lab
        from src.builder import create_model  
        
        self.mil_model = create_model(
            mil_name, 
            num_classes=num_classes,
            from_pretrained=mil_pretrained)
        
        if freeze_backbone:
            self.freeze()

        #self.out_dim = self._infer_output_dim()
    
    @property
    def backbone(self) -> nn.Module:
        return self.mil_model
    
    @ property
    def output_dim(self) -> int:
        return self.mil_model.model.embed_dim
    

    def freeze(self) -> None:
        for p in self.mil_model.parameters():
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.mil_model.parameters():
            p.requires_grad = True

    def layer_blocks(self):
        """
        Top-level blocks of the MIL core in forward order (used for layer-wise LR decay),
        e.g. ABMIL -> [patch_embed, global_attn]. The MIL classifier is excluded: CAMEL only
        uses `slide_feats`, so the classifier never receives gradients.
        """
        core = getattr(self.mil_model, "model", self.mil_model)
        prefix = "mil_model.model." if core is not self.mil_model else "mil_model."
        return [(prefix + n, m) for n, m in core.named_children()
                if n != "classifier" and next(m.parameters(), None) is not None]

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(
        self,
        x: torch.Tensor,
        loss_fn: Optional[Any] = None,
        label: Optional[torch.Tensor] = None,
        attn_mask=None,
        return_attn: bool = False,              # (optional) to get patch weights
        return_slide_feats: bool = False,       # <-- this returns the slide-level representation before the head
        
    ) -> Union[torch.Tensor, Tuple]:
        
        return self.mil_model(x, loss_fn, label, attn_mask, return_attn, return_slide_feats)




class AutoEncoder(nn.Module):
    
    def __init__(self, input_dim, hidden_sizes, latent_dim=None, activation='relu', dropout=0.0, weight_init='xavier_normal'):
        
        super(AutoEncoder, self).__init__()
        self.input_dim = input_dim
        self.hidden_sizes = hidden_sizes
        self.latent_dim = latent_dim

        self.encoder = None
        self.decoder = None

    def _build_model(self, encoder:bool=True) -> None:
        """
        Builds the neural network architecture based on the provided layer sizes.
        """
        layers = []
        in_dim = self.input_dim
        act = self._get_activation
        drop = self._dropout_layer

        if self.layer_sizes: 
            for size in self.layer_sizes:
                layers.append(nn.Linear(in_dim, size))
                layers.append(act())
                layers.append(drop())
                in_dim = size
            if encoder:
                self.encoder = nn.Sequential(*layers)
            else:
                self.decoder = nn.Sequential(*(layers.reverse()))
        else:
            raise ValueError("AutoEncoder requires non-empty layer_sizes to build encoder and decoder.")

        if self.out_dim is not None:
            self.pred_head = nn.Linear(in_dim, self.out_dim)  # final prediction layer

    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return z, recon
        

class MLP(nn.Module):
    """
    MLP used as encoder for high-dimensional RNA vectors and as prediction head.
    If activation='selu', uses AlphaDropout and (optionally) LeCun init for self-normalization.
    """
    def __init__(self, 
                 in_dim: int,
                 layer_sizes: list = [1024, 512, 256],
                 out_dim: int = None,                     # If None, no prediction head but just encoder
                 activation: str = None,                # 'relu' | 'gelu' | 'selu' | 'leaky_relu' | 'elu' | 'tanh'
                 dropout: float = 0.5,                    # if selu -> AlphaDropout is used
                 weight_init: str = 'xavier_normal',      # 'lecun' recommended with selu
                 return_embeds: bool = True):
        super(MLP, self).__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.layer_sizes = list(layer_sizes)
        self.activation = activation.lower() if activation else None
        self.dropout = float(dropout) if dropout else None
        self.weight_init = weight_init.lower() if weight_init is not None else None
        self.return_embeds = return_embeds
        
        # build self.encoder and self.pred_head
        self.pred_head = None
        self._build_model()

        # weight init (LeCun for SELU, otherwise chosen method)
        if self.weight_init is not None:
            self.encoder.apply(lambda m: self._init_weights(m, method=self.weight_init))
            if self.out_dim is not None:
                self.pred_head.apply(lambda m: self._init_weights(m, method=self.weight_init))

    @property
    def output_dim(self) -> int:
        if self.out_dim is not None:
            return self.out_dim
        return self.layer_sizes[-1] if self.layer_sizes else self.in_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
    
    def predict(self, z: torch.Tensor) -> torch.Tensor:
        if self.pred_head is None:
            raise RuntimeError("No prediction head (out_dim=None).")
        return self.pred_head(z)
    
    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        z = self.encode(x)
        if self.pred_head is None:
            return z
        logits = self.predict(z)
        if self.return_embeds:
            return z, logits
        return logits


    def layer_blocks(self):
        """Parameterised layers (Linear, or LoRA-wrapped Linear) in forward order (used for layer-wise LR decay)."""
        blocks = [(f"encoder.{i}", m) for i, m in enumerate(self.encoder) if next(m.parameters(), None) is not None] \
            if isinstance(self.encoder, nn.Sequential) else []
        if self.pred_head is not None:
            blocks.append(("pred_head", self.pred_head))
        return blocks

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -- internals --

    def _get_activation(self) -> nn.Module:
        if self.activation is not None:
            a = self.activation
            if a == 'relu':
                return nn.ReLU(inplace=True)
            if a == 'gelu':
                return nn.GELU()
            if a == 'selu':
                return nn.SELU(inplace=True)
            if a == 'leaky_relu':
                return nn.LeakyReLU(0.01, inplace=True)
            if a == 'elu':
                return nn.ELU(inplace=True)
            if a == 'tanh':
                return nn.Tanh()
            raise ValueError(f"Unknown activation: {self.activation}")
        else:
            return None

    def _dropout_layer(self) -> nn.Module:
        # Use AlphaDropout with SELU to preserve mean/variance
        if self.activation is not None:
            if self.activation == 'selu':
                return nn.AlphaDropout(self.dropout) if self.dropout > 0 else nn.Identity()
            return nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity()

    def _build_model(self) -> None:
        """
        Builds the neural network architecture based on the provided layer sizes.
        """
        layers = []
        in_dim = self.in_dim
        act = self._get_activation
        drop = self._dropout_layer

        if self.layer_sizes: 
            for size in self.layer_sizes:
                layers.append(nn.Linear(in_dim, size))
                layers.append(act())
                layers.append(drop())
                in_dim = size
        
            self.encoder = nn.Sequential(*layers)
        else:
            self.encoder = nn.Identity()
        
        if self.out_dim is not None:
            self.pred_head = nn.Linear(in_dim, self.out_dim)  # final prediction layer
         

    # --- initialisation helpers ---

    def __lecun_init(self, module: nn.Module) -> None:
        """
        LeCun normal init (std = sqrt(1/fan_in)) for Linear/Conv layers.
        """
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            if isinstance(module, nn.Linear):
                fan_in = module.weight.data.size(1)
            else:
                fan_in = nn.init._calculate_correct_fan(module.weight, 'fan_in')
            std = math.sqrt(1.0 / max(fan_in, 1))
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _init_weights(self, m: nn.Module, method: str = "lecun") -> None:
        if isinstance(m, nn.Linear):
            if method == "xavier_uniform":
                nn.init.xavier_uniform_(m.weight)
            elif method == "xavier_normal":
                nn.init.xavier_normal_(m.weight)
            elif method == "kaiming_uniform":
                nn.init.kaiming_uniform_(m.weight, nonlinearity="leaky_relu")
            elif method == "kaiming_normal":
                nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            elif method == "orthogonal":
                nn.init.orthogonal_(m.weight)
            elif method == "uniform":
                nn.init.uniform_(m.weight, -0.1, 0.1)
            elif method == "normal":
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif method == "lecun":
                self.__lecun_init(m)
            else:
                raise ValueError(f"Unknown initialization method: {method}")
            if m.bias is not None:
                m.bias.data.fill_(0.01)
