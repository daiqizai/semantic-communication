import torch
import torch.nn as nn
from .channel import AWGNChannel, RayleighChannel 

class SemanticTransmitter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_dim = cfg.embed_dim
        
        # --- 升级点 1：Convolutional Stem ---
        # 使用重叠卷积替代简单的 Patch切块，消除网格伪影
        # 96x96 -> 24x24 (下采样 4 倍)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, cfg.embed_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(cfg.embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg.embed_dim // 2, cfg.embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(cfg.embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # 估算 Feature Map 大小 (96 // 4 = 24)
        fmap_size = cfg.img_size // 4
        self.num_patches = fmap_size ** 2
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, cfg.embed_dim))
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=cfg.embed_dim, nhead=cfg.num_heads, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
        
        # JSCC 压缩
        self.to_channel = nn.Linear(cfg.embed_dim, cfg.channel_dim)
    def power_normalize(self, x):
        """
        将每个样本的平均发射功率归一化到 1
        x shape: (B, N, C)
        归一化后满足: (1 / (N*C)) * sum(x_i^2) = 1 对每个样本成立
        """
        flat = x.reshape(x.shape[0], -1)                       # (B, N*C)
        power = torch.mean(flat ** 2, dim=-1, keepdim=True)     # (B, 1)
        normalized = flat / (torch.sqrt(power) + 1e-8)          # (B, N*C)
        return normalized.reshape(x.shape)                      # (B, N, C)
    def forward(self, x):
        # 1. Conv Stem
        x = self.conv_stem(x)       # [B, 128, 24, 24]
        x = x.flatten(2).transpose(1, 2) # [B, 576, 128]
        
        # 2. Pos Embed (简单的尺寸匹配)
        if x.shape[1] == self.pos_embed.shape[1]:
            x = x + self.pos_embed
            
        # 3. Transformer
        features = self.transformer(x)
        
        # 4. Channel Mapping & Power Norm
        symbols = self.to_channel(features)
                # ======== 改动 3：替换调用 ========
        # 原来: symbols = self.power_norm(symbols)
        symbols = self.power_normalize(symbols)

        return symbols
        return symbols

class SemanticReceiver(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_dim = cfg.embed_dim
        
        # JSCC De-mapping
        self.from_channel = nn.Linear(cfg.channel_dim, cfg.embed_dim)
        
        # Pos Embed for Decoder
        fmap_size = cfg.img_size // 4
        self.pos_embed = nn.Parameter(torch.zeros(1, fmap_size**2, cfg.embed_dim))
        
        # Transformer Decoder
        decoder_layer = nn.TransformerEncoderLayer(d_model=cfg.embed_dim, nhead=cfg.num_heads, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=cfg.num_layers)
        
        # --- 升级点 2：PixelShuffle 上采样 ---
        # 从 24x24 恢复到 96x96
        self.upsample = nn.Sequential(
            # Stage 1: 24 -> 48
            nn.ConvTranspose2d(cfg.embed_dim, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Stage 2: 48 -> 96
            nn.ConvTranspose2d(64, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid() # 输出归一化到 [0, 1]
        )

    def forward(self, symbols):
        # 1. Recover
        x = self.from_channel(symbols)
        if x.shape[1] == self.pos_embed.shape[1]:
            x = x + self.pos_embed
            
        # 2. Transformer
        x = self.transformer(x)
        
        # 3. Reshape [B, N, C] -> [B, C, H, W]
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        
        # 4. Upsample
        img = self.upsample(x)
        return img


# ... SemanticTransmitter 和 SemanticReceiver 不变 ...

class ViT_JSCC_System(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.transmitter = SemanticTransmitter(cfg)
        
        # 【修改点】切换信道模型
        # 你可以做个开关，或者直接在这里硬编码
        # self.channel = AWGNChannel() 
        self.channel = RayleighChannel() # <--- 换成这个
        
        self.receiver = SemanticReceiver(cfg)

    def forward(self, x, snr_db):
        symbols = self.transmitter(x)
        noisy_symbols = self.channel(symbols, snr_db)
        recon_img = self.receiver(noisy_symbols)
        return recon_img