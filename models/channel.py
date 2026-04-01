import torch
import torch.nn as nn

class AWGNChannel(nn.Module):
    """
    基础的高斯白噪声信道
    """
    def __init__(self):
        super(AWGNChannel, self).__init__()

    def forward(self, x, snr_db):
        # 1. 计算信号功率
        signal_power = torch.mean(x ** 2)
        
        if isinstance(snr_db, torch.Tensor):
            snr_db = snr_db.to(x.device)
            
        # 2. 计算噪声功率
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        noise_std = torch.sqrt(noise_power)
        
        # 3. 加噪声
        noise = torch.randn_like(x) * noise_std
        return x + noise

class RayleighChannel(nn.Module):
    """
    瑞利衰落信道 (Rayleigh Fading Channel)
    包含：衰落 + AWGN + 完美CSI均衡
    """
    def __init__(self):
        super(RayleighChannel, self).__init__()

    def forward(self, x, snr_db):
        """
        x: [Batch, Sequence, Dim]
        """
        device = x.device
        batch, seq, dim = x.shape
        
        # --- 1. 生成瑞利衰落系数 H ---
        # 瑞利分布 H = sqrt(X^2 + Y^2), 其中 X,Y ~ N(0, 1/2)
        # 除以 sqrt(2) 是为了让 E[H^2] = 1 (功率归一化)
        h_real = torch.randn(batch, seq, dim, device=device)
        h_imag = torch.randn(batch, seq, dim, device=device)
        h = torch.sqrt(h_real**2 + h_imag**2) / 1.4142
        
        # --- 2. 通过信道 (乘性干扰) ---
        x_faded = x * h
        
        # --- 3. 叠加噪声 (AWGN) ---
        # 基于发射信号功率计算噪声
        signal_power = torch.mean(x ** 2)
        
        if isinstance(snr_db, torch.Tensor):
            snr_db = snr_db.to(device)
            
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        noise_std = torch.sqrt(noise_power)
        
        noise = torch.randn_like(x) * noise_std
        
        y = x_faded + noise
        
        # --- 4. 完美 CSI 均衡 (Zero-Forcing) ---
        # x_hat = y / (h + epsilon)
        x_hat = y / (h + 1e-5)
        
        return x_hat