import torch
import os

class Config:
    # --- 1. 服务器路径规范 ---
    # 自动获取当前 Linux 用户名 (liulu 或 zhangluoning)
    username = os.getenv('USER') 
    # 数据集存放位置：严格遵守规范存放在 /data2
    data_root = f'/data2/liulu/semantic_comm/data'
    
    # --- 2. 性能爆发配置 (针对 24GB 显存) ---
    dataset_name = 'STL10'
    img_size = 96
    
    # 【关键】从 16 提升到 128。
    # 24G 显存足以吞下，这将显著稳定梯度，提升收敛效果！
    batch_size = 128  
    
    # 服务器 CPU 核多，设为 8 加快数据读取
    num_workers = 8   
    
    # --- 3. 模型与通信配置 ---
    # 下采样倍率 (96 -> 24)
    patch_size = 4
    embed_dim = 128
    num_heads = 4
    num_layers = 4
    
    # 信道带宽瓶颈：256 (你可以尝试改小到 128 来挑战极限)
    channel_dim = 256 
    
    # --- 4. 训练配置 ---
    epochs = 100
    lr = 1e-4
    weight_decay = 1e-4
    
    train_snr_min = 0
    train_snr_max = 20
    test_snr = 10
    
    # 自动检测 CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def __init__(self):
        # 自动创建数据目录和模型保存目录
        os.makedirs(self.data_root, exist_ok=True)
        os.makedirs(os.path.join(self.data_root, 'checkpoints'), exist_ok=True)