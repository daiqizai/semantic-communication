import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os
import numpy as np
import argparse
import torch.cuda.amp as amp # 混合精度
from pytorch_msssim import SSIM # pip install pytorch-msssim
import lpips # pip install lpips

from config import Config
from models.transceiver import ViT_JSCC_System
# 注意：Level 2 不再需要手写的 models.loss.VGGPerceptualLoss，直接用 lpips 库

def parse_args():
    parser = argparse.ArgumentParser(description="ViT-JSCC Training with LPIPS Optimization")
    parser.add_argument('--semantic', action='store_true', help='Enable Level 2 Semantic Loss (LPIPS)')
    
    # --- 关键权重配置 (方案二：LPIPS 直优策略) ---
    # 1. MSE 保底，防止颜色飘移
    parser.add_argument('--w_mse', type=float, default=0.01, help='Weight for MSE')
    # 2. SSIM 辅助，防止结构扭曲 (0.5 适中，太大容易导致纹理磨平)
    parser.add_argument('--w_ssim', type=float, default=0.1, help='Weight for SSIM')
    # 3. LPIPS 主攻，强力优化感知质量 (0.5 是一个很强的权重)
    parser.add_argument('--w_lpips', type=float, default=1, help='Weight for LPIPS')
    
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = Config()
    device = torch.device(cfg.device)
    
    print("="*50)
    print(f"=== Server Training: {'Level 2 (Semantic LPIPS)' if args.semantic else 'Level 1 (MSE)'} ===")
    print(f"Batch Size: {cfg.batch_size} | Device: {device}")
    if args.semantic:
        print(f"Weights -> MSE: {args.w_mse} | SSIM: {args.w_ssim} | LPIPS: {args.w_lpips}")
    print("="*50)
    
    # --- 1. 数据准备 ---
    transform = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(), 
    ])
    
    try:
        # 尝试自动下载
        train_dataset = datasets.STL10(root=cfg.data_root, split='train', download=True, transform=transform)
    except Exception as e:
        print(f"\n❌ 错误：无法自动下载数据。")
        print(f"请手动上传 stl10_binary.tar.gz 到: {cfg.data_root}/stl10/")
        raise e
        
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    
    # --- 2. 模型与优化器 ---
    model = ViT_JSCC_System(cfg).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    # 学习率调度器 (Cosine Annealing) - 帮助模型收敛到更低 Loss
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    
    # 混合精度 Scaler
    scaler = amp.GradScaler()
    
    # --- 3. 损失函数定义 ---
    mse_criterion = nn.MSELoss().to(device)
    
    if args.semantic:
        print(">>> Initializing LPIPS Loss (net='vgg')... This might take a moment.")
        # 使用 lpips 库作为 Loss。net='vgg' 效果通常最好
        # 首次运行会自动下载 vgg 权重到 ~/.cache/
        lpips_criterion = lpips.LPIPS(net='vgg').to(device)
        
        # SSIM Loss
        ssim_criterion = SSIM(data_range=1.0, size_average=True, channel=3).to(device)
    
    # --- 4. 训练循环 ---
    for epoch in range(cfg.epochs):
        model.train()
        loop_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        
        for imgs, _ in pbar:
            imgs = imgs.to(device)
            
            # 随机信道环境 (Curriculum Learning)
            # 建议前几个 epoch 信噪比好一点，后面再变差，这里直接随机
            snr = np.random.uniform(cfg.train_snr_min, cfg.train_snr_max)
            
            optimizer.zero_grad()
            
            # 开启混合精度上下文
            with amp.autocast():
                recon_imgs = model(imgs, snr)
                
                # 计算基础 MSE
                loss_mse = mse_criterion(recon_imgs, imgs)
                
                if args.semantic:
                    # 1. SSIM Loss (越小越好)
                    loss_ssim = 1 - ssim_criterion(recon_imgs, imgs)
                    
                    # 2. LPIPS Loss
                    # 【关键】LPIPS 要求输入范围 [-1, 1]
                    # 我们目前的 imgs 和 recon_imgs 是 [0, 1] (由 Sigmoid 保证)
                    # 转换公式: x * 2 - 1
                    imgs_norm = imgs * 2 - 1
                    recon_norm = recon_imgs * 2 - 1
                    
                    # lpips 返回的是 tensor [B, 1, 1, 1]，取 mean 变成标量
                    loss_lpips = lpips_criterion(recon_norm, imgs_norm).mean()
                    
                    # 3. 总 Loss
                    loss = (args.w_mse * loss_mse + 
                            args.w_ssim * loss_ssim + 
                            args.w_lpips * loss_lpips)
                    
                    # 打印信息
                    postfix = {
                        'MSE': f"{loss_mse.item():.4f}", 
                        'SSIM_L': f"{loss_ssim.item():.4f}", 
                        'LPIPS': f"{loss_lpips.item():.4f}" # 重点关注这个下降
                    }
                else:
                    loss = loss_mse
                    postfix = {'MSE': f"{loss.item():.4f}"}
            
        
            # 反向传播 (带 Scaler)
                scaler.scale(loss).backward()

            # 【新增】梯度裁剪，防止 SNR 自适应模块初期梯度爆炸
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update() 
            loop_loss += loss.item()
            pbar.set_postfix(postfix)
        
        # 更新学习率
        scheduler.step()
        
        # --- 5. 保存模型 ---
        # 保存路径: /data2/用户名/semantic_project/data/checkpoints/
        ckpt_dir = os.path.join(cfg.data_root, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        
        # 每 10 轮保存一次，或者最后一轮保存
        if (epoch + 1) % 10 == 0 or (epoch + 1) == cfg.epochs:
            suffix = "semantic" if args.semantic else "mse"
            
            # 保存 latest 版本
            save_path = os.path.join(ckpt_dir, f"stl10_{suffix}_latest.pth")
            torch.save(model.state_dict(), save_path)
            
            # 可选：如果这是第 100 轮，也可以存个定档文件
            if (epoch + 1) == cfg.epochs:
                final_path = os.path.join(ckpt_dir, f"stl10_{suffix}_epoch100.pth")
                torch.save(model.state_dict(), final_path)
                
            print(f"Saved checkpoint: {save_path}")

if __name__ == "__main__":
    main()