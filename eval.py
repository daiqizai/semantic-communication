import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 服务器无显示器
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import Config
from models.transceiver import ViT_JSCC_System
import numpy as np
import os
import argparse

# ========================================
# 1. 指标计算工具
# ========================================

def calc_psnr(img1, img2):
    """逐样本算 PSNR，返回 (B,) 的张量"""
    mse = torch.mean((img1 - img2) ** 2, dim=[1, 2, 3])
    psnr = 10 * torch.log10(1.0 / (mse + 1e-10))
    return psnr

def calc_ssim_batch(img1, img2):
    """用 pytorch_msssim 算 SSIM"""
    from pytorch_msssim import ssim
    return ssim(img1, img2, data_range=1.0, size_average=False)  # (B,)

class FeatureSimilarity:
    """用预训练 ResNet 高层特征衡量语义保留"""
    def __init__(self, device):
        import torchvision.models as models
        resnet = models.resnet18(pretrained=True).to(device)
        resnet.eval()
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1]).to(device)
        self.device = device

    @torch.no_grad()
    def calc(self, img1, img2):
        # ResNet 期望 224x224，但 96x96 也能跑，只是特征维度不同
        # 简单起见直接用，不 resize
        feat1 = self.feature_extractor(img1).flatten(1)
        feat2 = self.feature_extractor(img2).flatten(1)
        cos_sim = nn.functional.cosine_similarity(feat1, feat2, dim=1)
        return cos_sim  # (B,)


# ========================================
# 2. 定量评估：生成 PSNR/SSIM/LPIPS vs SNR 曲线
# ========================================

@torch.no_grad()
def quantitative_eval(model, dataloader, snr_list, device, use_lpips=True):
    """对每个 SNR 计算所有指标"""
    model.eval()

    # 初始化 LPIPS
    lpips_fn = None
    if use_lpips:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net='vgg').to(device)
            lpips_fn.eval()
            print("✅ LPIPS 加载成功")
        except ImportError:
            print("⚠️  lpips 未安装，跳过 LPIPS 指标")
            use_lpips = False

    # 初始化特征相似度
    feat_sim = FeatureSimilarity(device)
    print("✅ 特征相似度模块加载成功")

    results = {}

    for snr_db in snr_list:
        psnr_all = []
        ssim_all = []
        lpips_all = []
        cosine_all = []

        for imgs, _ in dataloader:
            imgs = imgs.to(device)
            recon = model(imgs, snr_db).clamp(0, 1)

            # PSNR
            psnr_batch = calc_psnr(imgs, recon)
            psnr_all.extend(psnr_batch.cpu().tolist())

            # SSIM
            ssim_batch = calc_ssim_batch(imgs, recon)
            ssim_all.extend(ssim_batch.cpu().tolist())

            # LPIPS
            if use_lpips:
                imgs_norm = imgs * 2 - 1
                recon_norm = recon * 2 - 1
                lpips_batch = lpips_fn(imgs_norm, recon_norm).squeeze()
                if lpips_batch.dim() == 0:
                    lpips_all.append(lpips_batch.cpu().item())
                else:
                    lpips_all.extend(lpips_batch.cpu().tolist())

            # 语义相似度
            cos_batch = feat_sim.calc(imgs, recon)
            cosine_all.extend(cos_batch.cpu().tolist())

        results[snr_db] = {
            'PSNR': np.mean(psnr_all),
            'SSIM': np.mean(ssim_all),
            'LPIPS': np.mean(lpips_all) if lpips_all else 0,
            'CosSim': np.mean(cosine_all),
        }

        print(f"SNR={snr_db:3d} dB | "
              f"PSNR={results[snr_db]['PSNR']:.2f} | "
              f"SSIM={results[snr_db]['SSIM']:.4f} | "
              f"LPIPS={results[snr_db]['LPIPS']:.4f} | "
              f"CosSim={results[snr_db]['CosSim']:.4f}")

    return results


# ========================================
# 3. 画曲线图（组会核心图）
# ========================================

def plot_curves(results, save_path='eval_curves.png'):
    snr_list = sorted(results.keys())
    psnr_vals = [results[s]['PSNR'] for s in snr_list]
    ssim_vals = [results[s]['SSIM'] for s in snr_list]
    lpips_vals = [results[s]['LPIPS'] for s in snr_list]
    cosine_vals = [results[s]['CosSim'] for s in snr_list]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('ViT-JSCC Performance vs SNR (Rayleigh Channel)', fontsize=14, fontweight='bold')

    # PSNR
    axes[0, 0].plot(snr_list, psnr_vals, 'b-o', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('SNR (dB)')
    axes[0, 0].set_ylabel('PSNR (dB)')
    axes[0, 0].set_title('PSNR vs SNR')
    axes[0, 0].grid(True, alpha=0.3)

    # SSIM
    axes[0, 1].plot(snr_list, ssim_vals, 'g-s', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('SNR (dB)')
    axes[0, 1].set_ylabel('SSIM')
    axes[0, 1].set_title('SSIM vs SNR')
    axes[0, 1].grid(True, alpha=0.3)

    # LPIPS (越低越好)
    axes[1, 0].plot(snr_list, lpips_vals, 'r-^', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel('SNR (dB)')
    axes[1, 0].set_ylabel('LPIPS (↓ lower is better)')
    axes[1, 0].set_title('LPIPS vs SNR (Perceptual Quality)')
    axes[1, 0].grid(True, alpha=0.3)

    # 语义相似度
    axes[1, 1].plot(snr_list, cosine_vals, 'm-D', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel('SNR (dB)')
    axes[1, 1].set_ylabel('Cosine Similarity (↑ higher is better)')
    axes[1, 1].set_title('Semantic Similarity vs SNR')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ 曲线图已保存: {save_path}")
    plt.close()


# ========================================
# 4. 可视化重建效果（直观对比图）
# ========================================

@torch.no_grad()
def visualize_recon(model, dataset, snr_list, device, num_imgs=5, save_path='eval_visual.png'):
    model.eval()
    indices = np.random.choice(len(dataset), num_imgs, replace=False)
    imgs = torch.stack([dataset[i][0] for i in indices]).to(device)

    num_rows = 1 + len(snr_list)
    fig, axes = plt.subplots(num_rows, num_imgs, figsize=(3 * num_imgs, 3 * num_rows))
    fig.suptitle('Reconstruction Quality at Different SNR Levels', fontsize=14, fontweight='bold')

    # 第一行：原图
    for i in range(num_imgs):
        axes[0, i].imshow(imgs[i].cpu().permute(1, 2, 0).numpy())
        axes[0, i].set_title('Original', fontsize=10)
        axes[0, i].axis('off')

    # 后续每行：不同 SNR 的重建
    for row, snr_db in enumerate(snr_list):
        recon = model(imgs, snr_db).clamp(0, 1)
        psnr_vals = calc_psnr(imgs, recon)

        for i in range(num_imgs):
            axes[row + 1, i].imshow(recon[i].cpu().permute(1, 2, 0).numpy())
            axes[row + 1, i].set_title(f'SNR={snr_db}dB\nPSNR={psnr_vals[i]:.1f}', fontsize=9)
            axes[row + 1, i].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ 可视化图已保存: {save_path}")
    plt.close()


# ========================================
# 5. 主函数
# ========================================

def main():
    parser = argparse.ArgumentParser(description="ViT-JSCC Evaluation")
    parser.add_argument('--ckpt', type=str, default=None, help='Checkpoint path')
    parser.add_argument('--mode', type=str, default='mse', choices=['mse', 'semantic'], help='Which model to load')
    parser.add_argument('--no-lpips', action='store_true', help='Skip LPIPS (if not installed)')
    args = parser.parse_args()

    cfg = Config()
    device = torch.device(cfg.device)
    print(f"Device: {device}")

    # --- 1. 加载模型 ---
    model = ViT_JSCC_System(cfg).to(device)

    # 自动寻找 checkpoint
    if args.ckpt:
        ckpt_path = args.ckpt
    else:
        ckpt_dir = os.path.join(cfg.data_root, 'checkpoints')
        suffix = args.mode
        # 按优先级搜索
        candidates = [
            os.path.join(ckpt_dir, f'stl10_{suffix}_epoch100.pth'),
            os.path.join(ckpt_dir, f'stl10_{suffix}_latest.pth'),
        ]
        ckpt_path = None
        for c in candidates:
            if os.path.exists(c):
                ckpt_path = c
                break

        if ckpt_path is None:
            print(f"❌ 找不到 checkpoint，搜索路径:")
            for c in candidates:
                print(f"   {c}")
            print(f"\n请用 --ckpt 手动指定路径")
            return

    print(f"📦 加载权重: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device)

    # strict=False：兼容旧模型权重（比如没有 snr_mod 的旧权重）
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"⚠️  新增参数（随机初始化）: {len(missing)} 个")
        for k in missing[:5]:
            print(f"     {k}")
        if len(missing) > 5:
            print(f"     ... 共 {len(missing)} 个")
    if unexpected:
        print(f"⚠️  旧模型多余参数（已忽略）: {len(unexpected)} 个")
    print("✅ 模型加载完成")

    # --- 2. 数据集 ---
    transform = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
    ])
    test_dataset = datasets.STL10(
        root=cfg.data_root, split='test',
        download=True, transform=transform
    )
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=True
    )
    print(f"✅ 测试集: {len(test_dataset)} 张图片")

    # --- 3. 定量评估 ---
    snr_list = [0, 2, 5, 10, 15, 20]
    print("\n" + "=" * 60)
    print("开始定量评估...")
    print("=" * 60)
    results = quantitative_eval(
        model, test_loader, snr_list, device,
        use_lpips=(not args.no_lpips)
    )

    # --- 4. 画曲线 ---
    plot_curves(results, save_path=f'eval_curves_{args.mode}.png')

    # --- 5. 可视化 ---
    visualize_recon(
        model, test_dataset, snr_list=[0, 5, 10, 20],
        device=device, num_imgs=6,
        save_path=f'eval_visual_{args.mode}.png'
    )

    # --- 6. 输出汇总表格（方便贴到 PPT 里）---
    print("\n" + "=" * 60)
    print("📊 结果汇总表（可直接贴 PPT）")
    print("=" * 60)
    print(f"{'SNR(dB)':>8} | {'PSNR(dB)':>9} | {'SSIM':>7} | {'LPIPS':>7} | {'CosSim':>7}")
    print("-" * 50)
    for snr_db in snr_list:
        r = results[snr_db]
        print(f"{snr_db:>8} | {r['PSNR']:>9.2f} | {r['SSIM']:>7.4f} | {r['LPIPS']:>7.4f} | {r['CosSim']:>7.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()