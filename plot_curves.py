import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 【新增】服务器无显示器
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import lpips
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import torchvision.models as models

from config import Config
from models.transceiver import ViT_JSCC_System


# 【新增】语义相似度计算
class FeatureSimilarity:
    def __init__(self, device):
        resnet = models.resnet18(pretrained=True).to(device)
        resnet.eval()
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1]).to(device)
        self.device = device

    @torch.no_grad()
    def calc(self, img1, img2):
        feat1 = self.feature_extractor(img1).flatten(1)
        feat2 = self.feature_extractor(img2).flatten(1)
        cos_sim = nn.functional.cosine_similarity(feat1, feat2, dim=1)
        return cos_sim.mean().item()


def evaluate_model(model, loader, device, snr_list, lpips_fn, feat_sim):
    model.eval()
    results = {'psnr': [], 'ssim': [], 'lpips': [], 'cossim': []}  # 【改动】加了 cossim
    
    for snr in snr_list:
        avg_psnr, avg_ssim, avg_lpips, avg_cossim = 0.0, 0.0, 0.0, 0.0
        count = 0
        
        print(f"Testing SNR = {snr} dB ...")
        with torch.no_grad():
            for imgs, _ in tqdm(loader, leave=False):
                imgs = imgs.to(device)
                count += imgs.size(0)
                
                recon = model(imgs, snr).clamp(0, 1)  # 【改动】加 clamp 防越界
                
                # LPIPS
                loss_l = lpips_fn(imgs * 2 - 1, recon * 2 - 1).mean().item()
                avg_lpips += loss_l * imgs.size(0)
                
                # 【新增】语义相似度
                cos_val = feat_sim.calc(imgs, recon)
                avg_cossim += cos_val * imgs.size(0)
                
                # PSNR & SSIM
                imgs_np = imgs.cpu().permute(0, 2, 3, 1).numpy().clip(0, 1)
                recon_np = recon.cpu().permute(0, 2, 3, 1).numpy().clip(0, 1)
                
                for i in range(imgs.size(0)):
                    p = psnr_metric(imgs_np[i], recon_np[i], data_range=1.0)
                    s = ssim_metric(imgs_np[i], recon_np[i], data_range=1.0, channel_axis=-1)
                    avg_psnr += p
                    avg_ssim += s

        results['psnr'].append(avg_psnr / count)
        results['ssim'].append(avg_ssim / count)
        results['lpips'].append(avg_lpips / count)
        results['cossim'].append(avg_cossim / count)

        # 【新增】实时打印
        print(f"  PSNR={results['psnr'][-1]:.2f} | SSIM={results['ssim'][-1]:.4f} | "
              f"LPIPS={results['lpips'][-1]:.4f} | CosSim={results['cossim'][-1]:.4f}")
        
    return results


# 【新增】安全加载权重，兼容新旧模型
def load_checkpoint(model, path, device):
    state_dict = torch.load(path, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  ⚠️ 新增参数（随机初始化）: {len(missing)} 个")
    if unexpected:
        print(f"  ⚠️ 旧参数（已忽略）: {len(unexpected)} 个")
    return model


def main():
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 数据
    transform = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(), 
    ])
    test_dataset = datasets.STL10(root=cfg.data_root, split='test', download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=8)
    
    # 2. 评估工具
    lpips_fn = lpips.LPIPS(net='alex').to(device)
    feat_sim = FeatureSimilarity(device)
    
    # 3. 加载模型
    print("Loading Models...")
    model_mse = ViT_JSCC_System(cfg).to(device)
    model_sem = ViT_JSCC_System(cfg).to(device)
    
    ckpt_dir = f"{cfg.data_root}/checkpoints"

    print("Loading MSE model...")
    load_checkpoint(model_mse, f"{ckpt_dir}/stl10_mse_latest.pth", device)

    print("Loading Semantic model...")
    load_checkpoint(model_sem, f"{ckpt_dir}/stl10_semantic_latest.pth", device)
    
    # 4. 评估
    snr_range = [0, 2, 5, 10, 15, 20]  # 【改动】加了 2dB 点，低SNR区间更密
    
    print("\n>>> Evaluating MSE Model...")
    res_mse = evaluate_model(model_mse, test_loader, device, snr_range, lpips_fn, feat_sim)
    
    print("\n>>> Evaluating Semantic Model...")
    res_sem = evaluate_model(model_sem, test_loader, device, snr_range, lpips_fn, feat_sim)
    
    # 5. 绘图 —— 【改动】从 3 张子图扩展到 4 张
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('ViT-JSCC Performance Comparison (Rayleigh Channel, STL-10)',
                 fontsize=14, fontweight='bold')
    
    # PSNR
    axes[0, 0].plot(snr_range, res_mse['psnr'], 'b-o', label='MSE Training', linewidth=2)
    axes[0, 0].plot(snr_range, res_sem['psnr'], 'r-s', label='Semantic Training', linewidth=2)
    axes[0, 0].set_xlabel('SNR (dB)'); axes[0, 0].set_ylabel('PSNR (dB)')
    axes[0, 0].set_title('PSNR (↑ higher is better)')
    axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend()
    
    # SSIM
    axes[0, 1].plot(snr_range, res_mse['ssim'], 'b-o', label='MSE Training', linewidth=2)
    axes[0, 1].plot(snr_range, res_sem['ssim'], 'r-s', label='Semantic Training', linewidth=2)
    axes[0, 1].set_xlabel('SNR (dB)'); axes[0, 1].set_ylabel('SSIM')
    axes[0, 1].set_title('SSIM (↑ higher is better)')
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend()
    
    # LPIPS
    axes[1, 0].plot(snr_range, res_mse['lpips'], 'b-o', label='MSE Training', linewidth=2)
    axes[1, 0].plot(snr_range, res_sem['lpips'], 'r-s', label='Semantic Training', linewidth=2)
    axes[1, 0].set_xlabel('SNR (dB)'); axes[1, 0].set_ylabel('LPIPS')
    axes[1, 0].set_title('LPIPS (↓ lower is better)')
    axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend()
    
    # 【新增】语义相似度
    axes[1, 1].plot(snr_range, res_mse['cossim'], 'b-o', label='MSE Training', linewidth=2)
    axes[1, 1].plot(snr_range, res_sem['cossim'], 'r-s', label='Semantic Training', linewidth=2)
    axes[1, 1].set_xlabel('SNR (dB)'); axes[1, 1].set_ylabel('Cosine Similarity')
    axes[1, 1].set_title('Semantic Similarity (↑ higher is better)')
    axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('performance_curves.png', dpi=150, bbox_inches='tight')
    print("\n✅ Done! Saved to performance_curves.png")

    # 【新增】打印汇总表格
    print("\n" + "=" * 70)
    print("📊 MSE Model Results")
    print(f"{'SNR':>6} | {'PSNR':>8} | {'SSIM':>7} | {'LPIPS':>7} | {'CosSim':>7}")
    print("-" * 50)
    for i, snr in enumerate(snr_range):
        print(f"{snr:>6} | {res_mse['psnr'][i]:>8.2f} | {res_mse['ssim'][i]:>7.4f} | "
              f"{res_mse['lpips'][i]:>7.4f} | {res_mse['cossim'][i]:>7.4f}")

    print("\n📊 Semantic Model Results")
    print(f"{'SNR':>6} | {'PSNR':>8} | {'SSIM':>7} | {'LPIPS':>7} | {'CosSim':>7}")
    print("-" * 50)
    for i, snr in enumerate(snr_range):
        print(f"{snr:>6} | {res_sem['psnr'][i]:>8.2f} | {res_sem['ssim'][i]:>7.4f} | "
              f"{res_sem['lpips'][i]:>7.4f} | {res_sem['cossim'][i]:>7.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()