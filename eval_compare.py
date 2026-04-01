# eval_compare.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import io
import os
from PIL import Image
from skimage.metrics import structural_similarity as compare_ssim
import matplotlib.pyplot as plt

# 导入你的模块
from config import Config
from models.transceiver import ViT_JSCC_System

# ============================================================
# 1. 基础工具函数
# ============================================================

def compute_psnr(img1, img2):
    """输入 [C,H,W] float [0,1]"""
    mse = ((img1 - img2) ** 2).mean().item()
    if mse < 1e-10:
        return 50.0
    return 10 * np.log10(1.0 / mse)


def compute_ssim(img1, img2):
    """输入 [C,H,W] float [0,1]"""
    a = img1.permute(1, 2, 0).cpu().numpy()
    b = img2.permute(1, 2, 0).cpu().numpy()
    return compare_ssim(a, b, channel_axis=2, data_range=1.0)


# ============================================================
# 2. 传统基线：JPEG / WebP + 理想信道编码
# ============================================================

def jpeg_compress_decompress(img_tensor, quality):
    img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG', quality=quality)
    size_bytes = buf.tell()
    buf.seek(0)
    recon_pil = Image.open(buf).convert('RGB')
    recon_tensor = torch.from_numpy(
        np.array(recon_pil).astype(np.float32) / 255.0
    ).permute(2, 0, 1)
    return recon_tensor, size_bytes


def webp_compress_decompress(img_tensor, quality):
    img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil_img.save(buf, format='WEBP', quality=quality)
    size_bytes = buf.tell()
    buf.seek(0)
    recon_pil = Image.open(buf).convert('RGB')
    recon_tensor = torch.from_numpy(
        np.array(recon_pil).astype(np.float32) / 255.0
    ).permute(2, 0, 1)
    return recon_tensor, size_bytes


def find_best_quality_under_budget(img_tensor, target_bytes, method='jpeg'):
    """二分搜索：找到不超过 target_bytes 的最高质量"""
    compress_fn = jpeg_compress_decompress if method == 'jpeg' else webp_compress_decompress
    lo, hi = 1, 95
    best_q, best_recon, best_size = None, None, None

    while lo <= hi:
        mid = (lo + hi) // 2
        recon, sz = compress_fn(img_tensor, mid)
        if sz <= target_bytes:
            best_q, best_recon, best_size = mid, recon, sz
            lo = mid + 1
        else:
            hi = mid - 1

    return best_q, best_recon, best_size


# ============================================================
# 3. 信道容量计算
# ============================================================

def awgn_capacity_real(snr_db):
    """实数 AWGN 信道容量 (bits/channel use)"""
    snr_lin = 10 ** (snr_db / 10.0)
    return 0.5 * np.log2(1 + snr_lin)


def rayleigh_ergodic_capacity_real(snr_db, num_samples=100000):
    """
    瑞利衰落 + 完美CSI 的遍历容量 (bits/real channel use)
    C = E_h[ 0.5 * log2(1 + h^2 * SNR) ]
    其中 h^2 ~ Exp(1)
    """
    snr_lin = 10 ** (snr_db / 10.0)
    h_sq = np.random.exponential(1.0, num_samples)
    capacity = np.mean(0.5 * np.log2(1 + h_sq * snr_lin))
    return capacity


# ============================================================
# 4. 评估你的语义通信模型
# ============================================================

@torch.no_grad()
def evaluate_semantic_model(model, dataloader, snr_db, device, max_images=1000):
    model.eval()
    psnr_list, ssim_list = [], []
    count = 0

    for imgs, _ in dataloader:
        imgs = imgs.to(device)
        recon = model(imgs, snr_db)
        recon = recon.clamp(0, 1)

        for i in range(imgs.size(0)):
            if count >= max_images:
                break
            orig = imgs[i].cpu()
            rec = recon[i].cpu()
            psnr_list.append(compute_psnr(orig, rec))
            ssim_list.append(compute_ssim(orig, rec))
            count += 1
        if count >= max_images:
            break

    return {
        'psnr': np.mean(psnr_list),
        'ssim': np.mean(ssim_list),
    }


# ============================================================
# 5. 评估传统基线
# ============================================================

@torch.no_grad()
def evaluate_traditional(dataloader, total_channel_uses, snr_db_list,
                         channel_type='rayleigh', max_images=1000):
    """
    Args:
        total_channel_uses: 576 * 256 = 147456 (实数)
        channel_type: 'awgn' 或 'rayleigh'
    """
    print("\n" + "=" * 65)
    print(f"传统基线: JPEG/WebP + 理想 {channel_type.upper()} 信道编码")
    print("=" * 65)

    results = {'jpeg': {}, 'webp': {}}

    for snr_db in snr_db_list:
        if channel_type == 'rayleigh':
            capacity = rayleigh_ergodic_capacity_real(snr_db)
        else:
            capacity = awgn_capacity_real(snr_db)

        total_bits = total_channel_uses * capacity
        target_bytes = total_bits / 8.0

        print(f"\n  SNR={snr_db:>3d}dB | 容量={capacity:.4f} bits/use | "
              f"总预算={total_bits:.0f} bits = {target_bytes:.0f} bytes")

        for method in ['jpeg', 'webp']:
            psnr_list, ssim_list = [], []
            fail_count, total_count = 0, 0

            for batch_imgs, _ in dataloader:
                for i in range(batch_imgs.size(0)):
                    if total_count >= max_images:
                        break
                    total_count += 1
                    img = batch_imgs[i]

                    quality, recon, size = find_best_quality_under_budget(
                        img, target_bytes, method=method
                    )

                    if quality is None:
                        fail_count += 1
                        psnr_list.append(0.0)
                        ssim_list.append(0.0)
                        continue

                    psnr_list.append(compute_psnr(img, recon))
                    ssim_list.append(compute_ssim(img, recon))

                if total_count >= max_images:
                    break

            avg_psnr = np.mean(psnr_list)
            avg_ssim = np.mean(ssim_list)
            fail_rate = fail_count / max(total_count, 1)

            results[method][snr_db] = {
                'psnr': avg_psnr,
                'ssim': avg_ssim,
                'fail_rate': fail_rate,
                'target_bytes': target_bytes,
            }

            status = f"❌ FAIL={fail_rate*100:.1f}%" if fail_rate > 0 else "✅"
            print(f"    {method.upper():>4s} | PSNR={avg_psnr:5.2f} | "
                  f"SSIM={avg_ssim:.4f} | {status}")

    return results


# ============================================================
# 6. 画对比图
# ============================================================

def plot_comparison(semantic_results, baseline_results, save_path='comparison_final.png'):
    snr_list = sorted(semantic_results.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # PSNR
    ax1.plot(snr_list, [semantic_results[s]['psnr'] for s in snr_list],
             'ro-', linewidth=2.5, markersize=9, label='Proposed DeepJSCC (Rayleigh)')

    for method, color, marker in [('jpeg', 'b', 's'), ('webp', 'g', '^')]:
        snrs = sorted(baseline_results[method].keys())
        psnrs = [baseline_results[method][s]['psnr'] for s in snrs]
        ax1.plot(snrs, psnrs, f'{color}{marker}--', linewidth=2,
                 markersize=8, label=f'{method.upper()} + Ideal Coding')

    ax1.set_xlabel('SNR (dB)', fontsize=13)
    ax1.set_ylabel('PSNR (dB)', fontsize=13)
    ax1.set_title('PSNR vs SNR (Rayleigh Fading)', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # SSIM
    ax2.plot(snr_list, [semantic_results[s]['ssim'] for s in snr_list],
             'ro-', linewidth=2.5, markersize=9, label='Proposed DeepJSCC (Rayleigh)')

    for method, color, marker in [('jpeg', 'b', 's'), ('webp', 'g', '^')]:
        snrs = sorted(baseline_results[method].keys())
        ssims = [baseline_results[method][s]['ssim'] for s in snrs]
        ax2.plot(snrs, ssims, f'{color}{marker}--', linewidth=2,
                 markersize=8, label=f'{method.upper()} + Ideal Coding')

    ax2.set_xlabel('SNR (dB)', fontsize=13)
    ax2.set_ylabel('SSIM', fontsize=13)
    ax2.set_title('SSIM vs SNR (Rayleigh Fading)', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 对比图已保存: {save_path}")
    plt.close()


# ============================================================
# 7. 主函数
# ============================================================

if __name__ == '__main__':
    cfg = Config()

    # ---- 你手动选 GPU ----
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    device = torch.device('cuda:0')

    # ---- 数据集 ----
    transform = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
    ])
    test_dataset = torchvision.datasets.STL10(
        root=cfg.data_root, split='test', transform=transform, download=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=64, shuffle=False, num_workers=cfg.num_workers
    )

    # ---- 加载你的模型 ----
    model = ViT_JSCC_System(cfg).to(device)
    
    ckpt_path = '/data2/liulu/semantic_comm/data/checkpoints/stl10_semantic_epoch100.pth'
    model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    
    model.eval()
    print(f"✅ 模型已加载: {ckpt_path}")

    # ---- 配置 ----
    SNR_LIST = [-5, 0, 5, 10, 15, 20]
    TOTAL_CHANNEL_USES = 576 * 256  # 147,456 实数信道使用

    # ---- 评估语义模型 ----
    print("\n" + "=" * 65)
    print("语义通信模型评估 (Rayleigh 信道)")
    print("=" * 65)
    semantic_results = {}
    for snr_db in SNR_LIST:
        res = evaluate_semantic_model(model, test_loader, snr_db, device, max_images=1000)
        semantic_results[snr_db] = res
        print(f"  SNR={snr_db:>3d}dB | PSNR={res['psnr']:.2f} | SSIM={res['ssim']:.4f}")

    # ---- 评估传统基线 ----
    baseline_results = evaluate_traditional(
        test_loader,
        total_channel_uses=TOTAL_CHANNEL_USES,
        snr_db_list=SNR_LIST,
        channel_type='rayleigh',  # 和你的模型用同一种信道
        max_images=1000,
    )

    # ---- 画对比图 ----
    plot_comparison(semantic_results, baseline_results, save_path='comparison_final.png')

    # ---- 打印总结表格 ----
    print("\n" + "=" * 75)
    print(f"{'SNR':>5s} | {'DeepJSCC PSNR':>13s} | {'JPEG PSNR':>10s} | {'WebP PSNR':>10s} | {'Winner':>10s}")
    print("-" * 75)
    for snr in SNR_LIST:
        dp = semantic_results[snr]['psnr']
        jp = baseline_results['jpeg'][snr]['psnr']
        wp = baseline_results['webp'][snr]['psnr']
        best = max(dp, jp, wp)
        winner = 'DeepJSCC' if dp == best else ('JPEG' if jp == best else 'WebP')
        print(f"{snr:>4d}dB | {dp:>12.2f}  | {jp:>9.2f}  | {wp:>9.2f}  | {winner:>10s}")
    print("=" * 75)