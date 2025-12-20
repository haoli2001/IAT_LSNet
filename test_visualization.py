"""
Test and Visualization Script for IAT_LSNet
Loads the best model and generates side-by-side comparison images
"""
import os
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from model.IAT_main import IAT, IAT_LSNet
from data_loaders.lol_v1 import lowlight_loader
from utils import calculate_psnr, calculate_ssim, AverageMeter


def parse_args():
    parser = argparse.ArgumentParser(description='Test and Visualize IAT_LSNet')

    parser.add_argument('--test_path', type=str,
                        default='/mnt/d/GraduateDesign/lol_dataset/eval15/low/',
                        help='Path to test low-light images')
    parser.add_argument('--checkpoint', type=str,
                        default='./workdirs/iat_lsnet_ls/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='iat_lsnet',
                        choices=['iat', 'iat_lsnet'],
                        help='Model type')
    parser.add_argument('--local_type', type=str, default='ls',
                        choices=['ls', 'hybrid', 'mixed', 'ccc'],
                        help='Local network type')
    parser.add_argument('--with_global', action='store_true', default=True,
                        help='Use global network')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save results')
    parser.add_argument('--gpu', type=str, default='0',
                        help='GPU id')

    return parser.parse_args()


def build_model(args):
    """Build model based on arguments"""
    if args.model == 'iat':
        model = IAT(in_dim=3, with_global=args.with_global, type='lol')
    else:
        model = IAT_LSNet(in_dim=3, with_global=args.with_global,
                          type='lol', local_type=args.local_type)
    return model


def tensor_to_numpy(tensor):
    """Convert tensor to numpy array for visualization"""
    img = tensor.squeeze(0).cpu().numpy()
    img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
    img = np.clip(img, 0, 1)
    return img


def create_comparison_image(low_img, enhanced_img, gt_img, psnr, ssim_val, filename):
    """Create side-by-side comparison image: Low | Enhanced | GT"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Low-light input
    axes[0].imshow(low_img)
    axes[0].set_title('Low-light Input', fontsize=12)
    axes[0].axis('off')

    # Enhanced output
    axes[1].imshow(enhanced_img)
    axes[1].set_title(f'Enhanced\nPSNR: {psnr:.2f} dB, SSIM: {ssim_val:.4f}', fontsize=12)
    axes[1].axis('off')

    # Ground truth
    axes[2].imshow(gt_img)
    axes[2].set_title('Ground Truth', fontsize=12)
    axes[2].axis('off')

    plt.suptitle(f'Image: {filename}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    return fig


def create_before_after_image(low_img, enhanced_img, psnr, ssim_val, filename):
    """Create before-after comparison image: Low | Enhanced"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Low-light input (Before)
    axes[0].imshow(low_img)
    axes[0].set_title('Before (Low-light)', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Enhanced output (After)
    axes[1].imshow(enhanced_img)
    axes[1].set_title(f'After (Enhanced)\nPSNR: {psnr:.2f} dB, SSIM: {ssim_val:.4f}', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    plt.suptitle(f'{filename}', fontsize=12)
    plt.tight_layout()

    return fig


@torch.no_grad()
def test_and_visualize(model, test_loader, args):
    """Test model and generate visualizations"""
    model.eval()

    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    # Create output directories
    comparison_dir = os.path.join(args.output_dir, 'comparisons')
    before_after_dir = os.path.join(args.output_dir, 'before_after')
    enhanced_dir = os.path.join(args.output_dir, 'enhanced')
    os.makedirs(comparison_dir, exist_ok=True)
    os.makedirs(before_after_dir, exist_ok=True)
    os.makedirs(enhanced_dir, exist_ok=True)

    results = []

    print("\nProcessing images...")
    pbar = tqdm(test_loader, desc='Testing')

    for low, high, filename in pbar:
        low = low.cuda()
        high = high.cuda()

        # Forward pass
        _, _, enhanced = model(low)
        enhanced = enhanced.clamp(0, 1)

        # Calculate metrics
        psnr = calculate_psnr(enhanced, high)
        ssim_val = calculate_ssim(enhanced, high)

        psnr_meter.update(psnr, 1)
        ssim_meter.update(ssim_val, 1)

        # Convert to numpy for visualization
        low_np = tensor_to_numpy(low)
        enhanced_np = tensor_to_numpy(enhanced)
        high_np = tensor_to_numpy(high)

        fname = filename[0]

        # Save comparison image (Low | Enhanced | GT)
        fig = create_comparison_image(low_np, enhanced_np, high_np, psnr, ssim_val, fname)
        fig.savefig(os.path.join(comparison_dir, f'{fname}_comparison.png'),
                    dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

        # Save before-after image (Low | Enhanced)
        fig = create_before_after_image(low_np, enhanced_np, psnr, ssim_val, fname)
        fig.savefig(os.path.join(before_after_dir, f'{fname}_before_after.png'),
                    dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

        # Save enhanced image only
        enhanced_pil = Image.fromarray((enhanced_np * 255).astype(np.uint8))
        enhanced_pil.save(os.path.join(enhanced_dir, f'{fname}_enhanced.png'))

        results.append({
            'filename': fname,
            'psnr': psnr,
            'ssim': ssim_val
        })

        pbar.set_postfix({'PSNR': f'{psnr:.2f}', 'SSIM': f'{ssim_val:.4f}'})

    return results, psnr_meter.avg, ssim_meter.avg


def save_results_report(results, avg_psnr, avg_ssim, args):
    """Save results to a text report"""
    report_path = os.path.join(args.output_dir, 'test_results.txt')

    with open(report_path, 'w') as f:
        f.write('=' * 60 + '\n')
        f.write('IAT_LSNet Test Results\n')
        f.write('=' * 60 + '\n\n')

        f.write(f'Model: {args.model}\n')
        f.write(f'Checkpoint: {args.checkpoint}\n')
        f.write(f'Test Path: {args.test_path}\n\n')

        f.write('-' * 60 + '\n')
        f.write('Per-Image Results:\n')
        f.write('-' * 60 + '\n')
        f.write(f'{"Filename":<20} {"PSNR (dB)":<15} {"SSIM":<15}\n')
        f.write('-' * 60 + '\n')

        for r in results:
            f.write(f'{r["filename"]:<20} {r["psnr"]:<15.4f} {r["ssim"]:<15.4f}\n')

        f.write('-' * 60 + '\n')
        f.write(f'{"Average":<20} {avg_psnr:<15.4f} {avg_ssim:<15.4f}\n')
        f.write('=' * 60 + '\n')

    print(f'\nResults saved to: {report_path}')


def create_summary_figure(results, avg_psnr, avg_ssim, output_dir):
    """Create a summary figure with bar charts"""
    filenames = [r['filename'] for r in results]
    psnrs = [r['psnr'] for r in results]
    ssims = [r['ssim'] for r in results]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # PSNR bar chart
    bars1 = axes[0].bar(range(len(filenames)), psnrs, color='steelblue', alpha=0.8)
    axes[0].axhline(y=avg_psnr, color='red', linestyle='--', linewidth=2, label=f'Avg: {avg_psnr:.2f} dB')
    axes[0].set_ylabel('PSNR (dB)', fontsize=12)
    axes[0].set_title('PSNR for Each Test Image', fontsize=14, fontweight='bold')
    axes[0].set_xticks(range(len(filenames)))
    axes[0].set_xticklabels(filenames, rotation=45, ha='right', fontsize=8)
    axes[0].legend(loc='upper right')
    axes[0].grid(axis='y', alpha=0.3)

    # SSIM bar chart
    bars2 = axes[1].bar(range(len(filenames)), ssims, color='seagreen', alpha=0.8)
    axes[1].axhline(y=avg_ssim, color='red', linestyle='--', linewidth=2, label=f'Avg: {avg_ssim:.4f}')
    axes[1].set_ylabel('SSIM', fontsize=12)
    axes[1].set_title('SSIM for Each Test Image', fontsize=14, fontweight='bold')
    axes[1].set_xticks(range(len(filenames)))
    axes[1].set_xticklabels(filenames, rotation=45, ha='right', fontsize=8)
    axes[1].legend(loc='upper right')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'metrics_summary.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'Metrics summary saved to: {os.path.join(output_dir, "metrics_summary.png")}')


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print('=' * 60)
    print('IAT_LSNet Test and Visualization')
    print('=' * 60)

    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f'Error: Checkpoint not found at {args.checkpoint}')
        print('Please train the model first or specify the correct checkpoint path.')
        return

    # Load model
    print(f'\nLoading model from: {args.checkpoint}')
    model = build_model(args).cuda()

    checkpoint = torch.load(args.checkpoint, map_location='cuda')
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
        print(f'Loaded checkpoint from epoch {checkpoint.get("epoch", "unknown")}')
        print(f'Checkpoint best PSNR: {checkpoint.get("best_psnr", "N/A")}')
        print(f'Checkpoint best SSIM: {checkpoint.get("best_ssim", "N/A")}')
    else:
        model.load_state_dict(checkpoint)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'Model: {args.model}')
    print(f'Total parameters: {total_params:,}')

    # Load test data
    print(f'\nLoading test data from: {args.test_path}')
    test_dataset = lowlight_loader(args.test_path, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    # Test and visualize
    results, avg_psnr, avg_ssim = test_and_visualize(model, test_loader, args)

    # Print results
    print('\n' + '=' * 60)
    print('Test Results Summary')
    print('=' * 60)
    print(f'{"Filename":<20} {"PSNR (dB)":<15} {"SSIM":<15}')
    print('-' * 60)
    for r in results:
        print(f'{r["filename"]:<20} {r["psnr"]:<15.2f} {r["ssim"]:<15.4f}')
    print('-' * 60)
    print(f'{"Average":<20} {avg_psnr:<15.2f} {avg_ssim:<15.4f}')
    print('=' * 60)

    # Save results
    save_results_report(results, avg_psnr, avg_ssim, args)
    create_summary_figure(results, avg_psnr, avg_ssim, args.output_dir)

    print(f'\nAll results saved to: {args.output_dir}')
    print(f'  - comparisons/     : Side-by-side comparisons (Low | Enhanced | GT)')
    print(f'  - before_after/    : Before-after comparisons (Low | Enhanced)')
    print(f'  - enhanced/        : Enhanced images only')
    print(f'  - test_results.txt : Detailed metrics report')
    print(f'  - metrics_summary.png : Metrics bar charts')


if __name__ == '__main__':
    main()
