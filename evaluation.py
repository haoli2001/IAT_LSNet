"""
Evaluation script for IAT_LSNet
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm

from model.IAT_main import IAT, IAT_LSNet
from data_loaders.lol_v1 import lowlight_loader
from utils import calculate_psnr, calculate_ssim, AverageMeter


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate IAT_LSNet')

    parser.add_argument('--test_path', type=str,
                        default='/mnt/d/GraduateDesign/lol_dataset/eval15/low/',
                        help='Path to test low-light images')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='iat_lsnet',
                        choices=['iat', 'iat_lsnet'],
                        help='Model type')
    parser.add_argument('--local_type', type=str, default='ls',
                        choices=['ls', 'hybrid', 'mixed', 'ccc'],
                        help='Local network type')
    parser.add_argument('--with_global', action='store_true', default=True,
                        help='Use global network')
    parser.add_argument('--save_results', action='store_true',
                        help='Save enhanced images')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save results')
    parser.add_argument('--gpu', type=str, default='0',
                        help='GPU id')

    return parser.parse_args()


def build_model(args):
    if args.model == 'iat':
        model = IAT(in_dim=3, with_global=args.with_global, type='lol')
    else:
        model = IAT_LSNet(in_dim=3, with_global=args.with_global,
                          type='lol', local_type=args.local_type)
    return model


@torch.no_grad()
def evaluate(model, test_loader, args):
    model.eval()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    if args.save_results:
        os.makedirs(args.output_dir, exist_ok=True)

    pbar = tqdm(test_loader, desc='Evaluating')
    for low, high, filename in pbar:
        low = low.cuda()
        high = high.cuda()

        _, _, enhanced = model(low)
        enhanced = enhanced.clamp(0, 1)

        psnr = calculate_psnr(enhanced, high)
        ssim_val = calculate_ssim(enhanced, high)

        psnr_meter.update(psnr, low.size(0))
        ssim_meter.update(ssim_val, low.size(0))

        pbar.set_postfix({'PSNR': f'{psnr:.2f}', 'SSIM': f'{ssim_val:.4f}'})

        if args.save_results:
            # Save enhanced image
            enhanced_np = enhanced[0].cpu().numpy().transpose(1, 2, 0)
            enhanced_np = (enhanced_np * 255).astype(np.uint8)
            Image.fromarray(enhanced_np).save(
                os.path.join(args.output_dir, f'{filename[0]}_enhanced.png')
            )

    print(f'\nResults:')
    print(f'Average PSNR: {psnr_meter.avg:.4f}')
    print(f'Average SSIM: {ssim_meter.avg:.4f}')

    return psnr_meter.avg, ssim_meter.avg


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # Load model
    print(f'Loading model from {args.checkpoint}')
    model = build_model(args).cuda()

    checkpoint = torch.load(args.checkpoint, map_location='cuda')
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    print(f'Model: {args.model}')
    print(f'Total parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Load data
    test_dataset = lowlight_loader(args.test_path, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    # Evaluate
    psnr, ssim = evaluate(model, test_loader, args)

    # Save results summary
    if args.save_results:
        with open(os.path.join(args.output_dir, 'results.txt'), 'w') as f:
            f.write(f'Model: {args.model}\n')
            f.write(f'Checkpoint: {args.checkpoint}\n')
            f.write(f'PSNR: {psnr:.4f}\n')
            f.write(f'SSIM: {ssim:.4f}\n')


if __name__ == '__main__':
    main()
