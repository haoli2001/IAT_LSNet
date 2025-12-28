"""
Training script for IAT_LSNet on LOL-v1 dataset
"""
import os
import sys
import argparse
import time
import logging
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from model.IAT_main import IAT, IAT_LSNet
from data_loaders.lol_v1 import lowlight_loader
from utils import (
    CombinedLoss, EnhancedCombinedLoss, CharbonnierLoss, SSIMLoss,
    calculate_psnr, calculate_ssim, AverageMeter
)


def setup_logger(save_dir, name='train'):
    """Setup logger for both console and file output"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    logger.handlers = []

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    log_file = os.path.join(save_dir, f'{name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)

    return logger, log_file


def parse_args():
    parser = argparse.ArgumentParser(description='Train IAT_LSNet on LOL-v1')

    # Data paths
    parser.add_argument('--train_path', type=str,
                        default='/mnt/d/GraduateDesign/lol_dataset/our485/low/',
                        help='Path to training low-light images')
    parser.add_argument('--val_path', type=str,
                        default='/mnt/d/GraduateDesign/lol_dataset/eval15/low/',
                        help='Path to validation low-light images')

    # Model
    parser.add_argument('--model', type=str, default='iat_lsnet',
                        choices=['iat', 'iat_lsnet'],
                        help='Model type')
    parser.add_argument('--local_type', type=str, default='ls',
                        choices=['ls', 'hybrid', 'mixed', 'ccc'],
                        help='Local network type for IAT_LSNet')
    parser.add_argument('--with_global', action='store_true', default=True,
                        help='Use global network')

    # Training
    parser.add_argument('--epochs', type=int, default=300,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--patch_size', type=int, default=256,
                        help='Training patch size')
    parser.add_argument('--lr', type=float, default=2e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--min_lr', type=float, default=1e-7,
                        help='Minimum learning rate for cosine annealing')

    # Data Augmentation
    parser.add_argument('--use_noise_aug', action='store_true', default=True,
                        help='Use noise augmentation')
    parser.add_argument('--use_color_jitter', action='store_true', default=True,
                        help='Use color jitter')
    parser.add_argument('--rotation_degrees', type=int, default=15,
                        help='Random rotation range in degrees (±N)')

    # Loss
    parser.add_argument('--loss_type', type=str, default='combined', choices=['combined', 'enhanced'],
                        help='Type of loss function')
    parser.add_argument('--l1_weight', type=float, default=1.0,
                        help='Weight for L1/Charbonnier loss')
    parser.add_argument('--ssim_weight', type=float, default=1.0,
                        help='Weight for SSIM loss')
    parser.add_argument('--perceptual_weight', type=float, default=0.1,
                        help='Weight for perceptual loss (EnhancedLoss only)')
    parser.add_argument('--color_weight', type=float, default=0.5,
                        help='Weight for color consistency loss (EnhancedLoss only)')
    parser.add_argument('--spa_weight', type=float, default=0.1,
                        help='Weight for spatial consistency loss (EnhancedLoss only)')
    parser.add_argument('--exp_weight', type=float, default=0.1,
                        help='Weight for exposure control loss (EnhancedLoss only)')

    # Checkpoints
    parser.add_argument('--save_dir', type=str, default='./workdirs',
                        help='Directory to save checkpoints')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    # Other
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--gpu', type=str, default='0',
                        help='GPU id to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--log_freq', type=int, default=100,
                        help='Log frequency')

    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(args):
    """Build model based on arguments"""
    if args.model == 'iat':
        model = IAT(in_dim=3, with_global=args.with_global, type='lol')
    else:
        model = IAT_LSNet(in_dim=3, with_global=args.with_global,
                          type='lol', local_type=args.local_type)
    return model


def train_one_epoch(model, train_loader, criterion, optimizer, epoch, args, logger, writer=None):
    """Train for one epoch"""
    model.train()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    # Initialize meters for enhanced loss components
    use_enhanced_loss = args.loss_type == 'enhanced'
    if use_enhanced_loss:
        char_meter = AverageMeter()
        ssim_loss_meter = AverageMeter()
        perceptual_meter = AverageMeter()
        color_meter = AverageMeter()
        spa_meter = AverageMeter()
        exp_meter = AverageMeter()
    else:
        l1_meter = AverageMeter()
        ssim_loss_meter = AverageMeter()
        l1_loss_fn = nn.L1Loss()
        ssim_loss_fn = SSIMLoss()

    start_time = time.time()

    for i, (low, high, _) in enumerate(train_loader):
        low = low.cuda()
        high = high.cuda()

        # Forward
        _, _, enhanced = model(low)
        criterion_output = criterion(enhanced, high)

        # Handle different loss function return types
        if use_enhanced_loss:
            loss, loss_dict = criterion_output
        else:
            loss = criterion_output
            # Calculate individual losses for logging (basic loss)
            with torch.no_grad():
                l1_loss = l1_loss_fn(enhanced, high)
                ssim_loss = ssim_loss_fn(enhanced, high)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        with torch.no_grad():
            enhanced_clamp = enhanced.clamp(0, 1)
            psnr = calculate_psnr(enhanced_clamp, high)
            ssim_val = calculate_ssim(enhanced_clamp, high)

        loss_meter.update(loss.item(), low.size(0))
        psnr_meter.update(psnr, low.size(0))
        ssim_meter.update(ssim_val, low.size(0))

        # Update loss component meters
        if use_enhanced_loss:
            if loss_dict:
                char_meter.update(loss_dict['char'], low.size(0))
                ssim_loss_meter.update(loss_dict['ssim'], low.size(0))
                perceptual_meter.update(loss_dict['perceptual'], low.size(0))
                color_meter.update(loss_dict['color'], low.size(0))
                spa_meter.update(loss_dict['spa'], low.size(0))
                exp_meter.update(loss_dict['exp'], low.size(0))
        else:
            l1_meter.update(l1_loss.item(), low.size(0))
            ssim_loss_meter.update(ssim_loss.item(), low.size(0))

        if (i + 1) % args.log_freq == 0:
            elapsed = time.time() - start_time
            if use_enhanced_loss:
                msg = (f'Epoch [{epoch}][{i+1}/{len(train_loader)}] '
                       f'Loss: {loss_meter.avg:.4f} (Char: {char_meter.avg:.4f}, SSIM: {ssim_loss_meter.avg:.4f}, '
                       f'Perceptual: {perceptual_meter.avg:.4f}, Color: {color_meter.avg:.4f}, '
                       f'Spa: {spa_meter.avg:.4f}, Exp: {exp_meter.avg:.4f}) '
                       f'PSNR: {psnr_meter.avg:.2f} SSIM: {ssim_meter.avg:.4f} '
                       f'Time: {elapsed:.1f}s')
            else:
                msg = (f'Epoch [{epoch}][{i+1}/{len(train_loader)}] '
                       f'Loss: {loss_meter.avg:.4f} (L1: {l1_meter.avg:.4f}, SSIM: {ssim_loss_meter.avg:.4f}) '
                       f'PSNR: {psnr_meter.avg:.2f} SSIM: {ssim_meter.avg:.4f} '
                       f'Time: {elapsed:.1f}s')
            logger.info(msg)

    # Log to tensorboard
    if writer:
        writer.add_scalar('Train/Loss', loss_meter.avg, epoch)
        writer.add_scalar('Train/PSNR', psnr_meter.avg, epoch)
        writer.add_scalar('Train/SSIM', ssim_meter.avg, epoch)

        if use_enhanced_loss:
            writer.add_scalar('Train/Char_Loss', char_meter.avg, epoch)
            writer.add_scalar('Train/SSIM_Loss', ssim_loss_meter.avg, epoch)
            writer.add_scalar('Train/Perceptual_Loss', perceptual_meter.avg, epoch)
            writer.add_scalar('Train/Color_Loss', color_meter.avg, epoch)
            writer.add_scalar('Train/Spa_Loss', spa_meter.avg, epoch)
            writer.add_scalar('Train/Exp_Loss', exp_meter.avg, epoch)
        else:
            writer.add_scalar('Train/L1_Loss', l1_meter.avg, epoch)
            writer.add_scalar('Train/SSIM_Loss', ssim_loss_meter.avg, epoch)

    return loss_meter.avg, psnr_meter.avg, ssim_meter.avg


@torch.no_grad()
def validate(model, val_loader, criterion, epoch, args, logger, writer=None):
    """Validate the model"""
    model.eval()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    l1_meter = AverageMeter()
    ssim_loss_meter = AverageMeter()

    l1_loss_fn = nn.L1Loss()
    ssim_loss_fn = SSIMLoss()

    for low, high, filename in val_loader:
        low = low.cuda()
        high = high.cuda()

        _, _, enhanced = model(low)
        enhanced = enhanced.clamp(0, 1)

        criterion_output = criterion(enhanced, high)

        # Handle different loss function return types
        if args.loss_type == 'enhanced':
            loss, loss_dict = criterion_output
        else:
            loss = criterion_output

        l1_loss = l1_loss_fn(enhanced, high)
        ssim_loss = ssim_loss_fn(enhanced, high)
        psnr = calculate_psnr(enhanced, high)
        ssim_val = calculate_ssim(enhanced, high)

        loss_meter.update(loss.item(), low.size(0))
        psnr_meter.update(psnr, low.size(0))
        ssim_meter.update(ssim_val, low.size(0))
        l1_meter.update(l1_loss.item(), low.size(0))
        ssim_loss_meter.update(ssim_loss.item(), low.size(0))

    msg = (f'Validation - Loss: {loss_meter.avg:.4f} (L1: {l1_meter.avg:.4f}, SSIM: {ssim_loss_meter.avg:.4f}) '
           f'PSNR: {psnr_meter.avg:.2f} SSIM: {ssim_meter.avg:.4f}')
    logger.info(msg)

    # Log to tensorboard
    if writer:
        writer.add_scalar('Val/Loss', loss_meter.avg, epoch)
        writer.add_scalar('Val/L1_Loss', l1_meter.avg, epoch)
        writer.add_scalar('Val/SSIM_Loss', ssim_loss_meter.avg, epoch)
        writer.add_scalar('Val/PSNR', psnr_meter.avg, epoch)
        writer.add_scalar('Val/SSIM', ssim_meter.avg, epoch)

    return loss_meter.avg, psnr_meter.avg, ssim_meter.avg


def main():
    args = parse_args()

    # Setup
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    set_seed(args.seed)

    # Create save directory
    exp_name = f'{args.model}_{args.local_type}' if args.model == 'iat_lsnet' else args.model
    save_dir = os.path.join(args.save_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)

    # Setup logger
    logger, log_file = setup_logger(save_dir)
    logger.info(f'Experiment: {exp_name}')
    logger.info(f'Log file: {log_file}')
    logger.info(f'Arguments: {args}')

    # Tensorboard
    tb_log_dir = os.path.join(save_dir, 'tensorboard')
    writer = SummaryWriter(log_dir=tb_log_dir)
    logger.info(f'Tensorboard log dir: {tb_log_dir}')

    # Data
    logger.info('Loading data...')
    train_dataset = lowlight_loader(
        args.train_path, mode='train', patch_size=args.patch_size,
        use_noise_aug=args.use_noise_aug, use_color_jitter=args.use_color_jitter,
        rotation_degrees=args.rotation_degrees
    )
    val_dataset = lowlight_loader(args.val_path, mode='test', patch_size=args.patch_size)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    logger.info(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}')

    # Model
    logger.info('Building model...')
    model = build_model(args).cuda()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Model: {args.model}')
    logger.info(f'Total parameters: {total_params:,}')
    logger.info(f'Trainable parameters: {trainable_params:,}')

    # Loss and optimizer
    if args.loss_type == 'enhanced':
        criterion = EnhancedCombinedLoss(
            char_weight=args.l1_weight,
            ssim_weight=args.ssim_weight,
            perceptual_weight=args.perceptual_weight,
            color_weight=args.color_weight,
            spa_weight=args.spa_weight,
            exp_weight=args.exp_weight
        ).cuda()
        logger.info(f'Loss: Enhanced (Char={args.l1_weight}, SSIM={args.ssim_weight}, '
                   f'Perceptual={args.perceptual_weight}, Color={args.color_weight}, '
                   f'Spa={args.spa_weight}, Exp={args.exp_weight})')
    else:
        criterion = CombinedLoss(l1_weight=args.l1_weight, ssim_weight=args.ssim_weight).cuda()
        logger.info(f'Loss: Combined (L1={args.l1_weight}, SSIM={args.ssim_weight})')

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    logger.info(f'Optimizer: AdamW, lr={args.lr}, weight_decay={args.weight_decay}')

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    logger.info(f'Scheduler: CosineAnnealingLR, T_max={args.epochs}, eta_min={args.min_lr}')

    # Resume
    start_epoch = 1
    best_psnr = 0
    best_ssim = 0
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f'Loading checkpoint from {args.resume}')
            checkpoint = torch.load(args.resume)
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            start_epoch = checkpoint['epoch'] + 1
            best_psnr = checkpoint.get('best_psnr', 0)
            best_ssim = checkpoint.get('best_ssim', 0)
            logger.info(f'Resumed from epoch {start_epoch-1}, best PSNR: {best_psnr:.2f}, best SSIM: {best_ssim:.4f}')

    # Training loop
    logger.info('='*60)
    logger.info('Starting training...')
    logger.info('='*60)

    for epoch in range(start_epoch, args.epochs + 1):
        lr = scheduler.get_last_lr()[0]
        logger.info(f'\nEpoch {epoch}/{args.epochs}, LR: {lr:.6f}')

        # Log learning rate
        if writer:
            writer.add_scalar('Train/LR', lr, epoch)

        train_loss, train_psnr, train_ssim = train_one_epoch(
            model, train_loader, criterion, optimizer, epoch, args, logger, writer
        )

        # Log epoch summary for training
        logger.info(f'Train Epoch {epoch} Summary - Loss: {train_loss:.4f}, PSNR: {train_psnr:.2f}, SSIM: {train_ssim:.4f}')

        val_loss, val_psnr, val_ssim = validate(
            model, val_loader, criterion, epoch, args, logger, writer
        )

        scheduler.step()

        # Save checkpoint
        is_best_psnr = val_psnr > best_psnr
        is_best_ssim = val_ssim > best_ssim
        best_psnr = max(val_psnr, best_psnr)
        best_ssim = max(val_ssim, best_ssim)

        checkpoint = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_psnr': best_psnr,
            'best_ssim': best_ssim,
            'val_psnr': val_psnr,
            'val_ssim': val_ssim,
            'args': args
        }

        if is_best_psnr:
            torch.save(checkpoint, os.path.join(save_dir, 'best_model.pth'))
            logger.info(f'*** New best PSNR: {best_psnr:.2f} ***')

        if is_best_ssim:
            torch.save(checkpoint, os.path.join(save_dir, 'best_ssim_model.pth'))
            logger.info(f'*** New best SSIM: {best_ssim:.4f} ***')

        if epoch % args.save_freq == 0:
            torch.save(checkpoint, os.path.join(save_dir, f'epoch_{epoch}.pth'))
            logger.info(f'Checkpoint saved: epoch_{epoch}.pth')

        # Always save latest
        torch.save(checkpoint, os.path.join(save_dir, 'latest.pth'))

    # Save final model
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    logger.info('='*60)
    logger.info(f'Training completed!')
    logger.info(f'Best PSNR: {best_psnr:.2f}')
    logger.info(f'Best SSIM: {best_ssim:.4f}')
    logger.info('='*60)

    if writer:
        writer.close()


if __name__ == '__main__':
    main()
