"""
Stage 2 Training: Fine-tune on full-resolution images
Based on Stage 1 training script with IAT-specific modifications for fine-tuning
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
from data_loaders.lol_v1_whole import lowlight_loader_whole
from utils import calculate_psnr, calculate_ssim, AverageMeter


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
    parser = argparse.ArgumentParser(description='Stage 2 Training: Full-resolution fine-tuning for IAT_LSNet')

    # Data paths
    parser.add_argument('--train_path', type=str,
                        default='/mnt/d/GraduateDesign/lol_dataset/our485/low/',
                        help='Path to training full-resolution low-light images')
    parser.add_argument('--val_path', type=str,
                        default='/mnt/d/GraduateDesign/lol_dataset/eval15/low/',
                        help='Path to validation low-light images')

    # Model
    parser.add_argument('--model', type=str, default='iat_lsnet',
                        choices=['iat', 'iat_lsnet'],
                        help='Model type')
    parser.add_argument('--local_type', type=str, default='ls',
                        choices=['ls', 'hybrid', 'mixed', 'ccc'],
                        help='Local network type for IAT_LSNet (must match Stage 1)')
    parser.add_argument('--with_global', action='store_true', default=True,
                        help='Use global network')

    # Pretrained model
    parser.add_argument('--pretrain_dir', type=str,
                        default='./workdirs/two_stage/stage1_ls/best_Epoch.pth',
                        help='Path to Stage 1 pretrained model (best_Epoch.pth)')

    # Training
    parser.add_argument('--epochs', type=int, default=400,
                        help='Number of epochs (default: 400 for Stage 2)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size (reduce to 4 or 2 if OOM)')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4 for Stage 2, half of Stage 1)')
    parser.add_argument('--weight_decay', type=float, default=0.0001,
                        help='Weight decay (default: 0.0001 for Stage 2, reduced from Stage 1)')

    # Checkpoints
    parser.add_argument('--save_dir', type=str, default='./workdirs/two_stage/stage2_ls',
                        help='Directory to save checkpoints')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save checkpoint every N epochs')

    # Other
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of data loading workers (increased from Stage 1)')
    parser.add_argument('--gpu', type=str, default='0',
                        help='GPU id to use')
    parser.add_argument('--seed', type=int, default=1143,
                        help='Random seed (default: 1143 matching IAT)')
    parser.add_argument('--log_freq', type=int, default=10,
                        help='Log frequency (default: 10)')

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


def load_pretrained_model(model, pretrain_path, logger):
    """Load pretrained model from Stage 1"""
    if pretrain_path is None or not os.path.exists(pretrain_path):
        logger.warning(f'Pretrained model not found: {pretrain_path}')
        logger.warning('Training from scratch...')
        return False

    logger.info(f'Loading pretrained model from: {pretrain_path}')

    try:
        checkpoint = torch.load(pretrain_path, map_location='cpu')

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            # Full checkpoint with multiple keys
            state_dict = checkpoint['model']
            logger.info(f'Loaded full checkpoint (epoch: {checkpoint.get("epoch", "N/A")})')
        else:
            # Just state_dict
            state_dict = checkpoint
            logger.info('Loaded state dict')

        # Load state dict
        model.load_state_dict(state_dict, strict=True)
        logger.info('Pretrained model loaded successfully!')
        return True

    except Exception as e:
        logger.error(f'Error loading pretrained model: {e}')
        logger.warning('Training from scratch...')
        return False


def train_one_epoch(model, train_loader, criterion, optimizer, epoch, args, logger, writer=None):
    """Train for one epoch"""
    model.train()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    start_time = time.time()

    for i, (low, high, _) in enumerate(train_loader):
        low = low.cuda()
        high = high.cuda()

        # Forward
        _, _, enhanced = model(low)
        loss = criterion(enhanced, high)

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

        if (i + 1) % args.log_freq == 0:
            elapsed = time.time() - start_time
            msg = (f'Epoch [{epoch}][{i+1}/{len(train_loader)}] '
                   f'Loss: {loss_meter.avg:.4f} '
                   f'PSNR: {psnr_meter.avg:.2f} SSIM: {ssim_meter.avg:.4f} '
                   f'Time: {elapsed:.1f}s')
            logger.info(msg)

    # Log to tensorboard
    if writer:
        writer.add_scalar('Train/Loss', loss_meter.avg, epoch)
        writer.add_scalar('Train/PSNR', psnr_meter.avg, epoch)
        writer.add_scalar('Train/SSIM', ssim_meter.avg, epoch)

    return loss_meter.avg, psnr_meter.avg, ssim_meter.avg


@torch.no_grad()
def validate(model, val_loader, criterion, epoch, args, logger, writer=None):
    """Validate the model"""
    model.eval()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    for low, high, filename in val_loader:
        low = low.cuda()
        high = high.cuda()

        _, _, enhanced = model(low)
        enhanced = enhanced.clamp(0, 1)

        loss = criterion(enhanced, high)
        psnr = calculate_psnr(enhanced, high)
        ssim_val = calculate_ssim(enhanced, high)

        loss_meter.update(loss.item(), low.size(0))
        psnr_meter.update(psnr, low.size(0))
        ssim_meter.update(ssim_val, low.size(0))

    msg = (f'Validation - Loss: {loss_meter.avg:.4f} '
           f'PSNR: {psnr_meter.avg:.2f} SSIM: {ssim_meter.avg:.4f}')
    logger.info(msg)

    # Log to tensorboard
    if writer:
        writer.add_scalar('Val/Loss', loss_meter.avg, epoch)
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
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    # Setup logger
    logger, log_file = setup_logger(save_dir)
    logger.info('='*60)
    logger.info('Stage 2 Training: Full-Resolution Fine-tuning')
    logger.info('='*60)
    logger.info(f'Experiment: {exp_name}')
    logger.info(f'Save directory: {save_dir}')
    logger.info(f'Log file: {log_file}')
    logger.info(f'Arguments: {args}')

    # Tensorboard
    tb_log_dir = os.path.join(save_dir, 'tensorboard')
    writer = SummaryWriter(log_dir=tb_log_dir)
    logger.info(f'Tensorboard log dir: {tb_log_dir}')

    # Data
    logger.info('Loading data...')
    train_dataset = lowlight_loader_whole(args.train_path, mode='train')
    val_dataset = lowlight_loader_whole(args.val_path, mode='test')

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    logger.info(f'Train images: {len(train_dataset)}, Val images: {len(val_dataset)}')
    logger.info(f'Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')

    # Model
    logger.info('Building model...')
    model = build_model(args).cuda()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Model: {args.model}')
    if args.model == 'iat_lsnet':
        logger.info(f'Local type: {args.local_type}')
    logger.info(f'Total parameters: {total_params:,}')
    logger.info(f'Trainable parameters: {trainable_params:,}')

    # Load pretrained model from Stage 1
    logger.info('='*60)
    load_pretrained_model(model, args.pretrain_dir, logger)
    logger.info('='*60)

    # Loss and optimizer (matching IAT Stage 2)
    criterion = nn.L1Loss().cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                          betas=(0.9, 0.999), eps=1e-8,
                          weight_decay=args.weight_decay)
    logger.info(f'Loss: L1Loss (pure L1, matching IAT)')
    logger.info(f'Optimizer: Adam, lr={args.lr}, weight_decay={args.weight_decay}')

    # Learning rate scheduler (per epoch, matching IAT)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    logger.info(f'Scheduler: CosineAnnealingLR, T_max={args.epochs} (per epoch)')

    # Training loop
    logger.info('='*60)
    logger.info('Starting Stage 2 training...')
    logger.info('='*60)

    best_ssim = 0
    best_psnr = 0

    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]['lr']
        logger.info(f'\nEpoch {epoch}/{args.epochs}, LR: {lr:.6f}')

        # Log learning rate
        if writer:
            writer.add_scalar('Train/LR', lr, epoch)

        epoch_start_time = time.time()

        train_loss, train_psnr, train_ssim = train_one_epoch(
            model, train_loader, criterion, optimizer, epoch, args, logger, writer
        )

        # Log epoch summary for training
        logger.info(f'Train Epoch {epoch} Summary - Loss: {train_loss:.4f}, PSNR: {train_psnr:.2f}, SSIM: {train_ssim:.4f}')

        val_loss, val_psnr, val_ssim = validate(
            model, val_loader, criterion, epoch, args, logger, writer
        )

        # Scheduler step (per epoch, matching IAT)
        scheduler.step()

        epoch_time = time.time() - epoch_start_time
        logger.info(f'Epoch {epoch} completed in {epoch_time:.1f}s')

        # Estimate remaining time
        epochs_left = args.epochs - epoch
        estimated_time = epoch_time * epochs_left
        hours = int(estimated_time // 3600)
        minutes = int((estimated_time % 3600) // 60)
        logger.info(f'Estimated remaining time: {hours}h {minutes}m')

        # Save best model based on SSIM (matching IAT)
        is_best_ssim = val_ssim > best_ssim
        is_best_psnr = val_psnr > best_psnr
        best_ssim = max(val_ssim, best_ssim)
        best_psnr = max(val_psnr, best_psnr)

        if is_best_ssim:
            # Save as best_Epoch.pth (matching IAT naming convention)
            best_path = os.path.join(save_dir, 'best_Epoch.pth')
            torch.save(model.state_dict(), best_path)
            logger.info(f'*** New best SSIM: {best_ssim:.4f} - Saved to {best_path} ***')

        # Save periodic checkpoints
        if epoch % args.save_freq == 0:
            checkpoint_path = os.path.join(save_dir, f'epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_ssim': best_ssim,
                'best_psnr': best_psnr,
                'val_ssim': val_ssim,
                'val_psnr': val_psnr,
                'args': args
            }, checkpoint_path)
            logger.info(f'Checkpoint saved: epoch_{epoch}.pth')

    # Save final model
    final_path = os.path.join(save_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_path)

    logger.info('='*60)
    logger.info(f'Stage 2 training completed!')
    logger.info(f'Best SSIM: {best_ssim:.4f}')
    logger.info(f'Best PSNR: {best_psnr:.2f}')
    logger.info(f'Best model saved to: {os.path.join(save_dir, "best_Epoch.pth")}')
    logger.info('='*60)

    if writer:
        writer.close()


if __name__ == '__main__':
    main()
