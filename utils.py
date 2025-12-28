"""
Utility functions for IAT_LSNet training and evaluation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import exp
import torchvision.models as models


class L_color(nn.Module):
    """Color constancy loss"""
    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, x):
        b, c, h, w = x.shape
        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
        Drg = torch.pow(mr - mg, 2)
        Drb = torch.pow(mr - mb, 2)
        Dgb = torch.pow(mb - mg, 2)
        k = torch.pow(torch.pow(Drg, 2) + torch.pow(Drb, 2) + torch.pow(Dgb, 2), 0.5)
        return k


class L_spa(nn.Module):
    """Spatial consistency loss"""
    def __init__(self):
        super(L_spa, self).__init__()
        kernel_left = torch.FloatTensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_right = torch.FloatTensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]]).cuda().unsqueeze(0).unsqueeze(0)
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance):
        b, c, h, w = org.shape
        org_mean = torch.mean(org, 1, keepdim=True)
        enhance_mean = torch.mean(enhance, 1, keepdim=True)

        org_pool = self.pool(org_mean)
        enhance_pool = self.pool(enhance_mean)

        D_org_left = F.conv2d(org_pool, self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool, self.weight_right, padding=1)
        D_org_up = F.conv2d(org_pool, self.weight_up, padding=1)
        D_org_down = F.conv2d(org_pool, self.weight_down, padding=1)

        D_enhance_left = F.conv2d(enhance_pool, self.weight_left, padding=1)
        D_enhance_right = F.conv2d(enhance_pool, self.weight_right, padding=1)
        D_enhance_up = F.conv2d(enhance_pool, self.weight_up, padding=1)
        D_enhance_down = F.conv2d(enhance_pool, self.weight_down, padding=1)

        D_left = torch.pow(D_org_left - D_enhance_left, 2)
        D_right = torch.pow(D_org_right - D_enhance_right, 2)
        D_up = torch.pow(D_org_up - D_enhance_up, 2)
        D_down = torch.pow(D_org_down - D_enhance_down, 2)
        E = (D_left + D_right + D_up + D_down)
        return E


class L_exp(nn.Module):
    """Exposure control loss"""
    def __init__(self, patch_size=16, mean_val=0.6):
        super(L_exp, self).__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val

    def forward(self, x):
        b, c, h, w = x.shape
        x = torch.mean(x, 1, keepdim=True)
        mean = self.pool(x)
        d = torch.mean(torch.pow(mean - torch.FloatTensor([self.mean_val]).cuda(), 2))
        return d


class L_TV(nn.Module):
    """Total variation loss"""
    def __init__(self, TVLoss_weight=1):
        super(L_TV, self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = (x.size()[2] - 1) * x.size()[3]
        count_w = x.size()[2] * (x.size()[3] - 1)
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.TVLoss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size


def gaussian(window_size, sigma):
    """Generate Gaussian kernel"""
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    """Create 2D Gaussian window"""
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    """Compute SSIM"""
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class SSIM(nn.Module):
    """SSIM loss module"""
    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            self.window = window
            self.channel = channel

        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)


def ssim(img1, img2, window_size=11, size_average=True):
    """Compute SSIM between two images"""
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    return _ssim(img1, img2, window, window_size, channel, size_average)


class SSIMLoss(nn.Module):
    """1 - SSIM as loss"""
    def __init__(self):
        super(SSIMLoss, self).__init__()
        self.ssim = SSIM()

    def forward(self, img1, img2):
        return 1 - self.ssim(img1, img2)


class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1 variant)"""
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))
        return loss


class CombinedLoss(nn.Module):
    """Combined L1 + SSIM loss"""
    def __init__(self, l1_weight=1.0, ssim_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

    def forward(self, pred, target):
        l1 = self.l1_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        return self.l1_weight * l1 + self.ssim_weight * ssim


class VGGPerceptualLoss(nn.Module):
    """VGG-based perceptual loss for better texture and color"""
    def __init__(self, layers=[2, 7, 12, 21], weights=[1.0, 1.0, 1.0, 1.0]):
        super(VGGPerceptualLoss, self).__init__()
        vgg = models.vgg16(pretrained=True).features
        self.layers = layers
        self.weights = weights
        self.slices = nn.ModuleList()

        prev_layer = 0
        for layer in layers:
            self.slices.append(nn.Sequential(*list(vgg.children())[prev_layer:layer]))
            prev_layer = layer

        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False

        # Normalization for VGG (ImageNet stats)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        pred = self.normalize(pred)
        target = self.normalize(target)

        loss = 0.0
        pred_feat = pred
        target_feat = target

        for i, slice_net in enumerate(self.slices):
            pred_feat = slice_net(pred_feat)
            target_feat = slice_net(target_feat)
            loss += self.weights[i] * F.l1_loss(pred_feat, target_feat)

        return loss


class ColorConsistencyLoss(nn.Module):
    """
    Color consistency loss to prevent color shift
    Measures the difference in color distribution between pred and target
    """
    def __init__(self):
        super(ColorConsistencyLoss, self).__init__()

    def forward(self, pred, target):
        # Mean color difference per channel
        pred_mean = torch.mean(pred, dim=[2, 3], keepdim=True)
        target_mean = torch.mean(target, dim=[2, 3], keepdim=True)
        mean_loss = F.l1_loss(pred_mean, target_mean)

        # Standard deviation difference per channel
        pred_std = torch.std(pred, dim=[2, 3], keepdim=True)
        target_std = torch.std(target, dim=[2, 3], keepdim=True)
        std_loss = F.l1_loss(pred_std, target_std)

        # Color histogram correlation loss (simplified)
        pred_rgb = pred.view(pred.size(0), 3, -1)
        target_rgb = target.view(target.size(0), 3, -1)

        # Compute channel correlation
        pred_corr = torch.bmm(pred_rgb, pred_rgb.transpose(1, 2)) / pred_rgb.size(2)
        target_corr = torch.bmm(target_rgb, target_rgb.transpose(1, 2)) / target_rgb.size(2)
        corr_loss = F.l1_loss(pred_corr, target_corr)

        return mean_loss + 0.5 * std_loss + 0.5 * corr_loss


class EnhancedCombinedLoss(nn.Module):
    """
    Enhanced loss function with multiple components:
    - Charbonnier Loss (smooth L1)
    - SSIM Loss
    - VGG Perceptual Loss
    - Color Consistency Loss
    - Spatial Consistency Loss (L_spa)
    - Exposure Control Loss (L_exp)
    """
    def __init__(self, char_weight=1.0, ssim_weight=1.0,
                 perceptual_weight=0.1, color_weight=0.5,
                 spa_weight=0.1, exp_weight=0.1):
        super(EnhancedCombinedLoss, self).__init__()
        self.char_loss = CharbonnierLoss(eps=1e-3)
        self.ssim_loss = SSIMLoss()
        self.perceptual_loss = VGGPerceptualLoss()
        self.color_loss = ColorConsistencyLoss()
        self.spa_loss = L_spa()
        self.exp_loss = L_exp(patch_size=16, mean_val=0.6)

        self.char_weight = char_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        self.color_weight = color_weight
        self.spa_weight = spa_weight
        self.exp_weight = exp_weight

    def forward(self, pred, target):
        char = self.char_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        perceptual = self.perceptual_loss(pred, target)
        color = self.color_loss(pred, target)
        spa = torch.mean(self.spa_loss(target, pred))  # Note: L_spa takes (org, enhance) order, returns tensor
        exp = self.exp_loss(pred)

        total_loss = (self.char_weight * char +
                      self.ssim_weight * ssim +
                      self.perceptual_weight * perceptual +
                      self.color_weight * color +
                      self.spa_weight * spa +
                      self.exp_weight * exp)

        return total_loss, {
            'char': char.item(),
            'ssim': ssim.item(),
            'perceptual': perceptual.item(),
            'color': color.item(),
            'spa': spa.item(),
            'exp': exp.item()
        }


def calculate_psnr(img1, img2):
    """Calculate PSNR between two images"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 1.0
    psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return psnr.item()


def calculate_ssim(img1, img2):
    """Calculate SSIM between two images"""
    return ssim(img1, img2).item()


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
