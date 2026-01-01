"""
Data loader for Stage 1 training: Pre-generated 256x256 patches
Adapted from IAT's lol_v1_new.py
"""
import os
import os.path as osp

import torch
import torch.utils.data as data

import numpy as np
from PIL import Image
from glob import glob
import random
import torchvision.transforms.functional as TF

# Set random seed for reproducibility
random.seed(1143)


def populate_train_list(images_path, mode='train'):
    """Get list of image paths"""
    image_list_lowlight = glob(images_path + '*.png')
    train_list = image_list_lowlight

    if mode == 'train':
        random.shuffle(train_list)

    return train_list


class lowlight_loader_patch(data.Dataset):
    """
    Data loader for pre-generated 256x256 patches (Stage 1 training).

    Args:
        images_path: Path to low-light patch directory
        mode: 'train' for training (with augmentation), 'test' for validation (no augmentation)
    """

    def __init__(self, images_path, mode='train'):
        self.train_list = populate_train_list(images_path, mode)
        self.mode = mode
        self.data_list = self.train_list
        print(f"Total {mode} patches:", len(self.train_list))

    def __getitem__(self, index):
        data_lowlight_path = self.data_list[index]

        if self.mode == 'train':
            # Load pre-generated patches (already 256x256, no cropping needed)
            data_lowlight = Image.open(data_lowlight_path).convert('RGB')
            data_highlight = Image.open(data_lowlight_path.replace('low', 'high')).convert('RGB')

            # Convert to tensor
            data_lowlight = TF.to_tensor(data_lowlight)
            data_highlight = TF.to_tensor(data_highlight)

            # Random augmentation (8 types)
            aug = random.randint(0, 8)

            # Apply augmentations
            if aug == 1:
                # Horizontal flip
                data_lowlight = data_lowlight.flip(1)
                data_highlight = data_highlight.flip(1)
            elif aug == 2:
                # Vertical flip
                data_lowlight = data_lowlight.flip(2)
                data_highlight = data_highlight.flip(2)
            elif aug == 3:
                # Rotate 90 degrees
                data_lowlight = torch.rot90(data_lowlight, dims=(1, 2))
                data_highlight = torch.rot90(data_highlight, dims=(1, 2))
            elif aug == 4:
                # Rotate 180 degrees
                data_lowlight = torch.rot90(data_lowlight, dims=(1, 2), k=2)
                data_highlight = torch.rot90(data_highlight, dims=(1, 2), k=2)
            elif aug == 5:
                # Rotate 270 degrees
                data_lowlight = torch.rot90(data_lowlight, dims=(1, 2), k=3)
                data_highlight = torch.rot90(data_highlight, dims=(1, 2), k=3)
            elif aug == 6:
                # Rotate 90 + horizontal flip
                data_lowlight = torch.rot90(data_lowlight.flip(1), dims=(1, 2))
                data_highlight = torch.rot90(data_highlight.flip(1), dims=(1, 2))
            elif aug == 7:
                # Rotate 90 + vertical flip
                data_lowlight = torch.rot90(data_lowlight.flip(2), dims=(1, 2))
                data_highlight = torch.rot90(data_highlight.flip(2), dims=(1, 2))
            # aug == 0: no augmentation

            filename = os.path.splitext(os.path.split(data_lowlight_path)[-1])[0]

            return data_lowlight, data_highlight, filename

        elif self.mode == 'test':
            # Load full-resolution images for validation (no cropping, no augmentation)
            data_lowlight = Image.open(data_lowlight_path).convert('RGB')
            data_highlight = Image.open(data_lowlight_path.replace('low', 'high')).convert('RGB')

            data_lowlight = TF.to_tensor(data_lowlight)
            data_highlight = TF.to_tensor(data_highlight)

            filename = os.path.splitext(os.path.split(data_lowlight_path)[-1])[0]

            return data_lowlight, data_highlight, filename

    def __len__(self):
        return len(self.data_list)


if __name__ == "__main__":
    # Test the data loader
    import sys

    if len(sys.argv) > 1:
        images_path = sys.argv[1]
    else:
        images_path = '/mnt/d/GraduateDesign/lol_dataset/our485_patch/low/'

    print("Testing patch data loader...")
    print(f"Images path: {images_path}")

    train_dataset = lowlight_loader_patch(images_path, mode='train')
    print(f"Number of training patches: {len(train_dataset)}")

    # Test loading a few samples
    for i in range(min(3, len(train_dataset))):
        low, high, filename = train_dataset[i]
        print(f"Sample {i+1}: {filename}, Low shape: {low.shape}, High shape: {high.shape}")

    print("Data loader test completed successfully!")
