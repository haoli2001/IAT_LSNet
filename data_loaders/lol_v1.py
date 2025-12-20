"""
Data loader for LOL-v1 dataset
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

random.seed(1143)


def populate_train_list(images_path, mode='train'):
    image_list_lowlight = glob(images_path + '*.png')
    train_list = image_list_lowlight
    if mode == 'train':
        random.shuffle(train_list)
    return train_list


class lowlight_loader(data.Dataset):
    """
    Data loader for LOL-v1 dataset

    Args:
        images_path: Path to low-light images
        mode: 'train', 'val', or 'test'
        patch_size: Size of training patches (default: 256)
    """

    def __init__(self, images_path, mode='train', patch_size=256):
        self.train_list = populate_train_list(images_path, mode)
        self.mode = mode
        self.data_list = self.train_list
        self.patch_size = patch_size
        print(f"Total {mode} examples:", len(self.train_list))

    def __getitem__(self, index):
        data_lowlight_path = self.data_list[index]
        ps = self.patch_size

        if self.mode == 'train':
            data_lowlight = Image.open(data_lowlight_path).convert('RGB')
            data_highlight = Image.open(data_lowlight_path.replace('low', 'high')).convert('RGB')
            w, h = data_lowlight.size

            data_lowlight = TF.to_tensor(data_lowlight)
            data_highlight = TF.to_tensor(data_highlight)
            hh, ww = data_highlight.shape[1], data_highlight.shape[2]

            # Random crop
            rr = random.randint(0, hh - ps)
            cc = random.randint(0, ww - ps)
            aug = random.randint(0, 8)

            data_lowlight = data_lowlight[:, rr:rr + ps, cc:cc + ps]
            data_highlight = data_highlight[:, rr:rr + ps, cc:cc + ps]

            # Data Augmentations
            if aug == 1:
                data_lowlight = data_lowlight.flip(1)
                data_highlight = data_highlight.flip(1)
            elif aug == 2:
                data_lowlight = data_lowlight.flip(2)
                data_highlight = data_highlight.flip(2)
            elif aug == 3:
                data_lowlight = torch.rot90(data_lowlight, dims=(1, 2))
                data_highlight = torch.rot90(data_highlight, dims=(1, 2))
            elif aug == 4:
                data_lowlight = torch.rot90(data_lowlight, dims=(1, 2), k=2)
                data_highlight = torch.rot90(data_highlight, dims=(1, 2), k=2)
            elif aug == 5:
                data_lowlight = torch.rot90(data_lowlight, dims=(1, 2), k=3)
                data_highlight = torch.rot90(data_highlight, dims=(1, 2), k=3)
            elif aug == 6:
                data_lowlight = torch.rot90(data_lowlight.flip(1), dims=(1, 2))
                data_highlight = torch.rot90(data_highlight.flip(1), dims=(1, 2))
            elif aug == 7:
                data_lowlight = torch.rot90(data_lowlight.flip(2), dims=(1, 2))
                data_highlight = torch.rot90(data_highlight.flip(2), dims=(1, 2))

            filename = os.path.splitext(os.path.split(data_lowlight_path)[-1])[0]
            return data_lowlight, data_highlight, filename

        elif self.mode == 'val':
            data_lowlight = Image.open(data_lowlight_path).convert('RGB')
            data_highlight = Image.open(data_lowlight_path.replace('low', 'high')).convert('RGB')

            if ps is not None:
                data_lowlight = TF.center_crop(data_lowlight, (ps, ps))
                data_highlight = TF.center_crop(data_highlight, (ps, ps))

            data_lowlight = TF.to_tensor(data_lowlight)
            data_highlight = TF.to_tensor(data_highlight)

            filename = os.path.splitext(os.path.split(data_lowlight_path)[-1])[0]
            return data_lowlight, data_highlight, filename

        elif self.mode == 'test':
            data_lowlight = Image.open(data_lowlight_path).convert('RGB')
            data_highlight = Image.open(data_lowlight_path.replace('low', 'high')).convert('RGB')

            data_lowlight = TF.to_tensor(data_lowlight)
            data_highlight = TF.to_tensor(data_highlight)

            filename = os.path.splitext(os.path.split(data_lowlight_path)[-1])[0]
            return data_lowlight, data_highlight, filename

    def __len__(self):
        return len(self.data_list)


if __name__ == "__main__":
    # Test data loader
    images_path = '/mnt/d/GraduateDesign/lol_dataset/our485/low/'
    train_dataset = lowlight_loader(images_path, mode='train')
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=4, shuffle=True, num_workers=0, pin_memory=True
    )

    for iteration, (low, high, filename) in enumerate(train_loader):
        print(f"Batch {iteration}: low shape {low.shape}, high shape {high.shape}")
        if iteration >= 2:
            break
