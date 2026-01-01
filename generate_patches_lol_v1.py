"""
Generate 256x256 patches from LOL-v1 training images for two-stage training.
Adapted from IAT's LOL_patch.py (https://github.com/cuiziteng/Illumination-Adaptive-Transformer)
"""
from glob import glob
from tqdm import tqdm
import numpy as np
import os
from natsort import natsorted
import cv2
from joblib import Parallel, delayed
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Generate patches from full resolution images for LOL-v1 dataset')
    parser.add_argument('--src_dir',
                        default='/mnt/d/GraduateDesign/lol_dataset/our485',
                        type=str,
                        help='Directory for full resolution images')
    parser.add_argument('--tar_dir',
                        default='/mnt/d/GraduateDesign/lol_dataset/our485_patch',
                        type=str,
                        help='Directory for image patches')
    parser.add_argument('--ps',
                        default=256,
                        type=int,
                        help='Patch size (default: 256)')
    parser.add_argument('--num_patches',
                        default=10,
                        type=int,
                        help='Number of patches per image (default: 10)')
    parser.add_argument('--num_cores',
                        default=6,
                        type=int,
                        help='Number of CPU cores for parallel processing (default: 6)')

    return parser.parse_args()


def save_patches(i, low_files, high_files, low_patch_dir, high_patch_dir, ps, num_patches):
    """
    Generate and save random patches from a single image pair.

    Args:
        i: Image index
        low_files: List of low-light image paths
        high_files: List of high-light image paths
        low_patch_dir: Output directory for low-light patches
        high_patch_dir: Output directory for high-light patches
        ps: Patch size
        num_patches: Number of patches to generate per image
    """
    low_file = low_files[i]
    high_file = high_files[i]

    # Read images
    low_img = cv2.imread(low_file)
    high_img = cv2.imread(high_file)

    if low_img is None or high_img is None:
        print(f"Warning: Failed to read image pair {i+1}, skipping...")
        return

    H, W = low_img.shape[0], low_img.shape[1]

    # Check if image is large enough for patches
    if H < ps or W < ps:
        print(f"Warning: Image {i+1} ({H}x{W}) is smaller than patch size ({ps}x{ps}), skipping...")
        return

    # Generate random patches
    for j in range(num_patches):
        # Random position for patch extraction
        rr = np.random.randint(0, H - ps)
        cc = np.random.randint(0, W - ps)

        # Extract patches at the same position
        low_patch = low_img[rr:rr + ps, cc:cc + ps, :]
        high_patch = high_img[rr:rr + ps, cc:cc + ps, :]

        # Save patches with naming convention: {image_id}_{patch_id}.png
        low_patch_path = os.path.join(low_patch_dir, f'{i+1}_{j+1}.png')
        high_patch_path = os.path.join(high_patch_dir, f'{i+1}_{j+1}.png')

        cv2.imwrite(low_patch_path, low_patch)
        cv2.imwrite(high_patch_path, high_patch)


def main():
    args = parse_args()

    print("="*60)
    print("LOL-v1 Patch Generation for Two-Stage Training")
    print("="*60)
    print(f"Source directory: {args.src_dir}")
    print(f"Target directory: {args.tar_dir}")
    print(f"Patch size: {args.ps}x{args.ps}")
    print(f"Patches per image: {args.num_patches}")
    print(f"CPU cores: {args.num_cores}")
    print("="*60)

    # Set random seed for reproducibility
    np.random.seed(1143)

    # Create output directories
    low_patch_dir = os.path.join(args.tar_dir, 'low')
    high_patch_dir = os.path.join(args.tar_dir, 'high')

    # Remove existing patch directory if it exists
    if os.path.exists(args.tar_dir):
        print(f"Warning: Target directory {args.tar_dir} already exists.")
        response = input("Do you want to remove it and continue? (yes/no): ")
        if response.lower() in ['yes', 'y']:
            import shutil
            shutil.rmtree(args.tar_dir)
            print(f"Removed existing directory: {args.tar_dir}")
        else:
            print("Aborted. Please specify a different target directory.")
            return

    # Create directories
    os.makedirs(low_patch_dir, exist_ok=True)
    os.makedirs(high_patch_dir, exist_ok=True)
    print(f"Created directories: {low_patch_dir}, {high_patch_dir}")

    # Get sorted file lists
    files = natsorted(glob(os.path.join(args.src_dir, '*', '*.png')))

    if len(files) == 0:
        print(f"Error: No PNG files found in {args.src_dir}")
        return

    low_files, high_files = [], []

    # Separate low and high files
    for file_ in files:
        filename = os.path.split(file_)[-2]  # Get parent directory name
        if 'low' in filename:
            low_files.append(file_)
        elif 'high' in filename:
            high_files.append(file_)

    print(f"Found {len(low_files)} low-light images")
    print(f"Found {len(high_files)} high-light images")

    if len(low_files) != len(high_files):
        print("Error: Number of low and high images don't match!")
        return

    if len(low_files) == 0:
        print("Error: No image pairs found!")
        return

    num_images = len(low_files)
    total_patches = num_images * args.num_patches

    print(f"\nGenerating {total_patches} patches from {num_images} images...")
    print("="*60)

    # Parallel patch generation
    Parallel(n_jobs=args.num_cores)(
        delayed(save_patches)(i, low_files, high_files, low_patch_dir, high_patch_dir,
                            args.ps, args.num_patches)
        for i in tqdm(range(num_images), desc="Processing images")
    )

    # Verify patch generation
    low_patches = glob(os.path.join(low_patch_dir, '*.png'))
    high_patches = glob(os.path.join(high_patch_dir, '*.png'))

    print("="*60)
    print("Patch generation completed!")
    print(f"Low-light patches generated: {len(low_patches)}")
    print(f"High-light patches generated: {len(high_patches)}")
    print(f"Expected: {total_patches}")

    if len(low_patches) == total_patches and len(high_patches) == total_patches:
        print("✓ All patches generated successfully!")
    else:
        print("⚠ Warning: Some patches may be missing.")

    print("="*60)
    print(f"Patches saved to: {args.tar_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
