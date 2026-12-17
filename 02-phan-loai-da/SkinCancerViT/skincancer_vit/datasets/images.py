from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from skincancer_vit.datasets.transforms import image_transform


class ImageDataset(Dataset):
    def __init__(self, frame, labels, transform, cache, train):
        self.indices = frame.rgb_index.tolist()
        self.rgb = np.memmap(cache, mode="r", dtype=np.uint8).reshape(-1, 224, 224, 3)
        if train:
            transform.transforms[1:1] = [
                transforms.RandomAffine(
                    degrees=15,
                    scale=(1.0, 1.10),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        self.paths = frame.image_path.tolist()
        self.targets = [labels.index(label) for label in frame.dx]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        pixels = self.transform(Image.fromarray(self.rgb[self.indices[index]]))
        return pixels, self.targets[index]


def build_loaders(name, seed, args, splits, labels):
    generators = {split: torch.Generator().manual_seed(seed) for split in splits}
    loaders = {
        split: DataLoader(
            ImageDataset(
                frame,
                labels,
                image_transform(name, train=split == "train"),
                Path(args.split_dir) / f"{split}.rgb",
                split == "train",
            ),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=0,
            generator=generators[split],
        )
        for split, frame in splits.items()
    }
    return generators, loaders
