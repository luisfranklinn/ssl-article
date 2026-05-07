import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import STL10
from torchvision import transforms
from skimage.color import rgb2lab, lab2rgb


class STL10Colorization(Dataset):
    """
    Wraps STL-10 and returns (L, ab) pairs in CIELAB space.
    L  → input  (1 channel, grayscale luminance)
    ab → target (2 channels, chrominance)
    """

    def __init__(self, root: str, split: str = "unlabeled", download: bool = True):
        self.data = STL10(
            root=root,
            split=split,
            download=download,
            transform=transforms.Compose([
                transforms.Resize((96, 96)),
                transforms.ToTensor(),          # [0, 1] RGB float
            ]),
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_rgb, _ = self.data[idx]

        # (C, H, W) → (H, W, C) numpy for skimage
        img_np = img_rgb.permute(1, 2, 0).numpy()

        # CIELAB conversion
        # L: [0, 100]   a: [-128, 127]   b: [-128, 127]
        lab = rgb2lab(img_np).astype(np.float32)

        L  = lab[:, :, 0:1]   # (H, W, 1)
        ab = lab[:, :, 1:3]   # (H, W, 2)

        # Normalise to [-1, 1] for stable training
        L_tensor  = torch.from_numpy(L).permute(2, 0, 1)   # (1, H, W)  / 50 - 1
        ab_tensor = torch.from_numpy(ab).permute(2, 0, 1)  # (2, H, W)

        L_norm  = L_tensor  / 50.0 - 1.0        # [0,100] → [-1, 1]
        ab_norm = ab_tensor / 110.0              # [-110,110] → ~[-1, 1]

        return L_norm, ab_norm


def lab_to_rgb(L_norm: torch.Tensor, ab_norm: torch.Tensor) -> np.ndarray:
    """
    Converts a normalised (L, ab) pair back to an RGB numpy image [0,1].
    Inputs: (1, H, W) and (2, H, W) tensors on CPU.
    """
    L  = (L_norm.squeeze(0).numpy() + 1.0) * 50.0   # [-1,1] → [0,100]
    ab = ab_norm.numpy() * 110.0                      # [-1,1] → [-110,110]

    lab = np.zeros((L.shape[0], L.shape[1], 3), dtype=np.float32)
    lab[:, :, 0]   = L
    lab[:, :, 1:3] = ab.transpose(1, 2, 0)

    rgb = lab2rgb(lab)
    return np.clip(rgb, 0, 1)
