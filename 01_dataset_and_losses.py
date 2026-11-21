import torch
from pathlib import Path
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import vgg19, VGG19_Weights

"""## UIEB Dataset

This class reads the degraded underwater images and matches each one with its reference image. Both images are resized to 256x256 and converted to tensors.

"""

# ============================================================
# 1) DATASET
# ============================================================

class UIEBDataset(Dataset):
    """Read paired UIEB images and resize/center-crop them."""

    IMG_EXTENSIONS = {".png"}

    def __init__(
        self,
        input_path: str,
        target_path: str,
        image_size: int,
    ):
        if type(image_size) is not int or image_size < 1:
            raise ValueError("image_size must be a positive integer.")

        self.input_path = Path(input_path)
        self.target_path = Path(target_path)
        self.image_size = image_size

        if not self.input_path.is_dir():
            raise FileNotFoundError(
                f"Input folder not found: {self.input_path}"
            )

        if not self.target_path.is_dir():
            raise FileNotFoundError(
                f"Target folder not found: {self.target_path}"
            )

        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor(),
        ])

        input_files = self._collect_images(self.input_path)
        target_files = self._collect_images(self.target_path)

        input_map = {p.stem: p for p in input_files}
        target_map = {p.stem: p for p in target_files}

        common_names = sorted(set(input_map) & set(target_map))

        if not common_names:
            raise ValueError(
                "No matching input/target image names were found. "
                "Check your UIEB folder paths."
            )

        self.pairs: List[Tuple[Path, Path]] = [
            (input_map[name], target_map[name])
            for name in common_names
        ]

        missing_targets = set(input_map) - set(target_map)

        if missing_targets:
            print(
                f"Warning: {len(missing_targets)} input image(s) "
                "have no target and will be ignored."
            )

        print(f"UIEBDataset: {len(self.pairs)} matched image pairs.")

    @classmethod
    def _collect_images(cls, folder: Path) -> List[Path]:
        return sorted(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in cls.IMG_EXTENSIONS
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        input_file, target_file = self.pairs[index]

        with Image.open(input_file) as image:
            input_tensor = self.transform(image.convert("RGB"))

        with Image.open(target_file) as image:
            target_tensor = self.transform(image.convert("RGB"))

        return input_tensor, target_tensor

# ============================================================
# 2) MOBILEIE BASELINE LOSS
# ============================================================

class OutlierAwareLoss(nn.Module):
    """
    MobileIE's Local-Variance/Outlier-Aware pixel loss idea.

    It gives adaptive weights to pixel errors based on how unusual
    they are relative to the error distribution in each image/channel.
    """

    def forward(self, prediction, target):
        delta = prediction - target

        # Same behavior as the official MobileIE implementation.
        std = delta.std(dim=(2, 3), keepdim=True) / (2 ** 0.5)
        mean = delta.mean(dim=(2, 3), keepdim=True)

        weight = torch.tanh(
            (delta - mean).abs() / (std + 1e-6)
        ).detach()

        return (delta.abs() * weight).mean()


class PSNRLoss(nn.Module):
    """
    Differentiable PSNR-based loss used by the official MobileIE code.
    """

    def forward(self, prediction, target):
        diff = prediction - target
        rmse = ((diff ** 2).mean(dim=(1, 2, 3)) + 1e-8).sqrt()

        psnr = 20 * torch.log10(1.0 / rmse).mean()

        # Official MobileIE converts PSNR to a minimization loss.
        loss = (50.0 - psnr) / 100.0
        return loss


class MobileIELoss(nn.Module):
    """
    Baseline loss for the MobileIE model.

    Official MobileIE UIE/LLE-style loss:
        OutlierAwareLoss
        + cosine color/similarity loss
        + 2 * PSNRLoss
    """

    def __init__(self):
        super().__init__()
        self.outlier_loss = OutlierAwareLoss()
        self.cosine_similarity = nn.CosineSimilarity(dim=1)
        self.psnr_loss = PSNRLoss()

    def forward(self, prediction, target):
        pixel_loss = self.outlier_loss(prediction, target)

        cosine_loss = (
            1.0
            - self.cosine_similarity(
                prediction.clamp(0, 1),
                target
            )
        ).mean()

        psnr_loss = self.psnr_loss(prediction, target)

        total_loss = pixel_loss + cosine_loss + 2.0 * psnr_loss
        return total_loss

"""## DICAM perceptual loss

For the second loss, I use a DICAM-inspired perceptual loss. It combines L1 loss, SSIM loss, and VGG19 feature loss so that the comparison also considers perceptual image quality.

"""

# ============================================================
# DICAM PERCEPTUAL LOSS
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights


# ------------------------------------------------------------
# Gaussian window for SSIM
# ------------------------------------------------------------

def gaussian(window_size, sigma):
    gauss = torch.tensor([
        torch.exp(
            torch.tensor(
                -((x - window_size // 2) ** 2) / (2 * sigma ** 2),
                dtype=torch.float32
            )
        )
        for x in range(window_size)
    ])

    return gauss / gauss.sum()


def create_window(window_size, channel):
    one_d = gaussian(window_size, 1.5).unsqueeze(1)

    two_d = one_d @ one_d.t()

    window = two_d.float().unsqueeze(0).unsqueeze(0)

    window = window.expand(
        channel,
        1,
        window_size,
        window_size
    ).contiguous()

    return window


# ------------------------------------------------------------
# SSIM
# ------------------------------------------------------------

def ssim(x, y, window_size=11):

    channel = x.size(1)

    window = create_window(
        window_size,
        channel
    ).to(x.device)

    padding = window_size // 2

    mu_x = F.conv2d(
        x,
        window,
        padding=padding,
        groups=channel
    )

    mu_y = F.conv2d(
        y,
        window,
        padding=padding,
        groups=channel
    )

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x2 = (
        F.conv2d(
            x * x,
            window,
            padding=padding,
            groups=channel
        )
        - mu_x2
    )

    sigma_y2 = (
        F.conv2d(
            y * y,
            window,
            padding=padding,
            groups=channel
        )
        - mu_y2
    )

    sigma_xy = (
        F.conv2d(
            x * y,
            window,
            padding=padding,
            groups=channel
        )
        - mu_xy
    )

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = (
        (2 * mu_xy + c1)
        * (2 * sigma_xy + c2)
    ) / (
        (mu_x2 + mu_y2 + c1)
        * (sigma_x2 + sigma_y2 + c2)
        + 1e-8
    )

    return ssim_map.mean()


# ------------------------------------------------------------
# VGG19 Feature Extractor
# ------------------------------------------------------------

class VGG19FeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        vgg = vgg19(
            weights=VGG19_Weights.IMAGENET1K_V1
        )

        # Extract features up to relu4_3
        self.features = vgg.features[:25]

        self.features.eval()

        for param in self.features.parameters():
            param.requires_grad = False

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)
        )

    def forward(self, x):

        x = x.clamp(0, 1)

        x = (
            x - self.mean
        ) / self.std

        return self.features(x)


# ------------------------------------------------------------
# DICAM Loss
# ------------------------------------------------------------

class DICAMLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.vgg = VGG19FeatureExtractor()

    def forward(
        self,
        prediction,
        target
    ):

        # 1. Pixel loss
        l1_loss = F.l1_loss(
            prediction,
            target
        )

        # 2. Structural similarity loss
        ssim_loss = (
            1.0
            - ssim(
                prediction.clamp(0, 1),
                target.clamp(0, 1)
            )
        )

        # 3. VGG perceptual feature loss
        prediction_features = self.vgg(
            prediction
        )

        with torch.no_grad():
            target_features = self.vgg(
                target
            )

        vgg_feature_loss = F.l1_loss(
            prediction_features,
            target_features
        )

        # Final perceptual loss
        total_loss = (
            l1_loss
            + ssim_loss
            + vgg_feature_loss
        )

        return total_loss

"""## Warm-up loss

This warm-up loss follows the MobileIE training idea. It is separate from the main baseline and perceptual losses and is mainly used during the early training stage.

"""

# ============================================================
# 4) WARM-UP LOSS
# ============================================================

class CharbonnierLoss(nn.Module):
    """
    Smooth robust pixel loss used in MobileIE warm-up.
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, prediction, target):
        return (
            F.mse_loss(prediction, target, reduction="none")
            + self.eps2
        ).sqrt().mean()


class WarmUpLoss(nn.Module):
    """
    MobileIE warm-up loss.

    Inputs:
        inputs        = degraded input image
        targets       = ground-truth/reference image
        enhanced      = warm-up enhanced output
        reconstructed = warm-up reconstructed input

    The original MobileIE warm-up objective is:
        Charbonnier(reconstructed, inputs)
        + Charbonnier(enhanced, targets)
        + cosine loss(enhanced, targets)
    """

    def __init__(self):
        super().__init__()
        self.charbonnier = CharbonnierLoss(eps=1e-8)
        self.cosine_similarity = nn.CosineSimilarity(dim=1)

    def forward(self, inputs, targets, enhanced, reconstructed):
        reconstruction_loss = self.charbonnier(
            reconstructed,
            inputs,
        )

        enhancement_loss = self.charbonnier(
            enhanced,
            targets,
        )

        cosine_loss = (
            1.0
            - self.cosine_similarity(
                enhanced.clamp(0, 1),
                targets
            )
        ).mean()

        return reconstruction_loss + enhancement_loss + cosine_loss
