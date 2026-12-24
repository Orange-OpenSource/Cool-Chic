import torch
import torch.nn.functional as F
from torch import Tensor

from coolchic.training.metrics.wasserstein import WassersteinLoss


class CircularWass(WassersteinLoss):
    def lowpass(self, x: Tensor, stride: int) -> Tensor:
        x_padded = F.pad(x, pad=(1, 1, 0, 0), mode="circular")
        x_padded = F.pad(x_padded, pad=(0, 0, 1, 1), mode="replicate")
        return F.conv2d(x_padded, self.lowpass_2d_kernel, stride=stride, padding=0)


# Global wasserstein_loss_module so that is is built only once
circular_wasserstein_loss_module = None


def circular_wasserstein_fn(decoded_img: Tensor, target_img: Tensor) -> Tensor:
    """Compute the wasserstein distance between two [1, 3, H, W] tensors.
    Dynamic range of the tensors is assumed to be [0., 1.]

    Args:
        decoded_img: Compressed image
        target_img: Reference image

    Returns:
        Tensor: Wasserstein distance (scalar value).
    """

    global circular_wasserstein_loss_module

    if circular_wasserstein_loss_module is None:
        circular_wasserstein_loss_module = torch.compile(CircularWass(), disable=True)

    if decoded_img.device != circular_wasserstein_loss_module.device:
        circular_wasserstein_loss_module.to_device(decoded_img.device)

    return circular_wasserstein_loss_module(decoded_img, target_img)
