import torch
from torch import Tensor

from coolchic.training.metrics.wasserstein import WassersteinLoss
from coolchic.training.metrics.ws_mse import precompute_erp_weights


class PolarSigmaWass(WassersteinLoss):
    def __init__(self, sigma_pole: int = 5):
        """
        sigma_pole: Controls the aggression of the polar summarization.
               Higher values push the poles to max summarization faster.
        """
        super().__init__()
        self.sigma_pole = sigma_pole

    def multi_wasserstein_distortion(
        self,
        decoded_features: list[Tensor],
        target_features: list[Tensor],
        img_size: tuple[int, int],
        log2_sigma: int = 3,
        num_levels: int = 5,
    ) -> Tensor:

        if len(decoded_features) != len(target_features):
            raise ValueError("Feature lists must have the same length.")

        device = decoded_features[0].device
        dist = torch.zeros((1), device=device)

        for fa, fb in zip(decoded_features, target_features):
            if fa.size() != fb.size():
                raise ValueError("Incompatible feature array sizes.")

            h, w = fa.size()[-2:]

            lat_w = precompute_erp_weights(h, unit_mean=False).to(device)

            ls = self.sigma_pole - (self.sigma_pole - log2_sigma) * lat_w

            ls = ls.expand(1, 1, h, w)

            ls = torch.clamp(ls, max=num_levels).round(decimals=0)
            d = self.wasserstein_distortion(
                fa,
                fb,
                ls,
                num_levels=num_levels,
            )
            dist = dist + d

        return dist


# Global wasserstein_loss_module so that is is built only once
polar_sigma_wasserstein_loss_module = None


def polar_sigma_wasserstein_fn(decoded_img: Tensor, target_img: Tensor) -> Tensor:
    """Compute the wasserstein distance between two [1, 3, H, W] tensors.
    Dynamic range of the tensors is assumed to be [0., 1.]

    Args:
        decoded_img: Compressed image
        target_img: Reference image

    Returns:
        Tensor: Wasserstein distance (scalar value).
    """

    global polar_sigma_wasserstein_loss_module

    if polar_sigma_wasserstein_loss_module is None:
        polar_sigma_wasserstein_loss_module = torch.compile(
            PolarSigmaWass(), disable=True
        )

    if decoded_img.device != polar_sigma_wasserstein_loss_module.device:
        polar_sigma_wasserstein_loss_module.to_device(decoded_img.device)

    return polar_sigma_wasserstein_loss_module(decoded_img, target_img)
