import torch
import torch.nn.functional as F
from torch import Tensor

from coolchic.training.metrics.wasserstein import WassersteinLoss, safe_clamp_min
from coolchic.training.metrics.ws_mse import precompute_erp_weights


class SphericalWass(WassersteinLoss):
    def __init__(self):
        super().__init__()

    def wasserstein_distortion(
        self,
        decoded_features: Tensor,
        target_features: Tensor,
        log2_sigma: Tensor,
        num_levels: int = 5,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Evaluates Wasserstein Distortion between two feature arrays.

        Args:
        decoded_features: Array, shape `(channels, height, width)`. The first feature
            array to be compared.
        target_features: Array, shape `(channels, height, width)`. The second feature
            array to be compared.
        log2_sigma: Array, shape `(height, width)`. The base two logarithm of the
            sigma map, which indicates the amount of summarization in each location.
            Must have the same height and width as the feature arrays.
        num_levels: Integer. The number of multi-scale levels of the feature
            statistics to compute. Must be greater or equal to the maximum of
            `log2_sigma`.
        sqrt_grad_limit: Float. Upper limit for the gradient of the square root
            applied to the empirical feature variance estimates, for numerical
            stability.
        return_intermediates: Boolean. If `True`, returns intermediate computations
            in a dictionary, besides the distortion value.

        Returns:
        Distortion value
        """
        if decoded_features.shape != target_features.shape:
            raise ValueError(
                f"`decoded_features` and `target_features` must have same shape, but received "
                f"{decoded_features.shape} and {target_features.shape}, respectively."
            )

        means_a, variances_a = self.compute_multiscale_stats(
            decoded_features, num_levels
        )
        means_b, variances_b = self.compute_multiscale_stats(
            target_features, num_levels
        )

        assert len(means_a) == len(means_b) == len(variances_a) == len(variances_b)

        wd_maps = [torch.square(decoded_features - target_features)]
        for ma, mb, va, vb in zip(means_a, means_b, variances_a, variances_b):
            assert ma.shape == mb.shape == va.shape == vb.shape

            va = safe_clamp_min(va, min=5e-7)
            vb = safe_clamp_min(vb, min=5e-7)
            sa = torch.sqrt(va)
            sb = torch.sqrt(vb)
            wd_maps.append(torch.square(ma - mb) + torch.square(sa - sb))
        assert len(wd_maps) == num_levels + 1

        dist = torch.zeros((1), device=decoded_features.device)
        for i, wd_map in enumerate(wd_maps):
            assert wd_map.size()[-2:] == log2_sigma.size()[-2:]
            weight = F.relu(1 - abs(log2_sigma - i))
            lat_w = precompute_erp_weights(wd_map.size(-2)).to(decoded_features.device)
            dist = dist + torch.mean(weight * wd_map * lat_w)

            if i > 0:
                log2_sigma = self.lowpass(log2_sigma, stride=2)

        return dist


# Global wasserstein_loss_module so that is is built only once
spherical_wasserstein_loss_module = None


def spherical_wasserstein_fn(decoded_img: Tensor, target_img: Tensor) -> Tensor:
    """Compute the wasserstein distance between two [1, 3, H, W] tensors.
    Dynamic range of the tensors is assumed to be [0., 1.]

    Args:
        decoded_img: Compressed image
        target_img: Reference image

    Returns:
        Tensor: Wasserstein distance (scalar value).
    """

    global spherical_wasserstein_loss_module

    if spherical_wasserstein_loss_module is None:
        spherical_wasserstein_loss_module = torch.compile(SphericalWass(), disable=True)

    if decoded_img.device != spherical_wasserstein_loss_module.device:
        spherical_wasserstein_loss_module.to_device(decoded_img.device)

    return spherical_wasserstein_loss_module(decoded_img, target_img)
