"""CNN policy input for the forest policy (``cnn: true`` in the run config).

The observation of :class:`~dronelab.planning.forest_env.ForestEnv` holds the forward camera
image (``cam``: ``ny`` x ``nx`` rays) and, with ``rays.stack``, the images of the previous steps.
:class:`ForestCNN` cuts them out as a ``stack`` x ``ny`` x ``nx`` image, runs it through a small
CNN and joins the result with the rest of the observation (goal, ring rays, motion, history),
which goes on unchanged; actor and critic MLPs (``net``) follow as usual in SB3.
"""

from __future__ import annotations

import numpy as np
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from dronelab.planning.forest_env import RAYS, CamStack, n_cam

IMG_FEATURES = 64


def image_index(rays: dict, dim: int) -> np.ndarray:
    """Observation indices of the camera images, (stack, ny, nx), newest first.

    Args:
        rays: sensor config (camera size and number of stacked frames).
        dim: length of the whole observation vector.
    """
    c, st = rays["cam"], CamStack(rays)
    k = max(st.k, 0)
    cur = st.at + np.arange(st.n)
    old = [dim - k * st.n + j * st.n + np.arange(st.n) for j in range(k)]
    # ray_dirs orders the camera grid azimuth-major: index = i_az * ny + i_el
    return np.stack([i.reshape(c["nx"], c["ny"]).T for i in [cur, *old]])


class ForestCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, rays: dict):
        dim = observation_space.shape[0]
        img = image_index(rays, dim)
        rest = np.setdiff1d(np.arange(dim), img.ravel())
        super().__init__(observation_space, IMG_FEATURES + len(rest))
        self.register_buffer("img", torch.as_tensor(img.ravel()), persistent=False)
        self.register_buffer("rest", torch.as_tensor(rest), persistent=False)
        self.shape = img.shape
        self.cnn = nn.Sequential(
            nn.Conv2d(img.shape[0], 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, *self.shape)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, IMG_FEATURES), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs[:, self.img].reshape(-1, *self.shape)
        return torch.cat([self.head(self.cnn(x)), obs[:, self.rest]], dim=1)


def policy_kwargs(hp: dict) -> dict:
    """SB3 ``policy_kwargs`` of a run: MLP, or (``cnn``) the CNN input in front of it.

    Args:
        hp: hyperparameters of the run: ``net`` (MLP layer sizes), ``log_std_init`` (initial
            log action std), ``cnn`` (use the camera CNN) and ``rays`` (sensor config).
    """
    kw = {"net_arch": list(hp["net"]), "log_std_init": hp["log_std_init"]}
    if hp.get("cnn"):
        rays = {**RAYS, **(hp.get("rays") or {})}
        if not n_cam(rays):
            raise ValueError("cnn needs a camera (rays.cam)")
        kw |= {"features_extractor_class": ForestCNN, "features_extractor_kwargs": {"rays": rays}}
    return kw
