# coding: utf-8

"""
The module that predicting a dense motion from sparse motion representation given by kp_source and kp_driving
"""

from torch import nn
from .conv3d import Conv3d
import torch.nn.functional as F
import torch
from .util import Hourglass, make_coordinate_grid, kp2gaussian
from .grid_sample_3d import grid_sample


class DenseMotionNetwork(nn.Module):
    def __init__(self, block_expansion, num_blocks, max_features, num_kp, feature_channel, reshape_depth, compress, estimate_occlusion_map=True):
        super(DenseMotionNetwork, self).__init__()
        self.hourglass = Hourglass(block_expansion=block_expansion, in_features=(num_kp+1)*(compress+1), max_features=max_features, num_blocks=num_blocks)  # ~60+G

        self.mask = Conv3d(self.hourglass.out_filters, num_kp + 1, kernel_size=7, padding=3)  # 65G! NOTE: computation cost is large
        self.compress = Conv3d(feature_channel, compress, kernel_size=1)  # 0.8G
        self.norm = nn.BatchNorm3d(compress, affine=True)
        self.num_kp = num_kp
        self.flag_estimate_occlusion_map = estimate_occlusion_map

        if self.flag_estimate_occlusion_map:
            self.occlusion = nn.Conv2d(self.hourglass.out_filters*reshape_depth, 1, kernel_size=7, padding=3)
        else:
            self.occlusion = None

    # NOTE: all tensors below are kept at rank <= 5 (Core ML's limit) by stacking the
    # (num_kp+1) motions along the depth axis: (bs, (num_kp+1)*d, h, w, ...). This is the
    # same computation as the original rank-6 layout (bs, num_kp+1, d, h, w, ...).

    def create_sparse_motions(self, feature, kp_driving, kp_source):
        bs, _, d, h, w = feature.shape  # (bs, 4, 16, 64, 64)
        identity_grid = make_coordinate_grid((d, h, w), ref=kp_source).view(1, d, h, w, 3)  # (1, d, h, w, 3)
        # NOTE: there lacks an one-order flow
        offset = (kp_source - kp_driving).reshape(bs * self.num_kp, 1, 1, 1, 3)
        driving_to_source = (identity_grid + offset).reshape(bs, self.num_kp * d, h, w, 3)   # (bs, num_kp*d, h, w, 3)

        # adding background feature
        background = identity_grid.expand(bs, d, h, w, 3)
        sparse_motions = torch.cat([background, driving_to_source], dim=1)                     # (bs, (1+num_kp)*d, h, w, 3)
        return sparse_motions

    def create_deformed_feature(self, feature, sparse_motions):
        # Sample the same feature volume with all (num_kp+1) grids at once, without
        # repeating the feature num_kp+1 times.
        return grid_sample(feature, sparse_motions)                                            # (bs, c, (1+num_kp)*d, h, w)

    def create_heatmap_representations(self, feature, kp_driving, kp_source):
        bs, _, d, h, w = feature.shape
        grid = make_coordinate_grid((d, h, w), ref=kp_source).view(1, d, h, w, 3)

        def gaussian(kp):
            diff = grid - kp.reshape(bs * self.num_kp, 1, 1, 1, 3)
            return torch.exp(-0.5 * (diff ** 2).sum(-1) / 0.01)                               # (bs*num_kp, d, h, w)

        heatmap = (gaussian(kp_driving) - gaussian(kp_source)).reshape(bs, self.num_kp, d, h * w)

        # adding background feature
        zeros = torch.zeros(bs, 1, d, h * w, dtype=heatmap.dtype, device=heatmap.device)
        return torch.cat([zeros, heatmap], dim=1)                                              # (bs, 1+num_kp, d, h*w)

    def forward(self, feature, kp_driving, kp_source):
        bs, _, d, h, w = feature.shape  # (bs, 32, 16, 64, 64)
        k = self.num_kp + 1

        feature = self.compress(feature)  # (bs, 4, 16, 64, 64)
        feature = self.norm(feature)  # (bs, 4, 16, 64, 64)
        feature = F.relu(feature)  # (bs, 4, 16, 64, 64)
        c = feature.shape[1]

        out_dict = dict()

        # 1. deform 3d feature
        sparse_motion = self.create_sparse_motions(feature, kp_driving, kp_source)  # (bs, (1+num_kp)*d, h, w, 3)
        deformed_feature = self.create_deformed_feature(feature, sparse_motion)  # (bs, c=4, (1+num_kp)*d, h, w)
        deformed_feature = deformed_feature.reshape(bs, c, k, d, h * w).permute(0, 2, 1, 3, 4)  # (bs, 1+num_kp, c, d, h*w)

        # 2. (bs, 1+num_kp, d, h, w)
        heatmap = self.create_heatmap_representations(feature, kp_driving, kp_source)  # (bs, 1+num_kp, d, h*w)

        input = torch.cat([heatmap.unsqueeze(2), deformed_feature], dim=2)  # (bs, 1+num_kp, c=5, d, h*w)
        input = input.reshape(bs, -1, d, h, w)  # (bs, (1+num_kp)*c=105, d=16, h=64, w=64)

        prediction = self.hourglass(input)

        mask = self.mask(prediction)
        mask = F.softmax(mask, dim=1)  # (bs, 1+num_kp, d=16, h=64, w=64)
        out_dict['mask'] = mask
        motion = sparse_motion.reshape(bs, k, d, h * w, 3)                                     # (bs, 1+num_kp, d, h*w, 3)
        deformation = (motion * mask.reshape(bs, k, d, h * w, 1)).sum(dim=1)                  # (bs, d, h*w, 3)  mask take effect in this place
        deformation = deformation.reshape(bs, d, h, w, 3)                                      # (bs, d, h, w, 3)

        out_dict['deformation'] = deformation

        if self.flag_estimate_occlusion_map:
            bs, _, d, h, w = prediction.shape
            prediction_reshape = prediction.view(bs, -1, h, w)
            occlusion_map = torch.sigmoid(self.occlusion(prediction_reshape))  # Bx1x64x64
            out_dict['occlusion_map'] = occlusion_map

        return out_dict
