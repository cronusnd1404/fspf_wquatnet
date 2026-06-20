from typing import Union
from tqdm import tqdm

import numpy as np
from sklearn import preprocessing

import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision.transforms.functional as VF


class PairExtractor:

    def __init__(
        self, add_flip: bool = False, normalize_features: bool = False, device: Union[torch.device, str] = 'cpu'
    ):
        self.add_flip = add_flip
        self.normalize_features = normalize_features
        self.device = device

    def extract(
        self, model: nn.Module, data_loader: DataLoader, group_number: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features_left = []
        features_right = []
        pair_labels = []
        with torch.no_grad():
            for _, (images_left, poses_left, images_right, poses_right, labels) in enumerate(tqdm(
                data_loader, desc='Pair feature extraction'
            )):
                images_left = images_left.to(self.device)
                poses_left = poses_left.to(self.device)
                images_right = images_right.to(self.device)
                poses_right = poses_right.to(self.device)

                feature_left = self.extract_single(model, images_left, poses_left)
                feature_right = self.extract_single(model, images_right, poses_right)

                features_left.append(feature_left)
                features_right.append(feature_right)
                pair_labels.append(labels.cpu().numpy())

        features_left = self.process(features_left, group_number)
        features_right = self.process(features_right, group_number)
        pair_labels = np.concatenate(pair_labels, axis=0).reshape(group_number, -1)

        return features_left, features_right, pair_labels

    def extract_single(self, model: nn.Module, images: torch.Tensor, poses: torch.Tensor) -> np.ndarray:
        features, _ = model(images, poses, None)
        features = features.cpu().numpy()

        if self.add_flip:
            images_flip = VF.hflip(images)
            features_flip, _ = model(images_flip, poses, None)
            features_flip = features_flip.cpu().numpy()

            features = features + features_flip

        return features

    def process(self, features: np.ndarray, group_number: int) -> np.ndarray:
        features = np.concatenate(features, axis=0)

        if self.normalize_features:
            features = preprocessing.normalize(features)

        features = features.reshape(group_number, -1, features.shape[-1])

        return features
