import pickle
from typing import Union, Optional
from tqdm import tqdm

import torch
from torch.utils.data import Dataset
from torchvision import transforms

import numpy as np
import mxnet as mx
from PIL import Image

from core.data.config import DatasetConfig
from core.data.pose_estimation import PoseEstimationMixin
from core.model.factory import ModelFactory


def load_bin(data_path: str) -> tuple[list[np.ndarray], list[bool]]:
    with open(data_path, 'rb') as f:
        bins, issame_list = pickle.load(f, encoding='bytes')
    data_list = []
    for idx in tqdm(range(len(issame_list) * 2), desc='Loading binary data file'):
        data_list.append(mx.image.imdecode(bins[idx]).asnumpy())

    return data_list, issame_list


class BinImageDataset(Dataset, DatasetConfig, PoseEstimationMixin):

    def __init__(
        self, data_config: dict, transform: Optional[transforms.Compose], model_factory: ModelFactory,
        device: Union[torch.device, str] = 'cpu'
    ):
        PoseEstimationMixin.__init__(self, data_config['pose'])

        self.load_config(data_config)

        self.transform = transform
        self.model_factory = model_factory
        self.device = device

        self.load_data()
        self.load_poses()

    def load_data(self):
        self.image_list, self.label_list = load_bin(self.image_files['bin_file'])

    def get_size(self, generation: bool = False) -> int:
        if generation:
            return len(self.image_list)
        return len(self.label_list)

    def load_image(self, index: int, transform: transforms.Compose = None) -> tuple[torch.Tensor, None]:
        image = self.image_list[index]
        image = Image.fromarray(image)

        if transform is not None:
            image = transform(image)

        return image, None

    def get_data_list_file(self) -> Optional[str]:
        return None

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image_left, _ = self.load_image(index * 2, self.transform)
        pose_left = self.load_pose(index * 2)
        image_right, _ = self.load_image((index * 2) + 1, self.transform)
        pose_right = self.load_pose((index * 2) + 1)

        return (
            image_left,
            pose_left.float(),
            image_right,
            pose_right.float(),
            torch.tensor(self.label_list[index])
        )
