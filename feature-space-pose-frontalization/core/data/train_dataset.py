import os
from typing import Union
from numbers import Number
import logging as logger

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as VF

import numpy as np
from PIL import Image
import mxnet as mx

import core
from core.data.config import DatasetConfig
from core.data.pose_estimation import PoseEstimationMixin
from core.data.feature_extractor import FrontalFeatureExtractorMixin
from core.model.factory import ModelFactory
from core.utils.data import read_csv


class ImageDataset(Dataset, DatasetConfig, PoseEstimationMixin, FrontalFeatureExtractorMixin):

    def __init__(
        self, data_config: dict, transform: transforms.Compose, dataset_factory: 'core.data.factory.DatasetFactory',
        model_factory: ModelFactory, device: Union[torch.device, str] = 'cpu'
    ):
        PoseEstimationMixin.__init__(self, data_config['pose'])
        FrontalFeatureExtractorMixin.__init__(self, data_config.get('frontal_features', {}))

        self.load_config(data_config)

        self.transform = transform
        self.dataset_factory = dataset_factory
        self.model_factory = model_factory
        self.device = device

        self.load_data()
        self.load_poses()
        self.load_features()

        logger.info(f'{self.dataset_id} dataset length: {len(self)}')

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image, label = self.load_image(index, self.transform)
        pose = self.load_pose(index).float()
        frontal_feature = self.load_feature(label)

        return (
            image,
            pose,
            frontal_feature if frontal_feature is not None else torch.nan,
            torch.tensor(label)
        )


class MXImageDataset(ImageDataset):

    def load_data(self):
        self.imgrec = mx.recordio.MXIndexedRecordIO(self.image_files['idx_file'], self.image_files['rec_file'], 'r')
        if list(self.imgrec.idx)[0] == 1:
            s = self.imgrec.read_idx(0)
            header, _ = mx.recordio.unpack(s)
            if header.flag > 0:
                self.header0 = (int(header.label[0]), int(header.label[1]))
                self.imgidx = np.array(range(1, int(header.label[0])))
            else:
                self.imgidx = np.array(list(self.imgrec.keys))
        else:
            self.imgidx = np.array(list(self.imgrec.keys))

    def load_image(self, index: int, transform: transforms.Compose = None) -> tuple[torch.Tensor, int]:
        idx = self.imgidx[index]
        s = self.imgrec.read_idx(idx)
        header, img = mx.recordio.unpack(s)

        label = header.label
        if not isinstance(label, Number):
            label = label[0]
        label = int(label)

        image = mx.image.imdecode(img).asnumpy()
        image = VF.to_pil_image(image)

        if transform is not None:
            image = transform(image)

        return image, label

    def get_size(self, generation: bool = False) -> int:
        return len(self.imgidx)

    def get_data_list_file(self) -> str:
        return self.image_files['idx_file']


class ListImageDataset(ImageDataset):

    def load_data(self):
        self.train_list = read_csv(
            self.image_files['list_file'],
            lambda el: (os.path.join(self.image_files['image_dir'], el[0]), int(el[1].encode("utf-8")))
        )

    def load_image(self, index: int, transform: transforms.Compose = None) -> tuple[torch.Tensor, int]:
        image_path, id_label = self.train_list[index]

        image = Image.open(image_path)

        if transform is not None:
            image = transform(image)

        return image, id_label

    def get_size(self, generation: bool = False) -> int:
        return len(self.train_list)

    def get_data_list_file(self) -> str:
        return self.image_files['list_file']
