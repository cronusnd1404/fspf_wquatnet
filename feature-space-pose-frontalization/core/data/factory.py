from typing import Union, Optional
import logging as logger

import torch
from torch.utils.data import Dataset, ConcatDataset
from torchvision import transforms

from core.data.train_dataset import MXImageDataset, ListImageDataset
from core.data.test_dataset import BinImageDataset
from core.model.factory import ModelFactory
from core.utils.data import load_yaml


class DatasetFactory:

    def __init__(
        self, data_config_file: str, transform: transforms.Compose, model_factory: ModelFactory,
        device: Union[torch.device, str] = 'cpu'
    ):
        self.transform = transform
        self.model_factory = model_factory
        self.device = device

        self.dataset_config = load_yaml(data_config_file)

    def create_dataset(self, dataset_ids: list[str]) -> ConcatDataset:
        return ConcatDataset(filter(
            lambda dataset: dataset is not None,
            [self.create_single_dataset(dataset_id) for dataset_id in dataset_ids]
        ))

    def create_single_dataset(self, dataset_id: str) -> Optional[Dataset]:
        config = {**self.dataset_config.get(dataset_id, {}), 'dataset_id': dataset_id}

        if config['type'] == 'mx':
            return MXImageDataset(config, self.transform, self, self.model_factory, device=self.device)
        elif config['type'] == 'list':
            return ListImageDataset(config, self.transform, self, self.model_factory, device=self.device)
        elif config['type'] == 'bin':
            return BinImageDataset(config, self.transform, self.model_factory, device=self.device)

        logger.warning(f"Dataset '{dataset_id}' with type \'{config['type']}\' is not supported.")
        return None
