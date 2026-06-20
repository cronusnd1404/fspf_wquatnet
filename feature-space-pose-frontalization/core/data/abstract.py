import abc
from typing import Optional

import torch
from torchvision import transforms

import core
from core.model.factory import ModelFactory


class AbstractDataset(abc.ABC):

    @property
    def dataset_factory(self) -> 'core.data.factory.DatasetFactory':
        return self._dataset_factory

    @dataset_factory.setter
    def dataset_factory(self, dataset_factory: 'core.data.factory.DatasetFactory'):
        self._dataset_factory = dataset_factory

    @property
    def model_factory(self) -> ModelFactory:
        return self._model_factory

    @model_factory.setter
    def model_factory(self, model_factory: ModelFactory):
        self._model_factory = model_factory

    @property
    def device(self) -> torch.device:
        return self._device

    @device.setter
    def device(self, device: torch.device):
        self._device = device

    @property
    def transform(self) -> transforms.Compose:
        return self._transform

    @transform.setter
    def transform(self, transform: transforms.Compose):
        self._transform = transform

    @abc.abstractmethod
    def load_data(self):
        pass

    @abc.abstractmethod
    def load_image(
        self, index: int, transform: Optional[transforms.Compose] = None
    ) -> tuple[torch.Tensor, Optional[int]]:
        pass

    @abc.abstractmethod
    def get_size(self, generation: bool = False) -> int:
        pass

    @abc.abstractmethod
    def get_data_list_file(self) -> Optional[str]:
        pass

    def __len__(self) -> int:
        return self.get_size()


class AbstractPoseEstimation(abc.ABC):

    @abc.abstractmethod
    def load_poses(self):
        pass

    @abc.abstractmethod
    def load_pose(self, index: int) -> torch.Tensor:
        pass
