import abc
from typing import Union

import torch
import torch.nn as nn


class AbstractLoss(abc.ABC):

    @property
    def loss(self) -> nn.Module:
        return self._loss

    @loss.setter
    def loss(self, loss: nn.Module):
        self._loss = loss

    @abc.abstractmethod
    def forward(
        self, features: torch.Tensor, frontal_features: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        pass

    def get_optimizable_parameters(self) -> list[torch.Tensor]:
        return []

    def to(self, device: Union[torch.device, str]):
        self.loss.to(device)
        return self


class CrossEntropyLoss(AbstractLoss):

    def __init__(self):
        self.loss = nn.CrossEntropyLoss()

    def forward(
        self, features: torch.Tensor, frontal_features: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        return self.loss(outputs, labels)


class AGPMMSELoss(AbstractLoss):

    def __init__(self):
        self.loss = nn.MSELoss(reduce=False)

    def forward(
        self, features: torch.Tensor, frontal_features: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        t, _ = torch.max(torch.abs(frontal_features), dim=1)
        w = torch.abs(frontal_features) / t.view(frontal_features.size(0), 1)
        return (self.loss(features, frontal_features.detach()) * w.detach()).mean() * 2.0


class ADAMSELoss(AbstractLoss):

    def __init__(self, enable_ada: bool = False):
        self.enable_ada = enable_ada
        self.loss = nn.MSELoss(reduction='mean')

        if self.enable_ada:
            self.attention_vector = nn.Linear(512, 512)

    def get_optimizable_parameters(self):
        if self.enable_ada:
            return [p for p in self.attention_vector.parameters() if p.requires_grad]
        return []

    def forward(
        self, features: torch.Tensor, frontal_features: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        if self.enable_ada:
            w = self.attention_vector(frontal_features)
            features = features * w
        return self.loss(features, frontal_features)

    def to(self, device: Union[torch.device, str]):
        super().to(device)
        if self.enable_ada:
            self.attention_vector.to(device)
        return self
