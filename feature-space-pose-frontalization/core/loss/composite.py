import logging as logger

import torch

from core.loss.functions import AbstractLoss


class CompositeLoss:

    def __init__(self):
        self.losses: list[tuple[str, AbstractLoss, float]] = []
        self.loss_items: dict[str, torch.Tensor] = {}

    def add_loss(self, loss_id: str, loss_name: str, loss: AbstractLoss, coefficient: float = 1.0):
        self.losses.append((loss_id, loss, coefficient))
        logger.info(f'Adding loss: {loss_name} - {loss_id} with coefficient {coefficient}.')

    def forward(
        self, features: torch.Tensor, frontal_features: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        self.loss_items = {}
        for (loss_id, loss, coefficient) in self.losses:
            value = loss.forward(features, frontal_features, outputs, labels) * coefficient
            self.loss_items[loss_id] = value

        loss = sum(self.loss_items.values())
        return loss

    def get_loss_items(self):
        return self.loss_items

    def get_optimizable_parameters(self):
        optimizable_params = []
        for _, loss, _ in self.losses:
            optimizable_params.extend(loss.get_optimizable_parameters())
        return optimizable_params

    def to(self, device):
        for _, loss, _ in self.losses:
            loss.to(device)
        return self
