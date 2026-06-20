from typing import Optional

import torch
from torch.nn import Module


class FaceModel(Module):

    def __init__(self, backbone: Module, frontalization_module: Module, head: Module, options: dict = {}):
        super(FaceModel, self).__init__()
        self.backbone = backbone
        self.frontalization_module = frontalization_module
        self.head = head

        self.options = options

    def forward(
        self, data: torch.Tensor, pose: torch.Tensor, label: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        fea = self.backbone(data)
        feature = self.frontalization_module(fea, pose)
        output = self.head(feature, label) if self.head is not None else None
        return feature, output
