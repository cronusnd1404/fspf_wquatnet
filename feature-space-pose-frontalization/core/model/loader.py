import torch
from torch import nn


class ModelLoader:

    @staticmethod
    def load_model(model: nn.Module, model_path: str) -> nn.Module:
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location='cpu')
        if 'state_dict' in pretrained_dict:
            pretrained_dict = pretrained_dict['state_dict']
        new_pretrained_dict = {}

        for k in model_dict:
            if k in pretrained_dict:
                new_pretrained_dict[k] = pretrained_dict[k]

        model_dict.update(new_pretrained_dict)
        model.load_state_dict(model_dict)
        return model

    @staticmethod
    def freeze_model(model: nn.Module):
        for param in model.parameters():
            param.requires_grad = False
