from typing import Optional
import logging as logger

from torch import nn

from core.model.resnet import Resnet
from core.model.frontalization import FeatureSpacePoseFrontalizationModule
from core.model.head.arcface import ArcFace
from core.model.model import FaceModel
from core.model.hopenet import Hopenet
from core.model.loader import ModelLoader
from core.utils.data import load_yaml


class ModelFactory:

    def __init__(self, model_config_file: str):
        self.model_config = load_yaml(model_config_file)

    def create_model(self, model_id: str) -> FaceModel:
        options = {
            'save_backbone_from_origin': self.model_config[model_id].get('save', {}).get('backbone_from_origin', False),
            'origin': self.model_config[model_id].get('load', {}).get('path', None),
        }
        model = FaceModel(
            self.create_backbone(model_id),
            self.create_frontalization_module(model_id),
            self.create_head(model_id),
            options
        )

        model_path = self.model_config[model_id].get('load', {}).get('path', None)
        freeze_backbone = self.model_config[model_id].get('load', {}).get('freeze_backbone', False)
        freeze_frontalization = self.model_config[model_id].get('load', {}).get('freeze_frontalization', False)

        if model_path is not None:
            ModelLoader.load_model(model, model_path)

        if freeze_backbone:
            ModelLoader.freeze_model(model.backbone)
        if freeze_frontalization:
            ModelLoader.freeze_model(model.frontalization_module)

        logger.info(f'model configuration: {self.model_config[model_id]}')

        return model

    def create_backbone(self, model_id: str) -> Optional[nn.Module]:
        if self.model_config[model_id]['backbone']['type'] == 'resnet':
            depth = self.model_config[model_id]['backbone']['depth']
            dropout_ratio = self.model_config[model_id]['backbone']['dropout_ratio']
            network_mode = self.model_config[model_id]['backbone']['network_mode']
            feature_dim = self.model_config[model_id]['backbone']['feature_dim']
            out_h = self.model_config[model_id]['backbone']['out_h']
            out_w = self.model_config[model_id]['backbone']['out_w']
            return Resnet(depth, dropout_ratio, network_mode, feature_dim, out_h, out_w)

        logger.warning(f"Backbone type {self.model_config[model_id]['backbone']['type']} is not supported.")
        return None

    def create_frontalization_module(self, model_id: str) -> Optional[nn.Module]:
        if 'frontalization' in self.model_config[model_id]:
            pose_input_feature_dim = self.model_config[model_id]['frontalization']['pose_input_feature_dim']
            feature_dim = self.model_config[model_id]['frontalization']['feature_dim']
            frontalization_module = FeatureSpacePoseFrontalizationModule(pose_input_feature_dim, feature_dim)
            return frontalization_module

        logger.warning('Frontalization module is not configured in the model config.')
        return None

    def create_head(self, model_id: str) -> Optional[nn.Module]:
        if 'head' not in self.model_config[model_id]:
            return None
        if self.model_config[model_id]['head']['type'] == 'arcface':
            feature_dim = self.model_config[model_id]['head']['feature_dim']
            class_num = self.model_config[model_id]['head']['class_num']
            margin_arc = self.model_config[model_id]['head']['margin_arc']
            margin_am = self.model_config[model_id]['head']['margin_am']
            scale = self.model_config[model_id]['head']['scale']
            return ArcFace(feature_dim, class_num, margin_arc, margin_am, scale)

        logger.warning(f"Head type {self.model_config[model_id]['head']['type']} is not supported.")
        return None

    def create_pose_model(self, model_id: str) -> Hopenet:
        model_path = self.model_config[model_id]['load']['path']

        model = Hopenet()
        ModelLoader.load_model(model, model_path)
        model.eval()

        return model
