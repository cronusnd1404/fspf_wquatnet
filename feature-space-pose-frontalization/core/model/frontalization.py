import torch
from torch.nn import Module, Linear, BatchNorm1d, Tanh, PReLU


class PoseFCBlock(Module):

    def __init__(self, input_feature_dim: int, feature_dim: int):
        super(PoseFCBlock, self).__init__()
        self.fc1 = Linear(input_feature_dim, feature_dim)
        self.bn1 = BatchNorm1d(feature_dim)
        self.relu1 = PReLU()
        self.fc2 = Linear(feature_dim, feature_dim)
        self.bn2 = BatchNorm1d(feature_dim)
        self.tanh = Tanh()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.tanh(features)
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.tanh(x)

        return x


class ResidualFCBlock(Module):

    def __init__(self, feature_dim: int):
        super(ResidualFCBlock, self).__init__()
        self.fc1 = Linear(feature_dim, feature_dim)
        self.bn1 = BatchNorm1d(feature_dim)
        self.relu1 = PReLU()
        self.fc2 = Linear(feature_dim, feature_dim)
        self.bn2 = BatchNorm1d(feature_dim)
        self.relu2 = PReLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.fc1(features)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        return x


class FeatureSpacePoseFrontalizationModule(Module):

    def __init__(self, pose_input_feat_dim: int = 2048, feature_dim: int = 512):
        super(FeatureSpacePoseFrontalizationModule, self).__init__()
        self.pose_mapping1 = PoseFCBlock(pose_input_feat_dim, feature_dim)
        self.pose_mapping2 = PoseFCBlock(pose_input_feat_dim, feature_dim)
        self.residual_block1 = ResidualFCBlock(feature_dim)
        self.residual_block2 = ResidualFCBlock(feature_dim)

    def forward(self, features: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        pose1 = self.pose_mapping1(pose)
        x1 = self.residual_block1(features)
        pose2 = self.pose_mapping2(pose)
        x2 = self.residual_block2(features)

        out = pose1 * x1 + pose2 * x2 + features

        return out
