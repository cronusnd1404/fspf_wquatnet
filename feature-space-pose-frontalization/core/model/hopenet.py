import numpy as np

import torch
from torch.nn import Module, Sequential, Linear, Conv2d, BatchNorm2d, ReLU, MaxPool2d, AvgPool2d
import torch.nn.functional as F
from torchvision.models import resnet


class Hopenet(Module):
    # Hopenet with 3 output layers for yaw, pitch and roll
    # Predicts Euler angles by binning and regression with the expected value

    def __init__(self, block: Module = resnet.Bottleneck, layers: list[int] = [3, 4, 6, 3], num_bins: int = 66):
        self.inplanes = 64
        super(Hopenet, self).__init__()
        self.conv1 = Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = BatchNorm2d(64)
        self.relu = ReLU(inplace=True)
        self.maxpool = MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = AvgPool2d(7)
        self.fc_yaw = Linear(512 * block.expansion, num_bins)
        self.fc_pitch = Linear(512 * block.expansion, num_bins)
        self.fc_roll = Linear(512 * block.expansion, num_bins)

        # Vestigial layer from previous experiments
        self.fc_finetune = Linear(512 * block.expansion + 3, 3)

        for m in self.modules():
            if isinstance(m, Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, np.sqrt(2. / n))
            elif isinstance(m, BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block: Module, planes: int, blocks: int, stride: int = 1) -> Module:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = Sequential(
                Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        return x

    def predict_angles(self, pose_embeddings: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        yaw = self.fc_yaw(pose_embeddings)
        pitch = self.fc_pitch(pose_embeddings)
        roll = self.fc_roll(pose_embeddings)

        return self.predict_angle(yaw), self.predict_angle(pitch), self.predict_angle(roll)

    def predict_yaw(self, pose_embeddings: torch.Tensor) -> np.ndarray:
        yaw = self.fc_yaw(pose_embeddings)

        return self.predict_angle(yaw)

    def predict_angle(self, angle_embeddings: torch.Tensor) -> np.ndarray:
        indices = torch.arange(66).float().to(angle_embeddings.device)
        out = F.softmax(angle_embeddings, dim=1)
        out = (out * indices).sum(dim=1) * 3 - 99
        return out.detach().cpu().numpy()

    def predict_embedding(self, images: torch.Tensor) -> torch.Tensor:
        embeddings = self(images)
        return embeddings.detach().cpu()
