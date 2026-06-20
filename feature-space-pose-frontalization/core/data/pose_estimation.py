import os
from tqdm import tqdm

import torch
from torchvision import transforms

from core.data.abstract import AbstractDataset, AbstractPoseEstimation
from core.data.config import PoseEstimationConfig
from core.utils.data import read_csv, save_csv, batch_generator


class PoseEstimationMixin(AbstractDataset, AbstractPoseEstimation, PoseEstimationConfig):

    def __init__(self, config: dict):
        PoseEstimationConfig.load_config(self, config)

        self.poses = []

    def load_poses(self):
        self.poses = []
        if os.path.isfile(self.pose_file):
            PoseEstimationMixin._read(self)
        else:
            PoseEstimationMixin._generate(self)

    def load_pose(self, index: int) -> torch.Tensor:
        return torch.load(self.poses[index], map_location='cpu').detach()

    def _read(self):
        self.poses = read_csv(self.pose_file, lambda el: el[1])

    def _generate(self):
        transform = transforms.Compose([
            transforms.Resize(size=(224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        pose_estimator = self.model_factory.create_pose_model(self.pose_model_id).to(self.device)

        if not os.path.exists(self.pose_data_dir):
            os.makedirs(self.pose_data_dir)

        dataset_size = self.get_size(generation=True)

        for batch_idx in tqdm(
            batch_generator(range(dataset_size), self.pose_eval_batch_size),
            total=dataset_size // self.pose_eval_batch_size, desc='Pose estimation'
        ):
            images = torch.stack([self.load_image(idx, transform)[0] for idx in batch_idx]).to(self.device)
            with torch.no_grad():
                embeddings = pose_estimator.predict_embedding(images)

            for idx in batch_idx:
                self.poses.append(os.path.join(self.pose_data_dir, f'{idx}_embeddings.pt'))
                torch.save(embeddings[idx % self.pose_eval_batch_size].clone(), self.poses[idx])

        save_csv(self.pose_file, list(enumerate(self.poses)))
