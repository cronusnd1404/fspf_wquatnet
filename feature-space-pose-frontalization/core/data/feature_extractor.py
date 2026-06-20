import os
from typing import Union, Optional
from collections import defaultdict
from tqdm import tqdm

import torch
from torchvision import transforms

from core.data.abstract import AbstractDataset, AbstractPoseEstimation
from core.data.config import FrontalFeatureExtractorConfig
from core.utils.data import read_csv, save_csv, batch_generator


class FrontalFeatureExtractorMixin(AbstractDataset, AbstractPoseEstimation, FrontalFeatureExtractorConfig):

    def __init__(self, config: dict):
        FrontalFeatureExtractorConfig.load_config(self, config)

        self.features = {}

    def load_features(self):
        if self.feature_file is None:
            return
        self.features = {}
        if os.path.isfile(self.feature_file):
            FrontalFeatureExtractorMixin._read(self)
        else:
            FrontalFeatureExtractorMixin._generate(self)

    def load_feature(self, label: int) -> Optional[torch.Tensor]:
        if label not in self.features:
            return None
        feature = torch.load(self.features[label], map_location='cpu')
        feature.requires_grad = False

        return feature

    def _read(self):
        self.features = {
            label: feature_path
            for (label, feature_path) in read_csv(self.feature_file, lambda el: (int(el[0]), el[1]))
        }

    def _generate(self):
        feature_extractor = self.model_factory.create_model(self.feature_extractor_model_id)
        feature_extractor = feature_extractor.to(self.device)
        feature_extractor.eval()

        source_dataset = self.dataset_factory.create_single_dataset(self.source_dataset_id)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        if not os.path.exists(self.feature_data_dir):
            os.makedirs(self.feature_data_dir)

        frontal_images = self.extract_frontal_images(transform, source_dataset)
        for frontal_images_batch in tqdm(
            batch_generator(frontal_images, self.feature_eval_batch_size),
            total=len(frontal_images) // self.feature_eval_batch_size, desc='Frontal feature extraction'
        ):
            image_batch = torch.stack([
                source_dataset.load_image(frontal_image[1], transform)[0] for frontal_image in frontal_images_batch
            ]).to(self.device)
            label_batch = [frontal_image[0] for frontal_image in frontal_images_batch]
            pose_batch = torch.stack(
                [source_dataset.load_pose(frontal_image[1]) for frontal_image in frontal_images_batch]
            ).to(self.device)

            with torch.no_grad():
                feature, _ = feature_extractor(image_batch, pose_batch, label_batch)

            for i, label in enumerate(label_batch):
                self.features[label] = os.path.join(self.feature_data_dir, f'{label}.pt')
                torch.save(feature[i].clone(), self.features[label])

        save_csv(self.feature_file, list(self.features.items()))

    def extract_frontal_images(
        self, transform: transforms.Compose, source_dataset: Union[AbstractDataset, AbstractPoseEstimation]
    ) -> list[tuple[int, int]]:
        pose_estimator = self.model_factory.create_pose_model(self.pose_estimator_model_id).to(self.device)
        dataset_size = source_dataset.get_size(generation=True)

        label_to_angles = defaultdict(list)
        for idx_batch in tqdm(
            batch_generator(range(dataset_size), self.feature_eval_batch_size),
            total=dataset_size // self.feature_eval_batch_size,
            desc='Most frontal image selection'
        ):
            pose_embeddings_batch = torch.stack([source_dataset.load_pose(idx) for idx in idx_batch]).to(self.device)
            label_batch = [source_dataset.load_image(idx, transform)[1] for idx in idx_batch]

            with torch.no_grad():
                yaw_angle_batch = pose_estimator.predict_yaw(pose_embeddings_batch)

            for idx, label, yaw_angle in zip(idx_batch, label_batch, yaw_angle_batch):
                label_to_angles[label].append((idx, yaw_angle))

        frontal_images = {
            label: sorted(angle_images, key=lambda el: abs(el[1]))[0][0]
            for label, angle_images in label_to_angles.items()
        }

        return [(label, index) for label, index in frontal_images.items()]
