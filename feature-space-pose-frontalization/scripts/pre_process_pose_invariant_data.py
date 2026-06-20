import numpy as np
np.bool = np.bool_

import argparse
from typing import Union
from dataclasses import dataclass
import logging as logger
from tqdm import tqdm

import torch
from torchvision import transforms

from core.data.abstract import AbstractDataset
from core.data.config import DatasetConfig
from core.data.pose_estimation import PoseEstimationMixin
from core.data.factory import DatasetFactory
from core.model.factory import ModelFactory
from core.utils.data import read_csv, save_csv, batch_generator

logger.basicConfig(
    level=logger.INFO,
    format='%(levelname)s %(asctime)s %(filename)s [%(lineno)d]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


@dataclass
class Config:
    dataset_config_file: str
    model_config_file: str
    dataset_ids: list[str]
    processed_dataset_image_list_files: list[str]
    batch_size: int
    device: torch.device


def process_dataset(
    config: Config, model_factory: ModelFactory, dataset: Union[AbstractDataset, DatasetConfig, PoseEstimationMixin],
    processed_dataset_file: str
):
    logger.info(f'Processing selection of pose invariant images from dataset: {dataset.dataset_id}')
    pose_estimator = model_factory.create_pose_model(dataset.pose_model_id).to(config.device)
    dataset_size = dataset.get_size(generation=True)

    dataset_list = read_csv(dataset.get_data_list_file())[:dataset_size]
    processed_dataset_list = []
    assert len(dataset_list) == dataset_size, f'Dataset size mismatch: {len(dataset_list)} != {dataset_size}'

    for idx_batch in tqdm(
        batch_generator(range(dataset_size), config.batch_size), total=dataset_size // config.batch_size,
        desc='Filtering pose invariant images'
    ):
        pose_embeddings = torch.stack([dataset.load_pose(idx) for idx in idx_batch]).to(config.device)

        with torch.no_grad():
            yaw_angles, pitch_angles, roll_angles = pose_estimator.predict_angles(pose_embeddings)

        for idx in idx_batch:
            yaw_angle = yaw_angles[idx % config.batch_size]
            pitch_angle = pitch_angles[idx % config.batch_size]
            roll_angle = roll_angles[idx % config.batch_size]

            if abs(yaw_angle) > 40 or abs(pitch_angle) > 40 or abs(roll_angle) > 40:
                processed_dataset_list.append(dataset_list[idx])

    save_csv(processed_dataset_file, processed_dataset_list, separator=' ' if dataset.type != 'mx' else '\t')

    logger.info(
        f'Selected {len(processed_dataset_list)}/{dataset_size} images with pose angles within [-40, 40] degrees '
        + f'from dataset: {dataset.dataset_id}'
    )


def process(config: Config):
    transform = transforms.Compose([
        transforms.Resize(size=(224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    model_factory = ModelFactory(config.model_config_file)
    dataset_factory = DatasetFactory(config.dataset_config_file, transform, model_factory, config.device)

    for dataset_id, processed_dataset_file in zip(config.dataset_ids, config.processed_dataset_image_list_files):
        process_dataset(
            config, model_factory, dataset_factory.create_single_dataset(dataset_id), processed_dataset_file
        )


def create_arguments_config() -> Config:
    config = argparse.ArgumentParser(description='Data processing script for extraction of pose invariant data.')
    config.add_argument(
        '--dataset_config_file', type=str, required=True, help='The path of the data configuration file.'
    )
    config.add_argument('--model_config_file', type=str, required=True, help='The path of model configuration file.')
    config.add_argument(
        '--dataset_ids', type=str, nargs='+', required=True,
        help='The dataset identifier/s specified in the data configuration file.'
    )
    config.add_argument(
        '--processed_dataset_image_list_files', type=str, nargs='+', required=True,
        help='The processed dataset image list files to be used to save them.'
    )
    config.add_argument('--batch_size', type=int, default=128, help='The processing batch size over all gpus.')
    config.add_argument(
        '--device', type=torch.device, default=torch.device('cuda:0'), help='The device to be used by pytorch.'
    )

    config = config.parse_args()
    return config


def main():
    config = create_arguments_config()
    logger.info(f'processing configuration: {config}')
    process(config)


if __name__ == '__main__':
    main()
