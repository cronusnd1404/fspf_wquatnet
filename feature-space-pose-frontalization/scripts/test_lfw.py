import numpy as np
np.bool = np.bool_

import os
import argparse
from typing import Union, Optional
from dataclasses import dataclass
import logging as logger
from prettytable import PrettyTable

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from core.data.config import DatasetConfig
from core.data.factory import DatasetFactory
from core.model.factory import ModelFactory
from core.model.loader import ModelLoader
from core.evaluate.feature_extractor import PairExtractor
from core.evaluate.lfw_evaluator import LFWEvaluator
from core.utils.parser import ModelRecursivePathArgumentParser

logger.basicConfig(
    level=logger.INFO,
    format='%(levelname)s %(asctime)s %(filename)s [%(lineno)d]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


@dataclass
class Config:
    dataset_config_file: str
    model_config_file: str
    test_set_ids: list[str]
    model_id: str
    model_paths: list[str]
    roc_dir: str
    add_flip: bool
    pca: Optional[int]
    normalize_features: bool
    batch_size: int
    device: torch.device


def evaluate_dataset(
    config: Config, model_factory: ModelFactory, evaluator: LFWEvaluator, dataset: Union[Dataset, DatasetConfig]
) -> dict:
    data_loader = DataLoader(dataset, batch_size=config.batch_size, num_workers=4, shuffle=False)

    evaluation = {}
    for model_path in config.model_paths:
        model = model_factory.create_model(config.model_id)
        ModelLoader.load_model(model, model_path)
        model = model.to(config.device)
        model.eval()
        model_evaluation = evaluator.evaluate(
            model, data_loader, dataset.options.get('group_number', 10), compute_metrics=['accuracy', 'roc'],
            roc_dir=os.path.join(config.roc_dir, '-'.join(model_path.split('/')[-2:]), dataset.dataset_id)
        )
        evaluation[model_path] = model_evaluation

    return evaluation


def evaluate(config: Config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    model_factory = ModelFactory(config.model_config_file)
    dataset_factory = DatasetFactory(config.dataset_config_file, transform, model_factory, config.device)

    feature_extractor = PairExtractor(config.add_flip, config.normalize_features, config.device)
    lfw_evaluator = LFWEvaluator(feature_extractor, pca=config.pca)

    evaluation = {
        test_set_id: evaluate_dataset(
            config, model_factory, lfw_evaluator, dataset_factory.create_single_dataset(test_set_id)
        ) for test_set_id in config.test_set_ids
    }

    pretty_table = PrettyTable([
        "dataset id", "model id",
        "accuracy", "accuracy standard error",
        "auc", "auc standard error", "eer", "eer standard error", "tpr001", "tpr01"
    ])
    for test_set_id in config.test_set_ids:
        for j, model_path in enumerate(sorted(config.model_paths), start=1):
            pretty_table.add_row((
                test_set_id if j == 1 else '', model_path.split('/')[-1],
                evaluation[test_set_id][model_path]['accuracy']['mean'],
                evaluation[test_set_id][model_path]['accuracy']['std'],
                evaluation[test_set_id][model_path]['roc']['auc_mean'],
                evaluation[test_set_id][model_path]['roc']['auc_std'],
                evaluation[test_set_id][model_path]['roc']['eer_mean'],
                evaluation[test_set_id][model_path]['roc']['eer_std'],
                evaluation[test_set_id][model_path]['roc']['tpr001_mean'],
                evaluation[test_set_id][model_path]['roc']['tpr01_mean']
            ), divider=j == len(config.model_paths))
    logger.info(f'\n{pretty_table}')


def create_arguments_config() -> Config:
    config = argparse.ArgumentParser(description='Testing script for lfw data protocol.')
    config.add_argument(
        "--dataset_config_file", type=str, required=True, help="The path of the data configuration file."
    )
    config.add_argument('--model_config_file', type=str, required=True, help='The path of model configuration file.')
    config.add_argument(
        '--test_set_ids', type=str, nargs='+', help='The test dataset identifier/s in the data configuration file.'
    )
    config.add_argument(
        '--model_id', type=str, required=True, help='The model identifier specified in the model configuration file.'
    )
    config.add_argument(
        '--model_paths', type=str, nargs='+', action=ModelRecursivePathArgumentParser, required=True,
        help='The path of model/s or the directory/s with models for evaluation.'
    )
    config.add_argument('--roc_dir', type=str, help='The path of roc curve directory to be used for saving them.')
    config.add_argument(
        '--add_flip', action='store_true', default=False,
        help='Whether the features used for evaluation are combination of the image and the flipped image.'
    )
    config.add_argument(
        '--pca', type=int, default=None,
        help='Whether to apply PCA and the dimension of it applied to features before comparing them.'
    )
    config.add_argument(
        '--normalize_features', action='store_true', default=False,
        help='Whether to normalize features before comparing them.'
    )
    config.add_argument('--batch_size', type=int, default=512, help='The training batch size over all gpus.')
    config.add_argument(
        '--device', type=torch.device, default=torch.device('cuda:0'), help='The device to be used by pytorch.'
    )

    config = config.parse_args()
    return config


def main():
    config = create_arguments_config()
    evaluate(config)


if __name__ == '__main__':
    main()
