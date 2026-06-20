import numpy as np
np.bool = np.bool_

import os
import re
import sys
import argparse
from typing import Union
from dataclasses import dataclass
import logging as logger

import torch
from torch import nn

import cv2

from core.utils.data import read_csv, save_csv

sys.path = sys.path[1:][:-1]
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'FaceX-Zoo/face_sdk'))
del sys.modules['core']
from core.model_loader.face_detection.FaceDetModelLoader import FaceDetModelLoader
from core.model_handler.face_detection.FaceDetModelHandler import FaceDetModelHandler
from core.model_loader.face_alignment.FaceAlignModelLoader import FaceAlignModelLoader
from core.model_handler.face_alignment.FaceAlignModelHandler import FaceAlignModelHandler
from core.image_cropper.arcface_cropper.FaceRecImageCropper import FaceRecImageCropper
FACE_MODELS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'FaceX-Zoo/face_sdk/models')

logger.basicConfig(
    level=logger.INFO,
    format='%(levelname)s %(asctime)s %(filename)s [%(lineno)d]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


@dataclass
class Config:
    dataset_file: str
    old_image_dir: str
    image_dir: str
    ms1m_dataset_file: str
    processed_dataset_file: str
    processed_image_dir: str
    angles_to_include: list[str]
    face_detection_model: str
    face_alignment_model: str
    device: torch.device


def process_data_path(config: Config, data: list[tuple[str, int]]) -> list[tuple[str, int]]:
    logger.info('Processing data paths.')
    return [(el[0].removeprefix(config.old_image_dir), el[1]) for el in data]


def process_include_more_angle_data(config: Config, data: list[tuple[str, int]]) -> list[tuple[str, int]]:
    logger.info('Processing include more angle data.')

    id_to_label = {re.search(r'(.*)_\d+-FaceId-\d+\.jpg', el[0].split('/')[-1]).group(1): el[1] for el in data}

    old_size = len(data)
    missing_people_ids = []
    for angle in config.angles_to_include:
        for root, _, files in os.walk(os.path.join(config.image_dir, 'real_simulated_for_googlenet', angle)):
            for file in sorted(files):
                id_ = re.search(r'(.*)_\d+-FaceId-\d+\.jpg', file).group(1)
                if id_ in id_to_label:
                    data.append((os.path.join(*root.split('/')[-2:], file), id_to_label[id_]))
                else:
                    missing_people_ids.append(id_)

    logger.info(f'New data included: {len(data) - old_size}')
    logger.warning(f'Total number of missing people images: {len(missing_people_ids)}')
    logger.warning(f'Number of missing people ids: {len(set(missing_people_ids))}')

    return data


def process_labels_to_ms1m(config: Config, data: list[tuple[str, int]]) -> list[tuple[str, int]]:
    logger.info('Processing labels to MS1M format.')
    id_to_label = {
        id_: label for id_, label in read_csv(config.ms1m_dataset_file, lambda el: (el[1].split('/')[-2], int(el[2])))
    }

    processed_data = []
    missing_people_ids = []
    for el in data:
        id_ = re.search(r'(.*)_\d+-FaceId-\d+\.jpg', el[0].split('/')[-1]).group(1)
        if id_ in id_to_label:
            processed_data.append((el[0], id_to_label[id_]))
        else:
            missing_people_ids.append(id_)

    logger.warning(f'Total number of missing people images: {len(missing_people_ids)}')
    logger.warning(f'Number of missing people ids: {len(set(missing_people_ids))}')

    return processed_data


def load_face_model(
    model_loader: Union[FaceDetModelLoader, FaceAlignModelLoader], model_type: str
) -> tuple[nn.Module, dict]:
    try:
        model = torch.load(model_loader.cfg['model_file_path'], weights_only=False)
    except Exception as e:
        logger.error(f"The model failed to load, please check the model path: {model_loader.cfg['model_file_path']}!")
        raise e
    else:
        logger.info(f'Successfully loaded the face {model_type} model!')
        return model, model_loader.cfg


def process_alignment(config: Config, data: list[tuple[str, int]]) -> list[tuple[str, int]]:
    logger.info('Processing alignment of the images.')
    logger.info('Loading face detection model.')
    try:
        model_category = 'face_detection'
        face_detection_model_loader = FaceDetModelLoader(FACE_MODELS_PATH, model_category, config.face_detection_model)
        model, model_config = load_face_model(face_detection_model_loader, 'detection')
        face_detection_model_handler = FaceDetModelHandler(model, config.device, model_config)
    except Exception as e:
        logger.error('Failed to load face detection model.')
        logger.error(f'{type(e)}: {e}')
        sys.exit(-1)
    else:
        logger.info('Successfully loaded face detection model.')

    logger.info('Start to load the face alignment model.')
    try:
        model_category = 'face_alignment'
        face_alignment_model_loader = FaceAlignModelLoader(
            FACE_MODELS_PATH, model_category, config.face_alignment_model
        )
        model, model_config = load_face_model(face_alignment_model_loader, 'landmark')
        face_alignment_model_handler = FaceAlignModelHandler(model, config.device, model_config)
    except Exception as e:
        logger.error('Failed to load face alignment model.')
        logger.error(f'{type(e)}: {e}')
        sys.exit(-1)
    else:
        logger.info('Successfully loaded face alignment model.')

    face_cropper = FaceRecImageCropper()

    errors = {'no_face': 0, 'more_than_one_face': 0}
    processed_data = []
    for (image_path, label) in data:
        image = cv2.imread(os.path.join(config.image_dir, image_path), cv2.IMREAD_COLOR)
        try:
            detected_faces = face_detection_model_handler.inference_on_image(image)
            if detected_faces.shape[0] == 0:
                logger.warning(f'Image {image_path} does not contain face!')
                errors['no_face'] += 1
                continue
            if detected_faces.shape[0] > 1:
                logger.warning(f'Image {image_path} has more than one face detected!')
                errors['more_than_one_face'] += 1

            landmarks = face_alignment_model_handler.inference_on_image(image, detected_faces[0])
            landmarks = sum([[x, y] for (x, y) in landmarks.astype(np.int32)], [])

            cropped_image = face_cropper.crop_image_by_mat(image, landmarks)

            processed_image_path = os.path.join(config.processed_image_dir, image_path)
            if not os.path.exists(os.path.dirname(processed_image_path)):
                os.makedirs(os.path.dirname(processed_image_path))
            cv2.imwrite(processed_image_path, cropped_image)
            processed_data.append((processed_image_path, label))
        except Exception as e:
            logger.error(f'Error processing image {image_path}.')
            logger.error(f'{type(e)}: {e}')
            sys.exit(-1)

    logger.warning(f"Images with no detected faces: {errors['no_face']}")
    logger.warning(f"Images with detected more than one face: {errors['more_than_one_face']}")
    logger.warning(f'Successfully processed {len(processed_data)} images.')

    return processed_data


def process(config: Config):
    data = read_csv(config.dataset_file, lambda el: (el[0], int(el[2])))

    data = process_data_path(config, data)
    data = process_include_more_angle_data(config, data)
    data = process_labels_to_ms1m(config, data)
    data = process_alignment(config, data)

    save_csv(config.processed_dataset_file, data)


def create_arguments_config() -> Config:
    config = argparse.ArgumentParser(description='Data processing script for MS1M-Pose-Sim.')
    config.add_argument('--dataset_file', type=str, required=True, help='The path of the dataset image list file.')
    config.add_argument(
        '--old_image_dir', type=str, required=True, help='The old image dir specified in the dataset image list file.'
    )
    config.add_argument(
        '--image_dir', type=str, required=True, help='The path of the directory containing the images.'
    )
    config.add_argument(
        '--ms1m_dataset_file', type=str, required=True, help='The path of the MS1M-RetinaFace dataset image list file.'
    )
    config.add_argument(
        '--processed_dataset_file', type=str, required=True, help='The path of the processed dataset image list file.'
    )
    config.add_argument(
        '--processed_image_dir', type=str, required=True,
        help='The path of the directory for saving the processed images.'
    )
    config.add_argument(
        '--angles_to_include', type=str, nargs='+', default=[],
        help='Which angles directories to include in the dataset image list file.'
    )
    config.add_argument(
        '--face_detection_model', type=str, required=True, help='The name of the face detection model to be used.'
    )
    config.add_argument(
        '--face_alignment_model', type=str, required=True, help='The name of the face detection model to be used.'
    )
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
