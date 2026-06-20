import numpy as np
np.bool = np.bool_

import os
import shutil
import argparse
from typing import Union, Optional
from dataclasses import dataclass
import logging as logger

import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tensorboardX import SummaryWriter

from core.data.factory import DatasetFactory
from core.model.model import FaceModel
from core.model.factory import ModelFactory
from core.loss.functions import CrossEntropyLoss, AGPMMSELoss, ADAMSELoss
from core.loss.composite import CompositeLoss
from core.loss.meter import AverageMeter
from core.utils.parser import DictArgumentParser
from core.utils.metrics import compute_accuracy, extract_learning_rate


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
    model_id: str
    epoches: int
    lr: float
    lr_step: dict[int, float]
    batch_size: int
    momentum: float
    weight_decay: float
    ce_loss: Optional[float]
    agpm_mse_loss: Optional[float]
    mse_loss: Optional[float]
    ada_loss: bool
    pytorch_seed: Optional[int]
    device: torch.device
    parallel: bool
    pretrain_model: str
    resume: bool
    print_freq: int
    model_output_dir: str
    log_dir: str
    tensorboardx_log_dir: str
    writer: Optional[SummaryWriter]


def log_epoch_info(
    config: Config, data_loader: DataLoader, criterion: CompositeLoss, optimizer: optim.Optimizer,
    loss_meter: AverageMeter, epoch: int, idx_batch: int, images: torch.Tensor, labels: torch.Tensor,
    outputs: torch.Tensor, loss: torch.Tensor
):
    loss_meter.update(loss.item(), images.shape[0])
    if idx_batch % config.print_freq == 0:
        loss_items = criterion.get_loss_items()
        loss_avg = loss_meter.get_average()
        lr = extract_learning_rate(optimizer)
        accuracy = compute_accuracy(outputs, labels).item()
        logger.info(
            f'Epoch {epoch}, iter {idx_batch}/{len(data_loader)}, lr {lr}, average loss {loss_avg}, loss {loss.item()}'
            + ', ' + ', '.join([f'{key} {value.item()}' for key, value in loss_items.items() if value is not None])
            + f', acc {accuracy}'
        )
        idx_global_batch = epoch * len(data_loader) + idx_batch
        config.writer.add_scalar('Train_loss', loss_avg, idx_global_batch)
        config.writer.add_scalar('Train_loss_batch', loss.item(), idx_global_batch)
        config.writer.add_scalar('Train_lr', lr, idx_global_batch)
        config.writer.add_scalar('Train_acc', accuracy, idx_global_batch)
        for key, value in loss_items.items():
            if value is not None:
                config.writer.add_scalar(f'{key}_loss_batch', value.item(), idx_global_batch)
        loss_meter.reset()


def save_model(config: Config, model: Union[nn.Module, FaceModel], optimizer: optim.Optimizer, epoch: int):
    saved_name = f'Epoch_{epoch}.pt'
    state_dict = model.state_dict()

    if model.options.get('save_backbone_from_origin', False):
        origin_path = model.options.get('origin', None)
        if origin_path is not None and os.path.exists(origin_path):
            origin_state_dict = torch.load(origin_path, map_location='cpu')['state_dict']
            for key in list(origin_state_dict.keys()):
                if key.startswith('backbone.'):
                    state_dict[key] = origin_state_dict[key]

    state = {
        'state_dict': state_dict,
        'epoch': epoch,
        'optimizer': optimizer.state_dict()
    }
    torch.save(state, os.path.join(config.model_output_dir, saved_name))
    logger.info(f'Save checkpoint {saved_name} to disk...')


def train_one_epoch(
    config: Config, data_loader: DataLoader, model: nn.Module, criterion: CompositeLoss, optimizer: optim.Optimizer,
    loss_meter: AverageMeter, epoch: int
):
    for idx_batch, (images, poses, frontal_features, labels) in enumerate(data_loader):
        images = images.to(config.device)
        poses = poses.to(config.device)
        frontal_features = frontal_features.to(config.device)
        labels = labels.to(config.device)

        optimizer.zero_grad()

        features, outputs = model.forward(images, poses, labels)

        loss = criterion.forward(features, frontal_features, outputs, labels)
        loss.backward()
        optimizer.step()
        log_epoch_info(
            config, data_loader, criterion, optimizer, loss_meter, epoch, idx_batch, images, labels, outputs, loss
        )

    save_model(config, model, optimizer, epoch)


def create_data_loader(config: Config, model_factory: ModelFactory) -> DataLoader:
    transform = transforms.Compose([
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    dataset_factory = DatasetFactory(config.dataset_config_file, transform, model_factory, config.device)
    dataset = dataset_factory.create_dataset(config.dataset_ids)
    data_loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=10)

    return data_loader


def create_model(config: Config, model_factory: ModelFactory) -> tuple[nn.Module, int]:
    epoch = 0

    model = model_factory.create_model(config.model_id)

    if config.resume:
        epoch = torch.load(config.pretrain_model)['epoch'] + 1
        state_dict = torch.load(config.pretrain_model)['state_dict']
        model.load_state_dict(state_dict)
    if config.parallel:
        model = nn.DataParallel(model).cuda()
    else:
        model = model.to(config.device)

    logger.info(f'Model parameters to be optimized: {sum(p.numel() for p in model.parameters() if p.requires_grad)}')

    return model, epoch


def create_criterion(config: Config) -> CompositeLoss:
    criterion = CompositeLoss()

    if config.ce_loss:
        criterion.add_loss('ce_loss', 'Standard Cross Entropy', CrossEntropyLoss(), config.ce_loss)
    if config.agpm_mse_loss:
        criterion.add_loss('agpm_mse_loss', 'AGPM MSE', AGPMMSELoss(), config.agpm_mse_loss)
    if config.mse_loss:
        if config.ada_loss:
            criterion.add_loss(
                'ada_mse_loss', 'Attention-Guided Domain Adaptation (ADA)', ADAMSELoss(config.ada_loss),
                config.mse_loss
            )
        else:
            criterion.add_loss('mse_loss', 'MSE', ADAMSELoss(), config.mse_loss)

    criterion.to(config.device)

    return criterion


def create_optimizer(
    config: Config, model: nn.Module, criterion: CompositeLoss
) -> tuple[optim.Optimizer, optim.lr_scheduler.LRScheduler]:
    parameters = [p for p in model.parameters() if p.requires_grad] + criterion.get_optimizable_parameters()
    optimizer = optim.SGD(parameters, lr=config.lr, momentum=config.momentum, weight_decay=config.weight_decay)
    lr_schedule = optim.lr_scheduler.MultiplicativeLR(
        optimizer, lr_lambda=lambda epoch: config.lr_step[epoch] if epoch in config.lr_step else 1
    )

    return optimizer, lr_schedule


def train(config: Config):
    if config.pytorch_seed is not None:
        torch.manual_seed(config.pytorch_seed)

    model_factory = ModelFactory(config.model_config_file)

    data_loader = create_data_loader(config, model_factory)
    model, ori_epoch = create_model(config, model_factory)
    criterion = create_criterion(config)
    optimizer, lr_schedule = create_optimizer(config, model, criterion)

    loss_meter = AverageMeter()
    model.train()

    for epoch in range(ori_epoch, config.epoches):
        train_one_epoch(config, data_loader, model, criterion, optimizer, loss_meter, epoch)
        lr_schedule.step()


def create_arguments_config() -> Config:
    config = argparse.ArgumentParser(
        description='Training script for Pose-Invariant Face Recognition via Feature-Space Pose Frontalization.'
    )
    config.add_argument(
        '--dataset_config_file', type=str, required=True, help='The path of the data configuration file.'
    )
    config.add_argument('--model_config_file', type=str, required=True, help='The path of model configuration file.')
    config.add_argument(
        '--dataset_ids', type=str, nargs='+', required=True,
        help='The dataset identifier/s specified in the data configuration file.'
    )
    config.add_argument(
        '--model_id', type=str, required=True, help='The model identifier specified in the model configuration file.'
    )
    config.add_argument('--epoches', type=int, default=9, help='The number of training epoches.')
    config.add_argument('--lr', type=float, default=0.1, help='The initial learning rate.')
    config.add_argument(
        '--lr_step', type=str, action=DictArgumentParser[int, float], nargs='+', default={},
        help='The step epoch and value for the learning rate.'
    )
    config.add_argument('--batch_size', type=int, default=128, help='The training batch size over all gpus.')
    config.add_argument('--momentum', type=float, default=0.9, help='The momentum for SGD.')
    config.add_argument('--weight_decay', type=float, default=1e-4, help='The weight decay for SGD.')
    config.add_argument(
        '--ce_loss', type=float, default=None, help='Whether to use and weight coefficient for cross entropy loss.'
    )
    config.add_argument(
        '--agpm_mse_loss', type=float, default=None, help='Whether to use and weight coefficient for AGPM MSE loss.'
    )
    config.add_argument(
        '--mse_loss', type=float, default=None, help='Whether to use and weight coefficient for MSE loss.'
    )
    config.add_argument(
        '--ada_loss', action='store_true', default=False,
        help='Whether to use Attention-Guided Domain Adaptation (ADA) loss.'
    )
    config.add_argument(
        '--pytorch_seed', type=int, default=None, help='Whether to use and random seed used by pytorch.'
    )
    config.add_argument(
        '--device', type=torch.device, default=torch.device('cuda:0'), help='The device to be used by pytorch.'
    )
    config.add_argument(
        '--parallel', action='store_true', default=False, help='Whether to train a model on multiple GPUs.'
    )
    config.add_argument(
        '--pretrain_model', type=str, default=None, help='The path of pretrained model used for resuming training.'
    )
    config.add_argument(
        '--resume', '-r', action='store_true', default=False, help='Whether to resume from a checkpoint.'
    )
    config.add_argument('--print_freq', type=int, default=10, help='The print frequency for training state.')
    config.add_argument('--model_output_dir', type=str, required=True, help='The folder to save models.')
    config.add_argument('--log_dir', type=str, default='log', help='The directory to save the log file: log.log')
    config.add_argument(
        '--tensorboardx_log_dir', type=str, default='mv-fspfm', help='The directory to save the tensorboardx logs'
    )

    config = config.parse_args()
    return config


def setup_logging(config: Config):
    if not os.path.exists(config.model_output_dir):
        os.makedirs(config.model_output_dir)
    if not os.path.exists(config.log_dir):
        os.makedirs(config.log_dir)
    tensorboardx_log_dir = os.path.join(config.log_dir, config.tensorboardx_log_dir)
    if os.path.exists(tensorboardx_log_dir):
        shutil.rmtree(tensorboardx_log_dir)
    writer = SummaryWriter(log_dir=tensorboardx_log_dir)
    config.writer = writer


def main():
    config = create_arguments_config()

    setup_logging(config)
    logger.info('Start optimization.')
    logger.info(config)
    train(config)
    logger.info('Optimization done!')


if __name__ == '__main__':
    main()
