import torch
from torch import optim


def compute_accuracy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _, predicted = torch.max(x, dim=1)
    correct = (predicted == y).float()
    accuracy = torch.mean(correct) * 100.0

    return accuracy


def extract_learning_rate(optimizer: optim.Optimizer) -> float:
    for param_group in optimizer.param_groups:
        return param_group['lr']
