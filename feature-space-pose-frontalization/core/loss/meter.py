class AverageMeter(object):

    def __init__(self):
        self.sum: float = 0
        self.count: int = 0

    def reset(self):
        self.sum = 0
        self.count = 0

    def update(self, value: float, n: int = 1):
        self.sum += value * n
        self.count += n

    def get_average(self) -> float:
        return self.sum / self.count
