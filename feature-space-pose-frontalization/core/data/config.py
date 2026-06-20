import abc
import logging as logger


class Config(abc.ABC):

    @abc.abstractmethod
    def load_config(self, config: dict):
        pass


class DatasetConfig(Config):

    def load_config(self, config: dict):
        logger.info(f'dataset configuration: {config}')

        self.dataset_id = config['dataset_id']
        self.type = config['type']

        self.image_files = config['image']

        self.options = config.get('options', {})


class PoseEstimationConfig(Config):

    def load_config(self, config: dict):
        logger.info(f'pose estimation configuration: {config}')

        self.pose_model_id = config['model_id']
        self.pose_file = config['file']
        self.pose_data_dir = config['data_dir']
        self.pose_eval_batch_size = config['eval_batch_size']


class FrontalFeatureExtractorConfig(Config):

    def load_config(self, config: dict):
        logger.info(f'feature extractor configuration: {config}')

        self.source_dataset_id = config.get('source', None)
        self.feature_extractor_model_id = config.get('model_id', None)
        self.pose_estimator_model_id = config.get('pose_model_id', None)
        self.feature_file = config.get('file', None)
        self.feature_data_dir = config.get('data_dir', None)
        self.feature_eval_batch_size = config.get('eval_batch_size', None)
