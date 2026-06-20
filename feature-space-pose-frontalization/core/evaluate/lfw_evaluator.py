import os
import logging as logger

import bisect
import numpy as np
from sklearn import metrics
from sklearn import preprocessing
from sklearn.decomposition import PCA
from scipy.spatial import distance
from scipy.optimize import fsolve

import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader

from core.evaluate.feature_extractor import PairExtractor


class LFWEvaluator(object):

    def __init__(self, feature_extractor: PairExtractor, pca: bool = False):
        self.feature_extractor = feature_extractor

        self.pca = pca

    def evaluate(
        self, model: nn.Module, data_loader: DataLoader, group_number: int, compute_metrics: list[str] = ['accuracy'],
        roc_dir: str = 'roc'
    ) -> dict:
        features_left, features_right, pair_labels = self.feature_extractor.extract(model, data_loader, group_number)
        pair_scores = self._compute_cosine_similarity(features_left, features_right)

        results = {}
        for metric in compute_metrics:
            if metric == 'accuracy':
                results[metric] = self.compute_accuracy(features_left, features_right, pair_labels, pair_scores)
            elif metric == 'roc':
                results[metric] = self.compute_roc(pair_scores, pair_labels, roc_dir)
            else:
                logger.error(f'Unsupported metric: {metric}. It is not going to be processed.')

        return results

    def compute_accuracy(
        self, features_left: np.ndarray, features_right: np.ndarray, pair_labels: np.ndarray, pair_scores: np.ndarray
    ) -> dict[str, float]:
        subset_accuracy = []
        for subset_idx, (test_scores, test_labels) in enumerate(zip(pair_scores, pair_labels)):
            if self.pca:
                pair_scores = self._apply_pca(features_left, features_right, subset_idx)

            train_selector = np.arange(len(pair_scores)) != subset_idx
            train_scores = pair_scores[train_selector].flatten()
            train_labels = pair_labels[train_selector].flatten()
            best_threshold = self._compute_threshold(train_scores, train_labels)

            positive_scores = test_scores[test_labels == 1]
            negative_scores = test_scores[test_labels == 0]
            true_positive_pairs = np.sum(positive_scores >= best_threshold)
            true_negative_pairs = np.sum(negative_scores < best_threshold)

            subset_accuracy.append((true_positive_pairs + true_negative_pairs) / len(pair_labels[0]))

        return {
            'mean': np.mean(subset_accuracy),
            'std': np.std(subset_accuracy, ddof=1) / np.sqrt(len(pair_labels))
        }

    def compute_roc(self, pair_scores: np.ndarray, pair_labels: np.ndarray, roc_dir: str = 'roc') -> dict[str, float]:
        fprs, tprs, aucs, eers, tprs001, tprs01 = [], [], [], [], [], []

        for subset_idx, (subset_pair_scores, subset_pair_labels) in enumerate((zip(pair_scores, pair_labels))):
            fpr, tpr, _ = metrics.roc_curve(subset_pair_labels, subset_pair_scores)
            fprs.append(fpr)
            tprs.append(tpr)

            tprs001.append(tpr[bisect.bisect_left(fpr, 0.001)])
            tprs01.append(tpr[bisect.bisect_left(fpr, 0.01)])
            aucs.append(metrics.auc(fpr, tpr))
            eers.append(self._calc_eer(fpr, tpr))

            self._draw_roc(fpr, tpr, subset_idx, 'center loss', roc_dir)

        self._draw_multiple_roc(fprs, tprs, list(range(len(pair_scores))), "all center losses", roc_dir)

        return {
            'auc_mean': np.mean(aucs),
            'auc_std': np.std(aucs),
            'eer_mean': np.mean(eers),
            'eer_std': np.std(eers),
            'tpr001_mean': np.mean(tprs001),
            'tpr01_mean': np.mean(tprs01)
        }

    def _compute_cosine_similarity(self, features_left: np.ndarray, features_right: np.ndarray) -> np.ndarray:
        pair_scores = []
        for subset_feature_left, subset_feature_right in zip(features_left, features_right):
            subset_scores = []
            for feature_left, feature_right in zip(subset_feature_left, subset_feature_right):
                score = 1 - distance.cosine(feature_left, feature_right)
                subset_scores.append(score)
            pair_scores.append(np.array(subset_scores, dtype=np.float32))
        pair_scores = np.array(pair_scores, dtype=np.float32)

        return pair_scores

    def _apply_pca(self, features_left: np.ndarray, features_right: np.ndarray, train_subset_idx: int) -> np.ndarray:
        train_subset_features = np.concatenate((
            np.concatenate(features_left[train_subset_idx], axis=0),
            np.concatenate(features_right[train_subset_idx], axis=0)
        ), axis=0)

        pca_model = PCA(n_components=256)
        pca_model.fit(train_subset_features)

        pca_features_left = preprocessing.normalize(pca_model.transform(np.concatenate(features_left, axis=0)))
        pca_features_right = preprocessing.normalize(pca_model.transform(np.concatenate(features_right, axis=0)))

        pair_scores = self._compute_cosine_similarity(
            pca_features_left.reshape(features_left.shape[0], -1),
            pca_features_right.reshape(features_left.shape[0], -1)
        )

        return pair_scores

    def _compute_threshold(self, pair_scores: np.ndarray, pair_labels: np.ndarray, thresholds_num: int = 1000) -> float:
        pos_pair_scores = pair_scores[pair_labels == 1]
        neg_pair_scores = pair_scores[pair_labels == 0]

        max_score = np.max(pair_scores)
        min_score = np.min(pair_scores)
        score_span = max_score - min_score
        step = score_span / thresholds_num
        thresholds = min_score + step * np.array(range(1, thresholds_num + 1))

        fpr = []
        tpr = []
        for threshold in thresholds:
            fpr.append(np.sum(neg_pair_scores > threshold) / neg_pair_scores.size)
            tpr.append(np.sum(pos_pair_scores > threshold) / pos_pair_scores.size)

        fpr = np.array(fpr)
        tpr = np.array(tpr)
        best_index = np.argmax(tpr - fpr)

        return thresholds[best_index]

    def _calc_eer(self, fpr: np.ndarray, tpr: np.ndarray, method: int = 0) -> float:
        if method == 0:
            min_dis, eer = 100.0, 1.0
            for i in range(fpr.size):
                if fpr[i] + tpr[i] > 1.0:
                    break
                mid_res = abs(fpr[i] + tpr[i] - 1.0)
                if mid_res < min_dis:
                    min_dis = mid_res
                    eer = fpr[i]
            return eer
        else:
            return fsolve(lambda x: np.interp(x, fpr, tpr) + x - 1, 0.0)

    def _draw_roc(self, fpr: np.ndarray, tpr: np.ndarray, label: str, title: str, roc_dir: str = 'roc'):
        if not os.path.exists(roc_dir):
            os.makedirs(roc_dir)

        plt.figure(figsize=(16, 8))
        plt.yticks(np.arange(0.0, 1.05, 0.05))
        plt.xticks(np.arange(0.0, 1.05, 0.05))
        plt.title(title)
        plt.plot(fpr, tpr, linewidth=1, color='r')
        plt.savefig(os.path.join(roc_dir, f'roc-{label}.png'))

    def _draw_multiple_roc(self, fprs: list, tprs: list, labels: list, title: str, roc_dir: str = 'roc'):
        if not os.path.exists(roc_dir):
            os.makedirs(roc_dir)

        plt.figure(figsize=(16, 8))
        plt.yticks(np.arange(0.0, 1.05, 0.05))
        plt.xticks(np.arange(0.0, 1.05, 0.05))
        for fpr, tpr, label in zip(fprs, tprs, labels):
            plt.plot(fpr, tpr, label=label)
        plt.legend(loc=4)
        plt.title(title)
        plt.savefig(os.path.join(roc_dir, 'roc-all.png'))
