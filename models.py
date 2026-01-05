#import clip
import torch
from timm.models.layers import trunc_normal_
import numpy as np
import torch
import torch.nn as nn
#from torch.nn import functional as F
#from torch.cuda.amp import GradScaler, autocast

#from dassl.engine import TRAINER_REGISTRY, TrainerX
#from dassl.metrics import compute_accuracy
#from dassl.utils import load_pretrained_weights, load_checkpoint
#from dassl.optim import build_optimizer, build_lr_scheduler

#from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

class ClusterHead(nn.Module):
    def __init__(self, in_dim=512, num_clusters=10):
        super().__init__()
        self.num_clusters = num_clusters
        self.cluster_head_text = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, num_clusters),
            nn.Softmax(dim=1),
        )
        self.cluster_head_image = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, num_clusters),
            nn.Softmax(dim=1),
        )
        trunc_normal_(self.cluster_head_text[0].weight, std=0.02)
        trunc_normal_(self.cluster_head_text[3].weight, std=0.02)
        trunc_normal_(self.cluster_head_image[0].weight, std=0.02)
        trunc_normal_(self.cluster_head_image[3].weight, std=0.02)

    def forward(self, text, image):
        logit_text = self.cluster_head_text(text)
        logit_image = self.cluster_head_image(image)
        return logit_text, logit_image


    def forward_embedding(self, image):
        embedding = self.cluster_head_image[0](image)
        embedding = self.cluster_head_image[1](embedding)
        embedding = self.cluster_head_image[2](embedding)
        embedding = self.cluster_head_image[3](embedding)
        return embedding
# 计算欧氏距离
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))
class KMeans:
    def __init__(self, k=3, max_iters=100):
        self.k = k
        self.max_iters = max_iters
        self.centroids = None

    # 聚类函数
    def fit(self, X):
        # 随机初始化质心
        random_indices = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[random_indices]

        for _ in range(self.max_iters):
            # 创建一个列表存储每个簇
            clusters = [[] for _ in range(self.k)]

            # 将数据点分配到最近的质心
            for point in X:
                distances = [euclidean_distance(point, centroid) for centroid in self.centroids]
                closest_centroid = np.argmin(distances)
                clusters[closest_centroid].append(point)

            # 保存当前质心用于比较
            old_centroids = self.centroids

            # 重新计算每个簇的质心
            self.centroids = np.array([np.mean(cluster, axis=0) for cluster in clusters if cluster])

            # 如果质心不再变化，提前退出循环
            if np.all(old_centroids == self.centroids):
                break

    def getdistance(self,X):
        distance_to_center=[]
        for point in X:
            distances = [euclidean_distance(point, centroid) for centroid in self.centroids]
            distance_to_center.append(distances)
        return distance_to_center
    # 预测函数
    def predict(self, X):
        predictions = []
        for point in X:
            distances = [euclidean_distance(point, centroid) for centroid in self.centroids]
            closest_centroid = np.argmin(distances)
            predictions.append(closest_centroid)
        return predictions