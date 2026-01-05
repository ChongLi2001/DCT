import csv

import torch
import faiss
import numpy as np
import torch.nn.functional as F
import os
import pandas as pd

def kmeans(X, cluster_num):
    print("Perform K-means clustering...")
    d = X.shape[1]
    X = X.astype(np.float32)
    kmeans = faiss.Kmeans(d, cluster_num, gpu=True, spherical=True, niter=300, nredo=10)
    kmeans.train(X)
    D, I = kmeans.index.search(X, 1)
    I = I.reshape(-1)
    print("K-means clustering done.")
    return I


if __name__ == "__main__":
    dataset = "ImageNet-Dogs"  # ["CIFAR-10", "CIFAR-20", "STL-10", "ImageNet-10", "ImageNet-Dogs", "DTD", "UCF101", "ImageNet"]

    #cluster_num = 167  # [167, 167, 17, 43, 65, 141, 303, 4271]

    if dataset == "CIFAR-10" or dataset == "CIFAR-20" :
        cluster_num = 167
    elif dataset == "STL-10":
        cluster_num = 17
    elif dataset == "ImageNet-10":
        cluster_num = 43
    elif dataset == "ImageNet-Dogs":
        cluster_num = 65
    elif dataset == "DTD":
        cluster_num = 141
    elif dataset == "UCF101":
        cluster_num = 303
    elif dataset == "ImageNet":
        cluster_num = 4271
    else:
        raise NotImplementedError
    #cifar-10共有50000张train_image+10000张test_image, 给定N个图像，估计cluster_num数量为大约为N/300，50000/300约等于167
    topK = 5

    nouns_embedding = np.load("./data/nouns_embedding_ensemble.npy")
    nouns_embedding = nouns_embedding / np.linalg.norm(
        nouns_embedding, axis=1, keepdims=True
    )
    images_embedding = np.load("./data/" + dataset + "_image_embedding_train.npy")
    images_embedding = images_embedding / np.linalg.norm(
        images_embedding, axis=1, keepdims=True
    )
#self.half()`` is equivalent to ``self.to(torch.float16)``. See :func:`to` 会有精度上的损失
    nouns_embedding = torch.from_numpy(nouns_embedding).cuda().half()
    nouns_num = nouns_embedding.shape[0]

    images_embedding = torch.from_numpy(images_embedding).cuda().half()
    image_num = images_embedding.shape[0]
    preds = kmeans(images_embedding.cpu().numpy(), cluster_num)
    np.save(
        "./data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy", preds
    )

    try:
        preds = np.load(
            "./data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = kmeans(images_embedding.cpu().numpy(), cluster_num)
        np.save(
            "./data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy", preds
        )

        print("Please rerun the script.")
        exit()

    image_centers = torch.zeros((cluster_num, 512), dtype=torch.float16).cuda()
    for k in range(cluster_num):
        #预测出image的标签后，把所有该类的image_embedding取平均，再存入image_center中
        image_centers[k] = images_embedding[preds == k].mean(dim=0)
    image_centers = F.normalize(image_centers, dim=1)

    similarity = torch.matmul(image_centers,nouns_embedding.T)
    softmax_nouns = torch.softmax(similarity, dim=0).cpu().float()
    class_pred = torch.argmax(softmax_nouns, dim=0).long()
#torch.argmax(input, dim=None, keepdim=False)返回指定维度最大值的序号
#torch.argsort()返回只是排序后的值所对应原输入input的下标，即torch.sort()返回的indices
    selected_idx = torch.zeros_like(class_pred, dtype=torch.bool)
    for k in range(cluster_num):
        if (class_pred == k).sum() == 0:
            continue
        class_index = torch.where(class_pred == k)[0]
        softmax_class = softmax_nouns[:, class_index]#包含属于聚类k的名词嵌入的softmax概率。
        confidence = softmax_class.max(dim=0)[0]#存储当前集群中每个名词嵌入的最大概率，表示预测的置信度。
        rank = torch.argsort(confidence, descending=True)#存储将按降序对置信度张量排序的索引，即从最高置信度到最低置信度。
        selected_idx[class_index[rank[:topK]]] = True
    selected_idx = selected_idx.cpu().numpy()

    print(selected_idx.sum(), "nouns selected.")
    nouns_embedding_selected = nouns_embedding[selected_idx]

    np.save(
        "./data/" + dataset + "_filtered_nouns_embedding.npy",
        nouns_embedding_selected.cpu().numpy(),
    )
    nouns = pd.read_csv("./data/WordNetNouns.csv").values
    nouns=nouns[selected_idx]
    nouns=nouns[:, 0]
    with open("./data/" + dataset + "_filtered_nouns.csv","w") as f:
        for classname in nouns:
            f.write(classname+'\n')

