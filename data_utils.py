import os

import cv2
import faiss
import torchvision
import numpy as np
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.transforms import InterpolationMode
from torchvision.datasets import CIFAR10, CIFAR100, STL10, ImageFolder
import torch
#import difftopk.difftopk
from OT_Topk import *
import torch.nn.functional as F
from filter_nouns import kmeans
BICUBIC = InterpolationMode.BICUBIC
def extract_frames(video_path, output_dir, interval=1):
    """
    将视频转换为图像帧
    :param video_path: 视频文件路径
    :param output_dir: 保存帧的文件夹路径
    :param interval: 每隔多少帧保存一帧
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    success = True
    while success:
        success, frame = cap.read()
        if frame_id % interval == 0 and success:
            frame_filename = os.path.join(output_dir, f"frame_{frame_id:05d}.jpg")
            cv2.imwrite(frame_filename, frame)
        frame_id += 1
    cap.release()


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def get_transforms(dataset="CIFAR-10"):
    if (
        dataset == "CIFAR-10"
        or dataset == "CIFAR-20"
        or dataset == "STL-10"
        or dataset == "DTD"
        or dataset == "UCF101"
    ):
        transforms = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(224, interpolation=BICUBIC),
                torchvision.transforms.CenterCrop(224),
                _convert_image_to_rgb,
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
    elif (
        dataset == "ImageNet-Dogs" or dataset == "ImageNet-10" or dataset == "ImageNet"
    ):
        transforms = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(256, interpolation=BICUBIC),
                torchvision.transforms.CenterCrop(224),
                _convert_image_to_rgb,
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
    else:
        raise NotImplementedError
    return transforms

def get_dataloader(dataset="CIFAR-10", batch_size=4096):
    transforms = get_transforms(dataset)
    if dataset == "CIFAR-10":
        data_train = CIFAR10(
            root="./data", train=True, download=True, transform=transforms
        )
        data_test = CIFAR10(
            root="./data", train=False, download=True, transform=transforms
        )
    elif dataset == "CIFAR-20":
        data_train = CIFAR100(
            root="./data", train=True, download=True, transform=transforms
        )
        data_test = CIFAR100(
            root="./data", train=False, download=True, transform=transforms
        )
    elif dataset == "STL-10":
        data_train = STL10(
            root="./data", split="train", download=True, transform=transforms
        )
        data_test = STL10(
            root="./data", split="test", download=True, transform=transforms
        )
    elif dataset == "ImageNet-10":
        data_train = ImageFolder("./data/ImageNet-10", transform=transforms)
        data_test = ImageFolder("./data/ImageNet-10", transform=transforms)
    elif dataset == "ImageNet-Dogs":
        data_train = ImageFolder("/home/lc/project/DATA/ImageNet-dogs", transform=transforms)
        data_test = ImageFolder("/home/lc/project/DATA/ImageNet-dogs-val", transform=transforms)
    elif dataset == "DTD":
        dtd_dataset = ImageFolder("./data/dtd/images", transform=transforms)

        train_size = int(0.8 * len(dtd_dataset))  # 80% 用作训练集
        val_size = len(dtd_dataset) - train_size  # 20% 用作验证集
        data_train, data_test = random_split(dtd_dataset, [train_size, val_size])
    elif dataset == "UCF101":

        data_train = ImageFolder("./data/UCF101-frames/train", transform=transforms)
        data_test = ImageFolder("./data/UCF101-frames/test", transform=transforms)
    elif dataset == "ImageNet":
        data_train = ImageFolder("/home/public_datasets/ImageNet/train", transform=transforms)
        data_test = ImageFolder("/home/public_datasets/ImageNet/val", transform=transforms)
    else:
        raise NotImplementedError

    dataloader_train = DataLoader(
        data_train, batch_size=batch_size, shuffle=False, drop_last=False
    )
    dataloader_test = DataLoader(
        data_test, batch_size=batch_size, shuffle=False, drop_last=False
    )

    return dataloader_train, dataloader_test

def get_transforms2(dataset="CIFAR-10"):
    if (
        dataset == "CIFAR-10"
        or dataset == "CIFAR-20"
        or dataset == "STL-10"
        or dataset == "DTD"
        or dataset == "UCF101"
    ):
        transforms = torchvision.transforms.Compose(
            [
                torchvision.transforms.RandomCrop(32, padding=4),  # 随机裁剪并填充4个像素
                torchvision.transforms.RandomHorizontalFlip(),  # 随机水平翻转
                torchvision.transforms.RandomRotation(15),  # 随机旋转 ±15度
                torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 颜色抖动

                torchvision.transforms.Resize(224, interpolation=BICUBIC),
                torchvision.transforms.CenterCrop(224),
                _convert_image_to_rgb,
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
    elif (
        dataset == "ImageNet-Dogs" or dataset == "ImageNet-10" or dataset == "ImageNet"
    ):
        transforms = torchvision.transforms.Compose(
            [
                torchvision.transforms.RandomHorizontalFlip(p=1),
                torchvision.transforms.Resize(256, interpolation=BICUBIC),
                torchvision.transforms.CenterCrop(224),
                _convert_image_to_rgb,
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
    else:
        raise NotImplementedError
    return transforms

def get_dataloader2(dataset="CIFAR-10", batch_size=4096):
    transforms = get_transforms2(dataset)
    if dataset == "CIFAR-10":
        data_train = CIFAR10(
            root="./data", train=True, download=True, transform=transforms
        )
        data_test = CIFAR10(
            root="./data", train=False, download=True, transform=transforms
        )
    elif dataset == "CIFAR-20":
        data_train = CIFAR100(
            root="./data", train=True, download=True, transform=transforms
        )
        data_test = CIFAR100(
            root="./data", train=False, download=True, transform=transforms
        )
    elif dataset == "STL-10":
        data_train = STL10(
            root="./data", split="train", download=True, transform=transforms
        )
        data_test = STL10(
            root="./data", split="test", download=True, transform=transforms
        )
    elif dataset == "ImageNet-10":
        data_train = ImageFolder("./data/ImageNet-10", transform=transforms)
        data_test = ImageFolder("./data/ImageNet-10", transform=transforms)
    elif dataset == "ImageNet-Dogs":
        data_train = ImageFolder("/home/lc/project/DATA/ImageNet-dogs", transform=transforms)
        data_test = ImageFolder("/home/lc/project/DATA/ImageNet-dogs-val", transform=transforms)
    elif dataset == "DTD":
        dtd_dataset = ImageFolder("./data/dtd/images", transform=transforms)

        train_size = int(0.8 * len(dtd_dataset))  # 80% 用作训练集
        val_size = len(dtd_dataset) - train_size  # 20% 用作验证集
        data_train, data_test = random_split(dtd_dataset, [train_size, val_size])
    elif dataset == "UCF101":
        data_train = ImageFolder("./data/UCF101-frames/train", transform=transforms)
        data_test = ImageFolder("./data/UCF101-frames/test", transform=transforms)
    elif dataset == "ImageNet":
        data_train = ImageFolder("/home/public_datasets/ImageNet/train", transform=transforms)
        data_test = ImageFolder("/home/public_datasets/ImageNet/val", transform=transforms)
    else:
        raise NotImplementedError

    dataloader_train = DataLoader(
        data_train, batch_size=batch_size, shuffle=False, drop_last=False
    )
    dataloader_test = DataLoader(
        data_test, batch_size=batch_size, shuffle=False, drop_last=False
    )

    return dataloader_train, dataloader_test

def Image_distance_matrix(dataset,features):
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
    preds = np.load(
        "./data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy"
    )  # preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products = []
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)
    return pairwise_inner_products

def OT_kmeans_min_text_neighbors(dataset,features, topk=50):
    print("compute the text neighbors.")
    if dataset == "CIFAR-10" or dataset == "CIFAR-20":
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
    try:
        preds = np.load(
            "/home/lc/project/DATA/data/" + dataset + "_kmeans_text_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = kmeans(features, cluster_num)
        np.save(
            "/home/lc/project/DATA/data/" + dataset + "_kmeans_text_" + str(cluster_num) + "cluster.npy", preds
        )

        print("Please rerun the script.")
        exit()
    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products =[]
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)


    features = torch.tensor(features)
    #inner_products = torch.matmul(features, features.T)  # 形状为 (n_features, n_features)
    # 获取最近邻的索引
    #indices = torch.argsort(inner_products, dim=1, descending=True)[:, :topk]  # 选择前 topk 个
    #n_features = features.shape[0]
    ##neighbors_matrix={i: [] for i in range(features.shape[0])}
    #R_matrix = np.zeros((features.shape[0],topk),dtype=int)
    R_matrix =[]
    print("计算OT_neightbors")
    neighbors_dict = {i: [] for i in range(features.shape[0])}
    for i,cluster_edge in enumerate(pairwise_inner_products):
        print("第" + str(i) + "个cluster")
        for j,(vex_1,vex_2,distance) in enumerate(cluster_edge):

            neighbors_dict[vex_1].append((vex_2, distance))
            # 把 (vex_1, distance) 插入 vex_2 的邻居列表
            neighbors_dict[vex_2].append((vex_1, distance))
    """        
        sorted_results = sorted(results, key=lambda x: x[1],reverse=True)
        limited_results = sorted_results[:50]
        neighbors_matrix.append([x[0] for x in limited_results])
        """
    for j in range(features.shape[0]):
        print("进行到:" + str(j) + "   总共" + str(features.shape[0]))
        if j==1411:
            print("第1411个text")

        neighbors = neighbors_dict[j]
        indices = np.array([v[0] for v in neighbors])  # vex 值
        x = np.array([v[1] for v in neighbors])
        y = np.linspace(0,1,len(x))
        x_args = np.argsort(x)
        x = torch.tensor(x).float()
        x=F.normalize(x,dim=0)
        x_size=len(x)
        y_size=x_size
        a = np.ones(x_size) / x_size
        b = np.ones(y_size) / y_size
        x = x.numpy()

        eps_ticks = np.linspace(5e-2, 1, 20)
        for i, eps in enumerate(eps_ticks):
            R, S = Rank_Sort_log(a, b, x, y, eps, g=squash)
        R_args = np.argsort(R)
        R_ranks = R_args.argsort()
        sorted_indices = np.argsort(R_ranks)
        # 获取最大50个值的索引（如果数组长度小于50，将返回所有的索引）
        OT_indices = sorted_indices[-topk:][::-1]

        #R_matrix[j,:]=OT_indices
        #R_matrix[j,:] = indices[OT_indices]
        if indices[OT_indices].size==0:
            R_matrix.append(np.array([j]))
        else:
            R_matrix.append(indices[OT_indices])
    return R_matrix

def OT_kmeans_min_image_neighbors(dataset,features, topk=50):
    if dataset == "CIFAR-10" or dataset == "CIFAR-20":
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
    try:
        preds = np.load(
            "/home/lc/project/DATA/data/" + dataset + "_kmeans_image_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = kmeans(features, cluster_num)
        np.save(
            "/home/lc/project/DATA/data/" + dataset + "_kmeans_image_" + str(cluster_num) + "cluster.npy", preds
        )
 # preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products =[]
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)


    features = torch.tensor(features)
    #inner_products = torch.matmul(features, features.T)  # 形状为 (n_features, n_features)
    # 获取最近邻的索引
    #indices = torch.argsort(inner_products, dim=1, descending=True)[:, :topk]  # 选择前 topk 个
    #n_features = features.shape[0]
    ##neighbors_matrix={i: [] for i in range(features.shape[0])}
    #R_matrix = []np.zeros((features.shape[0],topk),dtype=int)
    R_matrix = []
    print("计算OT_neightbors")
    neighbors_dict = {i: [] for i in range(features.shape[0])}
    for i,cluster_edge in enumerate(pairwise_inner_products):
        print("第" + str(i) + "个cluster")
        for j,(vex_1,vex_2,distance) in enumerate(cluster_edge):

            neighbors_dict[vex_1].append((vex_2, distance))
            # 把 (vex_1, distance) 插入 vex_2 的邻居列表
            neighbors_dict[vex_2].append((vex_1, distance))
    """        
        sorted_results = sorted(results, key=lambda x: x[1],reverse=True)
        limited_results = sorted_results[:50]
        neighbors_matrix.append([x[0] for x in limited_results])
        """
    for j in range(features.shape[0]):
        print("进行到:" + str(j) + "   总共" + str(features.shape[0]))

        neighbors = neighbors_dict[j]
        indices = np.array([v[0] for v in neighbors])  # vex 值
        x = np.array([v[1] for v in neighbors])
        y = np.linspace(0,1,len(x))
        x_args = np.argsort(x)
        x = torch.tensor(x).float()
        x=F.normalize(x,dim=0)
        x_size=len(x)
        y_size=x_size
        a = np.ones(x_size) / x_size
        b = np.ones(y_size) / y_size
        x = x.numpy()

        eps_ticks = np.linspace(5e-2, 1, 20)
        for i, eps in enumerate(eps_ticks):
            R, S = Rank_Sort_log(a, b, x, y, eps, g=squash)
        R_args = np.argsort(R)
        R_ranks = R_args.argsort()
        sorted_indices = np.argsort(R_ranks)
        # 获取最大50个值的索引（如果数组长度小于50，将返回所有的索引）
        OT_indices = sorted_indices[-topk:][::-1]

        #R_matrix[j,:]=OT_indices
        R_matrix.append(indices[OT_indices])

    return R_matrix
def ImageNet_OT_proxy_min_text_neighbors(dataset,features, topk=50):
    print("compute the text neighbors.")
    if dataset == "CIFAR-10" or dataset == "CIFAR-20":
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
    try:
        preds = np.load(
            "./data/" + dataset + "_text_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = imagenet_soft_clustering(features, cluster_num)
        np.save(
            "./data/" + dataset + "_text_" + str(cluster_num) + "cluster.npy", preds
        )

        print("soft_clustering complished")

    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products =[]
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)


    features = torch.tensor(features)
    #inner_products = torch.matmul(features, features.T)  # 形状为 (n_features, n_features)
    # 获取最近邻的索引
    #indices = torch.argsort(inner_products, dim=1, descending=True)[:, :topk]  # 选择前 topk 个
    #n_features = features.shape[0]
    ##neighbors_matrix={i: [] for i in range(features.shape[0])}
    #R_matrix = np.zeros((features.shape[0],topk),dtype=int)
    R_matrix =[]
    print("计算OT_neightbors")
    neighbors_dict = {i: [] for i in range(features.shape[0])}
    for i,cluster_edge in enumerate(pairwise_inner_products):
        print("第" + str(i) + "个cluster")
        for j,(vex_1,vex_2,distance) in enumerate(cluster_edge):

            neighbors_dict[vex_1].append((vex_2, distance))
            # 把 (vex_1, distance) 插入 vex_2 的邻居列表
            neighbors_dict[vex_2].append((vex_1, distance))
    """        
        sorted_results = sorted(results, key=lambda x: x[1],reverse=True)
        limited_results = sorted_results[:50]
        neighbors_matrix.append([x[0] for x in limited_results])
    """
    for j in range(features.shape[0]):
        print("进行到:" + str(j) + "   总共" + str(features.shape[0]))
        if j==1411:
            print("第1411个text")

        neighbors = neighbors_dict[j]
        indices = np.array([v[0] for v in neighbors])  # vex 值
        x = np.array([v[1] for v in neighbors])
        y = np.linspace(0,1,len(x))
        x_args = np.argsort(x)
        x = torch.tensor(x).float()
        x=F.normalize(x,dim=0)
        x_size=len(x)
        y_size=x_size
        a = np.ones(x_size) / x_size
        b = np.ones(y_size) / y_size
        x = x.numpy()

        eps_ticks = np.linspace(5e-2, 1, 20)
        for i, eps in enumerate(eps_ticks):
            R, S = Rank_Sort_log(a, b, x, y, eps, g=squash)
        R_args = np.argsort(R)
        R_ranks = R_args.argsort()
        sorted_indices = np.argsort(R_ranks)
        # 获取最大50个值的索引（如果数组长度小于50，将返回所有的索引）
        OT_indices = sorted_indices[-topk:][::-1]

        #R_matrix[j,:]=OT_indices
        #R_matrix[j,:] = indices[OT_indices]
        if indices[OT_indices].size==0:
            R_matrix.append(np.array([j]))
        else:
            R_matrix.append(indices[OT_indices])
    return R_matrix
def ImageNet_OT_proxy_min_image_neighbors(dataset,features, topk=50):
    if dataset == "CIFAR-10" or dataset == "CIFAR-20":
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
    try:
        preds = np.load(
            "./data/" + dataset + "_text_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = imagenet_soft_clustering(features, cluster_num)
        np.save(
            "./data/" + dataset + "_text_" + str(cluster_num) + "cluster.npy", preds
        )

        print("soft_clustering complished")
    #preds = np.load(
    #    "./data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy"
    #)  # preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products =[]
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)


    features = torch.tensor(features)
    #inner_products = torch.matmul(features, features.T)  # 形状为 (n_features, n_features)
    # 获取最近邻的索引
    #indices = torch.argsort(inner_products, dim=1, descending=True)[:, :topk]  # 选择前 topk 个
    #n_features = features.shape[0]
    ##neighbors_matrix={i: [] for i in range(features.shape[0])}
    #R_matrix = []np.zeros((features.shape[0],topk),dtype=int)
    R_matrix = []
    print("计算OT_neightbors")
    neighbors_dict = {i: [] for i in range(features.shape[0])}
    for i,cluster_edge in enumerate(pairwise_inner_products):
        print("第" + str(i) + "个cluster")
        for j,(vex_1,vex_2,distance) in enumerate(cluster_edge):

            neighbors_dict[vex_1].append((vex_2, distance))
            # 把 (vex_1, distance) 插入 vex_2 的邻居列表
            neighbors_dict[vex_2].append((vex_1, distance))
    """        
        sorted_results = sorted(results, key=lambda x: x[1],reverse=True)
        limited_results = sorted_results[:50]
        neighbors_matrix.append([x[0] for x in limited_results])
        """
    for j in range(features.shape[0]):
        print("进行到:" + str(j) + "   总共" + str(features.shape[0]))

        neighbors = neighbors_dict[j]
        indices = np.array([v[0] for v in neighbors])  # vex 值
        x = np.array([v[1] for v in neighbors])
        y = np.linspace(0,1,len(x))
        x_args = np.argsort(x)
        x = torch.tensor(x).float()
        x=F.normalize(x,dim=0)
        x_size=len(x)
        y_size=x_size
        a = np.ones(x_size) / x_size
        b = np.ones(y_size) / y_size
        x = x.numpy()

        eps_ticks = np.linspace(5e-2, 1, 20)
        for i, eps in enumerate(eps_ticks):
            R, S = Rank_Sort_log(a, b, x, y, eps, g=squash)
        R_args = np.argsort(R)
        R_ranks = R_args.argsort()
        sorted_indices = np.argsort(R_ranks)
        # 获取最大50个值的索引（如果数组长度小于50，将返回所有的索引）
        OT_indices = sorted_indices[-topk:][::-1]

        #R_matrix[j,:]=OT_indices
        R_matrix.append(indices[OT_indices])

    return R_matrix
def OT_proxy_min_text_neighbors(dataset,features, topk=50):
    print("compute the text neighbors.")
    if dataset == "CIFAR-10" or dataset == "CIFAR-20":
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
    try:
        preds = np.load(
            "/home/lc/project/DATA/data/" + dataset + "_text_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = soft_clustering(features, cluster_num)
        np.save(
            "/home/lc/project/DATA/data/" + dataset + "_text_" + str(cluster_num) + "cluster.npy", preds
        )

        print("soft_clustering complished")

    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products =[]
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)


    features = torch.tensor(features)
    #inner_products = torch.matmul(features, features.T)  # 形状为 (n_features, n_features)
    # 获取最近邻的索引
    #indices = torch.argsort(inner_products, dim=1, descending=True)[:, :topk]  # 选择前 topk 个
    #n_features = features.shape[0]
    ##neighbors_matrix={i: [] for i in range(features.shape[0])}
    #R_matrix = np.zeros((features.shape[0],topk),dtype=int)
    R_matrix =[]
    print("计算OT_neightbors")
    neighbors_dict = {i: [] for i in range(features.shape[0])}
    for i,cluster_edge in enumerate(pairwise_inner_products):
        print("第" + str(i) + "个cluster")
        for j,(vex_1,vex_2,distance) in enumerate(cluster_edge):

            neighbors_dict[vex_1].append((vex_2, distance))
            # 把 (vex_1, distance) 插入 vex_2 的邻居列表
            neighbors_dict[vex_2].append((vex_1, distance))
    """
        sorted_results = sorted(results, key=lambda x: x[1],reverse=True)
        limited_results = sorted_results[:50]
        neighbors_matrix.append([x[0] for x in limited_results])
        """
    for j in range(features.shape[0]):
        print("进行到:" + str(j) + "   总共" + str(features.shape[0]))
        if j==1411:
            print("第1411个text")

        neighbors = neighbors_dict[j]
        indices = np.array([v[0] for v in neighbors])  # vex 值
        x = np.array([v[1] for v in neighbors])
        y = np.linspace(0,1,len(x))
        x_args = np.argsort(x)
        x = torch.tensor(x).float()
        x=F.normalize(x,dim=0)
        x_size=len(x)
        y_size=x_size
        a = np.ones(x_size) / x_size
        b = np.ones(y_size) / y_size
        x = x.numpy()

        eps_ticks = np.linspace(5e-2, 1, 20)
        for i, eps in enumerate(eps_ticks):
            R, S = Rank_Sort_log(a, b, x, y, eps, g=squash)
        R_args = np.argsort(R)
        R_ranks = R_args.argsort()
        sorted_indices = np.argsort(R_ranks)
        # 获取最大50个值的索引（如果数组长度小于50，将返回所有的索引）
        OT_indices = sorted_indices[-topk:][::-1]

        #R_matrix[j,:]=OT_indices
        #R_matrix[j,:] = indices[OT_indices]
        if indices[OT_indices].size==0:
            R_matrix.append(np.array([j]))
        else:
            R_matrix.append(indices[OT_indices])
    return R_matrix
def OT_proxy_min_image_neighbors(dataset,features, topk=50):
    if dataset == "CIFAR-10" or dataset == "CIFAR-20":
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
    try:
        preds = np.load(
            "/home/lc/project/DATA/data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy"
        )#preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    except:
        preds = soft_clustering(features, cluster_num)
        np.save(
            "/home/lc/project/DATA/data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy", preds
        )

        print("soft_clustering complished")
    #preds = np.load(
    #    "./data/" + dataset + "_image_" + str(cluster_num) + "cluster.npy"
    #)  # preds是聚类的预测，为每一个image聚类成标签，例如cifar-10中，preds中的每个值为0~166
    unique_values = np.unique(preds)  # 找到不同的值
    index_matrix = [np.where(preds == value)[0].tolist() for value in unique_values]
    pairwise_inner_products =[]
    for indices in index_matrix:
        selected_features = features[indices]  # 提取特定类的特征
        n = len(indices)
        inner_products = []  # 保存该类的两两内积
        for i in range(n):
            for j in range(i + 1, n):  # 避免重复计算
                # 计算点积
                dot_product = np.dot(selected_features[i], selected_features[j])
                inner_products.append((indices[i], indices[j], dot_product))
        pairwise_inner_products.append(inner_products)


    features = torch.tensor(features)
    #inner_products = torch.matmul(features, features.T)  # 形状为 (n_features, n_features)
    # 获取最近邻的索引
    #indices = torch.argsort(inner_products, dim=1, descending=True)[:, :topk]  # 选择前 topk 个
    #n_features = features.shape[0]
    ##neighbors_matrix={i: [] for i in range(features.shape[0])}
    #R_matrix = []np.zeros((features.shape[0],topk),dtype=int)
    R_matrix = []
    print("计算OT_neightbors")
    neighbors_dict = {i: [] for i in range(features.shape[0])}
    for i,cluster_edge in enumerate(pairwise_inner_products):
        print("第" + str(i) + "个cluster")
        for j,(vex_1,vex_2,distance) in enumerate(cluster_edge):

            neighbors_dict[vex_1].append((vex_2, distance))
            # 把 (vex_1, distance) 插入 vex_2 的邻居列表
            neighbors_dict[vex_2].append((vex_1, distance))
    """        
        sorted_results = sorted(results, key=lambda x: x[1],reverse=True)
        limited_results = sorted_results[:50]
        neighbors_matrix.append([x[0] for x in limited_results])
        """
    for j in range(features.shape[0]):
        print("进行到:" + str(j) + "   总共" + str(features.shape[0]))

        neighbors = neighbors_dict[j]
        indices = np.array([v[0] for v in neighbors])  # vex 值
        x = np.array([v[1] for v in neighbors])
        y = np.linspace(0,1,len(x))
        x_args = np.argsort(x)
        x = torch.tensor(x).float()
        x=F.normalize(x,dim=0)
        x_size=len(x)
        y_size=x_size
        a = np.ones(x_size) / x_size
        b = np.ones(y_size) / y_size
        x = x.numpy()

        eps_ticks = np.linspace(5e-2, 1, 20)
        for i, eps in enumerate(eps_ticks):
            R, S = Rank_Sort_log(a, b, x, y, eps, g=squash)
        R_args = np.argsort(R)
        R_ranks = R_args.argsort()
        sorted_indices = np.argsort(R_ranks)
        # 获取最大50个值的索引（如果数组长度小于50，将返回所有的索引）
        OT_indices = sorted_indices[-topk:][::-1]
        #R_matrix[j,:]=OT_indices
        R_matrix.append(indices[OT_indices])

    return R_matrix
def mine_nearest_neighbors(features, topk=50):
    print("Computing nearest neighbors...")
    features = features.astype(np.float32)
    n, dim = features.shape[0], features.shape[1]
    index = faiss.IndexFlatIP(dim)
    #index = faiss.index_cpu_to_all_gpus(index)
    index.add(features)
    distances, indices = index.search(features, topk + 1)  # Sample itself is included
    print("Nearest neighbors computed.")
    return indices[:, 1:]

class NeighborsDatasets(Dataset):
    def __init__(self, dataset_text, dataset_image, dataset_image_turn, indices_text, indices_image,):
        super(NeighborsDataset, self).__init__()

        self.dataset_text = dataset_text
        self.dataset_image = dataset_image
        self.dataset_image_turn=dataset_image_turn
        self.indices_text = indices_text
        self.indices_image = indices_image
        assert self.indices_text.shape[0] == len(self.indices_text)
        assert self.indices_image.shape[0] == len(self.indices_image)

    def __len__(self):
        return len(self.dataset_text)

    def __getitem__(self, index):
        anchor_text = self.dataset_text.__getitem__(index)
        anchor_image = self.dataset_image.__getitem__(index)
        neighbor_index_text = np.random.choice(self.indices_text[index], 1)[0]
        neighbor_text = self.dataset_text.__getitem__(neighbor_index_text)
        neighbor_index_image = np.random.choice(self.indices_image[index], 1)[0]
        neighbor_image = self.dataset_image.__getitem__(neighbor_index_image)
        anchor_image_turn = self.dataset_image_turn.__getitem__(index)
        return anchor_text, anchor_image,anchor_image_turn, neighbor_text, neighbor_image


class NeighborsDataset(Dataset):
    #def __init__(self, dataset_text, dataset_image,dataset_image_turn,indices_text, indices_image,indices_image_turn):
    def __init__(self, dataset_text, dataset_image, dataset_image_turn, indices_text, indices_image):
        super(NeighborsDataset, self).__init__()

        self.dataset_text = dataset_text
        # 获取 dataset_image 中实际的图像 Tensor
        '''
        image_data = dataset_image.tensors[0]  # 假设 dataset_image 是 TensorDataset

        # 确保列数可以均分
        width = image_data.shape[1]  # 列数 (这里是 1024)
        assert width % 2 == 0, "列数应为偶数，以便正确分离"
       self.dataset_image = image_data[:, :width // 2]  # 前半部分列是 img1
        self.dataset_image_turn = image_data[:, width // 2:]  # 后半部分列是 img2 
        '''

        # 将数据按列数一分为二
        self.dataset_image = dataset_image  # 前半部分列是 img1
        self.dataset_image_turn = dataset_image_turn  # 后半部分列是 img2

        self.indices_text = indices_text
        self.indices_image = indices_image
        #self.indices_image_turn=indices_image_turn
        assert len(self.indices_text) == len(self.indices_text)
        #assert self.indices_image.shape[0] == len(self.indices_image)
        #assert self.indices_text.shape[0] == len(self.indices_text)
        assert len(self.indices_image) == len(self.indices_image)
        #assert self.indices_image_turn.shape[0] == len(self.indices_image_turn)

    def __len__(self):
        return len(self.dataset_text)
    '''
        def __getitem__(self, index):
        anchor_text = self.dataset_text[index]
        anchor_image = self.dataset_image[index]
        anchor_image_turn = self.dataset_image_turn[index]

        neighbor_indices_text = self.indices_text[index]
        neighbor_indices_image = self.indices_image[index]

        # 返回列表形式的邻居
        neighbor_text = [self.dataset_text[i] for i in neighbor_indices_text]
        neighbor_image = [self.dataset_image[i] for i in neighbor_indices_image]

        return anchor_text, anchor_image, anchor_image_turn, neighbor_text, neighbor_image
    '''
    def __getitem__(self, index):
        # 锚点样本
        anchor_text = self.dataset_text[index]
        anchor_image = self.dataset_image[index]

        # 检查文本邻居索引是否非空
        if len(self.indices_text[index]) == 0:
            #self.indices_text[index]=index
            neighbor_text = self.dataset_text[index][0]
            neighbor_text = (neighbor_text,)
            #raise ValueError(f"No text neighbors found for index {index}")

        # 计算邻居文本的平均值

        # 处理整数为 0 的情况

        else:
            neighbor_text_indices = self.indices_text[index]
            neighbor_texts = [self.dataset_text[i][0] for i in neighbor_text_indices]
            neighbor_texts = torch.stack(neighbor_texts, dim=0)
            neighbor_text = neighbor_texts[np.random.choice(neighbor_texts.shape[0])]

            #neighbor_texts = torch.cat(neighbor_texts, dim=0)  # 合并为形状 (N, 512) 的张量
            #neighbor_text = neighbor_texts[0]

            #np.random.choice(self.indices_image_turn[index], 1)[0]
            #neighbor_text = neighbor_texts.mean(dim=0, keepdim=True)
            #neighbor_text = neighbor_text.squeeze(0)
            neighbor_text = (neighbor_text,)

        # 检查图像邻居索引是否非空

        """        
        # 检查文本邻居索引是否非空
        if len(self.indices_image[index]) == 0:
            self.indices_image[index]=index
            neighbor_image = self.dataset_image[index][0]
            neighbor_image = (neighbor_image,)
            #raise ValueError(f"No text neighbors found for index {index}")

        # 计算邻居文本的平均值

        # 处理整数为 0 的情况

        else:
            neighbor_image_indices = self.indices_image[index]
            neighbor_images = [self.dataset_image[i][0] for i in neighbor_image_indices]
            neighbor_images = torch.stack(neighbor_images, dim=0)
            neighbor_image = neighbor_images[np.random.choice(neighbor_images.shape[0])]

            #neighbor_texts = torch.cat(neighbor_texts, dim=0)  # 合并为形状 (N, 512) 的张量
            #neighbor_text = neighbor_texts[0]

            #np.random.choice(self.indices_image_turn[index], 1)[0]
            #neighbor_text = neighbor_texts.mean(dim=0, keepdim=True)
            #neighbor_text = neighbor_text.squeeze(0)
            neighbor_image = (neighbor_image,)
        """
        # 检查图像邻居索引是否非空

        # 随机选取图像邻居

        neighbor_image_indices = self.indices_image[index]
        neighbor_images = [self.dataset_image[i][0] for i in neighbor_image_indices]
        if len(neighbor_images) == 0:
            #self.indices_image[index] = index
            neighbor_images = self.dataset_image[index][0]
            neighbor_image = (neighbor_images,)
        else:
            neighbor_images = torch.stack(neighbor_images, dim=0)
            #neighbor_images = torch.cat(neighbor_images, dim=1)  # 合并为形状 (N, 512) 的张量
            neighbor_image = neighbor_images[np.random.choice(neighbor_images.shape[0])]

            #neighbor_image = neighbor_images.mean(dim=0, keepdim=True)
            #neighbor_image = neighbor_image.squeeze(0)# 对第一个维度取平均，保持形状为 (1, 512)
            neighbor_image = (neighbor_image,)

        anchor_image_turn = self.dataset_image_turn.__getitem__(index)
        return anchor_text, anchor_image,anchor_image_turn, neighbor_text, neighbor_image
    '''
        def __getitem__(self, index):
        # 返回所有邻居的索引而不是随机选择
        anchor_text = self.dataset_text.__getitem__(index)
        anchor_image = self.dataset_image.__getitem__(index)
        """neighbor_index_text = np.random.choice(self.indices_text[index], 1)[0]
        neighbor_index_image = np.random.choice(self.indices_image[index], 1)[0]"""
        neighbor_index_text = np.random.choice(self.indices_text[index], 1)[0]
        neighbor_text = self.dataset_text[self.indices_text[index]]
        #neighbor_text = self.dataset_text.__getitem__(neighbor_index_text)
        neighbor_image = self.dataset_image[self.indices_image[index]]
        #neighbor_image = self.dataset_image.__getitem__(neighbor_index_image)
        anchor_image_turn = self.dataset_image_turn.__getitem__(index)
       # neighbor_index_image_turn = np.random.choice(self.indices_image_turn[index], 1)[0]
        #neighbor_image_turn = self.dataset_image.__getitem__(neighbor_index_image_turn)
        #neighbor_image_turn = self.dataset_image_turn[self.indices_image_turn[index]]
        #return anchor_text, anchor_image,anchor_image_turn, neighbor_text, neighbor_image,neighbor_image_turn

        #return anchor_text, anchor_image, anchor_image_turn, neighbor_text, neighbor_image, neighbor_image_turn
        return anchor_text, anchor_image, anchor_image_turn, neighbor_text, neighbor_image
    
    '''



def soft_clustering(features, cluster_number):
    """
    软聚类算法，将图像特征分配到代理（聚类）。
    :param features: 图像特征矩阵，形状为 (N, D)，N 是样本数，D 是特征维度
    :param cluster_number: 代理（聚类）数量
    :param alpha: 熵正则化参数
    :param max_iter: 最大迭代次数
    :param tol: 收敛阈值
    :return: preds, 一个数组，preds[i] = j 表示第 i 张图片属于第 j 个代理
    """
    N, D = features.shape
    H = cluster_number
    alpha = 0.05
    max_iter = 100
    tol = 1e-4
    # 1. 初始化聚类中心 (随机选择数据点作为初始中心)
    centers = features[np.random.choice(N, H, replace=False)]

    # 2. 迭代优化
    for iteration in range(max_iter):
        # 2.1 计算样本与聚类中心的平方欧几里得距离
        distances = np.linalg.norm(features[:, np.newaxis] - centers, axis=2) ** 2  # 形状 (N, H)

        # 2.2 更新分配变量 psi
        psi = np.exp(-distances / alpha)  # 分子

        # 防止除以零：添加一个小的常数到分母
        psi_sum = np.sum(psi, axis=1, keepdims=True)
        psi_sum[psi_sum == 0] = 1e-10  # 如果和为0，设置为一个很小的值
        psi /= psi_sum  # 归一化，形状 (N, H)
        '''
        # 2.2 更新分配变量 psi
        psi = np.exp(-distances / alpha)  # 分子
        psi /= np.sum(psi, axis=1, keepdims=True)  # 归一化，形状 (N, H)
        '''


        # 2.3 更新聚类中心
        new_centers = np.zeros_like(centers)
        for j in range(H):
            new_centers[j] = np.sum(psi[:, j][:, np.newaxis] * features, axis=0) / np.sum(psi[:, j])

        # 2.4 检查收敛
        center_shift = np.linalg.norm(new_centers - centers)
        if center_shift < tol:
            print(f"Converged at iteration {iteration + 1}")
            break

        centers = new_centers

    if iteration == max_iter - 1:
        print("Reached maximum iterations")

    # 3. 计算硬分配标签
    preds = np.argmin(distances, axis=1)  # 每个样本分配到最近的聚类中心

    return preds

def imagenet_soft_clustering(features, cluster_number):
    """
    软聚类算法，将图像特征分配到代理（聚类）。
    :param features: 图像特征矩阵，形状为 (N, D)，N 是样本数，D 是特征维度
    :param cluster_number: 代理（聚类）数量
    :param alpha: 熵正则化参数
    :param max_iter: 最大迭代次数
    :param tol: 收敛阈值
    :return: preds, 一个数组，preds[i] = j 表示第 i 张图片属于第 j 个代理
    """
    N, D = features.shape
    H = cluster_number
    alpha = 0.05
    max_iter = 100
    tol = 1e-4
    # 1. 初始化聚类中心 (随机选择数据点作为初始中心)
    centers = features[np.random.choice(N, H, replace=False)]

    # 2. 迭代优化
    for iteration in range(max_iter):
        # 2.1 计算样本与聚类中心的平方欧几里得距离
        distances = np.empty((features.shape[0], centers.shape[0]))

        batch_size=1000
        for i in range(0, features.shape[0], batch_size):
            batch_features = features[i:i + batch_size]
            batch_distances = np.linalg.norm(batch_features[:, np.newaxis] - centers, axis=2) ** 2
            distances[i:i + batch_size] = batch_distances
        # 2.2 更新分配变量 psi
        psi = np.exp(-distances / alpha)  # 分子

        # 防止除以零：添加一个小的常数到分母
        psi_sum = np.sum(psi, axis=1, keepdims=True)
        psi_sum[psi_sum == 0] = 1e-10  # 如果和为0，设置为一个很小的值
        psi /= psi_sum  # 归一化，形状 (N, H)
        '''
        # 2.2 更新分配变量 psi
        psi = np.exp(-distances / alpha)  # 分子
        psi /= np.sum(psi, axis=1, keepdims=True)  # 归一化，形状 (N, H)
        '''


        # 2.3 更新聚类中心
        new_centers = np.zeros_like(centers)
        for j in range(H):
            new_centers[j] = np.sum(psi[:, j][:, np.newaxis] * features, axis=0) / np.sum(psi[:, j])

        # 2.4 检查收敛
        center_shift = np.linalg.norm(new_centers - centers)
        if center_shift < tol:
            print(f"Converged at iteration {iteration + 1}")
            break

        centers = new_centers

    if iteration == max_iter - 1:
        print("Reached maximum iterations")

    # 3. 计算硬分配标签
    preds = np.argmin(distances, axis=1)  # 每个样本分配到最近的聚类中心

    return preds
