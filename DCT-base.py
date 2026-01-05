import os
import pickle
#import faiss
import torch
import numpy as np
from models import ClusterHead
import torch.nn as nn
from eval_utils import cluster_metric, set_seed
from torch.utils.data import DataLoader, TensorDataset
from loss_utils import DistillLoss, consistency_loss, entropy
from data_utils import NeighborsDataset, mine_nearest_neighbors, OT_min_image_neighbors, \
    OT_min_text_neighbors, OT_proxy_min_text_neighbors, OT_proxy_min_image_neighbors
import IID_losses
import torch.nn.functional as F
# from sklearn.metrics.pairwise import cosine_similarity
# from  scipy.stats import entropy
import IID_losses
from ADNCE import DRO_Loss
from OT_Topk import *
from torch.nn.utils.rnn import pad_sequence


def custom_collate_fn(batch):
    anchor_texts, anchor_images, anchor_image_turns, neighbor_texts, neighbor_images = zip(*batch)

    # 将邻居数据转换为 Tensor 并填充
    neighbor_texts = [torch.tensor(neigh) for neigh in neighbor_texts]
    neighbor_images = [torch.tensor(neigh) for neigh in neighbor_images]

    neighbor_texts_padded = pad_sequence(neighbor_texts, batch_first=True, padding_value=-1)
    neighbor_images_padded = pad_sequence(neighbor_images, batch_first=True, padding_value=-1)

    return {
        "anchor_texts": torch.stack(anchor_texts),
        "anchor_images": torch.stack(anchor_images),
        "anchor_image_turns": torch.stack(anchor_image_turns),
        "neighbor_texts": neighbor_texts_padded,
        "neighbor_images": neighbor_images_padded,
    }

def infer(model, dataloader):
    model.eval()
    preds = []
    logits_image = []
    with torch.no_grad():
        for iter, (image) in enumerate(dataloader):
            image = image[0].cuda()
            _, logit_image = model(image, image)
            pred = torch.argmax(logit_image, dim=1).cpu().numpy()
            preds.append(pred)
            logits_image.append(logit_image.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    logits_image = np.concatenate(logits_image, axis=0)
    return preds, logits_image


def update_ema(teacher_encoder, student_encoder, ema_decay):
    for teacher_param, student_param in zip(teacher_encoder.parameters(), student_encoder.parameters()):
        teacher_param.data = ema_decay * teacher_param.data + (1.0 - ema_decay) * student_param.data


'''
def contrastive_loss(student_output, teacher_output,temperature=0.1):


    # 假设使用余弦相似度
    student_output = F.normalize(student_output, dim=-1)
    teacher_output = F.normalize(teacher_output, dim=-1)

    logits = torch.mm(student_output, teacher_output.T) / temperature
    labels = torch.arange(logits.size(0)).cuda()  # 假设用GPU训练

    # 使用交叉熵损失来计算对比损失
    loss = F.cross_entropy(logits, labels)
    return loss
'''


def contrastive_loss(dataset, student_output, teacher_output, batch_size):
    temperature = 0.4
    tau_plus = 0.7
    beta = 0.5
    if (dataset == 'CIFAR-10' or dataset == "DTD" or dataset == 'UCF101'):
        temperature = 0.4
        tau_plus = 0.7
        beta = 0.5
    if (dataset == 'CIFAR-20'):
        temperature = 0.3
        tau_plus = 0.5
        beta = 1
    if (dataset == 'STL-10'):
        temperature = 0.2
        tau_plus = 0.8
        beta = 1
    dro_loss = DRO_Loss(temperature, tau_plus, batch_size, beta, student_output,
                        teacher_output, )  # temperature, tau_plus, batch_size, beta, out_1, out_2
    return dro_loss


if __name__ == "__main__":
    dataset = "CIFAR-20"  # ["CIFAR-10", "CIFAR-20", "STL-10", "ImageNet-10", "ImageNet-Dogs", "DTD", "UCF101", "ImageNet"]
    dataset_name = dataset
    dataset_nmi_threshold = 60
    dataset_acc_threshold = 50
    dataset_ari_threshold = 33
    if dataset == "UCF101" or dataset == "ImageNet":  # For large cluster number
        epochs = 100
        batch_size = 8192
        temperature = 5.0
    else:
        epochs = 20
        batch_size = 512
        temperature = 0.5
    topK = 50

    if dataset == "CIFAR-10" or dataset == "STL-10" or dataset == "ImageNet-10":
        cluster_num = 10
    elif dataset == "CIFAR-20":
        cluster_num = 20
    elif dataset == "ImageNet-Dogs":
        cluster_num = 15
    elif dataset == "DTD":
        cluster_num = 47
    elif dataset == "UCF101":
        cluster_num = 101
    elif dataset == "ImageNet":
        cluster_num = 1000
    else:
        raise NotImplementedError
    # set_seed(42)
    nouns_embedding = np.load("./data/" + dataset + "_retrieved_nouns_embedding.npy")
    nouns_embedding = nouns_embedding / np.linalg.norm(
        nouns_embedding, axis=1, keepdims=True
    )
    images_embedding_train = np.load("./data/" + dataset + "_image_embedding_train.npy")

    images_embedding_train_turn = np.load("./data/" + dataset + "_image_embedding_train_turn.npy")

    images_embedding_train = images_embedding_train / np.linalg.norm(
        images_embedding_train, axis=1, keepdims=True
    )
    images_embedding_train_turn = images_embedding_train_turn / np.linalg.norm(
        images_embedding_train_turn, axis=1, keepdims=True
    )
    images_embedding_test = np.load("./data/" + dataset + "_image_embedding_test.npy")
    images_embedding_test = images_embedding_test / np.linalg.norm(
        images_embedding_test, axis=1, keepdims=True
    )
    labels_test = np.loadtxt("./data/" + dataset + "_labels_test.txt")
    labels_train = np.loadtxt("./data/" + dataset + "_labels_train.txt")

    dataset_text_train = TensorDataset(torch.from_numpy(nouns_embedding).float())
    '''
        img_embedding=torch.from_numpy(images_embedding_train).float()
    img_embedding_turn=torch.from_numpy(images_embedding_train_turn).float()
    merged_embedding=torch.cat((img_embedding,img_embedding_turn), dim=1)

    '''

    dataset_image_train = TensorDataset(
        torch.from_numpy(images_embedding_train).float()
    )

    dataset_image_train_turn = TensorDataset(
        torch.from_numpy(images_embedding_train_turn).float()
    )

    dataset_image_test = TensorDataset(torch.from_numpy(images_embedding_test).float())
    '''
    topK_image = 50
    topK_text = 20

    try:
        with open("./data/" + dataset + "_OT_proxy_indices" + str(topK_text) + "_text.pkl", "rb") as f:
            indices_text = pickle.load(f)

        with open("./data/" + dataset + "_OT_proxy_indices" + str(topK_image) + "_image.pkl", "rb") as f:
            indices_image = pickle.load(f)

        indices_image = np.load(
            "./data/" + dataset + "_OT_indices" + str(topK_image) + "_image.npy"
        )
        '''


        print("Pre-computed indices loaded.")
    except:
        indices_text = OT_proxy_min_text_neighbors(dataset, nouns_embedding, topk=topK_text)
        indices_image = OT_proxy_min_image_neighbors(dataset, images_embedding_train, topk=topK_image)
        with open("./data/" + dataset + "_OT_proxy_indices" + str(topK_text) + "_text.pkl", "wb") as f:
            pickle.dump(indices_text, f)
        with open("./data/" + dataset + "_OT_proxy_indices" + str(topK_image) + "_image.pkl", "wb") as f:
            pickle.dump(indices_image, f)
        '''
        '''
                np.save("./data/" + dataset + "_OT_indices" + str(topK_text) + "_text.npy",
                np.array(indices_text, dtype=object))
        np.save("./data/" + dataset + "_OT_indices" + str(topK_image) + "_image.npy",
                np.array(indices_image, dtype=object))
        '''


        # indices_image_turn = OT_min_neighbors(images_embedding_train_turn, topk=topK)
        '''
        np.save(
            "./data/" + dataset + "_OT_indices" + str(topK_text) + "_text.npy", indices_text
        )
        np.save(
            "./data/" + dataset + "_OT_indices" + str(topK_image) + "_image.npy", indices_image
        )
        '''
    '''   
        indices_image_turn = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_image_turn.npy"
        )
    np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_image_turn.npy", indices_image_turn
        )
    indices_text = mine_nearest_neighbors(nouns_embedding, topk=topK)
    indices_image = mine_nearest_neighbors(images_embedding_train, topk=topK)

   # OT_indices_image=OT_min_neighbors(images_embedding_train, topk=topK)
    indices_image_turn = mine_nearest_neighbors(images_embedding_train_turn, topk=topK)
    '''

    '''
        if(OT_indices_image==indices_image_turn):
        print("equal")
    try:
        indices_text = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_text.npy"
        )
        indices_image = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_image.npy"
        )
        indices_image_turn = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_image_turn.npy"
        )
        print("Pre-computed indices loaded.")
    except:
        indices_text = mine_nearest_neighbors(nouns_embedding, topk=topK)
        indices_image = mine_nearest_neighbors(images_embedding_train, topk=topK)
        indices_image_turn = mine_nearest_neighbors(images_embedding_train_turn, topk=topK)
        np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_text.npy", indices_text
        )
        np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_image.npy", indices_image
        )

        np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_image_turn.npy", indices_image_turn
        )
        print("Please rerun the script.")
        exit()
        dataset_turn = NeighborsDataset(
            dataset_text_train, dataset_image_train_turn, indices_text, indices_image
        )
            dataset = NeighborsDataset(
        dataset_text_train, dataset_image_train, dataset_image_train_turn, indices_text, indices_image, indices_image_turn
    )
    '''
    try:
        indices_text = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_text.npy"
        )
        indices_image = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_image.npy"
        )
        indices_image_turn = np.load(
            "./data/" + dataset + "_indices" + str(topK) + "_image_turn.npy"
        )
        print("Pre-computed indices loaded.")
    except:
        indices_text = mine_nearest_neighbors(nouns_embedding, topk=topK)
        indices_image = mine_nearest_neighbors(images_embedding_train, topk=topK)
        indices_image_turn = mine_nearest_neighbors(images_embedding_train_turn, topk=topK)
        np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_text.npy", indices_text
        )
        np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_image.npy", indices_image
        )

        np.save(
            "./data/" + dataset + "_indices" + str(topK) + "_image_turn.npy", indices_image_turn
        )
        print("Please rerun the script.")
        exit()
    dataset = NeighborsDataset(
        dataset_text_train, dataset_image_train, dataset_image_train_turn, indices_text, indices_image
    )

    dataloader_train = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )

    '''
    dataloader_train_turn = DataLoader(
        dataset_turn, batch_size=batch_size, shuffle=False, drop_last=True
    )
    '''

    dataloader_test = DataLoader(
        dataset_image_test, batch_size=batch_size, shuffle=False, drop_last=False
    )
    # Kmeans
    # concat_embedding = np.concatenate([images_embedding_train, nouns_embedding], axis=1)

    # probabilities_kmeans= kmeans(concat_embedding, cluster_num)
    # print("kmeans performance:")
    maxAcc = 0
    maxNmi = 0
    maxAri = 0
    result = []

    print("Start training...")
    exp_time = 100
    for i in range(exp_time):
        model = ClusterHead(in_dim=512, num_clusters=cluster_num).cuda()
        tea_head = ClusterHead(in_dim=512, num_clusters=cluster_num).cuda()

        optimizer = torch.optim.Adam(model.parameters(), betas=(0.9, 0.99), lr=0.001)
        distill_loss = DistillLoss(class_num=cluster_num, temperature=temperature)
        print("第{:02d}次实验".format(i))
        for epoch in range(epochs):
            model.train()
            loss_distill_epoch = loss_consist_epoch = loss_entropy_epoch = 0
            # bachsize=0
            # start=0
            # for iter, (text, image, neigh_text, neigh_image,_,image_turn,_,_) in enumerate(zip(dataloader_train,dataloader_train_turn)):
            for iter, (text, image, image_turn, neigh_text, neigh_image) in enumerate(dataloader_train):
                text = text[0].cuda()
                image = image[0].cuda()
                image_turn = image_turn[0].cuda()
                neigh_text = neigh_text[0].cuda()
                #neigh_text = neigh_text.squeeze(1)

                neigh_image = neigh_image[0].cuda()
                #neigh_image = neigh_image.squeeze(1)
                # neigh_image_turn = neigh_image_turn[0].cuda()

                logit_text, logit_image = model(text, image)

                _, logit_image_turn = model(text, image_turn)

                IID_loss, _ = IID_losses.IID_loss(logit_image, logit_image_turn)
                #neigh_text_avg = neigh_text.mean(dim=1)  # 512 x 512
                #neigh_image_avg = neigh_image.mean(dim=1)  # 512 x 512
                neigh_logit_text, neigh_logit_image = model(neigh_text, neigh_image)

                loss_distill = distill_loss(logit_image, neigh_logit_text) + distill_loss(logit_text, neigh_logit_image)
                '''
                end=start+np.size(logit_image,0)
                probabilities_kmeans_batch=probabilities_kmeans[start : end]
                start = end + 1
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                '''
                '''
                cos_sim = cosine_similarity(pred_model.reshape(1, -1), pred_kmeans_batch.reshape(1, -1))
                cos_sim=torch.from_numpy(cos_sim)

                cos_sim=cos_sim[0][0]

                cos_sim=cos_sim.to(device)

                start=end+1   
                '''
                # prob_kmeans = torch.from_numpy(probabilities_kmeans_batch)
                # probabilities_kmeans=probabilities_kmeans.to(device)
                # prob_kmeans = prob_kmeans.to(device)
                # criterion_ce = nn.CrossEntropyLoss()

                # loss_ce = criterion_ce(prob_kmeans, logit_image)
                # prob_kmeans_log = torch.log(prob_kmeans)
                # kl_divergence = F.kl_div(prob_kmeans_log, logit_image, reduction='batchmean')

                loss_consist = consistency_loss(logit_text, logit_image)
                loss_entropy = entropy(logit_text) + entropy(logit_image)
                # loss=loss_distill + loss_consist - 5*loss_entropy

                # contra_loss=DRO_loss(logit_image,tea_logit_image,0.1)
                contra_loss = contrastive_loss(dataset_name, logit_image, logit_image_turn, batch_size)
                # contra_loss = contrastive_loss(logit_image, logit_image_turn)
                # loss =IID_loss + loss_distill + 0.5*contra_loss + loss_consist - 5*loss_entropy
                # loss = IID_loss + contra_loss + loss_distill + loss_consist - 5 * loss_entropy
                # loss = loss_distill + loss_consist - 5 * loss_entropy
                # loss= IID_loss + loss_distill + 0.5*contra_loss
                loss_DTAC=loss_distill + loss_consist - 5 * loss_entropy
                #loss = IID_loss + 0.5 * contra_loss + loss_DTAC
                loss=0.5 * contra_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                loss_distill_epoch += loss_distill.item()
                loss_consist_epoch += loss_consist.item()
                loss_entropy_epoch += loss_entropy.item()

                if (iter + 1) % 50 == 0 or iter + 1 == len(dataloader_train):
                    print(
                        "[Epoch {}/{}] [Iter {}/{}] loss: {:.4f} contra_loss: {:.4f} IID_loss : {:,.4f} Loss Distill: {:.4f} Loss Consist: {:.4f} Loss Entropy: {:.4f} ".format(
                            epoch + 1,
                            epochs,
                            iter + 1,
                            len(dataloader_train),
                            loss.item(),
                            contra_loss.item(),
                            IID_loss.item(),
                            loss_distill.item(),
                            loss_consist.item(),
                            loss_entropy.item()

                        )
                    )
            print(
                "[Epoch: {}] Loss Distill: {:.4f} Loss Consist: {:.4f} Loss Entropy: {:.4f}".format(
                    epoch + 1,
                    loss_distill_epoch / (iter + 1),
                    loss_consist_epoch / (iter + 1),
                    loss_entropy_epoch / (iter + 1),
                )
            )

            # print("kl_divergence: "+str(kl_divergence))

            preds, confidences_image = infer(model, dataloader_test)
            nmi, acc, ari = cluster_metric(labels_test, preds)

            if (acc > maxAcc and nmi > maxNmi and ari > maxAri):
                maxAcc = acc
                maxNmi = nmi
                maxAri = ari
                if (
                    maxAcc > dataset_acc_threshold and maxNmi > dataset_nmi_threshold and maxAri > dataset_ari_threshold):
                    print("Save model NMI = {:.2f},ACC = {:.2f}, ARI = {:.2f}".format(maxNmi, maxAcc, maxAri))
                    model_name = "NMI = {:.2f},ACC = {:.2f}, ARI = {:.2f}".format(maxNmi, maxAcc, maxAri)
                    dir_path = './experiment/model/OT/proxy/loss = IID_loss + 0.5*dro_loss + loss_distill + loss_consist - 5 * loss_entropy/' + dataset_name + '/'
                    if (not os.path.exists(dir_path)):
                        os.makedirs(dir_path)
                    torch.save(model, dir_path  + model_name + '_head.pkl')

            '''
            flag=False
            if(acc>maxAcc):
                maxAcc=acc
                flag=True
            if(nmi>maxNmi):
                maxNmi=nmi
                flag = True
            if(ari>maxAri):
                maxAri = ari
                flag = True
            if(flag):
                result.append(nmi,acc,ari)
            '''

        '''
        dir_name="NMI = {:.2f},ACC = {:.2f}, ARI = {:.2f}".format(maxNmi,maxAcc,maxAri)
        path = './model/'+dataset_name+'/'+dir_name
        os.makedirs(path)
        torch.save(model,path+"/cluster_head.pkl")
        '''

        print("The maximum is  NMI = {:.2f},ACC = {:.2f}, ARI = {:.2f}".format(maxNmi, maxAcc, maxAri))