import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50
import numpy as np
from scipy.special import lambertw
import math
import torch.autograd as autograd


class Model(nn.Module):
    def __init__(self, feature_dim=128):
        super(Model, self).__init__()

        self.f = []
        for name, module in resnet50().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        # encoder
        self.f = nn.Sequential(*self.f)
        # projection head
        self.g = nn.Sequential(nn.Linear(2048, 512, bias=False), nn.BatchNorm1d(512),
                               nn.ReLU(inplace=True), nn.Linear(512, feature_dim, bias=True))

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.g(feature)
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)


def get_negative_mask(batch_size):
    negative_mask = torch.ones((batch_size, 2 * batch_size), dtype=bool)
    for i in range(batch_size):
        negative_mask[i, i] = 0
        negative_mask[i, i + batch_size] = 0

    negative_mask = torch.cat((negative_mask, negative_mask), 0)
    return negative_mask



def DRO_Loss(temperature, tau_plus, batch_size, beta, out_1, out_2):
    device = out_1.device
    # batch_size = out_1.size(0)

    out = torch.cat([out_1, out_2], dim=0)
    neg = torch.exp(torch.mm(out, out.t().contiguous()) / temperature)
    old_neg = neg.clone()
    mask = get_negative_mask(batch_size).to(device)
    neg = neg.masked_select(mask).view(2 * batch_size, -1)
    # pos score
    pos = torch.exp(torch.sum(out_1 * out_2, dim=-1) /temperature)
    pos = torch.cat([pos, pos], dim=0)

    #N = self.batch_size * 2 - 2
    import math
    mu = tau_plus
    sigma = beta
    weight = 1. / (sigma * math.sqrt(2 * math.pi)) * torch.exp(
        - (neg.log() * temperature - mu) ** 2 / (2 * math.pow(sigma, 2)))
    weight = weight / weight.mean(dim=-1, keepdim=True)
    # loss compute
    Ng = torch.sum(neg * weight.detach(), dim=1)
    loss = (- torch.log(pos / (pos + Ng))).mean()
    return loss
