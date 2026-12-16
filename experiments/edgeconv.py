import torch
from torch import nn


class EdgeBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * in_features, out_features), nn.ReLU())

    def forward(self, features):
        # Each patch is an independent graph. Select the four nearest other nodes.
        with torch.no_grad():
            dist = torch.cdist(features.detach(), features.detach())
            dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
            neighbors = dist.topk(4, largest=False).indices
        batch = torch.arange(len(features), device=features.device)[:, None, None]
        nearby = features[batch, neighbors]
        center = features.unsqueeze(2).expand_as(nearby)
        edges = torch.cat((center, nearby - center), dim=-1)
        return self.mlp(edges).amax(dim=2)


class EdgeFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = EdgeBlock(3, 16)
        self.second = EdgeBlock(16, 32)
        self.head = nn.Sequential(nn.Linear(49, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, xyz, height):
        first = self.first(xyz)
        second = self.second(first)
        return self.head(torch.cat((first[:, 0], second[:, 0], height), dim=1))
