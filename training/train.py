from pathlib import Path
import numpy as np
import torch
from torch import nn

here = Path(__file__).resolve().parent
torch.manual_seed(42)
torch.set_num_threads(2)


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()

        def branch():
            return nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU())

        self.radius, self.nearest = branch(), branch()
        self.head = nn.Sequential(nn.Linear(65, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, r, mask, k, z):
        a = self.radius(r).masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        b = self.nearest(k).amax(1)
        return self.head(torch.cat((a, b, z), 1))


net = Frontend()
opt = torch.optim.Adam(net.parameters(), lr=0.001)
lossfn = nn.CrossEntropyLoss()
with np.load(here / "training.npz") as data:
    r, mask, k, z, y = [torch.from_numpy(data[key]) for key in ("r", "mask", "k", "z", "y")]
for epoch in range(35):
    total = 0.0
    for ids in torch.multinomial(
        1.0 / torch.bincount(y)[y].float(), len(y), replacement=True
    ).split(128):
        loss = lossfn(net(r[ids], mask[ids], k[ids], z[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(ids)
    print(epoch + 1, total / len(y), flush=True)
net.eval()
output = here.parent / "runs" / "training"
output.mkdir(exist_ok=True, parents=True)
np.savez(output / "frontend.npz", **{k: v.detach().numpy() for k, v in net.state_dict().items()})
