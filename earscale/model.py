"""Compact, permutation-equivariant two-candidate decoder."""
import torch
from torch import nn
import torch.nn.functional as F


def unit(x):
    return F.normalize(x - x.mean(1, keepdim=True), dim=1, eps=1e-6)


class Decoder(nn.Module):
    def __init__(self, c, budget):
        super().__init__()
        k = self.k = max(1, round((budget-1)/(c+24)))
        self.space = nn.Parameter(torch.randn(c, k) / c**.5)
        self.taps = nn.Parameter(torch.randn(k, 9) / 3)
        # Nested 150, 250 and 450 ms filter lengths at 20 Hz.
        self.register_buffer('support', (torch.arange(9)[None] <
                             torch.tensor([3,5,9])[:,None]).float())
        self.scale = nn.Parameter(torch.zeros(k, 3))
        self.audio = nn.Parameter(torch.randn(10, k)*.1)
        with torch.no_grad():
            self.audio[0] += 1
        self.gain = nn.Parameter(torch.zeros(k))
        self.mix = nn.Parameter(torch.zeros(k))
        self.temp = nn.Parameter(torch.tensor(-1.6))
        self.macs = k*(48*c + 40*9 + 80*10 + 80 + 2)
        assert sum(p.numel() for p in self.parameters()) == k*(c+24)+1

    def forward(self, x, q):
        # x [N,48,C], q [N,40,2,10]. Positive lag = EEG after audio.
        spatial = x @ self.space
        kernel = self.taps * (self.scale.softmax(-1) @ self.support)
        z = (spatial.unfold(1, 9, 1)*kernel).sum(-1)
        z = z + self.gain.tanh()*F.gelu(z)
        h = q @ self.audio
        r = (unit(z).unsqueeze(2)*unit(h)).sum(1)
        w = self.mix.softmax(0)
        logits = (r @ w)/(.02+.48*self.temp.sigmoid())
        return logits, z @ w

    def restrict(self):
        for name, p in self.named_parameters():
            p.requires_grad_(name in ('space','mix','temp'))


def train(net, data, epochs, lr, seed):
    x,q,y = data
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=lr, weight_decay=.001)
    net.train()
    for _ in range(epochs):
        for ix in torch.randperm(len(y), generator=gen).split(32):
            a,b,c = x[ix],q[ix],y[ix]
            logits, recon = net(a,b)
            env = b[torch.arange(len(ix)),:,c,0]
            loss = F.cross_entropy(logits,c) + .2*(1-(unit(recon)*unit(env)).sum(1).mean())
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite objective')
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    net.eval()
