"""Reconstruction models. GOAL imports its upstream attention layers unmodified."""
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent / "goal_upstream"))
from model.layer import Layer


def tensors(records, device):
    a = torch.tensor([r["a"] for r in records], dtype=torch.float32,device=device)
    w = torch.tensor([r["w"] for r in records], dtype=torch.float32,device=device)
    if "pair" in records[0]:
        pair = torch.tensor([r["pair"] for r in records], dtype=torch.float32,device=device)
    else:
        pair = (a @ a.transpose(1,2) > 0).float()
        pair.diagonal(dim1=1,dim2=2).zero_()
    feats = torch.stack((w/100, a.sum(-1)/5, torch.ones_like(w)),dim=-1)
    y = torch.zeros_like(w)
    for i,r in enumerate(records):
        if r["label"] is not None:
            y[i,r["label"]] = 1
    return a,pair,feats,y


class TypedLayer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.attn = nn.MultiheadAttention(d,4,batch_first=True)
        self.inc = nn.Linear(d,d,bias=False)
        self.pair = nn.Linear(d,d,bias=False)
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self,x,f,a,p):
        factor = f + a.transpose(1,2) @ x / a.sum(1).clamp_min(1).unsqueeze(-1)
        incidence = a @ factor / a.sum(2).clamp_min(1).unsqueeze(-1)
        neighbor = p @ x / p.sum(2).clamp_min(1).unsqueeze(-1)
        ctx = self.attn(x,x,x,need_weights=False)[0]
        x = self.norm1(x + ctx + self.inc(incidence) + self.pair(neighbor))
        return self.norm2(x + self.ff(x)),factor


class Typed(nn.Module):
    def __init__(self,d=48):
        super().__init__()
        self.object = nn.Linear(3,d)
        self.factor = nn.Linear(1,d)
        self.layers = nn.ModuleList([TypedLayer(d) for _ in range(2)])
        self.row = nn.Parameter(torch.zeros(d))
        self.head = nn.Linear(d,1)
        self.recon = nn.Linear(d,3)

    def encode(self,a,p,v):
        x = self.object(v)+self.row
        f = self.factor((a.sum(1)/10).unsqueeze(-1))
        for layer in self.layers:
            x,f=layer(x,f,a,p)
        return x

    def forward(self,a,p,v):
        return self.head(self.encode(a,p,v)).squeeze(-1)


class GoalRank(nn.Module):
    """Binary selection adapters for novel tasks using GOAL's entire layer stack."""
    def __init__(self, pretrained=False):
        super().__init__()
        self.node=nn.Linear(3,128)
        self.factor=nn.Linear(1,128)
        self.edge=nn.Linear(2,128,bias=False)
        self.layers=nn.ModuleList([Layer(128,512,8,"relu") for _ in range(9)])
        self.head=nn.Linear(128,1)
        if pretrained:
            ckpt=torch.load("goal_upstream/pretrained/multi.best", map_location="cpu", weights_only=False)
            state=ckpt.get("net",ckpt.get("model_state_dict",ckpt))
            layers={k.split("layers.",1)[1]:v for k,v in state.items() if k.startswith(("layers.","module.layers."))}
            self.layers.load_state_dict(layers,strict=True)

    def forward(self,a,p,v):
        b,n,m=a.shape
        state=torch.cat([self.node(v),self.factor((a.sum(1)/10).unsqueeze(-1))],1)
        e=a.new_zeros(b,n+m,n+m,2)
        e[:,:n,:n,0]=p
        e[:,:n,n:,1]=a
        e[:,n:,:n,1]=a.transpose(1,2)
        edge=self.edge(e)
        for layer in self.layers:
            state=layer(state,edge)
        return self.head(state[:,:n]).squeeze(-1)

