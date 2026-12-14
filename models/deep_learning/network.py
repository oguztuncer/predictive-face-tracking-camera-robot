"""Küçük, tek yönlü LSTM ve state_dict yükleyicisi."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class DeltaLSTM(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm=nn.LSTM(9,hidden,num_layers=1,batch_first=True,bidirectional=False)
        self.head=nn.Sequential(nn.Linear(hidden,16),nn.ReLU(),nn.Linear(16,2))

    def forward(self,x):
        # Her pencere bağımsız. Bir başka örnekten gizli durum taşınmaz.
        sequence,_=self.lstm(x)
        return self.head(sequence[:,-1,:])


def restore(folder,name,device="cpu"):
    folder=Path(folder)
    cfg=json.loads((folder/(name+".json")).read_bytes())
    model=DeltaLSTM(cfg["hidden"])
    state=torch.load(folder/(name+".pt"),map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval(),cfg


@torch.inference_mode()
def predict(model,cfg,x):
    """[örnek, pencere, 9] ham girdiden [örnek, 2] piksel koordinatı."""
    if x.shape[1:]!=(cfg["window"],9) or not np.isfinite(x).all():
        raise ValueError("Pencere biçimi veya eksik girdi")
    norm=(x-cfg["mean"])/cfg["scale"]
    t=torch.as_tensor(norm,dtype=torch.float32,device=next(model.parameters()).device)
    return x[:,-1,1:3]+model(t).cpu().numpy()
