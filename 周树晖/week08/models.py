"""基于课件共享 BERT 的双塔/交互架构，预训练初始化与离线加载分离。"""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoConfig
from common import ROOT,BASE,CONFIG


class Matcher(nn.Module):
    def __init__(self,method,pretrained=True):
        super().__init__()
        self.method=method
        self.encoder=(AutoModel.from_pretrained(str(BASE),add_pooling_layer=False) if pretrained
                      else AutoModel.from_config(AutoConfig.from_pretrained(str(ROOT/'models/base_config')),add_pooling_layer=False))
        self.dropout=nn.Dropout(CONFIG['dropout'])
        if method=='cross':
            self.classifier=nn.Linear(self.encoder.config.hidden_size,2)

    def encode(self,encoded):
        hidden=self.encoder(**encoded,return_dict=True).last_hidden_state
        mask=encoded['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        return F.normalize(self.dropout(pooled),p=2,dim=-1)

    def forward(self,batch):
        if self.method=='cross':
            hidden=self.encoder(**batch['pair'],return_dict=True).last_hidden_state[:,0]
            return self.classifier(self.dropout(hidden))
        u,v=self.encode(batch['a']),self.encode(batch['b'])
        return (u*v).sum(-1)
