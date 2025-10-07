

import torch.nn as nn
from transformers import BertModel, AutoModelForMaskedLM, RobertaModel, AutoModelForMaskedLM
import torch


class BertEncoder(nn.Module):
    def __init__(self, args):
        super(BertEncoder, self).__init__()
        self.args = args
        self.bert = BertModel.from_pretrained(args.bert_model)

    def forward(self, txt, mask, segment):
        out = self.bert(
            txt,
            token_type_ids=segment,
            attention_mask=mask
        )[0]
        out = torch.mean(out, dim=1)
        return out


class BertClf(nn.Module):
    def __init__(self, args):
        super(BertClf, self).__init__()
        self.args = args
        self.enc = BertEncoder(args)
        self.clf = nn.Linear(args.hidden_sz, args.n_classes, bias=False)

    def forward(self, input_ids, attention_mask, token_type_ids, **kwargs):
        x = self.enc(input_ids, attention_mask, token_type_ids)
        x = self.clf(x)
        return x
