import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import VisionTransformer
from transformers import ViTModel, ViTConfig
import torch.nn.functional as F
import timm


class ImageEncoder(nn.Module):
    def __init__(self, args):
        super(ImageEncoder, self).__init__()
        self.args = args
        model = timm.create_model('swinv2_tiny_window8_256',pretrained=True,
                                  num_classes=self.args.img_hidden_sz,
                                  pretrained_cfg_overlay=dict(file='./swinv2_tiny_patch4_window8_256.pth') )
        new_in_channels = 5
        old_weight = model.patch_embed.proj.weight.data
        new_weight = torch.zeros((old_weight.size(0), new_in_channels, old_weight.size(2), old_weight.size(3)))
        new_weight[:, :3, :, :] = old_weight
        new_channels_weight = old_weight[:, :3, :, :].mean(dim=1, keepdim=True)
        new_weight[:, 3:5, :, :] = new_channels_weight.expand_as(new_weight[:, 3:5, :, :])
        model.patch_embed.proj.weight = torch.nn.Parameter(new_weight)
        model.patch_embed.proj.in_channels = new_in_channels
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out


class ImgCls(nn.Module):
    def __init__(self, args):
        super(ImgCls, self).__init__()

        self.args = args
        self.img_model = ImageEncoder(args)
        self.mlp_head = nn.Linear(self.args.img_hidden_sz, self.args.n_classes, bias=False)

    def forward(self, image, **kwargs):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = self.img_model(image)
        x = self.mlp_head(x)
        return x
