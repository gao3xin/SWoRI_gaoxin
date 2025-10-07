import torch
import torch.nn as nn
from MedMNIST2D import ResNet18, ResNet50
from acsconv.converters import ACSConverter, Conv3dConverter
from utils import Transform3D, model_to_syncbn


class ImageEncoder(nn.Module):
    def __init__(self, args):
        super(ImageEncoder, self).__init__()
        self.args = args
        model = ResNet18(in_channels=self.args.inp, num_classes=self.args.n_classes)
        model = model_to_syncbn(Conv3dConverter(model, i3d_repeat_axis=None))
        model2_dict = model.state_dict()
        pretext_model = torch.load(
            './2d_resnet18_torch.pth')
        state_dict_new = {k: v for k, v in pretext_model.items() if k in model2_dict.keys()}
        model2_dict.update(state_dict_new)
        try:
            model.load_state_dict(model2_dict)
        except RuntimeError as e:
            print('Ignoring "' + str(e) + '"')

        modules = list(model.children())[:-2]
        self.model = nn.Sequential(*modules)

        pool_func = (
            nn.AdaptiveAvgPool3d
            if args.img_embed_pool_type == "avg"
            else nn.AdaptiveMaxPool3d
        )

        if args.num_image_embeds == 1:
            self.pool = pool_func((1, 1, 1))
        elif args.num_image_embeds == 8:
            self.pool = pool_func((2, 2, 2))
        elif args.num_image_embeds == 12:
            self.pool = pool_func((2, 2, 3))
        elif args.num_image_embeds == 12:
            self.pool = pool_func((2, 3, 3))

    def forward(self, x):
        out = self.model(x)
        out = self.pool(out)
        out = torch.flatten(out, start_dim=2)
        out = out.transpose(1, 2).contiguous()
        return out


class ImgCls(nn.Module):
    def __init__(self, args):
        super(ImgCls, self).__init__()
        self.args = args
        self.img_model = ImageEncoder(args)
        self.dropout = nn.Dropout(0.5)
        self.fc_layer = nn.Linear(args.img_hidden_sz, args.n_classes, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, image, **kwargs):
        x = self.img_model(image)
        x = x.flatten(1)
        # x = self.dropout(x)
        x = self.fc_layer(x)
        return x
