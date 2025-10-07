import torch
import torch.nn as nn
import torchvision.models as models
from MedMNIST2D import ResNet18, ResNet50


class ImageEncoder(nn.Module):
    def __init__(self, args):
        super(ImageEncoder, self).__init__()
        self.args = args
        model = models.densenet169(pretrained=False)
        model.features.conv0 = nn.Conv2d(args.inp, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)

        model2_dict = model.state_dict()
        pretext_model = torch.load(
            './2d_densenet169_torch.pth')
        state_dict_new = {}
        for k, v in pretext_model.items():
            k = k.replace('.1.','1.')
            k = k.replace('.2.','2.')
            if k in model2_dict.keys():
                state_dict_new[k] = v
        model2_dict.update(state_dict_new)
        try:
            model.load_state_dict(model2_dict)
        except RuntimeError as e:
            print('Ignoring "' + str(e) + '"')

        modules = list(model.children())[0][:-1]
        self.model = nn.Sequential(*modules)

        pool_func = (
            nn.AdaptiveAvgPool2d
            if args.img_embed_pool_type == "avg"
            else nn.AdaptiveMaxPool2d
        )

        if args.num_image_embeds in [1,2,3,5,7]:
            self.pool = pool_func((args.num_image_embeds, 1))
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
        self.fc_layer = nn.Linear(args.img_hidden_sz, args.n_classes, bias=False)

    def forward(self, image, **kwargs):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        shape = (self.args.batch_size,5,1664)
        modal_emb = torch.zeros(shape).to(device)
        for i in range(image.shape[1]):
            one_modal = image[:,i,:,:,:]
            one_modal = self.img_model(one_modal)
            modal_emb[:,i,:] = one_modal.squeeze(1)
        modal_emb = torch.mean(modal_emb,dim=1)
        # x = self.img_model(image)
        # x = x.flatten(1)
        x = self.fc_layer(modal_emb)
        return x
