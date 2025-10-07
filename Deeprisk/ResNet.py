import torch.nn as nn


def conv3x3(in_channel, out_channel, stride=1):
    return nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_channel, out_channel, stride=1):
    return nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=stride,
                     bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channel, out_channel, stride=1, downsample=None, first_block=False):
        super(BasicBlock, self).__init__()
        self.bn0 = nn.BatchNorm2d(in_channel)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = conv3x3(in_channel, out_channel, stride)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = conv3x3(out_channel, out_channel)

        self.first_block = first_block
        self.stride = stride
        if downsample is not None:
            self.downsample = nn.Sequential(
                conv1x1(in_channel, out_channel * self.expansion, stride),
                # nn.BatchNorm2d(out_channel),
            )
        else:
            self.downsample = downsample

    def forward(self, x):
        identity = x

        if self.first_block:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
        else:
            out = self.bn0(x)
            out = self.relu(out)
            out = self.conv1(out)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, first_block=False):
        super(Bottleneck, self).__init__()
        self.bn0 = nn.BatchNorm2d(inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.downsample = downsample
        self.first_block = first_block
        self.stride = stride
        self.conv4 = conv1x1(inplanes, planes * self.expansion)
        if downsample is not None:
            self.downsample = nn.Sequential(
                conv1x1(inplanes, planes * self.expansion, stride),
                # nn.BatchNorm2d(out_channel),
            )
        else:
            self.downsample = downsample

    def forward(self, x):
        identity = x

        if self.first_block:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu(out)

            out = self.conv3(out)
            # out = self.bn3(out)
        else:
            out = self.bn0(x)
            out = self.relu(out)
            out = self.conv1(out)
            out = self.bn1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu(out)

            out = self.conv3(out)
            # out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        if self.first_block:
            identity = self.conv4(x)

        out += identity
        return out


class Res34(nn.Module):

    def __init__(self, layer_num, num_classess=2):
        super(Res34, self).__init__()
        self.inplanes = 64

        self.init_layer = nn.Sequential(
            nn.Conv2d(layer_num, 64, kernel_size=7, stride=2, padding=3,
                      bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.block1 = nn.Sequential(
            BasicBlock(in_channel=64, out_channel=64, first_block=True),
            BasicBlock(in_channel=64, out_channel=64),
            BasicBlock(in_channel=64, out_channel=64),
        )

        self.block2 = nn.Sequential(
            BasicBlock(in_channel=64, out_channel=128, stride=2, downsample=True),
            BasicBlock(in_channel=128, out_channel=128),
            BasicBlock(in_channel=128, out_channel=128),
            BasicBlock(in_channel=128, out_channel=128),
        )

        self.block3 = nn.Sequential(
            BasicBlock(in_channel=128, out_channel=256, stride=2, downsample=True),
            BasicBlock(in_channel=256, out_channel=256),
            BasicBlock(in_channel=256, out_channel=256),
            BasicBlock(in_channel=256, out_channel=256),
            BasicBlock(in_channel=256, out_channel=256),
            BasicBlock(in_channel=256, out_channel=256),
        )

        self.block4 = nn.Sequential(
            BasicBlock(in_channel=256, out_channel=512, stride=2, downsample=True),
            BasicBlock(in_channel=512, out_channel=512),
            BasicBlock(in_channel=512, out_channel=512),
        )

        self.bn1 = nn.BatchNorm2d(512)
        self.relu = nn.ReLU(inplace=True)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        # self.fc2 = nn.Linear(256, num_classes)
        self.sigmoid = nn.Sigmoid()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.init_layer(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)

        x = self.fc(x)
        x = self.sigmoid(x)

        return x
