# import torch
import mindspore
import mindspore.nn as nn
# import torch.nn as nn


class BasicConv2d(nn.Cell):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,pad_mode="pad",
                              padding=padding, dilation=dilation, has_bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU()

    def construct(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class DenseLayer(nn.Cell):
    def __init__(self, in_C, out_C, down_factor=4, k=4):
        """
        更像是DenseNet的Block，从而构造特征内的密集连接
        """
        super(DenseLayer, self).__init__()
        self.k = k
        self.down_factor = down_factor
        mid_C = out_C // self.down_factor

        self.down = nn.Conv2d(in_C, mid_C, 1)

        # self.denseblock = nn.CellList()
        # for i in range(1, self.k + 1):
        #     self.denseblock.append(BasicConv2d(mid_C * i, mid_C, 3, 1, 1))

        self.fuse = BasicConv2d(in_C + mid_C, out_C, kernel_size=3, stride=1, padding=1)
        # self.mindsopre = mindspore
        self.cell_list = nn.CellList()
        for i in range(1,k+1):
            layer = BasicConv2d(
                mid_C * i,
                mid_C,
                3, 1, 1
            )
            self.cell_list.append(layer)
        self.cat = mindspore.ops.Concat(axis=1)

    def construct(self, in_feat):
        features = self.down(in_feat)
        for layer in self.cell_list:
            new_features = layer(features)
            features = self.cat((features, new_features))
        # out_feats = []
        # feats=[]
        # outfeat = []
        # for denseblock in self.denseblock:
        #     for out_feat in out_feats:
        #         outfeat = self.cat((out_feat, down_feats))
        #     feats = denseblock(outfeat)
        #     out_feats.append(feats)
        # feats = self.cat((in_feat, features))
        return self.fuse(features)
        # return features
