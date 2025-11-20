import mindspore
from mindspore import Tensor
import mindspore.nn as nn


class SELayer(nn.Cell):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = mindspore.ops.AdaptiveAvgPool2D(1)
        self.liner1 = nn.Dense(channel, channel // reduction, has_bias=False)
        self.liner2 = nn.Dense(channel // reduction, channel, has_bias=False)
        self.relu = nn.ReLU()
        self.sig = mindspore.ops.shape

        self.fc = nn.SequentialCell(
            nn.Dense(channel, channel // reduction, has_bias=False),
            nn.ReLU(),
            nn.Dense(channel // reduction, channel, has_bias=False),
            nn.Sigmoid()
        )
        self.shape = mindspore.ops.shape

    def construct(self, x, T):
        b, c, _, _ = self.shape(x)
        y = self.avg_pool(x).view((b, c))
        y = self.liner1(y)
        y = self.relu(y)
        y = self.liner2(y)
        y = self.sig(y)
        y = y.view((b, c, 1, 1))
        return T * y.expand_as(T)
