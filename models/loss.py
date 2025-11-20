import mindspore
import mindspore.nn as nn
import mindspore.ops as ops


class StructureLoss(nn.Cell):
    """自定义损失函数StructureLoss"""

    def __init__(self):
        """初始化"""
        super(StructureLoss, self).__init__()
        self.abs = ops.Abs()
        self.reduce_mean = ops.ReduceMean()
        self.op = ops.ReduceSum(keep_dims=True)
        self.avg = ops.AvgPool(pad_mode="SAME", kernel_size=31, strides=1)
        self.ops = mindspore.ops
        self.abs = mindspore.ops.Abs()
        self.sig=self.ops.Sigmoid()
        self.binary_cross_entropy = ops.BinaryCrossEntropy(reduction='none')

    def construct(self, pred, mask):
        """调用算子"""
        weit = 1 + 5 * self.abs(
            self.avg(mask) - mask)
        wbce = self.binary_cross_entropy(self.sig(pred), mask,None)
        weit = self.op(weit, (2, 3))
        wbce = weit * wbce
        wbce = self.op(wbce, (2, 3))
        wbce = wbce / weit

        pred = self.sig(pred)
        inter = (pred * mask) * weit
        inter = self.op(inter, (2, 3))
        union = (pred + mask) * weit
        union = self.op(union, (2, 3))
        wiou = 1 - (inter + 1) / (union - inter + 1)
        return (wbce + wiou).mean()


def structure_loss(pred, mask):
    weit = 1 + 5 * mindspore.ops.Abs(mindspore.ops.AdaptiveAvgPool2D(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = mindspore.ops.BinaryCrossEntropy(ops.Sigmoid(pred), mask, reduce='none')
    op = ops.ReduceSum(keep_dims=True)
    weit = op(weit, (2, 3))
    wbce = weit * wbce
    wbce = op(wbce, (2, 3))
    wbce = wbce / weit

    pred = ops.Sigmoid(pred)
    inter = (pred * mask) * weit
    inter = op(inter, (2, 3))
    union = (pred + mask) * weit
    union = op(union, (2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


if __name__ == "__main__":
    zeros = ops.Zeros()
    a = zeros((12, 3, 256, 256),mindspore.float32)
    b = zeros((12, 3, 256, 256),mindspore.float32)
    print(a.shape)
    pixel_shuffle = StructureLoss()
    c = pixel_shuffle(a,b)
    print(c)
    # x = Tensor(np.ones([10, 33, 34, 35]), mindspore.float32)
    # weight = Tensor(np.zeros([32, 33, 3, 3]), mindspore.float32)
    # conv2d = ops.Conv2D(out_channel=32, kernel_size=3)
    # output = conv2d(x, weight)
    # print(output.shape)