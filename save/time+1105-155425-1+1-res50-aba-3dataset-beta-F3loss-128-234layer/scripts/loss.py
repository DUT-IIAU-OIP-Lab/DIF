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

    def construct(self, pred, mask):
        """调用算子"""
        weit = 1 + 5 * mindspore.ops.Abs(
            mindspore.ops.AdaptiveAvgPool2D(mask, kernel_size=31, stride=1, padding=15) - mask)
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
