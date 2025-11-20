import numpy as np
import mindspore as ms
import mindspore.ops as ops
from models.lr_generator import get_lr

lr = get_lr(lr_init=0.1,lr_end=0.001,lr_max=10,warmup_epochs=2,total_epochs=50,steps_per_epoch=10,lr_decay_mode="step")
print(lr)