import os
import mindspore
from PIL import Image
import mindspore.dataset.transforms.py_transforms as transforms
# from mindspore.dataset import vision, transforms
import mindspore.dataset.vision.py_transforms as py_vision
from PIL import ImageEnhance
import numpy as np
import cv2
from PIL import Image
import random


class SalObjDataset:
    def __init__(self, image_root, depth_root, gt_root, trainsize):
        self.trainsize = trainsize

        self.image = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg')
                      or f.endswith('.png')]
        self.depth = [depth_root + f for f in os.listdir(depth_root) if f.endswith('.jpg')
                      or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.jpg')
                    or f.endswith('.png')]

        self.image = sorted(self.image)
        self.depth = sorted(self.depth)
        self.gts = sorted(self.gts)
        self.filter_files()
        self.size = len(self.image)
        self.img_transform = transforms.Compose([
            py_vision.Resize((self.trainsize, self.trainsize)),
            py_vision.ToTensor(),
            py_vision.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.depth_transform = transforms.Compose([
            py_vision.Resize((self.trainsize, self.trainsize)),
            py_vision.ToTensor()])
        self.gt_transform = transforms.Compose([
            py_vision.Resize((self.trainsize, self.trainsize)),
            py_vision.ToTensor()])

    def __getitem__(self, index):
        # image = self.rgb_loader(self.image[index])
        # depth = self.binary_loader(self.depth[index])
        # gt = self.binary_loader(self.gts[index])

        # 不加数据增强

        img_path = self.image[index]
        gt_path = self.gts[index]
        depth_path = self.depth[index]
        # label_name = gt_path.split('\\')[-1]
        image = cv2.imread(img_path)[:, :, ::-1].astype(np.uint8)
        depth = cv2.imread(depth_path, 0).astype(np.uint8)
        gt = cv2.imread(gt_path, 0).astype(np.uint8)

        image = Image.fromarray(image)
        depth = Image.fromarray(depth)
        gt = Image.fromarray(gt)


        image = self.img_transform(image)
        depth = self.depth_transform(depth)
        # depth = mindspore.ops.Div(depth, 255)

        gt = self.gt_transform(gt)
        # gt = np.array(gt, dtype=np.int32)
        # gt[gt <= 255 / 2] = 0
        # gt[gt > 255 / 2] = 1
        # gt = mindspore.tensor.from_numpy(gt)
        # gt = gt.ExpandDims(0)
        # gt = gt.ops.Reshape(1, self.trainsize, self.trainsize)

        # name
        name = self.image[index].split('/')[-1]
        if name.endswith('.jpg'):
            name = name.split('.jpg')[0] + '.png'
        # return image, depth, gt, name
        return image[0], depth[0], gt[0],name

    def filter_files(self):
        print(len(self.image), len(self.gts))
        assert len(self.image) == len(self.gts)
        depth = []
        image = []
        gts = []
        for image_path, depth_path, gt_path in zip(self.image, self.depth, self.gts):
            img = Image.open(image_path)
            dep = Image.open(depth_path)
            gt = Image.open(gt_path)
            if img.size == gt.size == dep.size:
                image.append(image_path)
                depth.append(depth_path)
                gts.append(gt_path)
            # print(len(depth))

        print("Read done")
        self.image = image
        self.depth = depth
        self.gts = gts

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            # return img.convert('1')
            return img.convert('L')
    def resize(self, img, gt):
        assert img.size == gt.size
        w, h = img.size
        if h < self.trainsize or w < self.trainsize:
            h = max(h, self.trainsize)
            w = max(w, self.trainsize)
            return img.resize((w, h), Image.BILINEAR), gt.resize((w, h), Image.NEAREST)
        else:
            return img, gt

    def __len__(self):
        return self.size


def get_loader(image_root, depth_root, gt_root, batchsize, numworkers, trainsize, shuffle=True, pin_memory=True,
               iftrain=True):
    dataset = SalObjDataset(image_root, depth_root, gt_root, trainsize)

    # 获取数量
    numbers = len(dataset)
    # 多卡
    # train_sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    # data_loader = data.DataLoader(dataset=dataset,
    #                               batch_size=batchsize,
    #                               num_workers=numworkers,
    #                               shuffle=shuffle,
    #                               pin_memory=pin_memory)  # 多卡,sampler=train_sampler
    data_loader = mindspore.dataset.GeneratorDataset(list(dataset),
                                                     ["image", "depth", "gt","name"],
                                                     shuffle=shuffle,
                                                     num_parallel_workers=numworkers)
    datasets = data_loader.batch(batch_size=batchsize)
    # iterator = datasets.create_dict_iterator()
    return datasets, numbers

