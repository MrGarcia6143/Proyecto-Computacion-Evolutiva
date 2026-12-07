"""
CIFAR-10 dataset: loads the images from ./data/cifar-10 and defines their transforms
(random crop and horizontal flip for training, normalization for all splits). The splits
and DataLoaders come from BaseDataset, which reserves 20 % of the training images for validation.
"""
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.data import DataLoader

from Utils.BaseDataset import BaseDataset


class datasetCIFAR10(BaseDataset):
    """
    CIFAR-10 dataset class.
    """
    def __init__(self, validation=False, download=True, seed=0, pin_memory=True, num_workers=0,cutout=16, train_size=80,batch_size_train=128,batch_size_test=128):
        normalization = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2434, 0.2615))
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalization,
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            normalization,
        ])
        # 10 classes, 3 channels, 20 % of the training images for validation.
        # [STRATEGY B] Unlike datasetCIFAR100, this class does not override do_validation, so
        # train_size has no effect; overriding do_validation here is one place to add the subset.
        super().__init__(10, 3, 0.2, batch_size_train, batch_size_test, normalization,
                         transform_train, transform_test, './data/cifar-10', validation, download, seed, pin_memory, num_workers, cutout, train_size)



    def get_trainset(self):
        """
        Returns the CIFAR-10 training dataset.
        """
        return torchvision.datasets.CIFAR10(root=self.root, train=True, download=self.download, transform=self.transform_train)

    def get_validationset(self):
        """
        Returns the CIFAR-10 validation dataset.
        """
        return torchvision.datasets.CIFAR10(root=self.root, train=True, download=self.download, transform=self.transform_test)

    def get_testset(self):
        """
        Returns the CIFAR-10 test dataset.
        """
        return torchvision.datasets.CIFAR10(root=self.root, train=False, download=self.download, transform=self.transform_test)

