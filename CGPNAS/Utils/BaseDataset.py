"""
Base class shared by all datasets. It builds the DataLoaders in one of two modes: during the
search, a fixed random split of the training images into training (80 %) and validation (20 %);
for the final training, the full training set (with Cutout augmentation) and the test set.
Subclasses only say how to load their images and which transforms to apply.
"""
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.data import DataLoader

from Utils.Cutout import Cutout


class BaseDataset:
    """
    Base class for datasets.

    Attributes:
        n_class (int): Number of classes in the dataset.
        channel (int): Number of channels in the images.
        valid_size (float): Proportion of the training set to use for validation.
        batch_size_train (int): Batch size for training.
        batch_size_test (int): Batch size for testing.
        normalization (transforms.Normalize): Normalization transform.
        transform_train (transforms.Compose): Transformations for training data.
        transform_test (transforms.Compose): Transformations for test data.
        root (str): Root directory for the dataset.
        download (bool): Whether to download the dataset.
        seed (int): Random seed for reproducibility.
        pin_memory (bool): Whether to use pinned memory.
        num_workers (int): Number of worker threads for data loading.
        cutout (int): Size of the cutout augmentation.
        trainloader (DataLoader): DataLoader for training data.
        testloader (DataLoader): DataLoader for test data.
        validationloader (DataLoader): DataLoader for validation data.
        train_size (int): Number of training dataset size % (default: 80).
    """
    def __init__(self, n_class, channel, valid_size, batch_size_train, batch_size_test, normalization, transform_train,
                 transform_test, root, validation=False, download=True, seed=0, pin_memory=True, num_workers=0, cutout=16, train_size=80):

        self.n_class = n_class
        self.channel = channel
        self.train_size=train_size
        self.valid_size = valid_size
        self.batch_size_train = batch_size_train
        self.batch_size_test = batch_size_test
        self.normalization = normalization
        self.transform_train = transform_train
        self.transform_test = transform_test
        self.root = root
        self.download = download
        self.seed = seed
        self.pin_memory = pin_memory
        self.num_workers = num_workers
        self.cutout = cutout
        self.trainloader = None
        self.testloader = None
        self.validationloader = None
        if validation:
            self.do_validation()
        else:
            self.do()

    def do(self):
        """
        Prepares the training and test datasets and their respective DataLoaders.
        """
        # Final-training mode (validation=False, used by RunSolution.py): 50 000 train / 10 000 test.
        if self.cutout > 1:
            self.transform_train.transforms.append(Cutout(self.cutout))
        trainset = self.get_trainset()
        testset = self.get_testset()
        self.trainloader = DataLoader(trainset, batch_size=self.batch_size_train, shuffle=True, num_workers=self.num_workers, pin_memory=self.pin_memory)
        self.testloader = DataLoader(testset, batch_size=self.batch_size_test, shuffle=False, num_workers=self.num_workers, pin_memory=self.pin_memory)

    def do_validation(self):
        """
        Prepares the training and validation datasets and their respective DataLoaders.
        """
        # Search mode (validation=True, used by NNevalW): 40 000 train / 10 000 validation images,
        # both taken from the CIFAR training set. The test set is never seen during the search.
        # [STRATEGY B] self.train_size is ignored here, so CIFAR-10 always trains on all 40 000
        # images. To train on a fraction, shorten train_idx to train_size % of the 50 000 images
        # (at most 80, so it never overlaps validation), as Utils/DatasetCIFAR100.py does in its
        # own do_validation.
        trainset = self.get_trainset()  # training images with augmentation (crop + flip)
        validationSet = self.get_validationset()  # the same images without augmentation
        num_train = len(trainset)  # 50 000 for CIFAR-10
        indices = list(range(num_train))  # image ids, shuffled below
        split = int(np.floor(self.valid_size * num_train))  # validation size: 20 % = 10 000
        np.random.seed(self.seed)  # fixed seed -> the same split for every architecture
        np.random.shuffle(indices)
        train_idx, valid_idx = indices[split:], indices[:split]  # train ids, validation ids
        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)
        self.trainloader = DataLoader(trainset, batch_size=self.batch_size_train, sampler=train_sampler, num_workers=self.num_workers, pin_memory=self.pin_memory)
        self.validationloader = DataLoader(validationSet, batch_size=self.batch_size_test, sampler=valid_sampler, num_workers=self.num_workers, pin_memory=self.pin_memory)

    def get_trainset(self):
        """
        Returns the training dataset. Must be implemented by subclasses.

        Args:
            transform (callable, optional): A function/transform that takes in an image and returns a transformed version.
        """
        raise NotImplementedError

    def get_validationset(self):
        """
        Returns the validation dataset. Must be implemented by subclasses.
        """
        raise NotImplementedError

    def get_testset(self):
        """
        Returns the test dataset. Must be implemented by subclasses.
        """
        raise NotImplementedError

