#!/usr/bin/env python
import numpy
import torch
from datasets.chestxray14dataset import ChestXray14Dataset
from datasets.githubcovid import GitHubCOVIDDataset
import torchvision.transforms as transforms


class DomainConfoundedDataset(torch.utils.data.Dataset):
    def __init__(self, datasetclass1, datasetclass2):
        self.ds1 = datasetclass1
        self.ds2 = datasetclass2
        self.len1 = len(self.ds1)
        self.len2 = len(self.ds2)
        self.filename_array = numpy.arange(self.len1 + self.len2)
        print(len(self.ds1))
        print(len(self.ds2))
        self.labels = self.ds1.labels
        self.n_classes = 15
        #self.transforms = transform
        self.preprocessing = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    def init_worker(self, worker_id):
        self.ds1.init_worker(worker_id)
        self.ds2.init_worker(worker_id)
    def __getitem__(self, idx):
        if idx < self.len1:
            item = self.ds1[idx]
        else: # if idx >= self.len1
            item = self.ds2[idx-self.len1]
        #item[0], item[1], item[2], item[3] = item
        #print(item)
        return item[0], item[1]#, item[2], item[3]
    def __len__(self):
        return self.len1+self.len2
    def get_all_labels(self):
        labels1 = self.ds1.get_all_labels()
        labels2 = self.ds2.get_all_labels()
        if labels1.shape[0] == 1:
            return numpy.concatenate((self.ds1.get_all_labels(),
                                      self.ds2.get_all_labels()), axis=1)
        else:
            return numpy.concatenate((self.ds1.get_all_labels(),
                                      self.ds2.get_all_labels()), axis=0)
        
def get_chestxray(data_path, split="train", preprocessing=False):
    return DomainConfoundedDataset(
            ChestXray14Dataset(fold=split, labels='chestx-ray14', random_state=5),
            GitHubCOVIDDataset(fold=split, labels='chestx-ray14', random_state=5)
            )