#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 13 15:21:40 2025

@author: andrewoh
"""
import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import random_split
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


device = torch.device('mps')
transforms = transforms.Compose([
    
    ])

datap = 'location'
dataset = datasets.ImageFolder(datap, transforms)
labels = dataset.classes
numLabel = len(labels)

trainLoader = torch.utils.data.dataloader(dataset, batch= 128, shuffle = False)



class RNN(nn.module):
    def __init__(self, batch, inputs, neurons):
        super(RNN, self).__init__()
        # RNN Cells(
        self.rnn1 = nn.RNNCell(inputs, neurons)
        self.rnn2 = nn.RNNCell(neurons, neurons)
        self.rnn2 = nn.RNNCell(neurons, neurons)
        # hidden states
        self.hx1 = torch.randn(batch, neurons)
        self.hx2 = torch.randn(batch, neurons)
        self.hx3 = torch.randn(batch, neurons)
        
    def forward(self, X):
        output = []
        for i in range(timeSteps):
            self.hx1 = self.rnn1(X[i], self.hx1)
            self.hx2 = self.rnn2(self.hx1, self.hx2)
            self.hx3 = self.rnn3(self.hx2, self.hx3)
            
            output.append(self.hx3)
            
        return output, self.hx3
    
#%% CNN Practice 1

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.cnn1 = nn.Conv2d(2, 3, kernel = 3, padding = 1)
        self.fc1 = nn.Linear(128, 5)
        self.fc2 = nn.Linear(5, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropou(.5)
        
    def forward(self, x):
        x = self.pool(F.relu(self.cnn1(x)))
        x = x.view(125, 23)
        x = F.relu(self.fc1(x))
        x = self.dropout(self.fc2(x))
        return x

val_losses = []
train_losses = []

def trainVal(epochs, model, lossFn, optimizer, trainLoader, valLoader):
    for epoch in range(1, epochs +1):
        #train
        for imgs, labels in trainLoader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            output = model(imgs)
            
            loss = lossFn(output, labels)
            runningLoss += loss.item()
            
            optimizer.zeroGrad()
            loss.Backward()
            optimizer.step()
        avg_trainLoss = runningLoss / len(trainLoader)
        train_losses.append(avg_trainLoss)
        #val
        model.eval()
        loss_val = 0.0
        correct = 0
        total = 0
        
        with torch.no_Grad():
            for imgs, labels in valLoader:
                imgs = imgs.to(Device)
                labels = labels.to(device)
                
                outputs = model(imgs)
                loss = lossFn(outputs, labels)
                runningLossval += loss.item()
                
                _, predicted = torch.max(outputs, dim = 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        avg_valLoss = runningLossVal / len(valLoader)
        val_losses.append(avg_valLoss)
        accuracy = correct / total * 100
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        