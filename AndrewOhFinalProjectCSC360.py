#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 24 15:42:43 2025

@author: andrewoh
"""

import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import random_split
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from PIL import Image
import matplotlib.pyplot as plt
#%% Data Loader and CNN
# Define Device
device = torch.device('mps')

# Define Transformations
transform = transforms.Compose([
    transforms.Resize((200,200)),
    transforms.ToTensor(),
    transforms.Normalize(mean= [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]),
    ])

# Data Loader
# Data Root Paths
dataP = '/Users/andrewoh/Documents/Python/VENV360/CSC360/Final Project/Data/Training-Validation'

# Load dataset
dataset = datasets.ImageFolder(root = dataP, transform = transform)


# Get Labels
labels = dataset.classes
numLabel = len(labels)

# Train/Test Split
trainRatio = 0.6
valRatio = 0.3
trainSize = int(trainRatio * len(dataset))
valSize = int(valRatio * len(dataset))
testSize = len(dataset) - (trainSize + valSize)


trainSet, valSet, testSet = random_split(dataset, [trainSize, valSize, testSize])

#Architecture
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size = 3, padding = 1) # Convolution Layer 1
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 3, padding = 1) # Convolution Layer 2
        self.conv3 = nn.Conv2d(64, 128, kernel_size = 3, padding = 1) # Convolution Layer 3
        self.fc1 = nn.Linear(128 * 25 * 25, 512) # FC Layer 1
        self.fc2 = nn.Linear(512, 6) # FC Layer 2
        self.dropout = nn.Dropout(0.5) # FC Dropout
        self.pool = nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 25 * 25)  # Flatten the tensor
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
#%% Old Loops
# Training Loop Function
val_losses = []
train_losses = []
epochs = 0
def training_loop(epochs, optimizer, model, lossFn, train_loader):
    epochs = epochs
    for epoch in range(1, epochs + 1):
        loss_train = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device) #Send imgs to device
            labels = labels.to(device) # Send labels to device
            
            outputs = model(imgs)
            loss = lossFn(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_train += loss.item()
            epochLossTrain = loss_train / len(train_loader)
        avgTrainLoss = epochLossTrain / len(train_loader)
        train_losses.append(avgTrainLoss)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch: {epoch}, Training loss: {epochLossTrain}")
            
# Hyperparameters, Run Training Loop
train_loader = torch.utils.data.DataLoader(trainSet, batch_size = 128, shuffle = True)
model = Net().to(device = device) #Move model to device
optimizer = optim.Adam(model.parameters(), lr = 2e-3) #Optimizer
lossFn = nn.CrossEntropyLoss() #Loss Function
print(f'Training on device: {device}')

training_loop(5, optimizer, model, lossFn, train_loader) # Run Training Loop, also define epochs

# Validation Function
def validate(epochs, model, train_loader, val_loader, lossFn):
    for epoch in range(1, epochs + 1):
        for name, loader in [("train", train_loader), ("val", val_loader)]:
            loss_val = 0.0
            correct = 0
            total = 0
            with torch.no_grad(): # No grad for validation
                for imgs, labels in loader:
                    imgs = imgs.to(device) # Send imgs to device
                    labels = labels.to(device) # Send labels to device
                    
                    outputs = model(imgs)
                    _, predicted = torch.max(outputs, dim = 1)
                    total += labels.shape[0]
                    correct += int((predicted == labels).sum())
                    accuracy = correct / total * 100
                    
                    loss = lossFn(outputs, labels)
                    loss_val += loss.item()
                    epochLossVal = loss_val / labels.size(0)
                avgValLoss = epochLossVal / len(val_loader)
                val_losses.append(avgValLoss)
            print(f"Accuracy: {name}: {accuracy:.2f}%")
        
# Run Validation
val_loader = torch.utils.data.DataLoader(valSet, batch_size = 128, shuffle = False) # Validation Data Loader
validate(5, model, train_loader, val_loader, lossFn) #Run validation

#%% Training Loop New
val_losses = []
train_losses = []
# Train and Validate Function
def train_and_validate(epochs, model, optimizer, lossFn, train_loader, val_loader):
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        loss_train = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = lossFn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_train += loss.item()

        avg_train_loss = loss_train / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        loss_val = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)

                outputs = model(imgs)
                loss = lossFn(outputs, labels)

                loss_val += loss.item()

                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = loss_val / len(val_loader)
        accuracy = correct / total * 100
        val_losses.append(avg_val_loss)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}, Val Accuracy = {accuracy:.2f}%")

# Run Train and Validate
print(f'Training on device: {device}')
val_loader = torch.utils.data.DataLoader(valSet, batch_size = 128, shuffle = False) # Validation Data Loader
train_loader = torch.utils.data.DataLoader(trainSet, batch_size = 128, shuffle = True) # Training Data Loader
model = Net().to(device = device) #Move model to device
optimizer = optim.Adam(model.parameters(), lr = 2e-3) #Optimizer
lossFn = nn.CrossEntropyLoss() #Loss Function
train_and_validate(10, model, optimizer, lossFn, train_loader, val_loader)
#%%
# Loss Plot
#plt.xlim(0, epochs)
#plt.figure(figsize = (10, 6))
plt.title('Training and Validation Loss')
plt.plot(range(1, 11), val_losses, label = 'Validation')
plt.plot(range(1, 11), train_losses, label = 'Training')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# %% Test Function
# Test Function
def test(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad(): # No grad for test
        for imgs, labels in test_loader:
            imgs = imgs.to(device) # Send imgs to device
            labels = labels.to(device) # Send labels to device
                
            outputs = model(imgs)
            _, predicted = torch.max(outputs, dim = 1)
            total += labels.shape[0]
            correct += int((predicted == labels).sum())
            accuracy = correct / total * 100
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy
     

# Run Test
test_loader = torch.utils.data.DataLoader(testSet, batch_size = 128, shuffle = False) # Validation Data Loader
test(model, test_loader) #Run Test

# %% Predict/Display Image Function
def prediction(model, path, transform, device):
    image = Image.open(path).convert('RGB')
    imageT = transform(image).unsqueeze(0).to(device)
    model.eval()
    model.to(device)
    with torch.no_grad():
        outputs = model(imageT)
        _, predicted = torch.max(outputs, 1)
        predictedLabel = labels[predicted.item()]
    
    #display image/prediction
    plt.imshow(image)
    plt.title(f'Predicted: {predictedLabel}')
    plt.axis('off')
    plt.show()

testPath = '/Users/andrewoh/Documents/Python/VENV360/CSC360/Final Project/Data/Training-Validation/B/0506251444o.jpg'
prediction(Net(), testPath, transform, device)