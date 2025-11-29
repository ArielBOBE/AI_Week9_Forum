import numpy as np
import matplotlib.pyplot as plt

import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader

import torch.nn.functional as F
from torchvision import datasets 
from torchvision.transforms import ToTensor

# importing MNIST dataset as tensor
training_data = datasets.MNIST(
    root="data", # path where data is stored
    train=True, # specificies that it is training data
    download=True, # downloads from internet if not at root
    transform=ToTensor() # transforms into tensor 
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

figure = plt.figure(figsize=(8,8))
cols, rows = 4, 4

def showRandInput(display):
    if display:
        for i in range(1, cols * rows + 1):
            sample_idx = torch.randint(len(training_data), size=(1,)).item() 
            img, label = training_data[sample_idx]
            figure.add_subplot(rows, cols, i)
            plt.axis("off")
            plt.imshow(img.squeeze(), cmap="gray")   
        plt.show()

showRandInput(False)

# CNN starts here
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

class CNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(CNN, self).__init__()
        self.flatten = nn.Flatten()
        # 1st convolutional layer 
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1)
        # Max pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 2nd convolutional layer
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        # Fully connected layer
        self.fc1 = nn.Linear(16 * 7 * 7, num_classes)
        

    def forward(self, x):
        """
        Define the forward pass of the neural network.

        Parameters:
            x: Input tensor.

        Returns:
            torch.Tensor
                The output tensor after passing through the network.
        """
        x = F.relu(self.conv1(x))  # Apply first convolution and ReLU activation
        x = self.pool(x)           # Apply max pooling
        x = F.relu(self.conv2(x))  # Apply second convolution and ReLU activation
        x = self.pool(x)           # Apply max pooling
        x = self.flatten(x)        # Flatten the tensor
        x = self.fc1(x)            # Apply fully connected layer
        return x
    
model = CNN(in_channels=1, num_classes=10)
print(model)

# Train testing starts here
learning_rate = 1e-3
batch_size = 64
epochs = 5

# Initialize the loss function - normalizes logits and computes the prediction error
loss_fn = nn.CrossEntropyLoss()

# Define the optimizer
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

def trainLoop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train() # setting mode to training mode
    train_loss = 0
    avg_loss = 0
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)
        train_loss += loss.detach().numpy()
        # Back propogation 
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # repeats above until batch is 0
        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
            print(f'Type: {type(loss)}')
    n = size//batch_size + 1 if size % batch_size != 0 else size//batch_size
    # or 
    # n = len(dataloader)
    avg_loss = train_loss/(n)
    return avg_loss

def testLoop(dataloader, model, loss_fn):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

epochs = 10
train_loss = []
epochLst = [1,2,3,4,5,6,7,8,9,10]
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loss.append(trainLoop(train_dataloader, model, loss_fn, optimizer))
    testLoop(test_dataloader, model, loss_fn)

np_loss = np.array(train_loss)
np_epoch = np.array(epochLst)
plt.plot(np_epoch, np_loss)
plt.xlabel("Epoch")
plt.ylabel("Average Train Loss")
plt.show()
print("Done!")
