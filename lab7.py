# Convolutional neural networks (CNNs) in PyTorch

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

class NeuralNetwork(nn.Module):
    def __init__(self, num_classes, n1, n2, n3, learning_rate):
        super(NeuralNetwork, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, n1, kernel_size = 5, padding = 1),
            nn.BatchNorm2d(n1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(n1, n2, kernel_size = 5, padding = 1),
            nn.BatchNorm2d(n2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(n3 * 18, num_classes),
            nn.ReLU()
        )

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.parameters(), lr = learning_rate, weight_decay = 0.0005, momentum = 0.9)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out
    
    def fit(self, train_loader, num_epochs = 20):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        for epoch in range(num_epochs):
            for i, (images, labels) in enumerate(train_loader):
                images = images.to(device)
                labels = labels.to(device)

                outputs = self(images)
                loss = self.criterion(outputs, labels)

                self.optimizer.zero_grad() # set the gradients to zero (for optimization)
                loss.backward() # calculate the new gradients
                self.optimizer.step() # update the weights

            print(f"Epoch {epoch + 1}/{num_epochs}, loss: {loss.item():.4f}")

            # self.get_accuracy(train_loader, test_loader)

    def get_accuracy(self, train_loader, test_loader):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        with torch.no_grad():
            # train images
            correct = 0
            total = 0
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = self(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            print(f"[eliminating regularization] Accuracy of the network on the 50000 train images: {100 * correct / total} %")
            
            # test images
            correct = 0
            total = 0
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = self(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            print(f"[eliminating regularization] Accuracy of the network on the 10000 test images: {100 * correct / total} %")

    
def load_train_data(batch_size):
    all_transforms = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean = [0.4914, 0.4822, 0.4465], std = [0.2023, 0.1994, 0.2010])
    ])
    train_dataset = torchvision.datasets.CIFAR10(
        root = './data',
        train = True,
        download = True,
        transform = all_transforms
    )
    train_loader = torch.utils.data.DataLoader(
        dataset = train_dataset,
        batch_size = batch_size,
        shuffle = True
    )
    return train_loader

def load_test_data(batch_size):
    all_transforms = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean = [0.4914, 0.4822, 0.4465], std = [0.2023, 0.1994, 0.2010])
    ])
    test_dataset = torchvision.datasets.CIFAR10(
        root = './data',
        train = False,
        download = True,
        transform = all_transforms
    )
    test_loader = torch.utils.data.DataLoader(
        dataset = test_dataset,
        batch_size = batch_size,
        shuffle = True
    )
    return test_loader

def main():
    batch_size = 128
    num_classes = 10
    learning_rate = 0.001
    num_epochs = 20

    n1 = 32
    n2 = 64
    n3 = 128

    train_loader = load_train_data(batch_size)
    test_loader = load_test_data(batch_size)

    model = NeuralNetwork(num_classes, n1, n2, n3, learning_rate)
    model.fit(train_loader, num_epochs)
    model.get_accuracy(train_loader, test_loader)


if __name__ == "__main__":
    main()