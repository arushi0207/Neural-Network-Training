import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms



def get_data_loader(training = True):
    """
    TODO: implement this function.

    INPUT: 
        An optional boolean argument (default value is True for training dataset)

    RETURNS:
        Dataloader for the training set (if training = True) or the test set (if training = False)
    """
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
    dataset = datasets.FashionMNIST('./data',train=training, download=True,transform=transform)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=training)

    return data_loader

def build_model():
    """
    TODO: implement this function.

    INPUT: 
        None

    RETURNS:
        An untrained neural network model
    """

    model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
    )

    return model



def build_deeper_model():
    """
    TODO: implement this function.

    INPUT: 
        None

    RETURNS:
        An untrained neural network model
    """

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10)
    )

    return model



def train_model(model, train_loader, criterion, T):
    """
    TODO: implement this function.

    INPUT: 
        model - the model produced by the previous function
        train_loader  - the train DataLoader produced by the first function
        criterion   - cross-entropy 
        T - number of epochs for training

    RETURNS:
        None
    """

    opt = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    model.train()

    for epoch in range(T):
        correct_pred = 0
        loss = 0

        for image,label in train_loader:
            opt.zero_grad()
            output = model(image)
            l = criterion(output,label)
            l.backward()
            opt.step()

            loss += l.item() * image.size(0)
            pred = output.argmax(dim=1)
            correct_pred += (pred == label).sum().item()

        avg_loss = loss / len(train_loader.dataset)
        accuracy = (correct_pred / len(train_loader.dataset)) * 100

        print(f"Train Epoch: {epoch} Accuracy: {correct_pred}/{len(train_loader.dataset)} ({accuracy:.2f}%) Loss: {avg_loss:.3f}")


    


def evaluate_model(model, test_loader, criterion, show_loss = True):
    """
    TODO: implement this function.

    INPUT: 
        model - the the trained model produced by the previous function
        test_loader    - the test DataLoader
        criterion   - cropy-entropy 

    RETURNS:
        None
    """
    model.eval()
    correct_pred = 0
    loss = 0
    total = 0
    with torch.no_grad():
        for data, labels in test_loader:
            output = model(data)
            l = criterion(output, labels)

            loss += l.item() * data.size(0) 
            pred = output.argmax(dim=1)
            correct_pred += (pred == labels).sum().item()
            total += labels.size(0)

    accuracy = 100.0 * correct_pred / total

    if show_loss:
        avg_loss = loss / total
        print(f"Average loss: {avg_loss:.4f}")

    print(f"Accuracy: {accuracy:.2f}%") 



def predict_label(model, test_images, index):
    """
    TODO: implement this function.

    INPUT: 
        model - the trained model
        test_images   -  a tensor. test image set of shape Nx1x28x28
        index   -  specific index  i of the image to be tested: 0 <= i <= N - 1


    RETURNS:
        None
    """

    class_names = ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle Boot']
    model.eval()
    with torch.no_grad():
        out = model(test_images[index:index+1])
        prob = F.softmax(out, dim=1)[0]

        top3_probs, top3_indices = torch.topk(prob, 3)

    for i in range(3):
        label = class_names[top3_indices[i].item()]
        three_prob = top3_probs[i].item() * 100
        print(f"{label}: {three_prob:.2f}%")



if __name__ == '__main__':
    '''
    Feel free to write your own test code here to exaime the correctness of your functions. 
    Note that this part will not be graded.
    '''
    criterion = nn.CrossEntropyLoss()

