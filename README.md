# 🧠 Neural Network Training with PyTorch – FashionMNIST Classification

This project implements and trains feedforward **neural networks** using **PyTorch** on the **FashionMNIST** dataset. It demonstrates model construction, training, and evaluation using `torch.nn.Sequential`, `CrossEntropyLoss`, and `SGD` optimization while comparing the performance of shallow and deep networks.

---

## 🎯 Project Goals

- Implement and train neural networks from scratch using **PyTorch**  
- Use **torchvision** to load and preprocess the **FashionMNIST** dataset  
- Apply **SGD** optimization with **Cross-Entropy Loss**  
- Compare a **basic** and **deeper** feedforward network  
- Evaluate model accuracy on unseen data  
- Interpret classification probabilities using **Softmax**

---

## 📘 Summary

The **FashionMNIST** dataset consists of 60,000 training and 10,000 testing grayscale images (28×28) belonging to **10 clothing categories**:  
`T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot`.  

Each image is represented as a flattened 784-dimensional vector, and the model outputs logits for 10 possible classes.  
Training uses **SGD with momentum = 0.9** and **Cross-Entropy Loss**, while evaluation reports accuracy and average loss.  
You also build a **deeper model** to explore how additional hidden layers impact learning.

---

## ⚙️ How It Works

1️⃣ **Data Loading & Normalization:**  
The dataset is downloaded automatically using `torchvision.datasets.FashionMNIST`, then normalized to improve training stability:  
$$
x' = \frac{x - 0.1307}{0.3081}
$$

2️⃣ **Model Architecture:**  
Two network variants are implemented.  
- **Base model:**  
$$
\text{Input }(28\times28) \rightarrow 128 \rightarrow 64 \rightarrow 10
$$
- **Deeper model:**  
$$
\text{Input }(28\times28) \rightarrow 256 \rightarrow 128 \rightarrow 64 \rightarrow 32 \rightarrow 10
$$

3️⃣ **Training:**  
Models are trained using **Stochastic Gradient Descent (SGD)** with learning rate = 0.001 and momentum = 0.9.  
The **Cross-Entropy Loss** function is minimized:
$$
\mathcal{L} = -\frac{1}{N} \sum_i \sum_{c=1}^{10} \mathbf{1}[y_i=c]\log(\hat{p}_c(x_i))
$$
After each epoch, accuracy and average loss are printed.

4️⃣ **Evaluation:**  
During evaluation, gradient computation is disabled, and test accuracy and loss are displayed.  
Typical output:

```
Average loss: 0.4116
Accuracy: 85.39%
```

5️⃣ **Prediction:**  
For visualization, predictions are passed through **Softmax** to obtain class probabilities:  
$$
\text{probs} = \text{Softmax}(\text{logits})
$$
The top-3 predicted labels are displayed, e.g.:

```
Pullover: 92.48%
Shirt: 5.93%
Coat: 1.48%
```


---

### 🧠 Implemented Functions

| Function | Description |
|-----------|--------------|
| `get_data_loader(training=True)` | Returns a DataLoader for training (default) or test dataset |
| `build_model()` | Builds and returns a basic 2-hidden-layer neural network |
| `build_deeper_model()` | Builds and returns a 4-hidden-layer deep neural network |
| `train_model(model, train_loader, criterion, T)` | Trains the model for `T` epochs and prints accuracy/loss per epoch |
| `evaluate_model(model, test_loader, criterion, show_loss=True)` | Evaluates performance on test set and prints metrics |
| `predict_label(model, test_images, index)` | Prints top-3 predicted labels and probabilities for the selected image |

---

### 📊 Concepts Demonstrated

- End-to-end neural network training workflow using PyTorch  
- Data preprocessing and normalization with `torchvision.transforms`  
- Model definition via `torch.nn.Sequential`  
- Optimization using **SGD** and **Cross-Entropy Loss**  
- Model evaluation with `torch.no_grad()`  
- Softmax probability interpretation  
- Shallow vs. deep network performance comparison  

---

### 🧮 Skills Highlighted

Python · PyTorch · Torchvision · Deep Learning · Neural Networks · SGD Optimization · Cross-Entropy Loss · Model Evaluation
