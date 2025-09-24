# VGG16 From Scratch (PyTorch)

This repository provides an implementation of the **VGG16 architecture** built completely from scratch in **PyTorch**.  
The goal is to replicate the original VGG16 model design, making it easy to understand, modify, and train on custom datasets.

---

## 📖 Model Overview
- **13 Convolutional layers** (3×3 kernels, stride=1, padding=1)  
- **5 MaxPooling layers** (2×2, stride=2)  
- **3 Fully Connected layers**  
- Total: **16 learnable layers (VGG16)**  

The implementation also includes:
- Kaiming initialization for Conv layers  
- Normal initialization for Linear layers  
- Utility function to count total trainable parameters  

---

## 📦 Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/anas-1111/VGG16_FromScratch.git
cd VGG16_FromScratch
pip install torch torchvision
```

(Optional) for model summary:
```bash
pip install torchsummary
```

---

## 🚀 Usage Example

### 1. Import and build the model
```python
import torch
from vgg16_pytorch import VGG16_FromScratch, count_parameters

# Build model for 1000 classes (ImageNet style)
model = VGG16_FromScratch(num_classes=1000)

# Count parameters
print("Total parameters:", count_parameters(model))
```

### 2. Forward pass with dummy input
```python
x = torch.randn(1, 3, 224, 224)  # batch of 1 RGB image
out = model(x)
print("Output shape:", out.shape)
```

### 3. (Optional) Show architecture summary
```python
from torchsummary import summary
summary(model, (3, 224, 224))
```

---

## 📝 Notes
- The first `Linear` layer assumes **input size = 224×224**.  
- If using different input sizes, replace the last pooling with:
  ```python
  nn.AdaptiveAvgPool2d((7,7))
  ```
- To adapt for your dataset, set `num_classes` in the constructor.  

---

## 📜 License
MIT License
