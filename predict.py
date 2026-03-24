import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# Model class (same as training)
class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*30*30, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

# Load model
model = CNN(2)
model.load_state_dict(torch.load("model/plant_model.pth"))
model.eval()

# Class names
classes = ["Tomato_Early_blight", "Tomato_Late_blight"]

# Image transform
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# Load image
img = Image.open("test.jpg")
img = transform(img).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(img)
    _, predicted = torch.max(output, 1)

print("🌿 Prediction:", classes[predicted.item()])