from fastapi import FastAPI, HTTPException, UploadFile, File
from torchvision import transforms
import torch
import torch.nn as nn
import json
import uvicorn
import io
from PIL import Image

class Imagenette(nn.Module):
    def __init__(self, num_classes):
        super(Imagenette, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

with open("classes.json", "r", encoding="utf-8") as f:
    classes = json.load(f)

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Imagenette(len(classes)).to(device)
model.load_state_dict(torch.load("imagenette_cnn.pth", map_location=device))
model.eval()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Мындай типтеги сурот болбойт")

    img_data = await file.read()
    if not img_data:
        raise HTTPException(status_code=400, detail="Сурот жок")

    try:
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Сурот ачылган жок: {e}")

    try:
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.inference_mode():
            y_pred = model(img_tensor).argmax(dim=1).item()

        return {"result": classes[y_pred]}
    except Exception:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Серверден ката: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)