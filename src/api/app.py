import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import cv2
import numpy as np
import tensorflow as tf
import base64
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

root_project = Path(__file__).resolve().parent.parent.parent
frontend_path = root_project / "frontend"

app.mount("/frontend", StaticFiles(directory=frontend_path), name="frontend")

@app.get("/")
async def read_index():
    return FileResponse(frontend_path / "index.html")

def build_model():
    vgg = tf.keras.applications.VGG16(include_top=False, weights=None, input_shape=(None, None, 3))
    x = vgg.get_layer('block4_conv3').output

    for filters, dilation in [(512, 2), (512, 2), (512, 2), (256, 4), (128, 4), (64, 4)]:
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding='same', dilation_rate=dilation)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('relu')(x)

    x = tf.keras.layers.Conv2D(1, (1, 1), padding='same')(x)
    x = tf.keras.layers.Activation('relu')(x)
    output = tf.keras.layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(x)
    return tf.keras.models.Model(inputs=vgg.input, outputs=output)

models = {}

@app.on_event("startup")
async def load_models():
    print("Ładowanie modeli...")
    models["dense"] = build_model()
    models["dense"].load_weights(root_project / "src/models/model_for_part_A.keras")

    models["sparse"] = build_model()
    models["sparse"].load_weights(root_project / "src/models/model_for_part_B.keras")
    print("Modele gotowe")

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_type: str = Form(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(status_code=400, content={"error": "Nie udało się odczytać obrazu"})

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w, _ = img_rgb.shape
        new_h, new_w = (h // 16) * 16, (w // 16) * 16
        img_resized = cv2.resize(img_rgb, (new_w, new_h))

        img_input = img_resized.astype('float32')
        img_input -= [123.68, 116.779, 103.939]
        img_input /= 255.0
        img_input = np.expand_dims(img_input, axis=0)

        target_model = models.get(model_type)
        if target_model is None:
            return JSONResponse(status_code=400, content={"error": "Niepoprawny typ modelu"})

        preds = target_model.predict(img_input, verbose=0)
        density_map = preds[0, :, :, 0]

        count = np.sum(density_map) / 1000.0

        density_norm = cv2.normalize(density_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap = cv2.applyColorMap(density_norm, cv2.COLORMAP_JET)

        _, buffer = cv2.imencode('.jpg', heatmap)
        heatmap_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "count": round(float(count), 2),
            "heatmap": f"data:image/jpeg;base64,{heatmap_base64}"
        }

    except Exception as e:
        print(f"Błąd podczas predykcji: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)