import numpy as np
import cv2
import h5py
import random
import scipy.ndimage as ndimage
from pathlib import Path

datasets_config = {
    "train_B": {
        "h5": Path("/content/drive/MyDrive/part_B/train_data/ground-truth-h5"),
        "img": Path("/content/drive/MyDrive/part_B/train_data/images"),
        "crops": 5
    },
    "test_B": {
        "h5": Path("/content/drive/MyDrive/part_B/test_data/ground-truth-h5"),
        "img": Path("/content/drive/MyDrive/part_B/test_data/images"),
        "crops": 1
    }
}

def resize_density_map(density_map, target_width, target_height):
    old_sum = np.sum(density_map)
    resized_map = cv2.resize(density_map, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    resized_map = resized_map * (old_sum / (np.sum(resized_map) + 1e-9))
    return resized_map

GAUSSIAN_SIGMA = 4.0
def apply_gaussian_filter(density_map, sigma=GAUSSIAN_SIGMA):
    return ndimage.gaussian_filter(density_map, sigma=sigma)

CROP_SIZE = 512
DENSITY_MULTIPLIER = 1000.0
save_path = "/content/"
def process_and_save(name, config):
    print(f"\nPrzetwarzanie Part B: {name} (Sigma: {GAUSSIAN_SIGMA})")
    images_list, targets_list = [], []
    h5_files = list(config["h5"].glob("*.h5"))

    for h5_path in h5_files:
        image_path = config["img"] / (h5_path.stem + ".jpg")
        if not image_path.exists(): continue

        img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)

        with h5py.File(h5_path, 'r') as f:
            dane_raw = f['density'][:]
        h, w = dane_raw.shape

        if h < CROP_SIZE or w < CROP_SIZE:
            scale = max(CROP_SIZE / h, CROP_SIZE / w)
            new_h, new_w = int(h * scale) + 1, int(w * scale) + 1
            img = cv2.resize(img, (new_w, new_h))
            dane_raw = resize_density_map(dane_raw, new_w, new_h)
            h, w = dane_raw.shape

        crops_done = 0
        while crops_done < config["crops"]:
            top, left = random.randint(0, h - CROP_SIZE), random.randint(0, w - CROP_SIZE)

            dane_crop_raw = dane_raw[top:top + CROP_SIZE, left:left + CROP_SIZE]

            if name == "train_B" and np.sum(dane_crop_raw) < 0.05:
                continue

            img_crop = img[top:top + CROP_SIZE, left:left + CROP_SIZE].copy()

            dane_crop = apply_gaussian_filter(dane_crop_raw)

            if random.random() > 0.5:
                img_crop, dane_crop = cv2.flip(img_crop, 1), cv2.flip(dane_crop, 1)

            images_list.append(img_crop)
            targets_list.append(dane_crop * DENSITY_MULTIPLIER)
            crops_done += 1

    X = np.array(images_list).astype('float32')
    X -= [123.68, 116.779, 103.939]
    X /= 255.0

    y = np.expand_dims(np.array(targets_list), axis=-1).astype('float32')
    np.save(f"{save_path}X_{name}.npy", X)
    np.save(f"{save_path}y_{name}.npy", y)
    print(f"Zapisano {name}: {X.shape}")

    avg_count = np.mean([np.sum(t) for t in targets_list]) / DENSITY_MULTIPLIER
    print(f"Zapisano {name}: {X.shape}. Śr. osób: {avg_count:.2f}")

for name, config in datasets_config.items():
    process_and_save(name, config)