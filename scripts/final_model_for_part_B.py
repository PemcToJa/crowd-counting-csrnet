import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

print("Wczytywanie danych z plików .npy...")
X_train = np.load("/content/X_train_B.npy")
y_train = np.load("/content/y_train_B.npy")
X_val = np.load("/content/X_test_B.npy")
y_val = np.load("/content/y_test_B.npy")

print(f"Dane załadowane: Train={X_train.shape}, Val={X_val.shape}")

def build_model_for_part_B(input_shape=(512, 512, 3)):
    vgg = tf.keras.applications.VGG16(include_top=False, weights='imagenet', input_shape=input_shape)
    vgg.trainable = True

    x = vgg.get_layer('block4_conv3').output

    for filters, dilation in [(512, 2), (512, 2), (512, 2), (256, 4), (128, 4), (64, 4)]:
        x = layers.Conv2D(filters, (3, 3), padding='same', dilation_rate=dilation)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

    x = layers.Conv2D(1, (1, 1), padding='same')(x)
    x = layers.Activation('relu')(x)

    output = layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(x)

    return models.Model(inputs=vgg.input, outputs=output)

model = build_model_for_part_B()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
    loss='mse',
    metrics=['mae']
)

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(200).batch(4)
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(4)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint("model_for_part_B.keras", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor='val_loss'),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor='val_loss', verbose=1)
]

print("\nRozpoczynanie treningu:")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=callbacks
)

print("\nTrening zakończony")