import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

train_dir = "C:/Users/Admin/Downloads/AI/Face_Recognition/FACE_RAP001_K51"

img_width, img_height = 64, 64
batch_size = 32
epochs = 30       
num_classes = 25  


train_datagen = ImageDataGenerator(
    rescale=1.0/255, 
    rotation_range=20, 
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2 
)


train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training" 
)


val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation" 
)


class_indices = train_generator.class_indices
np.save('class_indices.npy', class_indices)
print("Đã lưu file class_indices.npy thành công!")


model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(img_width, img_height, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation="relu"), 
    Dropout(0.5), 
    Dense(num_classes, activation="softmax") 
])


model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.summary()


checkpoint = ModelCheckpoint(
    "face_recognition_model.h5", 
    monitor="val_accuracy",           
    save_best_only=True,             
    mode="max",                       
    verbose=1
)

print("Bắt đầu train 30 epochs ...")
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    callbacks=[checkpoint]            
)


plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label="Kết quả huấn luyện (Train Acc)")
plt.plot(history.history['val_accuracy'], label="Độ chính xác xác thực (Val Acc)")
plt.title("Độ chính xác qua 30 Epochs")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label="Độ hao hụt huấn luyện (Train Loss)")
plt.plot(history.history['val_loss'], label="Độ hao hụt xác thực (Val Loss)")
plt.title("Độ hao hụt (Loss) qua 30 Epochs")
plt.legend()
plt.show()