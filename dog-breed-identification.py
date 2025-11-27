import os
import cv2
import numpy as np 
import pandas as pd 
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.applications.resnet_v2 import ResNet50V2, preprocess_input
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# ========== CONFIG ==========
num_breeds = 60
im_size = 224
batch_size = 64
epochs = 20
learning_rate = 1e-3
pred_img_path = 'germanshepherd.jpg'  # Change this if needed
# ============================

# 🔍 Auto-find a file or folder
def find_path(filename, search_folder="."):
    for root, dirs, files in os.walk(search_folder):
        if filename in files or filename in dirs:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"{filename} not found in {search_folder}")

# Find labels.csv and train folder
label_csv_path = find_path("labels.csv")
train_dir = find_path("train")

print(f"✅ Found labels.csv at: {label_csv_path}")
print(f"✅ Found train folder at: {train_dir}")

# Load labels and filter breeds
encoder = LabelEncoder()
df_labels = pd.read_csv(label_csv_path)

breed_dict = list(df_labels['breed'].value_counts().keys()) 
new_list = sorted(breed_dict, reverse=True)[:num_breeds*2+1:2]
df_labels = df_labels.query('breed in @new_list')
df_labels['img_file'] = df_labels['id'].apply(lambda x: x + ".jpg")

# Load images safely
valid_img_paths = []
valid_labels = []

for i, row in df_labels.iterrows():
    img_path = os.path.join(train_dir, row['img_file'])
    if os.path.exists(img_path):
        valid_img_paths.append(img_path)
        valid_labels.append(row['breed'])
    else:
        print(f"⚠️ Skipping missing image: {img_path}")

# Prepare image array
train_x = np.zeros((len(valid_img_paths), im_size, im_size, 3), dtype='float32')
for i, img_path in enumerate(valid_img_paths):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((im_size, im_size))
    img_array = preprocess_input(np.expand_dims(np.array(img).astype(np.float32), axis=0))
    train_x[i] = img_array

train_y = encoder.fit_transform(valid_labels)

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(train_x, train_y, test_size=0.2, random_state=42)

# Data generators
train_datagen = ImageDataGenerator(rotation_range=45,
                                   width_shift_range=0.2,
                                   height_shift_range=0.2,
                                   shear_range=0.2,
                                   zoom_range=0.25,
                                   horizontal_flip=True,
                                   fill_mode='nearest')
test_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(x_train, y_train, batch_size=batch_size)
test_generator = test_datagen.flow(x_test, y_test, batch_size=batch_size)

# Build model
resnet = ResNet50V2(input_shape=(im_size, im_size, 3), weights='imagenet', include_top=False)
for layer in resnet.layers:
    layer.trainable = False

x = resnet.output
x = BatchNormalization()(x)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(1024, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(num_breeds, activation='softmax')(x)

model = Model(inputs=resnet.input, outputs=predictions)

optimizer = RMSprop(learning_rate=learning_rate, rho=0.9)
model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=["accuracy"])

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-6)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train
model.fit(train_generator,
          steps_per_epoch=len(x_train) // batch_size,
          epochs=epochs,
          validation_data=test_generator,
          validation_steps=len(x_test) // batch_size,
          callbacks=[reduce_lr, early_stop])

# Save model
model.save("model")

# Predict
model = load_model("model")

# Predict single image
if os.path.exists(pred_img_path):
    pred_img = Image.open(pred_img_path).convert("RGB")
    pred_img = pred_img.resize((im_size, im_size))
    pred_img_array = preprocess_input(np.expand_dims(np.array(pred_img).astype(np.float32), axis=0))
    pred = model.predict(pred_img_array)
    pred_label = np.argmax(pred, axis=1)
    pred_breed = encoder.inverse_transform(pred_label)
    print("✅ Predicted Dog Breed:", pred_breed[0])
else:
    print(f"❌ Prediction image not found: {pred_img_path}")
