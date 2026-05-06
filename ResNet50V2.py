#!/usr/bin/env python
# coding: utf-8

# In[6]:


# الواردات
import tensorflow as tf
import scipy
import sklearn
from tensorflow.keras import applications
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers.schedules import ExponentialDecay
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  
print("TensorFlow version:", tf.__version__)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.keras.backend.clear_session()


# In[7]:


# مسارات البيانات في Kaggle
base_dir = "/kaggle/input/balance-dtat-1"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')

# دالة المعالجة المسبقة للصور
def preprocess_image(image):
    if image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    image = image / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    return image

# إعداد مولدات البيانات
train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=preprocess_image
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_image)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_image)

# مولدات البيانات
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode='categorical'
)

validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

# التحقق من توزيع الفئات
print("Class indices:", train_generator.class_indices)
print("Number of training samples:", train_generator.samples)
print("Number of validation samples:", validation_generator.samples)
print("Number of test samples:", test_generator.samples)


# In[9]:


# بناء النموذج باستخدام ResNet50V2
base_model = applications.ResNet50V2(weights='imagenet', include_top=False, input_shape=(300, 300, 3))
base_model.trainable = False

# إضافة الطبقات المخصصة
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = Dropout(0.2)(x)
x = Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = Dropout(0.2)(x)
predictions = Dense(4, activation='softmax')(x)

# النموذج الكامل
model = Model(inputs=base_model.input, outputs=predictions)

# تجميع النموذج
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# حساب أوزان الفئات
train_labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", class_weight_dict)

# إعداد الـ Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint('/kaggle/working/best_model_initial.weights.h5', monitor='val_accuracy', save_best_only=True, save_weights_only=True)



# In[10]:


# التدريب الأولي
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=30,
    callbacks=[early_stopping, checkpoint],
    class_weight=class_weight_dict,
    verbose=1
)


# In[11]:


# التدريب الدقيق
base_model.trainable = True
num_layers = len(base_model.layers)
for layer in base_model.layers[:int(num_layers * 0.25)]:
    layer.trainable = False

# جدولة معدل التعلم
initial_learning_rate = 0.0001
lr_schedule = ExponentialDecay(initial_learning_rate, decay_steps=1000, decay_rate=0.95)

# إعادة تجميع النموذج
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# التدريب الدقيق
history_fine = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=25,
    callbacks=[early_stopping, checkpoint],
    class_weight=class_weight_dict,
    verbose=1
)


# In[12]:


# رسم الرسوم البيانية للأداء (Initial Training)
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy (Initial Training)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss (Initial Training)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# رسم الرسوم البيانية للأداء (Fine-Tuning)
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_fine.history['accuracy'], label='Training Accuracy')
plt.plot(history_fine.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy (Fine-tuning)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history_fine.history['loss'], label='Training Loss')
plt.plot(history_fine.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss (Fine-tuning)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()


# In[13]:


# تقييم النموذج
test_steps = test_generator.samples // test_generator.batch_size
if test_generator.samples % test_generator.batch_size != 0:
    test_steps += 1

test_loss, test_accuracy = model.evaluate(
    test_generator,
    steps=test_steps,
    verbose=1
)

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# الحصول على التنبؤات
class_names = list(test_generator.class_indices.keys())
test_generator.reset()
y_true = []
y_pred = []

for i in range(test_steps):
    try:
        X_batch, y_batch = next(test_generator)
        y_true.extend(np.argmax(y_batch, axis=1))
        y_pred_batch = model.predict(X_batch, verbose=0)
        y_pred.extend(np.argmax(y_pred_batch, axis=1))
    except StopIteration:
        break

y_true = np.array(y_true)
y_pred = np.array(y_pred)
expected_samples = test_generator.samples
y_true = y_true[:expected_samples]
y_pred = y_pred[:expected_samples]

# حساب المقاييس
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print("\nClassification Metrics:")
print(f"Precision (Weighted): {precision:.4f}")
print(f"Recall (Weighted): {recall:.4f}")
print(f"F1-Score (Weighted): {f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# رسم Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# جدول TP, TN, FP, FN
print("\nTP, TN, FP, FN Table for Each Class:")
for i, class_name in enumerate(class_names):
    TP = cm[i, i]
    FP = cm[:, i].sum() - TP
    FN = cm[i, :].sum() - TP
    TN = cm.sum() - (TP + FP + FN)
    print(f"\nClass: {class_name}")
    print(f"True Positives (TP): {TP}")
    print(f"True Negatives (TN): {TN}")
    print(f"False Positives (FP): {FP}")
    print(f"False Negatives (FN): {FN}")


# In[15]:


# عرض الصور التي تم تصنيفها خطأ
predictions = model.predict(test_generator)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes
incorrect_indices = np.where(predicted_classes != true_classes)[0]

for idx in incorrect_indices[:5]:
    img_path = test_generator.filepaths[idx]
    true_label = test_generator.classes[idx]
    pred_label = predicted_classes[idx]
    img = plt.imread(img_path)
    plt.imshow(img)
    true_class_name = class_names[true_label]
    pred_class_name = class_names[pred_label]
    plt.title(f"True: {true_class_name}, Predicted: {pred_class_name}")
    plt.axis('off')
    plt.show()


# In[16]:


# دوال Grad-CAM
def preprocess_image_for_model(img_path, target_size=(300, 300)):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    img = np.expand_dims(img, axis=0)
    return img

def get_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def display_gradcam(img_path, heatmap, alpha=0.4):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    return img, superimposed_img

# تحليل Grad-CAM لأول 5 صور
image_paths = []
for class_name in test_generator.class_indices.keys():
    class_dir = os.path.join(test_dir, class_name)
    img_files = [os.path.join(class_dir, f) for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if img_files:
        image_paths.append(img_files[0])

image_paths = image_paths[:5]
last_conv_layer_name = 'conv5_block3_out'

for img_path in image_paths:
    img_array = preprocess_image_for_model(img_path)
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction[0])
    class_names = list(test_generator.class_indices.keys())
    predicted_class_name = class_names[predicted_class]
    heatmap = get_gradcam_heatmap(model, img_array, last_conv_layer_name, predicted_class)
    original_img, superimposed_img = display_gradcam(img_path, heatmap)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title(f"Original Image\nTrue: {os.path.basename(os.path.dirname(img_path))}")
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(superimposed_img)
    plt.title(f"Grad-CAM\nPredicted: {predicted_class_name}")
    plt.axis('off')
    plt.show()

    save_path = f"/kaggle/working/gradcam_{os.path.basename(img_path)}"
    cv2.imwrite(save_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))


# In[17]:


import tensorflow as tf
import os

# التحقق من وجود النموذج
try:
    if 'model' not in globals():
        raise NameError("model is not defined. Please ensure the model is loaded.")

    # مسار حفظ النموذج في Kaggle
    save_path = '/kaggle/working/my_model3_RES.h5'

    # حفظ النموذج بصيغة HDF5
    model.save(save_path)

    print(f"Model saved successfully to {save_path}")
    print("You can download the file 'my_model.h5' from the Kaggle output directory.")

except NameError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"Error while saving the model: {e}")

