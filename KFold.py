#!/usr/bin/env python
# coding: utf-8

# In[1]:


# استيراد المكتبات اللازمة
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import KFold
import cv2
import os

# تحميل النموذج المدرب مسبقًا
# يجب رفع ملف النموذج (oct_classification_model.h5) إلى Kaggle أيضًا
model = load_model('/kaggle/input/my_model_c/tensorflow2/default/1/my_model.h5')  # استبدلي المسار بمسار رفعكِ

# تعريف دالة معالجة الصور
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

# إعداد مولد الصور
datagen = ImageDataGenerator(preprocessing_function=preprocess_image)
data_generator = datagen.flow_from_directory(
    '/kaggle/input/train-cross-1/train',  # استبدلي باسم المجموعة التي رفعتيها
    target_size=(300, 300),  # الحجم المتوقع من النموذج
    batch_size=16,
    class_mode='categorical',
    shuffle=True
)

# استخراج الصور والتسميات من المولد
images = []
labels = []
for i in range(len(data_generator)):
    batch_images, batch_labels = data_generator[i]
    images.append(batch_images)
    labels.append(batch_labels)
    if i * data_generator.batch_size >= data_generator.samples:
        break
images = np.concatenate(images)
labels = np.concatenate(labels)

# إعداد K-Fold Cross-Validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)  # 5 تجبيات
fold_scores = []

# تكرار التقييم عبر التجبيات
for fold, (train_indices, val_indices) in enumerate(kfold.split(images)):
    print(f'Fold {fold + 1}/5')
    X_val = images[val_indices]  # بيانات التحقق
    y_val = labels[val_indices]  # تسميات التحقق

    # تقييم النموذج على التجبة الحالية
    score = model.evaluate(X_val, y_val, verbose=0)
    fold_scores.append(score[1])  # الدقة (index 1 عادةً)
    print(f'Score for fold {fold + 1}: {score[1]:.4f}')

# حساب متوسط الدقة
print(f'Average accuracy across folds: {np.mean(fold_scores):.4f}')

# طباعة درجات كل تجبة
for i, score in enumerate(fold_scores, 1):
    print(f'Fold {i} Accuracy: {score:.4f}')


# In[2]:


# استيراد المكتبات اللازمة
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import KFold
import cv2
import os

# تحميل النموذج المدرب مسبقًا
# يجب رفع ملف النموذج (oct_classification_model.h5) إلى Kaggle أيضًا
model = load_model('/kaggle/input/my_model_c/tensorflow2/default/1/my_model.h5')  # استبدلي المسار بمسار رفعكِ

# تعريف دالة معالجة الصور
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

# إعداد مولد الصور
datagen = ImageDataGenerator(preprocessing_function=preprocess_image)
data_generator = datagen.flow_from_directory(
    '/kaggle/input/train-cross-1/train',  # استبدلي باسم المجموعة التي رفعتيها
    target_size=(300, 300),  # الحجم المتوقع من النموذج
    batch_size=16,
    class_mode='categorical',
    shuffle=True
)

# استخراج الصور والتسميات من المولد
images = []
labels = []
for i in range(len(data_generator)):
    batch_images, batch_labels = data_generator[i]
    images.append(batch_images)
    labels.append(batch_labels)
    if i * data_generator.batch_size >= data_generator.samples:
        break
images = np.concatenate(images)
labels = np.concatenate(labels)

# إعداد K-Fold Cross-Validation
kfold = KFold(n_splits=10, shuffle=True, random_state=42)  # 5 تجبيات
fold_scores = []

# تكرار التقييم عبر التجبيات
for fold, (train_indices, val_indices) in enumerate(kfold.split(images)):
    print(f'Fold {fold + 1}/10')
    X_val = images[val_indices]  # بيانات التحقق
    y_val = labels[val_indices]  # تسميات التحقق

    # تقييم النموذج على التجبة الحالية
    score = model.evaluate(X_val, y_val, verbose=0)
    fold_scores.append(score[1])  # الدقة (index 1 عادةً)
    print(f'Score for fold {fold + 1}: {score[1]:.4f}')

# حساب متوسط الدقة
print(f'Average accuracy across folds: {np.mean(fold_scores):.4f}')

# طباعة درجات كل تجبة
for i, score in enumerate(fold_scores, 1):
    print(f'Fold {i} Accuracy: {score:.4f}')

