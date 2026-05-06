#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# إعداد المكتبات والمسارات
import os
import cv2
import numpy as np
from tqdm import tqdm
import logging
import shutil
import random
from google.colab import drive
import zipfile

# ربط Google Drive
drive.mount('/content/drive', force_remount=True)

# إعداد التسجيل للأخطاء والتقدم
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='/content/drive/MyDrive/processing_log.txt'
)

print("تم إعداد المكتبات والمسارات بنجاح ")
logging.info("تم إعداد المكتبات والمسارات")

# جلب الداتا من Kaggle
try:
    # تثبيت Kaggle API وإعداد المسار
    get_ipython().system('pip install -q kaggle')
    get_ipython().system('mkdir -p ~/.kaggle')
    # إعداد ملف kaggle.json باستخدام الـ API المحدث
    kaggle_api = '{"username":"mohammadhadihayajneh","key":"6b85a382c50c91f3a2a2d189ecbcc031"}'
    with open('/root/.kaggle/kaggle.json', 'w') as file:
        file.write(kaggle_api)
    get_ipython().system('chmod 600 ~/.kaggle/kaggle.json')
    logging.info("تم تثبيت Kaggle API وإعداد المسار بنجاح")

    # تحميل الداتا
    get_ipython().system('kaggle datasets download -d paultimothymooney/kermany2018 -p /content/')
    logging.info("تم تحميل الداتا من Kaggle بنجاح")
except Exception as e:
    logging.error(f"فشل في جلب الداتا من Kaggle: {str(e)}")
    raise Exception(f"فشل في جلب الداتا: {str(e)}")

print("تم جلب الداتا من Kaggle بنجاح ")

# فك الضغط للداتا
zip_path = '/content/kermany2018.zip'
extract_path = '/content/kermany2018'
try:
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    logging.info("تم فك الضغط للداتا بنجاح")
    # حذف الملف المضغوط بعد الفك
    os.remove(zip_path)
    logging.info("تم حذف الملف المضغوط")
except Exception as e:
    logging.error(f"فشل في فك الضغط: {str(e)}")
    raise Exception(f"فشل في فك الضغط: {str(e)}")

print("تم فك الضغط للداتا بنجاح 🎉")

# مسارات الداتا الأصلية
extract_path = '/content/kermany2018'

# تصحيح اسم المجلد لو فيه مسافة
if os.path.exists(os.path.join(extract_path, 'OCT2017 ')):
    os.rename(os.path.join(extract_path, 'OCT2017 '), os.path.join(extract_path, 'OCT2017'))
    logging.info("تم تصحيح اسم المجلد من 'OCT2017 ' إلى 'OCT2017'")

base_path = os.path.join(extract_path, 'OCT2017')
train_dir = os.path.join(base_path, 'train')
val_dir = os.path.join(base_path, 'val')
test_dir = os.path.join(base_path, 'test')
class_dirs = ['CNV', 'NORMAL', 'DME', 'DRUSEN']

# مسارات الإخراج
output_base = '/content/drive/MyDrive/balanced_data'
output_train = os.path.join(output_base, 'train')
output_val = os.path.join(output_base, 'val')
output_test = os.path.join(output_base, 'test')

# تنظيف المجلد القديم وإنشاء المجلدات
if os.path.exists(output_base):
    shutil.rmtree(output_base)
    logging.info(f"تم مسح المجلد القديم: {output_base}")
os.makedirs(output_train, exist_ok=True)
os.makedirs(output_val, exist_ok=True)
os.makedirs(output_test, exist_ok=True)

# إعداد مجلد مؤقت لجمع الداتا
combined_dir = '/content/combined_data'
if os.path.exists(combined_dir):
    shutil.rmtree(combined_dir)
os.makedirs(combined_dir, exist_ok=True)

# جمع الصور
for class_name in class_dirs:
    combined_class_dir = os.path.join(combined_dir, class_name) #/content/combined_data/CNV
    os.makedirs(combined_class_dir, exist_ok=True)

    # جمع من train, val, test
    for src_dir, prefix in [(train_dir, 'train_'), (val_dir, 'val_'), (test_dir, 'test_')]:
        class_dir = os.path.join(src_dir, class_name)
        if os.path.exists(class_dir):
            images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            for img in tqdm(images, desc=f"جمع {src_dir.split('/')[-1]} - {class_name}"):
                src = os.path.join(class_dir, img)
                dst = os.path.join(combined_class_dir, f"{prefix}{img}")
                shutil.copy2(src, dst)

    combined_count = len(os.listdir(combined_class_dir))
    logging.info(f"تم جمع {class_name} - العدد الإجمالي: {combined_count}")
    print(f"تم جمع {class_name} - العدد الإجمالي: {combined_count}")



# توزيع الداتا
for class_name in class_dirs:
    combined_class_dir = os.path.join(combined_dir, class_name)
    output_train_class = os.path.join(output_train, class_name)
    output_val_class = os.path.join(output_val, class_name)
    output_test_class = os.path.join(output_test, class_name)
    os.makedirs(output_train_class, exist_ok=True)
    os.makedirs(output_val_class, exist_ok=True)
    os.makedirs(output_test_class, exist_ok=True)

    # جمع الصور وخلطها
    images = [f for f in os.listdir(combined_class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(images)

    # تقسيم بنسبة 80/10/10
    total_images = len(images)
    train_count = int(total_images * 0.8)  # 80%
    val_count = int(total_images * 0.1)    # 10%
    test_count = total_images - train_count - val_count  # الباقي (~10%)

    train_images = images[:train_count]
    val_images = images[train_count:train_count + val_count]
    test_images = images[train_count + val_count:]

    # نسخ الصور للمجلدات
    for img_list, dest_dir in [(train_images, output_train_class), (val_images, output_val_class), (test_images, output_test_class)]:
        for img in tqdm(img_list, desc=f"نسخ {dest_dir.split('/')[-2]} - {class_name}"):
            src = os.path.join(combined_class_dir, img)
            dst = os.path.join(dest_dir, img)
            shutil.copy2(src, dst)

    # عرض النتايج
    train_count = len(os.listdir(output_train_class))
    val_count = len(os.listdir(output_val_class))
    test_count = len(os.listdir(output_test_class))
    logging.info(f"تم توزيع {class_name} - Train: {train_count}, Val: {val_count}, Test: {test_count}")
    print(f"تم توزيع {class_name} - Train: {train_count}, Val: {val_count}, Test: {test_count}")


# عرض النتائج النهائية
for split, split_dir in [('Train', output_train), ('Val', output_val), ('Test', output_test)]:
    print(f"\nعدد الصور في {split} بعد التوزيع:")
    for class_name in class_dirs:
        class_dir = os.path.join(split_dir, class_name)
        count = len(os.listdir(class_dir))
        print(f"{class_name}: {count} صورة")

print("تم توزيع الداتا بنجاح ")
logging.info("اكتملت عملية التوزيع")

# مخرجات النتائج النهائية

print("تم توزيع الداتا بنجاح ")


# In[ ]:


from google.colab import drive
drive.mount('/content/drive')


# In[ ]:


import os
import random
import shutil
from tqdm import tqdm
import logging
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')
print("Drive mounted successfully!")

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='/content/drive/MyDrive/balance_test1_log.txt'
)

print("Libraries imported and logging set up")

# Define paths
base_input_path = r"/content/drive/MyDrive/balanced_data"
output_base = r"/content/drive/MyDrive/balance_test1"
output_train = os.path.join(output_base, 'train')
output_val = os.path.join(output_base, 'val')
output_test = os.path.join(output_base, 'test')
class_dirs = ['CNV', 'NORMAL', 'DME', 'DRUSEN']

print(f"Source: {base_input_path}")
print(f"Destination: {output_base}")

# Set up directories
if os.path.exists(output_base):
    shutil.rmtree(output_base)
    logging.info(f"Old directory removed: {output_base}")
os.makedirs(output_train, exist_ok=True)
os.makedirs(output_val, exist_ok=True)
os.makedirs(output_test, exist_ok=True)

print("Directories set up successfully")

# Define target distribution
train_target = 3000
val_target = 375
test_target = 375
total_target = train_target + val_target + test_target

print(f"Target: {train_target} Train, {val_target} Val, {test_target} Test per class")
print(f"Total target per class: {total_target}")

# Distribute images for each class
for class_name in class_dirs:
    input_class_dir = os.path.join(base_input_path, 'train', class_name)
    output_train_class = os.path.join(output_train, class_name)
    output_val_class = os.path.join(output_val, class_name)
    output_test_class = os.path.join(output_test, class_name)

    os.makedirs(output_train_class, exist_ok=True)
    os.makedirs(output_val_class, exist_ok=True)
    os.makedirs(output_test_class, exist_ok=True)

    images = [f for f in os.listdir(input_class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_available = len(images)
    print(f"Available images for {class_name}: {total_available}")

    if total_available < total_target:
        print(f"Warning: Available images for {class_name} ({total_available}) less than required ({total_target})")
        logging.warning(f"Images for {class_name} insufficient: {total_available} only")
        continue

    random.shuffle(images)

    train_images = images[:train_target]
    val_images = images[train_target:train_target + val_target]
    test_images = images[train_target + val_target:train_target + val_target + test_target]

    print(f"{class_name} - Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")

    for img_list, dest_dir in [(train_images, output_train_class),
                               (val_images, output_val_class),
                               (test_images, output_test_class)]:
        split_name = os.path.basename(os.path.dirname(dest_dir))
        print(f"Copying {len(img_list)} images to {split_name} - {class_name}")
        for img in tqdm(img_list, desc=f"Copying {split_name} - {class_name}"):
            src = os.path.join(input_class_dir, img)
            dst = os.path.join(dest_dir, img)
            shutil.copy2(src, dst)

    train_count = len(os.listdir(output_train_class))
    val_count = len(os.listdir(output_val_class))
    test_count = len(os.listdir(output_test_class))
    logging.info(f"Distributed {class_name} - Train: {train_count},-Val: {val_count}, Test: {test_count}")
    print(f"Distributed {class_name} - Train: {train_count}, Val: {val_count}, Test: {test_count}")

# Run the script if executed directly
if __name__ == "__main__":
    pass  # The script already runs sequentially, no additional logic needed here


# In[ ]:


import zipfile
import tarfile
import os

# تحديد مسار الملف المضغوط (قم بتغييره حسب اسم الملف)
compressed_file = r"/content/balance_test1-20250314T222710Z-001.zip"  # غيّره إلى مسار الملف الصحيح

# تحديد مسار مجلد الاستخراج - **تم تعديله**
extract_path = r"/content/balance_test1_extracted"  # اسم جديد للمجلد

# التحقق من نوع الملف وفك الضغط بناءً عليه
# بدلاً من إنشاء المجلد باستخدام os.makedirs، نتحقق أولًا مما إذا كان موجودًا:
if not os.path.exists(extract_path):
    os.makedirs(extract_path)

if compressed_file.endswith(".zip"):
    with zipfile.ZipFile(compressed_file, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("✅ تم فك ضغط ملف ZIP بنجاح!")

elif compressed_file.endswith((".tar", ".tar.gz", ".tgz")):
    with tarfile.open(compressed_file, 'r:*') as tar_ref:
        tar_ref.extractall(extract_path)
    print("✅ تم فك ضغط ملف TAR بنجاح!")

else:
    print("⚠️ تنسيق الملف غير مدعوم!")

# عرض الملفات التي تم فك ضغطها
print("📂 الملفات المستخرجة:")
print(os.listdir(extract_path))


# In[ ]:


get_ipython().system('pip install opencv-python')


# In[ ]:


import tensorflow as tf
import numpy as np
import os
import cv2
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import applications

# تعطيل رسائل التحذير غير الضرورية من TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# إعداد المسارات
base_dir = r"/content/drive/MyDrive/balance_test1"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')


# 

# In[ ]:


# دالة معالجة الصور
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

# إعداد Data Augmentation للتدريب
train_datagen = ImageDataGenerator(
    rotation_range=20,  # زيادة النطاق لتحسين التعميم
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=preprocess_image
)

# إعداد المولدات للتحقق والاختبار (بدون Augmentation)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_image)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_image)

# إعداد المولدات
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(300, 300),  # التأكد من الحجم الصحيح
    batch_size=16,  # زيادة Batch Size لتحسين الاستقرار
    class_mode='categorical'
)

validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(300, 300),  # تصحيح الخطأ (كان 3005)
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

# حساب أوزان الفئات للتعامل مع عدم التوازن
train_labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
class_weight_dict = dict(enumerate(class_weights))


# In[ ]:


# تحميل EfficientNetB7
base_model = applications.EfficientNetB7(weights='imagenet', include_top=False, input_shape=(300, 300, 3))

# تجميد الطبقات في التدريب الأولي
base_model.trainable = False

# إضافة الطبقات المخصصة
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x)
x = Dropout(0.0)(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
predictions = Dense(4, activation='softmax')(x)

# بناء النموذج
model = Model(inputs=base_model.input, outputs=predictions)

# تجميع النموذج للتدريب الأولي
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])


# In[ ]:


# إعداد Callbacks للتدريب الأولي
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint_initial = ModelCheckpoint('best_model_initial.weights.h5', monitor='val_accuracy', save_best_only=True, save_weights_only=True)

# التدريب الأولي
history_initial = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=20,
    callbacks=[early_stopping, checkpoint_initial],
    class_weight=class_weight_dict,
    verbose=1
)

print("Initial Training Completed!")
print(f"Best Validation Accuracy (Initial): {max(history_initial.history['val_accuracy']):.4f}")


# In[ ]:


# تحميل الأوزان المحفوظة من التدريب الأولي
checkpoint_path_initial = 'best_model_initial.weights.h5'
if os.path.exists(checkpoint_path_initial):
    print(" Loading saved weights from", checkpoint_path_initial)
    model.load_weights(checkpoint_path_initial)
else:
    print(" No saved weights found at", checkpoint_path_initial)

# إلغاء تجميد 75% من الطبقات (حوالي 610 طبقات)
base_model.trainable = True
num_layers = len(base_model.layers)
for layer in base_model.layers[:int(num_layers * 0.25)]:
    layer.trainable = False

# إعادة تجميع النموذج بمعدل تعلم مناسب
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# إعداد Callbacks لـ Fine-Tuning
early_stopping_fine = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, min_delta=0.0005)
checkpoint_finetune = ModelCheckpoint('best_model_finetune.weights.h5', monitor='val_accuracy', save_best_only=True, save_weights_only=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001)

# Fine-Tuning
history_fine = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=40,
    callbacks=[early_stopping_fine, checkpoint_finetune, lr_scheduler],
    class_weight=class_weight_dict,
    verbose=1
)

print("Fine-Tuning Completed!")
print(f"Best Validation Accuracy (Fine-Tuning): {max(history_fine.history['val_accuracy']):.4f}")


# In[ ]:


import matplotlib.pyplot as plt

# رسم المنحنيات للتدريب الأولي
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history_initial.history['accuracy'], label='Training Accuracy')
plt.plot(history_initial.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy (Initial Training)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_initial.history['loss'], label='Training Loss')
plt.plot(history_initial.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss (Initial Training)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# رسم المنحنيات لـ Fine-Tuning
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history_fine.history['accuracy'], label='Training Accuracy')
plt.plot(history_fine.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy (Fine-Tuning)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_fine.history['loss'], label='Training Loss')
plt.plot(history_fine.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss (Fine-Tuning)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()


# In[ ]:


import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

# تقييم النموذج على بيانات الاختبار
test_loss, test_accuracy = model.evaluate(
    test_generator,
    steps=test_generator.samples // test_generator.batch_size,
    verbose=1
)

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# الحصول على أسماء الفئات من test_generator
class_names = list(test_generator.class_indices.keys())

# الحصول على التنبؤات وبيانات الاختبار الحقيقية
test_generator.reset()  # إعادة تعيين المولد لضمان الترتيب الصحيح
y_true = []
y_pred = []

for i in range(test_generator.samples // test_generator.batch_size):
    X_batch, y_batch = next(test_generator)
    y_true.extend(np.argmax(y_batch, axis=1))  # تحويل One-Hot إلى تسميات
    y_pred_batch = model.predict(X_batch, verbose=0)
    y_pred.extend(np.argmax(y_pred_batch, axis=1))

# التأكد من أن الأطوال متساوية
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# 1. حساب Precision وRecall وF1-Score
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print("\nClassification Metrics:")
print(f"Precision (Weighted): {precision:.4f}")
print(f"Recall (Weighted): {recall:.4f}")
print(f"F1-Score (Weighted): {f1:.4f}")

# 2. تقرير التصنيف التفصيلي لكل فئة
print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# 3. حساب Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

# رسم Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# 4. حساب TP, TN, FP, FN لكل فئة
print("\nTP, TN, FP, FN Table for Each Class:")
for i, class_name in enumerate(class_names):
    TP = cm[i, i]  # True Positives
    FP = cm[:, i].sum() - TP  # False Positives
    FN = cm[i, :].sum() - TP  # False Negatives
    TN = cm.sum() - (TP + FP + FN)  # True Negatives
    print(f"\nClass: {class_name}")
    print(f"True Positives (TP): {TP}")
    print(f"True Negatives (TN): {TN}")
    print(f"False Positives (FP): {FP}")
    print(f"False Negatives (FN): {FN}")


# In[ ]:


for layer in model.layers:
    print(layer.name)


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

# التنبؤ باستخدام بيانات الاختبار
predictions = model.predict(test_generator)
predicted_classes = np.argmax(predictions, axis=1)  # تحويل الاحتمالات إلى فئات
true_classes = test_generator.classes  # التسميات الحقيقية

# تحديد الفئات التي تم تصنيفها خطأ
incorrect_indices = np.where(predicted_classes != true_classes)[0]

# عرض أول 5 أخطاء
for idx in incorrect_indices[:5]:
    img_path = test_generator.filepaths[idx]  # مسار الصورة
    true_label = test_generator.classes[idx]  # التسمية الحقيقية
    pred_label = predicted_classes[idx]  # التسمية المتوقعة

    # تحميل الصورة وعرضها
    img = plt.imread(img_path)
    plt.imshow(img)

    # تحويل التسميات الرقمية إلى أسماء الفئات
    class_names = list(test_generator.class_indices.keys())
    true_class_name = class_names[true_label]
    pred_class_name = class_names[pred_label]

    plt.title(f"True: {true_class_name}, Predicted: {pred_class_name}")
    plt.axis('off')  # إخفاء المحاور لعرض أوضح
    plt.show()


# In[ ]:


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from google.colab import files
import os

# دالة لتحضير الصورة للإدخال إلى النموذج
def preprocess_image_for_model(img_path, target_size=(300, 300)):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # تحويل من BGR إلى RGB
    img = cv2.resize(img, target_size)  # تغيير الحجم إلى 300x300
    img = img / 255.0  # تطبيع القيم إلى [0, 1]
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std  # تطبيع باستخدام معايير ImageNet
    img = np.expand_dims(img, axis=0)  # إضافة بُعد الدفعة (1, 300, 300, 3)
    return img

# دالة Grad-CAM
def get_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
    # إنشاء نموذج فرعي يأخذ الصورة كإدخال ويُخرج مخرجات الطبقة الالتفافية الأخيرة والتنبؤ
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # حساب التدرجات
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # حساب التدرجات بالنسبة لخريطة الميزات
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # ضرب خريطة الميزات في التدرجات المُجمعة
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # تطبيع الخريطة الحرارية
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# دالة لعرض الصورة مع الخريطة الحرارية
def display_gradcam(img_path, heatmap, alpha=0.4):
    # تحميل الصورة الأصلية
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # تغيير حجم الخريطة الحرارية لتتناسب مع الصورة
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    # تحويل الخريطة الحرارية إلى RGB
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # دمج الخريطة الحرارية مع الصورة الأصلية
    superimposed_img = heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    return img, superimposed_img

# تحميل أول 5 صور من بيانات الاختبار
image_paths = []
for class_name in test_generator.class_indices.keys():
    class_dir = os.path.join(test_dir, class_name)
    img_files = [os.path.join(class_dir, f) for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if img_files:  # التأكد من وجود صور
        image_paths.append(img_files[0])  # أخذ أول صورة من كل فئة

# التأكد من أن لدينا 5 صور على الأقل
image_paths = image_paths[:5]

# اسم الطبقة الالتفافية الأخيرة في EfficientNetB7
last_conv_layer_name = 'top_conv'  # هذه هي الطبقة الالتفافية الأخيرة في EfficientNetB7

# تحليل الصور باستخدام Grad-CAM وتحميلها إلى Colab
for img_path in image_paths:
    # تحضير الصورة
    img_array = preprocess_image_for_model(img_path)

    # التنبؤ بالفئة
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction[0])
    class_names = list(test_generator.class_indices.keys())
    predicted_class_name = class_names[predicted_class]

    # حساب الخريطة الحرارية باستخدام Grad-CAM
    heatmap = get_gradcam_heatmap(model, img_array, last_conv_layer_name, predicted_class)

    # عرض الصورة الأصلية والصورة مع الخريطة الحرارية
    original_img, superimposed_img = display_gradcam(img_path, heatmap)

    # عرض الصور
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

    # تحميل الصورة المدمجة إلى Colab
    save_path = f"gradcam_{os.path.basename(img_path)}"
    cv2.imwrite(save_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))
    files.download(save_path)


# In[ ]:


model_save_path = '/content/drive/MyDrive/my_model.h5'
model.save(model_save_path)
print(f"Model saved as SavedModel at: {model_save_path}")


# In[ ]:


import os
from google.colab import drive

# ربط Google Drive
drive.mount('/content/drive')

# المسار لحفظ النموذج على Google Drive
h5_model_path = '/content/drive/MyDrive/saved_model/my_model1.h5'

# التأكد من وجود المجلد
os.makedirs(os.path.dirname(h5_model_path), exist_ok=True)

# حفظ النموذج بأكمله (الهيكلية + الأوزان)
model.save(h5_model_path, save_format='h5')
print(f"Model saved to Google Drive at: {h5_model_path}")

# التحقق من وجود الملف
if os.path.exists(h5_model_path):
    print("Model successfully saved!")
else:
    print("Failed to save the model!")


# In[ ]:


get_ipython().system('pip install tensorflow-addons')


# In[ ]:


get_ipython().system('pip install tensorflow-addons --no-dependencies --force-reinstall')


# In[ ]:





# In[ ]:




