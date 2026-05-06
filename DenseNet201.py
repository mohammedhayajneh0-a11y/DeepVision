#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf
import numpy as np
import os
import cv2
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from math import ceil

# تعطيل رسائل التحذير غير الضرورية من TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# تحرير الذاكرة قبل البدء
tf.keras.backend.clear_session()

# إعداد المسارات
base_dir = "/kaggle/input/balance-dtat-1"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')

# دالة معالجة الصور (متوافقة مع DenseNet201)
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

# إعداد Data Augmentation للتدريب مع زيادة التنوع
train_datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    preprocessing_function=preprocess_image
)

# إعداد المولدات للتحقق والاختبار (بدون Augmentation)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_image)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_image)

# إعداد المولدات الأساسية
train_generator_base = train_datagen.flow_from_directory(
    train_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode='categorical',
    shuffle=True
)

validation_generator_base = val_datagen.flow_from_directory(
    val_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

test_generator_base = test_datagen.flow_from_directory(
    test_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

# تحويل المولدات إلى tf.data.Dataset مع التكرار
def generator_to_dataset(generator):
    dataset = tf.data.Dataset.from_generator(
        lambda: generator,
        output_types=(tf.float32, tf.float32),
        output_shapes=([None, 300, 300, 3], [None, 4])
    )
    return dataset.repeat()  # إضافة التكرار لضمان استمرار التدريب

train_dataset = generator_to_dataset(train_generator_base)
validation_dataset = generator_to_dataset(validation_generator_base)
test_dataset = generator_to_dataset(test_generator_base)

# حساب أوزان الفئات للتعامل مع عدم التوازن
train_labels = train_generator_base.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
class_weight_dict = dict(enumerate(class_weights))

# استخدام العدد الكلي للخطوات مع التقريب للأعلى لتغطية كل البيانات
steps_per_epoch = ceil(train_generator_base.samples / train_generator_base.batch_size)
validation_steps = ceil(validation_generator_base.samples / validation_generator_base.batch_size)
test_steps = ceil(test_generator_base.samples / test_generator_base.batch_size)

print("Data preparation completed!")
print(f"Number of training samples: {train_generator_base.samples}")
print(f"Number of validation samples: {validation_generator_base.samples}")
print(f"Number of test samples: {test_generator_base.samples}")
print(f"Class weights: {class_weight_dict}")
print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")
print(f"Test steps: {test_steps}")


# In[2]:


from tensorflow.keras import applications, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization

# تحميل DenseNet201
base_model = applications.DenseNet201(weights='imagenet', include_top=False, input_shape=(300, 300, 3))

# تجميد الطبقات في التدريب الأولي
base_model.trainable = False

# إضافة الطبقات المخصصة مع الـ Regularization المحسن
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0005))(x)
x = Dropout(0.2)(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0005))(x)
x = Dropout(0.2)(x)
x = BatchNormalization()(x)
predictions = Dense(4, activation='softmax')(x)

# بناء النموذج
model = Model(inputs=base_model.input, outputs=predictions)

print("Model built successfully!")


# In[4]:


from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import tensorflow as tf

# تجميع النموذج للتدريب الأولي باستخدام AdamW
model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=0.0001, weight_decay=0.01),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# إعداد Callbacks للتدريب الأولي
early_stopping_initial = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, min_delta=0.0005)
checkpoint_initial = ModelCheckpoint('best_model_initial.weights.h5', monitor='val_accuracy', save_best_only=True, save_weights_only=True)
lr_scheduler_initial = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001)

# التدريب الأولي باستخدام tf.data.Dataset
history_initial = model.fit(
    train_dataset,
    steps_per_epoch=steps_per_epoch,
    validation_data=validation_dataset,
    validation_steps=validation_steps,
    epochs=20,
    callbacks=[early_stopping_initial, checkpoint_initial, lr_scheduler_initial],
    class_weight=class_weight_dict,
    verbose=1
)

print("Initial Training Completed!")
print(f"Best Validation Accuracy (Initial Training): {max(history_initial.history['val_accuracy']):.4f}")


# In[6]:


# تحميل الأوزان المحفوظة من التدريب الأولي
checkpoint_path_initial = '/kaggle/working/best_model_initial.weights.h5'
if os.path.exists(checkpoint_path_initial):
    print("Loading saved weights from", checkpoint_path_initial)
    model.load_weights(checkpoint_path_initial)
else:
    print("No saved weights found at", checkpoint_path_initial)

# إلغاء تجميد 75% من الطبقات (حوالي 530 طبقة من 707 طبقات في DenseNet201)
base_model.trainable = True
num_layers = len(base_model.layers)
for layer in base_model.layers[:int(num_layers * 0.25)]:
    layer.trainable = False

# إعادة تجميع النموذج بمعدل تعلم أقل باستخدام AdamW
model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=0.00005, weight_decay=0.01),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# إعداد Callbacks لـ Fine-Tuning
early_stopping_fine = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, min_delta=0.0005)
checkpoint_finetune = ModelCheckpoint('/kaggle/working/best_model_finetune.weights.h5', monitor='val_accuracy', save_best_only=True, save_weights_only=True)
lr_scheduler_fine = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001)

# Fine-Tuning باستخدام tf.data.Dataset
history_fine = model.fit(
    train_dataset,
    steps_per_epoch=steps_per_epoch,
    validation_data=validation_dataset,
    validation_steps=validation_steps,
    epochs=27,
    callbacks=[early_stopping_fine, checkpoint_finetune, lr_scheduler_fine],
    class_weight=class_weight_dict,
    verbose=1
)

print("Fine-Tuning Completed!")
print(f"Best Validation Accuracy (Fine-Tuning): {max(history_fine.history['val_accuracy']):.4f}")


# In[17]:


import os
checkpoint_path = '/kaggle/working/best_model_finetune.weights.h5'
if os.path.exists(checkpoint_path):
    print("Best weights file exists at", checkpoint_path)
else:
    print("Best weights file NOT found at", checkpoint_path)


# In[7]:


test_loss, test_accuracy = model.evaluate(test_dataset, steps=test_steps, verbose=1)
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")


# In[19]:


import matplotlib.pyplot as plt
import tensorflow as tf

# === تحميل أوزان التدريب الأولي ===
model.load_weights('best_model_initial.weights.h5')
print("Loaded weights from 'best_model_initial.weights.h5'")

# رسم نتائج التدريب الأولي
acc1 = history_initial.history['accuracy']
val_acc1 = history_initial.history['val_accuracy']
loss1 = history_initial.history['loss']
val_loss1 = history_initial.history['val_loss']
epochs1 = range(1, len(acc1) + 1)

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs1, acc1, label='Training Accuracy')
plt.plot(epochs1, val_acc1, label='Validation Accuracy')
plt.title('Accuracy (Initial Training)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs1, loss1, label='Training Loss')
plt.plot(epochs1, val_loss1, label='Validation Loss')
plt.title('Loss (Initial Training)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('plot_initial_training.png')
print("Saved: plot_initial_training.png")


# === تحميل أوزان Fine-tuning ===
model.load_weights('best_model_finetune.weights.h5')
print("Loaded weights from 'best_model_finetune.weights.h5'")

# تأكد من وجود history_fine
try:
    acc2 = history_fine.history['accuracy']
    val_acc2 = history_fine.history['val_accuracy']
    loss2 = history_fine.history['loss']
    val_loss2 = history_fine.history['val_loss']
    epochs2 = range(1, len(acc2) + 1)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs2, acc2, label='Training Accuracy')
    plt.plot(epochs2, val_acc2, label='Validation Accuracy')
    plt.title('Accuracy (Fine-tuning)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs2, loss2, label='Training Loss')
    plt.plot(epochs2, val_loss2, label='Validation Loss')
    plt.title('Loss (Fine-tuning)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('plot_finetuning_training.png')
    print("Saved: plot_finetuning_training.png")

except NameError:
    print("❌ Error: 'history_fine' is not defined. Please make sure to run the fine-tuning phase and store its history.")


# In[20]:


# إعادة إنشاء test_dataset مع التأكد من عدد العينات
test_dataset = tf.data.Dataset.from_generator(
    lambda: test_generator_base,
    output_types=(tf.float32, tf.float32),
    output_shapes=([None, *test_generator_base.image_shape], [None, test_generator_base.num_classes])
).take(test_generator_base.samples // test_generator_base.batch_size + 1)

# إعادة حساب test_steps بناءً على العدد الفعلي للعينات
test_steps = (test_generator_base.samples + test_generator_base.batch_size - 1) // test_generator_base.batch_size
print(f"Recalculated test_steps: {test_steps}")


# In[21]:


import numpy as np

# الحصول على أسماء الفئات من test_generator
class_names = list(test_generator_base.class_indices.keys())

# الحصول على التنبؤات وبيانات الاختبار الحقيقية
test_generator_base.reset()
y_true = []
y_pred = []

for i in range(test_steps):
    try:
        X_batch, y_batch = next(iter(test_dataset))
        y_true.extend(np.argmax(y_batch.numpy(), axis=1))
        y_pred_batch = model.predict(X_batch, verbose=0)
        y_pred.extend(np.argmax(y_pred_batch, axis=1))
    except StopIteration:
        break

# التأكد من أن الأطوال متساوية
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# قص العينات الزائدة لتتطابق مع العدد المتوقع
expected_samples = test_generator_base.samples
y_true = y_true[:expected_samples]
y_pred = y_pred[:expected_samples]

# التحقق من أن عدد العينات المستخدمة يتطابق مع عدد العينات الفعلي
if len(y_true) != test_generator_base.samples:
    print(f"Warning: Number of evaluated samples ({len(y_true)}) does not match total test samples ({test_generator_base.samples})")
else:
    print(f"Number of evaluated samples matches total test samples: {len(y_true)}")


# In[22]:


from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print("\nClassification Metrics:")
print(f"Precision (Weighted): {precision:.4f}")
print(f"Recall (Weighted): {recall:.4f}")
print(f"F1-Score (Weighted): {f1:.4f}")


# In[23]:


from sklearn.metrics import classification_report

print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))


# In[24]:


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig('confusion_matrix.png')


# In[25]:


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


# In[26]:


import numpy as np
import matplotlib.pyplot as plt

# التحقق من وجود المتغيرات المطلوبة
try:
    if 'y_true' not in globals() or 'y_pred' not in globals():
        raise NameError("y_true or y_pred is not defined. Please ensure predictions and true labels are collected.")
    if 'test_generator_base' not in globals():
        raise NameError("test_generator_base is not defined. Please ensure the test generator is created.")

    # التحقق من أن y_true و y_pred لهما نفس الطول
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length of y_true ({len(y_true)}) does not match length of y_pred ({len(y_pred)})")

    # الحصول على أسماء الفئات من test_generator_base
    class_names = list(test_generator_base.class_indices.keys())

    # تحديد الفئات التي تم تصنيفها خطأ
    incorrect_indices = np.where(y_pred != y_true)[0]

    if len(incorrect_indices) == 0:
        print("No misclassified samples found!")
    else:
        print(f"Found {len(incorrect_indices)} misclassified samples. Displaying the first 5:")

        # عرض أول 5 أخطاء
        for idx in incorrect_indices[:5]:
            # التأكد من أن الفهرس ضمن النطاق
            if idx >= len(test_generator_base.filepaths):
                print(f"Index {idx} out of range for test_generator_base.filepaths. Skipping.")
                continue

            img_path = test_generator_base.filepaths[idx]  # مسار الصورة
            true_label = y_true[idx]  # التسمية الحقيقية
            pred_label = y_pred[idx]  # التسمية المتوقعة

            # تحميل الصورة وعرضها
            try:
                img = plt.imread(img_path)
                plt.figure(figsize=(5, 5))  # تحديد حجم الصورة
                plt.imshow(img)

                # تحويل التسميات الرقمية إلى أسماء الفئات
                true_class_name = class_names[true_label]
                pred_class_name = class_names[pred_label]

                # إضافة العنوان
                plt.title(f"True: {true_class_name}, Predicted: {pred_class_name}", fontsize=10)
                plt.axis('off')  # إخفاء المحاور لعرض أوضح
                plt.show()
            except Exception as e:
                print(f"Error displaying image at index {idx} (path: {img_path}): {e}")

except NameError as e:
    print(f"Error: {e}")
except ValueError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"Error while displaying misclassified images: {e}")


# In[27]:


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
import os

# دالة لتحضير الصورة للإدخال إلى النموذج
def preprocess_image_for_model(img_path, target_size=(300, 300)):  # تغيير الحجم إلى 300x300
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image from {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # تحويل من BGR إلى RGB
        img = cv2.resize(img, target_size)  # تغيير الحجم إلى 300x300 (حجم النموذج المستخدم)
        img = img / 255.0  # تطبيع القيم إلى [0, 1]
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std  # تطبيع باستخدام معايير ImageNet
        img = np.expand_dims(img, axis=0)  # إضافة بُعد الدفعة (1, 300, 300, 3)
        return img
    except Exception as e:
        print(f"Error preprocessing image {img_path}: {e}")
        return None

# دالة Grad-CAM
def get_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
    try:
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
    except Exception as e:
        print(f"Error computing Grad-CAM heatmap: {e}")
        return None

# دالة لعرض الصورة مع الخريطة الحرارية
def display_gradcam(img_path, heatmap, alpha=0.4):
    try:
        # تحميل الصورة الأصلية
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image from {img_path}")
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
    except Exception as e:
        print(f"Error displaying Grad-CAM for {img_path}: {e}")
        return None, None

# التحقق من وجود المتغيرات المطلوبة
try:
    if 'test_generator_base' not in globals():
        raise NameError("test_generator_base is not defined. Please ensure the test generator is created.")
    if 'model' not in globals():
        raise NameError("model is not defined. Please ensure the model is loaded.")

    # الحصول على أسماء الفئات من test_generator_base
    class_names = list(test_generator_base.class_indices.keys())
    num_classes = len(class_names)

    # اختيار أول صورة من كل فئة باستخدام test_generator_base
    image_paths = []
    class_indices = test_generator_base.classes  # تسميات الصور في test_generator_base
    file_paths = test_generator_base.filepaths  # مسارات الصور

    # جمع أول صورة من كل فئة
    selected_indices = []
    for class_idx in range(num_classes):
        # البحث عن أول صورة تنتمي إلى الفئة class_idx
        for idx, label in enumerate(class_indices):
            if label == class_idx and idx not in selected_indices:
                selected_indices.append(idx)
                image_paths.append(file_paths[idx])
                break

    # التأكد من أن لدينا 5 صور على الأقل (أو عدد الفئات إذا كان أقل من 5)
    image_paths = image_paths[:5]

    if not image_paths:
        raise ValueError("No images found to process with Grad-CAM.")

    print(f"Selected {len(image_paths)} images for Grad-CAM visualization.")

    # اسم الطبقة الالتفافية الأخيرة في DenseNet (تم تحديده بناءً على قائمة الطبقات)
    last_conv_layer_name = 'conv5_block32_2_conv'  # الطبقة الالتفافية الأخيرة قبل global_average_pooling2d

    # تحليل الصور باستخدام Grad-CAM وحفظ النتائج
    for img_path in image_paths:
        # تحضير الصورة
        img_array = preprocess_image_for_model(img_path, target_size=(300, 300))  # تغيير الحجم إلى 300x300
        if img_array is None:
            continue

        # التنبؤ بالفئة
        prediction = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(prediction[0])
        predicted_class_name = class_names[predicted_class]

        # الحصول على التسمية الحقيقية من مسار الصورة
        true_class_name = os.path.basename(os.path.dirname(img_path))

        # حساب الخريطة الحرارية باستخدام Grad-CAM
        heatmap = get_gradcam_heatmap(model, img_array, last_conv_layer_name, predicted_class)
        if heatmap is None:
            continue

        # عرض الصورة الأصلية والصورة مع الخريطة الحرارية
        original_img, superimposed_img = display_gradcam(img_path, heatmap)
        if original_img is None or superimposed_img is None:
            continue

        # عرض الصور
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(original_img)
        plt.title(f"Original Image\nTrue: {true_class_name}")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(superimposed_img)
        plt.title(f"Grad-CAM\nPredicted: {predicted_class_name}")
        plt.axis('off')

        plt.show()

        # حفظ الصورة المدمجة في Kaggle
        save_path = os.path.join('/kaggle/working', f"gradcam_{os.path.basename(img_path)}")
        cv2.imwrite(save_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))
        print(f"Saved Grad-CAM image to {save_path}")

except NameError as e:
    print(f"Error: {e}")
except ValueError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"Error while processing Grad-CAM: {e}")


# In[28]:


import tensorflow as tf
import os

# التحقق من وجود النموذج
try:
    if 'model' not in globals():
        raise NameError("model is not defined. Please ensure the model is loaded.")

    # مسار حفظ النموذج في Kaggle
    save_path = '/kaggle/working/my_model3_3.h5'

    # حفظ النموذج بصيغة HDF5
    model.save(save_path)

    print(f"Model saved successfully to {save_path}")
    print("You can download the file 'my_model.h5' from the Kaggle output directory.")

except NameError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"Error while saving the model: {e}")


# In[ ]:


import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

# مسارات ملف النموذج وملف الصورة في Kaggle
# استبدلي هذه المسارات حسب موقع ملفاتكِ في Kaggle
model_path = '/kaggle/working/my_model3.h5'  # مسار ملف النموذج
image_path = '/kaggle/input/cnv-12/test_CNV-163081-9.jpeg'  # مسار الصورة

# التحقق من وجود ملف النموذج
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}. Please check the path.")

# التحقق من وجود ملف الصورة
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image file not found at {image_path}. Please check the path.")

# تحميل النموذج
try:
    model = load_model(model_path)
    print("Model loaded successfully!")
    print("Model input shape:", model.input_shape)  # للتحقق من حجم الإدخال المتوقع
except Exception as e:
    print(f"Error loading model: {e}")
    raise

# دالة معالجة الصور (نفس الدالة المستخدمة أثناء التدريب)
def preprocess_image(image):
    # التأكد من أن الصورة بصيغة RGB
    if image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unexpected image channels: {image.shape[-1]}")

    # تطبيع الصورة
    image = image / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    return image

# دالة لتحميل ومعالجة الصورة
def load_and_preprocess_image(image_path, target_size=(300, 300)):
    try:
        # تحميل الصورة
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image at {image_path}")

        # تغيير حجم الصورة إلى 300x300 (حجم الإدخال المتوقع للنموذج)
        image = cv2.resize(image, target_size)

        # تطبيق المعالجة المسبقة
        image = preprocess_image(image)

        # إضافة بُعد الدفعة (batch dimension)
        image = np.expand_dims(image, axis=0)  # Shape: (1, 300, 300, 3)
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise

# تحميل ومعالجة الصورة
try:
    image = load_and_preprocess_image(image_path, target_size=(300, 300))
except Exception as e:
    print(f"Error loading and preprocessing image: {e}")
    raise

# عمل التنبؤ
try:
    predictions = model.predict(image, verbose=0)
except Exception as e:
    print(f"Error during prediction: {e}")
    raise

# الحصول على الفئة المتوقعة واحتمالات كل فئة
predicted_class = np.argmax(predictions, axis=1)[0]
probabilities = predictions[0]

# تعيين أسماء الفئات (تم تصحيح الخطأ الإملائي في 'NORMAL')
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# التحقق من أن عدد الفئات يتطابق مع مخرجات النموذج
if len(class_names) != predictions.shape[1]:
    raise ValueError(f"Number of class names ({len(class_names)}) does not match model output ({predictions.shape[1]})")

# عرض النتيجة
print(f"\nPredicted Class: {class_names[predicted_class]}")
print("Probabilities for each class:")
for i, prob in enumerate(probabilities):
    print(f"{class_names[i]}: {prob:.4f}")


# In[ ]:


import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

# مسارات ملف النموذج وملف الصورة في Kaggle
# استبدلي هذه المسارات حسب موقع ملفاتكِ في Kaggle
model_path = '/kaggle/working/my_model3.h5'  # مسار ملف النموذج
image_path = '/kaggle/input/normal-1/test_NORMAL-1081406-1.jpeg'  # مسار الصورة

# التحقق من وجود ملف النموذج
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}. Please check the path.")

# التحقق من وجود ملف الصورة
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image file not found at {image_path}. Please check the path.")

# تحميل النموذج
try:
    model = load_model(model_path)
    print("Model loaded successfully!")
    print("Model input shape:", model.input_shape)  # للتحقق من حجم الإدخال المتوقع
except Exception as e:
    print(f"Error loading model: {e}")
    raise

# دالة معالجة الصور (نفس الدالة المستخدمة أثناء التدريب)
def preprocess_image(image):
    # التأكد من أن الصورة بصيغة RGB
    if image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unexpected image channels: {image.shape[-1]}")

    # تطبيع الصورة
    image = image / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    return image

# دالة لتحميل ومعالجة الصورة
def load_and_preprocess_image(image_path, target_size=(300, 300)):
    try:
        # تحميل الصورة
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image at {image_path}")

        # تغيير حجم الصورة إلى 300x300 (حجم الإدخال المتوقع للنموذج)
        image = cv2.resize(image, target_size)

        # تطبيق المعالجة المسبقة
        image = preprocess_image(image)

        # إضافة بُعد الدفعة (batch dimension)
        image = np.expand_dims(image, axis=0)  # Shape: (1, 300, 300, 3)
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise

# تحميل ومعالجة الصورة
try:
    image = load_and_preprocess_image(image_path, target_size=(300, 300))
except Exception as e:
    print(f"Error loading and preprocessing image: {e}")
    raise

# عمل التنبؤ
try:
    predictions = model.predict(image, verbose=0)
except Exception as e:
    print(f"Error during prediction: {e}")
    raise

# الحصول على الفئة المتوقعة واحتمالات كل فئة
predicted_class = np.argmax(predictions, axis=1)[0]
probabilities = predictions[0]

# تعيين أسماء الفئات (تم تصحيح الخطأ الإملائي في 'NORMAL')
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# التحقق من أن عدد الفئات يتطابق مع مخرجات النموذج
if len(class_names) != predictions.shape[1]:
    raise ValueError(f"Number of class names ({len(class_names)}) does not match model output ({predictions.shape[1]})")

# عرض النتيجة
print(f"\nPredicted Class: {class_names[predicted_class]}")
print("Probabilities for each class:")
for i, prob in enumerate(probabilities):
    print(f"{class_names[i]}: {prob:.4f}")


# In[ ]:


import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

# مسارات ملف النموذج وملف الصورة في Kaggle
# استبدلي هذه المسارات حسب موقع ملفاتكِ في Kaggle
model_path = '/kaggle/working/my_model3.h5'  # مسار ملف النموذج
image_path = '/kaggle/input/dmee-1/DME_1.jpg'  # مسار الصورة

# التحقق من وجود ملف النموذج
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}. Please check the path.")

# التحقق من وجود ملف الصورة
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image file not found at {image_path}. Please check the path.")

# تحميل النموذج
try:
    model = load_model(model_path)
    print("Model loaded successfully!")
    print("Model input shape:", model.input_shape)  # للتحقق من حجم الإدخال المتوقع
except Exception as e:
    print(f"Error loading model: {e}")
    raise

# دالة معالجة الصور (نفس الدالة المستخدمة أثناء التدريب)
def preprocess_image(image):
    # التأكد من أن الصورة بصيغة RGB
    if image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unexpected image channels: {image.shape[-1]}")

    # تطبيع الصورة
    image = image / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    return image

# دالة لتحميل ومعالجة الصورة
def load_and_preprocess_image(image_path, target_size=(300, 300)):
    try:
        # تحميل الصورة
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image at {image_path}")

        # تغيير حجم الصورة إلى 300x300 (حجم الإدخال المتوقع للنموذج)
        image = cv2.resize(image, target_size)

        # تطبيق المعالجة المسبقة
        image = preprocess_image(image)

        # إضافة بُعد الدفعة (batch dimension)
        image = np.expand_dims(image, axis=0)  # Shape: (1, 300, 300, 3)
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise

# تحميل ومعالجة الصورة
try:
    image = load_and_preprocess_image(image_path, target_size=(300, 300))
except Exception as e:
    print(f"Error loading and preprocessing image: {e}")
    raise

# عمل التنبؤ
try:
    predictions = model.predict(image, verbose=0)
except Exception as e:
    print(f"Error during prediction: {e}")
    raise

# الحصول على الفئة المتوقعة واحتمالات كل فئة
predicted_class = np.argmax(predictions, axis=1)[0]
probabilities = predictions[0]

# تعيين أسماء الفئات (تم تصحيح الخطأ الإملائي في 'NORMAL')
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# التحقق من أن عدد الفئات يتطابق مع مخرجات النموذج
if len(class_names) != predictions.shape[1]:
    raise ValueError(f"Number of class names ({len(class_names)}) does not match model output ({predictions.shape[1]})")

# عرض النتيجة
print(f"\nPredicted Class: {class_names[predicted_class]}")
print("Probabilities for each class:")
for i, prob in enumerate(probabilities):
    print(f"{class_names[i]}: {prob:.4f}")


# In[ ]:


import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

# مسارات ملف النموذج وملف الصورة في Kaggle
# استبدلي هذه المسارات حسب موقع ملفاتكِ في Kaggle
model_path = '/kaggle/working/my_model3.h5'  # مسار ملف النموذج
image_path = '/kaggle/input/drus-12/train_DRUSEN-9894035-12.jpeg'  # مسار الصورة

# التحقق من وجود ملف النموذج
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}. Please check the path.")

# التحقق من وجود ملف الصورة
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image file not found at {image_path}. Please check the path.")

# تحميل النموذج
try:
    model = load_model(model_path)
    print("Model loaded successfully!")
    print("Model input shape:", model.input_shape)  # للتحقق من حجم الإدخال المتوقع
except Exception as e:
    print(f"Error loading model: {e}")
    raise

# دالة معالجة الصور (نفس الدالة المستخدمة أثناء التدريب)
def preprocess_image(image):
    # التأكد من أن الصورة بصيغة RGB
    if image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unexpected image channels: {image.shape[-1]}")

    # تطبيع الصورة
    image = image / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    return image

# دالة لتحميل ومعالجة الصورة
def load_and_preprocess_image(image_path, target_size=(300, 300)):
    try:
        # تحميل الصورة
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image at {image_path}")

        # تغيير حجم الصورة إلى 300x300 (حجم الإدخال المتوقع للنموذج)
        image = cv2.resize(image, target_size)

        # تطبيق المعالجة المسبقة
        image = preprocess_image(image)

        # إضافة بُعد الدفعة (batch dimension)
        image = np.expand_dims(image, axis=0)  # Shape: (1, 300, 300, 3)
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise

# تحميل ومعالجة الصورة
try:
    image = load_and_preprocess_image(image_path, target_size=(300, 300))
except Exception as e:
    print(f"Error loading and preprocessing image: {e}")
    raise

# عمل التنبؤ
try:
    predictions = model.predict(image, verbose=0)
except Exception as e:
    print(f"Error during prediction: {e}")
    raise

# الحصول على الفئة المتوقعة واحتمالات كل فئة
predicted_class = np.argmax(predictions, axis=1)[0]
probabilities = predictions[0]

# تعيين أسماء الفئات (تم تصحيح الخطأ الإملائي في 'NORMAL')
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# التحقق من أن عدد الفئات يتطابق مع مخرجات النموذج
if len(class_names) != predictions.shape[1]:
    raise ValueError(f"Number of class names ({len(class_names)}) does not match model output ({predictions.shape[1]})")

# عرض النتيجة
print(f"\nPredicted Class: {class_names[predicted_class]}")
print("Probabilities for each class:")
for i, prob in enumerate(probabilities):
    print(f"{class_names[i]}: {prob:.4f}")

