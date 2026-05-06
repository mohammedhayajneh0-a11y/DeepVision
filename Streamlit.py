#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('wget -q https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz')
get_ipython().system('tar -xvzf ngrok-v3-stable-linux-amd64.tgz')


# In[ ]:


get_ipython().system('npm install -g localtunnel')


# In[ ]:


get_ipython().system('fuser -k 8501/tcp || true')
get_ipython().system('streamlit run app.py &> /dev/null &')


# In[ ]:


get_ipython().system('pip install streamlit')
get_ipython().system('pip install pyngrok')
get_ipython().system('pip install gdown')


# In[ ]:


get_ipython().system('pip install streamlit pyngrok gdown')


# In[ ]:


from pyngrok import conf, ngrok

# ضع التوكن هنا
conf.get_default().auth_token = "2xKCuK91xTZL7Y75YJva2TEDHql_3iTyqEu4cxPsq1QPckP9W"


# In[ ]:


get_ipython().system('pip install -q streamlit tensorflow numpy Pillow pyngrok')


# In[ ]:


import gdown
import os

# 📌 الـ file ID من الرابط الجديد
file_id = "1whKmzdoQBpTqNmjEDG-Soq2siEsKtC0O"  # الـ file_id الجديد
model_path = "my_model.h5"  # الاسم اللي اخترته

# ✅ إذا الملف مش موجود، نزليه
if not os.path.exists(model_path):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, model_path, quiet=False)


# In[ ]:


pip install gdown


# In[ ]:


# تثبيت المكتبات المطلوبة (للتأكد من وجودها في بيئة Colab)
get_ipython().system('pip install -q streamlit tensorflow numpy Pillow pyngrok')

# كتابة ملف app.py لتطبيق Streamlit
get_ipython().run_line_magic('%writefile', 'app.py')
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# تحميل النموذج المدرب
@st.cache_resource
def load_model():
    # استبدلي المسار بمسار النموذج المدرب الخاص بك
    model = tf.keras.models.load_model('/content/my_model.h5')
    return model

model = load_model()

# معالجة الصورة المدخلة
def preprocess_image(image, target_size=(300, 300)):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)  # تغيير الحجم إلى 300x300 (حجم مدخل النماذج التي استخدمتِها)
    image = np.array(image) / 255.0  # تطبيع القيم إلى [0, 1]
    mean = np.array([0.485, 0.456, 0.406])  # معايير ImageNet
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # تطبيع بمعايير ImageNet
    image = np.expand_dims(image, axis=0)  # إضافة بُعد الدفعة
    return image

# قائمة الفئات (فئات مشروعك)
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# واجهة Streamlit
st.title("تشخيص أمراض الشبكية باستخدام صور OCT")
st.write("قم برفع صورة OCT لتشخيص الحالة (CNV، DME، DRUSEN، أو NORMAL).")

uploaded_file = st.file_uploader("رفع صورة OCT", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # عرض الصورة المدخلة
    image = Image.open(uploaded_file)
    st.image(image, caption="صورة OCT المدخلة", use_column_width=True)

    # معالجة الصورة وتصنيفها
    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # عرض النتيجة
    st.write(f"**الحالة المشخصة:** {predicted_class}")
    st.write(f"**نسبة الثقة:** {confidence:.2f}%")

# تشغيل Streamlit مع ngrok
from pyngrok import ngrok

# إنهاء أي جلسات ngrok سابقة (للتأكد من عدم وجود تعارض)
get_ipython().system('pkill ngrok')

# أدخل توكن ngrok الخاص بك
get_ipython().system('ngrok authtoken 2xKCuK91xTZL7Y75YJva2TEDHql_3iTyqEu4cxPsq1QPckP9W')

# تشغيل التطبيق
get_ipython().system('streamlit run /content/app.py &>/content/logs.txt &')

# إنشاء رابط عام باستخدام ngrok
public_url = ngrok.connect(8501, options={"bind_tls": True})
print("الرابط العام للتطبيق:", public_url)


# In[ ]:


# إنشاء رابط عام باستخدام ngrok
# public_url = ngrok.connect(8501, options={"bind_tls": True}) # Original line causing error
public_url = ngrok.connect(8501, bind_tls=True) # Pass bind_tls directly
print("الرابط العام للتطبيق:", public_url)


# In[ ]:


# تثبيت المكتبات المطلوبة (للتأكد من وجودها في بيئة Colab)
get_ipython().system('pip install -q streamlit tensorflow numpy Pillow pyngrok')

# كتابة ملف app.py باستخدام Python بدلاً من %%writefile
with open("app.py", "w") as f:
    f.write('''
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# تحميل النموذج المدرب
@st.cache_resource
def load_model():
    # استبدلي المسار بمسار النموذج المدرب الخاص بك
    model = tf.keras.models.load_model('/content/my_model.h5')
    return model

model = load_model()

# معالجة الصورة المدخلة
def preprocess_image(image, target_size=(300, 300)):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)  # تغيير الحجم إلى 300x300 (حجم مدخل النماذج التي استخدمتِها)
    image = np.array(image) / 255.0  # تطبيع القيم إلى [0, 1]
    mean = np.array([0.485, 0.456, 0.406])  # معايير ImageNet
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # تطبيع بمعايير ImageNet
    image = np.expand_dims(image, axis=0)  # إضافة بُعد الدفعة
    return image

# قائمة الفئات (فئات مشروعك)
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# واجهة Streamlit
st.title("تشخيص أمراض الشبكية باستخدام صور OCT")
st.write("قم برفع صورة OCT لتشخيص الحالة (CNV، DME، DRUSEN، أو NORMAL).")

uploaded_file = st.file_uploader("رفع صورة OCT", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # عرض الصورة المدخلة
    image = Image.open(uploaded_file)
    st.image(image, caption="صورة OCT المدخلة", use_column_width=True)

    # معالجة الصورة وتصنيفها
    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # عرض النتيجة
    st.write(f"**الحالة المشخصة:** {predicted_class}")
    st.write(f"**نسبة الثقة:** {confidence:.2f}%")
''')

# تشغيل Streamlit مع ngrok
from pyngrok import ngrok

# إنهاء أي جلسات ngrok سابقة (للتأكد من عدم وجود تعارض)
get_ipython().system('pkill ngrok')

# أدخل توكن ngrok الخاص بك
get_ipython().system('ngrok authtoken 2xKCuK91xTZL7Y75YJva2TEDHql_3iTyqEu4cxPsq1QPckP9W')

# تشغيل التطبيق
get_ipython().system('streamlit run /content/app.py &>/content/logs.txt &')


# In[ ]:


# إنشاء رابط عام باستخدام ngrok
# public_url = ngrok.connect(8501, options={"bind_tls": True}) # Original line causing error
public_url = ngrok.connect(8501, bind_tls=True) # Pass bind_tls directly
print("الرابط العام للتطبيق:", public_url)


# In[ ]:


# تثبيت المكتبات المطلوبة (للتأكد من وجودها في بيئة Colab)
get_ipython().system('pip install -q streamlit tensorflow numpy Pillow pyngrok')

# كتابة ملف app.py باستخدام Python
with open("app.py", "w") as f:
    f.write('''
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# تحميل النموذج المدرب
@st.cache_resource
def load_model():
    # استبدلي المسار بمسار النموذج المدرب الخاص بك
    model = tf.keras.models.load_model('/content/my_model.h5')
    return model

model = load_model()

# التحقق مما إذا كانت الصورة صورة OCT بناءً على نسبة الأبعاد
def is_oct_image(image):
    width, height = image.size
    aspect_ratio = width / height  # نسبة العرض إلى الارتفاع
    # صور OCT عادةً تكون مستطيلة أفقيًا، نسبة العرض إلى الارتفاع تتراوح بين 1.5 و4
    return 1.5 <= aspect_ratio <= 4

# معالجة الصورة المدخلة
def preprocess_image(image, target_size=(300, 300)):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)  # تغيير الحجم إلى 300x300
    image = np.array(image) / 255.0  # تطبيع القيم إلى [0, 1]
    mean = np.array([0.485, 0.456, 0.406])  # معايير ImageNet
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # تطبيع بمعايير ImageNet
    image = np.expand_dims(image, axis=0)  # إضافة بُعد الدفعة
    return image

# قائمة الفئات (فئات مشروعك)
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

# واجهة Streamlit
st.title("تشخيص أمراض الشبكية باستخدام صور OCT")
st.write("قم برفع صورة OCT لتشخيص الحالة (CNV، DME، DRUSEN، أو NORMAL).")

uploaded_file = st.file_uploader("رفع صورة OCT", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # فتح الصورة
        image = Image.open(uploaded_file)

        # التحقق مما إذا كانت الصورة صورة OCT
        if not is_oct_image(image):
            st.error("لا يمكن تحميل هذه الصورة. يرجى رفع صورة OCT بأبعاد مناسبة.")
        else:
            # عرض الصورة المدخلة
            st.image(image, caption="صورة OCT المدخلة", use_column_width=True)

            # معالجة الصورة وتصنيفها
            processed_image = preprocess_image(image)
            prediction = model.predict(processed_image)
            predicted_class = class_names[np.argmax(prediction)]
            confidence = np.max(prediction) * 100

            # عرض النتيجة
            st.write(f"**الحالة المشخصة:** {predicted_class}")
            st.write(f"**نسبة الثقة:** {confidence:.2f}%")
    except Exception as e:
        st.error(f"خطأ أثناء معالجة الصورة: {str(e)}")
''')

# تشغيل Streamlit مع ngrok
from pyngrok import ngrok

# إنهاء أي جلسات ngrok سابقة
ngrok.kill()

# تحديد التوكن وتفعيله برمجيًا
ngrok_token = "2xKCuK91xTZL7Y75YJva2TEDHql_3iTyqEu4cxPsq1QPckP9W"
ngrok.set_auth_token(ngrok_token)

# تشغيل التطبيق
get_ipython().system('streamlit run /content/app.py &>/content/logs.txt &')



# In[ ]:


# إنشاء رابط عام باستخدام ngrok
# public_url = ngrok.connect(8501, options={"bind_tls": True}) # Original line causing error
public_url = ngrok.connect(8501, bind_tls=True) # Pass bind_tls directly
print("الرابط العام للتطبيق:", public_url)


# In[ ]:


# تثبيت المكتبات المطلوبة
get_ipython().system('pip install -q streamlit tensorflow numpy Pillow pyngrok pandas gdown')

# كتابة ملف app.py
with open("app.py", "w") as f:
    f.write('''
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
import pandas as pd

# إعدادات الواجهة
st.set_page_config(page_title="Eye Diagnosis System", layout="centered")

st.markdown("""
<style>
body {
    background: linear-gradient(to right, #0072ff, #00c6ff);
    color: white;
}
.sidebar .sidebar-content {
    background: #003973;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# مسارات الملفات
DOCTORS_DB_PATH = "doctors.json"
PATIENTS_DB_PATH = "patients.json"
MODEL_PATH = "my_model.h5"

# تحميل النموذج
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None

model = load_model()
if model is None:
    st.stop()

# إنشاء ملفات قاعدة البيانات إذا لم تكن موجودة
if not os.path.exists(DOCTORS_DB_PATH):
    with open(DOCTORS_DB_PATH, 'w') as f:
        json.dump({}, f)

if not os.path.exists(PATIENTS_DB_PATH):
    with open(PATIENTS_DB_PATH, 'w') as f:
        json.dump([], f)

# تحميل قاعدة بيانات الأطباء
def load_users():
    with open(DOCTORS_DB_PATH, 'r') as f:
        return json.load(f)

# حفظ قاعدة بيانات الأطباء
def save_users(users):
    with open(DOCTORS_DB_PATH, 'w') as f:
        json.dump(users, f)

# تحميل قاعدة بيانات المرضى
def load_patients():
    with open(PATIENTS_DB_PATH, 'r') as f:
        return json.load(f)

# حفظ قاعدة بيانات المرضى
def save_patients(patients):
    with open(PATIENTS_DB_PATH, 'w') as f:
        json.dump(patients, f)

# التحقق مما إذا كانت الصورة صورة OCT صالحة
def is_valid_oct_image(image):
    try:
        img = Image.open(image)
        width, height = img.size
        aspect_ratio = width / height
        # صور OCT عادةً مستطيلة أفقيًا، نسبة 1.5 إلى 4
        if not (1.5 <= aspect_ratio <= 4):
            return False
        # التحقق من أن الصورة Gray أو RGB مع قنوات متطابقة
        img_array = np.array(img)
        if len(img_array.shape) == 2:  # Gray scale
            return True
        elif len(img_array.shape) == 3 and img_array.shape[2] == 3:  # RGB
            return np.all(img_array[:, :, 0] == img_array[:, :, 1]) and np.all(img_array[:, :, 1] == img_array[:, :, 2])
        return False
    except Exception as e:
        st.error(f"Error validating image: {str(e)}")
        return False

# معالجة الصورة المدخلة
def preprocess_image(image):
    try:
        img = Image.open(image)
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize((300, 300))  # تغيير الحجم إلى 300x300
        img_array = np.array(img) / 255.0  # تطبيع القيم إلى [0, 1]
        mean = np.array([0.485, 0.456, 0.406])  # معايير ImageNet
        std = np.array([0.229, 0.224, 0.225])
        img_array = (img_array - mean) / std  # تطبيع بمعايير ImageNet
        img_array = np.expand_dims(img_array, axis=0)  # إضافة بُعد الدفعة
        return img_array
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None

# شاشة الدخول
def login_screen():
    st.title("🔐 Doctor Login")
    users = load_users()
    menu = ["Login", "Register"]
    choice = st.sidebar.selectbox("Choose", menu)

    if choice == "Login":
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if username in users and users[username] == password:
                st.success(f"Welcome Dr. {username}!")
                st.session_state.logged_in = True
                st.session_state.username = username
                st.experimental_rerun()
            else:
                st.error("Invalid credentials.")
    elif choice == "Register":
        new_user = st.text_input("New Username")
        new_pass = st.text_input("New Password", type="password")
        if st.button("Register"):
            if new_user in users:
                st.warning("Username already exists.")
            else:
                users[new_user] = new_pass
                save_users(users)
                st.success("Account created.")
                st.session_state.logged_in = True
                st.session_state.username = new_user
                st.experimental_rerun()

# لوحة التحكم
def dashboard():
    st.sidebar.title("📋 Dashboard")
    page = st.sidebar.radio("Choose an option:", ["Add Patient", "View Patients"])

    if page == "Add Patient":
        st.header("➕ Add New Patient")
        name = st.text_input("Patient Name")
        age = st.number_input("Age", min_value=0, step=1)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        phone = st.text_input("Phone Number")
        image = st.file_uploader("Upload OCT Image", type=["jpg", "jpeg", "png"])

        if st.button("Submit"):
            if name and phone and image:
                if not is_valid_oct_image(image):
                    st.error("❌ Invalid image. Please upload a valid OCT image.")
                    return
                img_array = preprocess_image(image)
                if img_array is None:
                    return
                prediction = model.predict(img_array)
                predicted_class = ['CNV', 'DME', 'DRUSEN', 'NORMAL'][np.argmax(prediction)]
                confidence = np.max(prediction) * 100

                patient = {
                    "name": name,
                    "age": age,
                    "gender": gender,
                    "phone": phone,
                    "diagnosis": predicted_class,
                    "confidence": f"{confidence:.2f}%"
                }

                patients = load_patients()
                patients.append(patient)
                save_patients(patients)
                st.success(f"Diagnosis: {predicted_class} ({confidence:.2f}%)")
            else:
                st.warning("Please complete all fields and upload an image.")

    elif page == "View Patients":
        st.header("🧾 Patients Records")
        patients = load_patients()
        if patients:
            df = pd.DataFrame(patients)
            st.dataframe(df)
        else:
            st.info("No patient records found.")

# الوظيفة الرئيسية
def main():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if not st.session_state.logged_in:
        login_screen()
    else:
        dashboard()

if __name__ == '__main__':
    main()
''')

# تحميل النموذج من Google Drive
import gdown
import os

# 📌 الـ file ID من الرابط الجديد
file_id = "1whKmzdoQBpTqNmjEDG-Soq2siEsKtC0O"  # الـ file_id الجديد
model_path = "my_model.h5"  # الاسم اللي اخترته
if not os.path.exists(model_path):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, model_path, quiet=False)

# إضافة تأخير للتأكد من أن Streamlit بدأ التشغيل
import time
time.sleep(2)

# تشغيل Streamlit مع ngrok
from pyngrok import ngrok

# إنهاء جلسات ngrok السابقة
ngrok.kill()

# تفعيل التوكن
ngrok_token = "2xKCuK91xTZL7Y75YJva2TEDHql_3iTyqEu4cxPsq1QPckP9W"
ngrok.set_auth_token(ngrok_token)

# تشغيل التطبيق
get_ipython().system('streamlit run /content/app.py &>/content/logs.txt &')

# إضافة تأخير إضافي للتأكد من بدء Streamlit
time.sleep(10)



# In[ ]:


# إنشاء رابط عام باستخدام ngrok
# public_url = ngrok.connect(8501, options={"bind_tls": True}) # Original line causing error
# public_url = ngrok.connect(8501, bind_tls=True) # Pass bind_tls directly - This worked previously, but the last attempt failed
# public_url = ngrok.connect(8501, "http://localhost:8501", options={"bind_tls": True}) # Original line causing error
# public_url = ngrok.connect(8501, proto="http", options={"bind_tls": True}) # Specify protocol and pass options - This caused the error
public_url = ngrok.connect(8501, proto="http", bind_tls=True) # Correct: Specify protocol and pass bind_tls directly
print("الرابط العام للتطبيق:", public_url)


# In[ ]:


# تثبيت المكتبات المطلوبة
get_ipython().system('pip install -q streamlit tensorflow numpy Pillow pyngrok pandas gdown')

# كتابة ملف app.py
with open("app.py", "w") as f:
    f.write('''
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
import pandas as pd

# إعدادات الواجهة
st.set_page_config(page_title="Eye Diagnosis System", layout="centered")

st.markdown("""
<style>
body {
    background: linear-gradient(to right, #0072ff, #00c6ff);
    color: white;
}
.sidebar .sidebar-content {
    background: #003973;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# مسارات الملفات
DOCTORS_DB_PATH = "doctors.json"
PATIENTS_DB_PATH = "patients.json"
MODEL_PATH = "my_model.h5"

# تحميل النموذج
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None

model = load_model()
if model is None:
    st.stop()

# إنشاء ملفات قاعدة البيانات إذا لم تكن موجودة
if not os.path.exists(DOCTORS_DB_PATH):
    with open(DOCTORS_DB_PATH, 'w') as f:
        json.dump({}, f)

if not os.path.exists(PATIENTS_DB_PATH):
    with open(PATIENTS_DB_PATH, 'w') as f:
        json.dump([], f)

# تحميل قاعدة بيانات الأطباء
def load_users():
    with open(DOCTORS_DB_PATH, 'r') as f:
        return json.load(f)

# حفظ قاعدة بيانات الأطباء
def save_users(users):
    with open(DOCTORS_DB_PATH, 'w') as f:
        json.dump(users, f)

# تحميل قاعدة بيانات المرضى
def load_patients():
    with open(PATIENTS_DB_PATH, 'r') as f:
        return json.load(f)

# حفظ قاعدة بيانات المرضى
def save_patients(patients):
    with open(PATIENTS_DB_PATH, 'w') as f:
        json.dump(patients, f)

# التحقق مما إذا كانت الصورة صورة OCT صالحة
def is_valid_oct_image(image):
    try:
        img = Image.open(image)
        width, height = img.size
        aspect_ratio = width / height
        if not (1 <= aspect_ratio <= 5):
            st.error(f"Aspect ratio {aspect_ratio:.2f} is out of range (1 to 5).")
            return False
        img_array = np.array(img)
        if len(img_array.shape) == 2:  # Gray scale
            return True
        elif len(img_array.shape) == 3 and img_array.shape[2] in [1, 3]:  # Accept both single channel and RGB
            return True
        st.error(f"Image shape {img_array.shape} is not supported.")
        return False
    except Exception as e:
        st.error(f"Error validating image: {str(e)}")
        return False

# معالجة الصورة المدخلة
def preprocess_image(image):
    try:
        img = Image.open(image)
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize((300, 300))
        img_array = np.array(img) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_array = (img_array - mean) / std
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None

# شاشة الدخول
def login_screen():
    st.title("🔐 Doctor Login")
    users = load_users()
    menu = ["Login", "Register"]
    choice = st.sidebar.selectbox("Choose", menu)

    if choice == "Login":
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if username in users and users[username] == password:
                st.success(f"Welcome Dr. {username}!")
                st.session_state.logged_in = True
                st.session_state.username = username
                st.experimental_rerun()
            else:
                st.error("Invalid credentials.")
    elif choice == "Register":
        new_user = st.text_input("New Username")
        new_pass = st.text_input("New Password", type="password")
        if st.button("Register"):
            if new_user in users:
                st.warning("Username already exists.")
            else:
                users[new_user] = new_pass
                save_users(users)
                st.success("Account created.")
                st.session_state.logged_in = True
                st.session_state.username = new_user
                st.experimental_rerun()

# لوحة التحكم
def dashboard():
    st.sidebar.title("📋 Dashboard")
    page = st.sidebar.radio("Choose an option:", ["Add Patient", "View Patients"])

    if page == "Add Patient":
        st.header("➕ Add New Patient")
        name = st.text_input("Patient Name")
        age = st.number_input("Age", min_value=0, step=1)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        phone = st.text_input("Phone Number")
        image = st.file_uploader("Upload OCT Image", type=["jpg", "jpeg", "png"])

        if st.button("Submit"):
            if not name:
                st.warning("Please enter the patient's name.")
                return
            if not phone:
                st.warning("Please enter the patient's phone number.")
                return
            if not image:
                st.warning("Please upload an OCT image.")
                return
            if not is_valid_oct_image(image):
                st.error("❌ Invalid image. Please upload a valid OCT image.")
                return
            img_array = preprocess_image(image)
            if img_array is None:
                st.error("Failed to preprocess the image.")
                return
            prediction = model.predict(img_array)
            predicted_class = ['CNV', 'DME', 'DRUSEN', 'NORMAL'][np.argmax(prediction)]
            confidence = np.max(prediction) * 100

            patient = {
                "name": name,
                "age": age,
                "gender": gender,
                "phone": phone,
                "diagnosis": predicted_class,
                "confidence": f"{confidence:.2f}%"
            }

            patients = load_patients()
            patients.append(patient)
            save_patients(patients)
            st.success(f"Diagnosis: {predicted_class} ({confidence:.2f}%)")

    elif page == "View Patients":
        st.header("🧾 Patients Records")
        patients = load_patients()
        if patients:
            df = pd.DataFrame(patients)
            st.dataframe(df)
        else:
            st.info("No patient records found.")

# الوظيفة الرئيسية
def main():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if not st.session_state.logged_in:
        login_screen()
    else:
        dashboard()

if __name__ == '__main__':
    main()
''')

# تحميل النموذج من Google Drive
import gdown
import os

file_id = "1whKmzdoQBpTqNmjEDG-Soq2siEsKtC0O"
model_path = "my_model.h5"
if not os.path.exists(model_path):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, model_path, quiet=False)

# إضافة تأخير للتأكد من أن Streamlit بدأ التشغيل
import time
time.sleep(2)

# تشغيل Streamlit مع ngrok
from pyngrok import ngrok

# إنهاء جلسات ngrok السابقة
ngrok.kill()

# تفعيل التوكن
ngrok_token = "2xKCuK91xTZL7Y75YJva2TEDHql_3iTyqEu4cxPsq1QPckP9W"
ngrok.set_auth_token(ngrok_token)

# تشغيل التطبيق
get_ipython().system('streamlit run /content/app.py &>/content/logs.txt &')

# إضافة تأخير إضافي للتأكد من بدء Streamlit
time.sleep(10)

# إنشاء رابط عام
public_url = ngrok.connect(8501, proto="http", bind_tls=True)
print("الرابط العام للتطبيق:", public_url)

