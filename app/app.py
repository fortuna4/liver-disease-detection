import streamlit as st
import numpy as np
import tensorflow as tf
import joblib


# ==================== ЗАГРУЗКА МОДЕЛИ И ПРЕОБРАЗОВАТЕЛЕЙ ====================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('liver_model.h5')


@st.cache_resource
def load_scaler():
    return joblib.load('scaler.save')


@st.cache_resource
def load_gender_encoder():
    return joblib.load('gender_encoder.save')


model = load_model()
scaler = load_scaler()
gender_encoder = load_gender_encoder()

# ==================== НАСТРОЙКА СТРАНИЦЫ ====================
st.set_page_config(page_title="Диагностика заболеваний печени", page_icon="🩺")
st.title("🩺 Диагностика заболеваний печени")
st.write("Введите клинические показатели пациента:")

# ==================== ИНТЕРФЕЙС ВВОДА ====================

### 1. Личные данные
st.subheader("📋 Личные данные")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Возраст (лет)", min_value=1, max_value=100, value=45, step=1)
with col2:
    gender = st.radio("Пол", options=["Male", "Female"], horizontal=True)
    # Преобразуем в число (Male=1, Female=0) — так учился encoder
    gender_val = 1 if gender == "Male" else 0

### 2. Анализы крови
st.subheader("🧪 Анализы крови")

col1, col2 = st.columns(2)
with col1:
    total_bilirubin = st.number_input("Общий билирубин", min_value=0.1, max_value=100.0, value=1.0, step=0.1,
                                      format="%.1f")
    direct_bilirubin = st.number_input("Прямой билирубин", min_value=0.1, max_value=50.0, value=0.3, step=0.1,
                                       format="%.1f")
    alkaline_phosphotase = st.number_input("Щелочная фосфатаза", min_value=10, max_value=2500, value=200, step=1)
    alamine = st.number_input("АЛТ (аланинаминотрансфераза)", min_value=1, max_value=2000, value=30, step=1)

with col2:
    aspartate = st.number_input("АСТ (аспартатаминотрансфераза)", min_value=1, max_value=5000, value=35, step=1)
    total_proteins = st.number_input("Общий белок", min_value=1.0, max_value=10.0, value=6.5, step=0.1, format="%.1f")
    albumin = st.number_input("Альбумин", min_value=0.5, max_value=6.0, value=3.5, step=0.1, format="%.1f")
    albumin_ratio = st.number_input("Соотношение альбумин/глобулин", min_value=0.1, max_value=3.0, value=1.0, step=0.1,
                                    format="%.1f")

# ==================== ПРЕДСКАЗАНИЕ ====================
if st.button("🩺 Оценить риск"):
    # Формируем массив признаков в том же порядке, что при обучении
    features = np.array([[
        age,
        gender_val,
        total_bilirubin,
        direct_bilirubin,
        alkaline_phosphotase,
        alamine,
        aspartate,
        total_proteins,
        albumin,
        albumin_ratio
    ]])

    # Масштабируем
    features_scaled = scaler.transform(features)

    # Предсказание
    prob = model.predict(features_scaled)[0][0]

    # Результат
    st.subheader("📊 Результат:")
    if prob >= 0.5:
        st.error(f"🔴 **Высокий риск** заболевания печени")
        st.markdown(f"Вероятность наличия заболевания: **{prob*100:.1f}%**")
        st.warning("⚠️ Рекомендуется обратиться к гепатологу для детального обследования.")
    else:
        st.success(f"🟢 **Низкий риск** заболевания печени")
        st.markdown(f"Вероятность наличия заболевания: **{prob*100:.1f}%**")
        st.info("✅ Патологические изменения не обнаружены или незначительны.")

    st.caption("Данный результат не является медицинским диагнозом. Окончательное решение должен принимать специалист.")

# ==================== ОТЛАДКА (можно убрать) ====================
with st.expander("🔍 Показать введённые значения (для разработчика)"):
    st.write({
        "Age": age,
        "Gender": gender,
        "Total_Bilirubin": total_bilirubin,
        "Direct_Bilirubin": direct_bilirubin,
        "Alkaline_Phosphotase": alkaline_phosphotase,
        "Alamine_Aminotransferase": alamine,
        "Aspartate_Aminotransferase": aspartate,
        "Total_Proteins": total_proteins,
        "Albumin": albumin,
        "Albumin_and_Globulin_Ratio": albumin_ratio
    })