# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

# Путь
MODEL_PATH = 'models/stroke_prediction_model_v2.pkl'

# Категориальные признаки
CAT_COLS = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

# Бинарные признаки 
RISK_FACTORS = [
    'is_senior', 'hypertension', 'heart_disease',
    'high_glucose', 'is_smoker', 'working_high_risk'
]

# Преобразование Да/Нет → 1/0 (универсальное)
def yes_no_to_int(value):
    """Преобразует Да/Yes/1 → 1, Нет/No/0 → 0, иначе None"""
    if not value:
        return None
    value = str(value).strip()
    if value in ['Да', 'Yes', '1', 'да', 'yes']:
        return 1
    elif value in ['Нет', 'No', '0', 'нет', 'no']:
        return 0
    else:
        return None

# Проверка (валидация) ввода
def validate_input(data):
    errors = []

    # Возраст
    try:
        age = float(data['age'])
        if not (0 <= age <= 120):
            errors.append('Возраст должен быть от 0 до 120.')
    except:
        errors.append('Некорректный возраст.')

    # ИМТ
    try:
        bmi = float(data['bmi'])
        if not (10 <= bmi <= 100):
            errors.append('BMI должен быть от 10 до 100.')
    except:
        errors.append('Некорректный BMI.')

    # Глюкоза
    try:
        glucose = float(data['avg_glucose_level'])
        if not (50 <= glucose <= 300):
            errors.append('Глюкоза должна быть от 50 до 300.')
    except:
        errors.append('Некорректная глюкоза.')

    # Категории
    if data['gender'] not in ['Male', 'Female']:
        errors.append('Пол: Male или Female.')
    if data['ever_married'] not in ['Yes', 'No']:
        errors.append('Был в браке: Yes или No.')
    if data['Residence_type'] not in ['Urban', 'Rural']:
        errors.append('Место жительства: Urban или Rural.')
    if data['work_type'] not in ['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked']:
        errors.append('Неверный тип работы.')
    if data['smoking_status'] not in ['never smoked', 'formerly smoked', 'smokes', 'Unknown']:
        errors.append('Статус курения: never, formerly, smokes, Unknown.')

    # Гипертония и болезни сердца
    if data['hypertension'] not in [0, 1]:
        errors.append('Гипертония должно быть 0 или 1.')
    if data['heart_disease'] not in [0, 1]:
        errors.append('Болезни сердца должно быть 0 или 1.')

    return errors

# ПРЕДСКАЗАНИЕ
def predict_stroke(data):
    # Загружаем модель
    saved = joblib.load(MODEL_PATH)
    model = saved['model']
    encoder = saved['encoder']
    threshold = saved['threshold']

    df = pd.DataFrame([data])

    # Конвертируем числа
    try:
        df['age'] = pd.to_numeric(df['age'], errors='raise')
        df['avg_glucose_level'] = pd.to_numeric(df['avg_glucose_level'], errors='raise')
        df['bmi'] = pd.to_numeric(df['bmi'], errors='raise')
    except:
        raise ValueError("Возраст, глюкоза и ИМТ должны быть числами.")

    # Заполнение BMI по группам
    df['age_group'] = pd.cut(df['age'], [0, 18, 35, 50, 65, 100],
                             labels=['Child','Young','Middle','Pre-senior','Senior'], right=False)
    df['bmi'] = df.groupby(['gender', 'age_group'])['bmi'].transform(
        lambda x: x.fillna(x.median())
    )
    df['bmi'] = df['bmi'].fillna(df['bmi'].median())
    df = df.drop(columns=['age_group'], errors='ignore')

    # Очистка
    if 'Other' in df['gender'].values:
        raise ValueError('Пол "Other" не поддерживается.')
    df['ever_married'] = (df['ever_married'] == 'Yes').astype(int)
    df['Residence_type'] = (df['Residence_type'] == 'Urban').astype(int)

    df['is_senior'] = (df['age'] >= 60).astype(int)
    df['high_glucose'] = (df['avg_glucose_level'] >= 100).astype(int)
    df['is_smoker'] = (df['smoking_status'] == 'smokes').astype(int)

    working = ['Private', 'Self-employed', 'Govt_job']
    df['work_status'] = df['work_type'].isin(working).astype(int)
    df['working_high_risk'] = ((df['work_status'] == 1) & (df['age'] >= 50)).astype(int)

    df['total_risk_score'] = df[RISK_FACTORS].sum(axis=1)

    # Категории → строки
    for col in CAT_COLS:
        df[col] = df[col].astype(str).replace('nan', 'Unknown')

    # Удаляем ненужные
    cols_to_drop = ['age', 'avg_glucose_level', 'bmi',
                    'is_senior', 'high_glucose', 'is_smoker', 'working_high_risk']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

    # Кодируем категории
    X_cat = encoder.transform(df[CAT_COLS])
    X_num = df[[c for c in df.columns if c not in CAT_COLS]].astype(float).values
    X_combined = np.hstack([X_cat, X_num])

    # Предсказание
    proba = model.predict_proba(X_combined)[0, 1]
    risk_level = 'Высокий' if proba >= threshold else 'Низкий'

    return {
        'stroke_probability': float(proba),
        'risk_level': risk_level,
        'threshold': float(threshold)
    }

# FLASK 
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Собираем данные
        data = {
            'gender': request.form.get('gender'),
            'age': request.form.get('age'),
            'hypertension': yes_no_to_int(request.form.get('hypertension')),
            'heart_disease': yes_no_to_int(request.form.get('heart_disease')),
            'ever_married': request.form.get('ever_married'),
            'work_type': request.form.get('work_type'),
            'Residence_type': request.form.get('residence_type'),
            'avg_glucose_level': request.form.get('avg_glucose_level'),
            'bmi': request.form.get('bmi'),
            'smoking_status': request.form.get('smoking_status')
        }

        # Валидация
        errors = validate_input(data)
        if errors:
            return jsonify({'error': ' | '.join(errors)}), 400

        # Предсказание
        result = predict_stroke(data)

        return jsonify({
            'probability': round(result['stroke_probability'], 3),
            'risk_level': result['risk_level'],
            'threshold_used': result['threshold']
        })

    except Exception as e:
        print(" Ошибка:", str(e))
        return jsonify({'error': 'Ошибка: {}'.format(str(e))}), 500

if __name__ == '__main__':
    app.run(debug=True)
