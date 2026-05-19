# stroke_prediction.py

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import warnings

warnings.filterwarnings('ignore')

# КОНФИГУРАЦИЯ
RANDOM_STATE = 42
TEST_SIZE = 0.3
MODEL_PATH = 'models/stroke_prediction_model_v2.pkl'
THRESHOLD_PATH = 'best_threshold.npy'

# Категориальные признаки
CAT_COLS = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

# Бинарные факторы риска для total_risk_score
RISK_FACTORS = [
    'is_senior',
    'hypertension',
    'heart_disease',
    'high_glucose',
    'is_smoker',
    'working_high_risk'
]


def load_data(filepath='data/healthcare-dataset-stroke-data.csv'):
    """Загрузка данных."""
    print("Загрузка данных...")
    data = pd.read_csv(filepath)
    return data.drop(columns=['id'], errors='ignore')


def fill_bmi_by_group(df):
    """Заполнение BMI медианой по полу и возрастной группе."""
    df = df.copy()
    df['age_group'] = pd.cut(df['age'], bins=[0, 18, 35, 50, 65, 100],
                             labels=['Child', 'Young', 'Middle', 'Pre-senior', 'Senior'], right=False)
    df['bmi'] = df.groupby(['gender', 'age_group'])['bmi'].transform(
        lambda x: x.fillna(x.median())
    )
    df['bmi'] = df['bmi'].fillna(df['bmi'].median())  # на всякий случай
    return df.drop(columns=['age_group'])


def clean_data(df):
    """Очистка данных."""
    print("Очистка данных...")
    df = df[df['gender'] != 'Other'].copy()
    df['ever_married'] = (df['ever_married'] == 'Yes').astype(int)
    df['Residence_type'] = (df['Residence_type'] == 'Urban').astype(int)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def feature_engineering(df):
    """Создание новых признаков."""
    print("Feature engineering...")
    df = df.copy()

    # Возраст
    df['is_senior'] = (df['age'] >= 60).astype(int)

    # Глюкоза
    df['high_glucose'] = (df['avg_glucose_level'] >= 100).astype(int)

    # Курение
    df['is_smoker'] = (df['smoking_status'] == 'smokes').astype(int)

    # Работа
    working = ['Private', 'Self-employed', 'Govt_job']
    df['work_status'] = df['work_type'].isin(working).astype(int)
    df['working_high_risk'] = ((df['work_status'] == 1) & (df['age'] >= 50)).astype(int)

    # Суммарный риск
    df['total_risk_score'] = df[RISK_FACTORS].sum(axis=1)

    # Заменяем NaN в категориях на 'Unknown'
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).replace('nan', 'Unknown')

    # Удаляем ненужные признаки
    cols_to_drop = ['age', 'avg_glucose_level', 'bmi',
                'is_senior', 'high_glucose', 'is_smoker', 'working_high_risk']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

    return df


def prepare_data(df):
    """Подготовка X и y."""
    X = df.drop(columns=['stroke'])
    y = df['stroke']
    return X, y


def find_best_threshold(y_true, y_proba):
    """Поиск порога, максимизирующего F1."""
    thresholds = np.arange(0.01, 0.5, 0.01)
    f1_scores = [f1_score(y_true, (y_proba >= t).astype(int)) for t in thresholds]
    best_threshold = thresholds[np.argmax(f1_scores)]
    return best_threshold


def train_model(X_train, y_train, X_test, y_test):

    print("Подготовка к обучению...")

    # Кодирование категориальных признаков
    encoder = OrdinalEncoder(dtype=np.int32, handle_unknown='use_encoded_value', unknown_value=-1)
    X_train_encoded = encoder.fit_transform(X_train[CAT_COLS])
    X_test_encoded = encoder.transform(X_test[CAT_COLS])

    # Объединяем с числовыми
    num_cols = [col for col in X_train.columns if col not in CAT_COLS]
    X_train_num = X_train[num_cols].values
    X_test_num = X_test[num_cols].values

    X_train_combined = np.hstack([X_train_encoded, X_train_num])
    X_test_combined = np.hstack([X_test_encoded, X_test_num])

    # Индексы категориальных признаков
    cat_indices = list(range(X_train_encoded.shape[1]))

    # SMOTENC
    smote_nc = SMOTENC(categorical_features=cat_indices, random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote_nc.fit_resample(X_train_combined, y_train)

    # Обучение CatBoost
    print("Обучение CatBoost...")
    model = CatBoostClassifier(
        #cat_features=list(range(len(CAT_COLS))),  
        eval_metric='AUC',
        auto_class_weights='SqrtBalanced',
        random_state=RANDOM_STATE,
        verbose=100,
        early_stopping_rounds=50,
        max_depth=5,
        l2_leaf_reg=5,
        learning_rate=0.03,
        bagging_temperature=0.7,
        grow_policy='SymmetricTree',
        min_data_in_leaf=5,
        n_estimators=500
    )

    model.fit(
        X_train_bal,
        y_train_bal,
        eval_set=(X_test_combined, y_test),
        use_best_model=True,
        verbose=False
    )

    # Предсказания
    y_proba = model.predict_proba(X_test_combined)[:, 1]
    best_threshold = find_best_threshold(y_test, y_proba)
    y_pred = (y_proba >= best_threshold).astype(int)

    # Метрики
    print("\n=== Результаты на тесте ===")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    print(f"PR-AUC: {average_precision_score(y_test, y_proba):.3f}")
    print(f"F1: {f1_score(y_test, y_pred):.3f}")
    print(f"Threshold: {best_threshold:.2f}")

    return model, encoder, best_threshold


def save_model(model, encoder, threshold, model_path=MODEL_PATH, threshold_path=THRESHOLD_PATH):
    """Сохранение модели, энкодера и порога."""
    joblib.dump({'model': model, 'encoder': encoder, 'threshold': threshold}, model_path)
    print("Модель сохранена в {}".format(model_path))


def load_model(model_path=MODEL_PATH):
    """Загрузка модели."""
    return joblib.load(model_path)


def predict_stroke(patient_data, model_path=MODEL_PATH):
    """
    Предсказание риска инсульта для нового пациента.
    """
    # Загружаем модель
    saved = load_model(model_path)
    model = saved['model']
    encoder = saved['encoder']
    threshold = saved['threshold']

    # Преобразуем в DataFrame
    df = pd.DataFrame([patient_data])

    # Обработка
    df = fill_bmi_by_group(df)
    df = clean_data(df)
    df = feature_engineering(df)

    # Разделяем
    X = df.drop(columns=['stroke'], errors='ignore') if 'stroke' in df.columns else df

    # Кодируем
    X_cat = encoder.transform(X[CAT_COLS])
    X_num = X[[col for col in X.columns if col not in CAT_COLS]].values
    X_combined = np.hstack([X_cat, X_num])

    # Предсказание
    proba = model.predict_proba(X_combined)[0, 1]
    prediction = (proba >= threshold).astype(int)

    return {
        'stroke_probability': float(proba),
        'prediction': int(prediction),
        'threshold': float(threshold),
        'risk_level': 'Высокий' if prediction else 'Низкий'
    }


if __name__ == '__main__':
    # Полный пайплайн
    data = load_data()
    data = fill_bmi_by_group(data)
    data = clean_data(data)
    data = feature_engineering(data)
    X, y = prepare_data(data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model, encoder, threshold = train_model(X_train, y_train, X_test, y_test)
    save_model(model, encoder, threshold)

    # Пример предсказания
    sample_patient = {
        'gender': 'Female',
        'age': 65,
        'hypertension': 1,
        'heart_disease': 0,
        'ever_married': 'Yes',
        'work_type': 'Private',
        'Residence_type': 'Urban',
        'avg_glucose_level': 180,
        'bmi': 32,
        'smoking_status': 'formerly smoked'
    }

    result = predict_stroke(sample_patient)
    print("\n=== Пример предсказания ===")
    print(result)
