import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """İş mantığına dayalı yeni özellikler (Feature Engineering) türetir."""
    df = df.copy()
    # Ay başına sipariş sıklığı (0'a bölme hatasını önlemek için +1)
    df['OrdersPerMonth'] = df['OrderCount'] / (df['Tenure'].fillna(1) + 1)
    # Sipariş başına ortalama kazanılan cashback
    df['CashbackPerOrder'] = df['CashbackAmount'] / (df['OrderCount'] + 1)
    # Şikayet ve düşük memnuniyet birleşik risk skoru
    df['HighRiskFlag'] = ((df['Complain'] == 1) & (df['SatisfactionScore'] <= 2)).astype(int)
    return df

def train_model():
    # 1. Veriyi Yükle
    df = pd.read_csv('data/ecommerce_churn.csv')
    df = add_features(df)
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # 2. Eğitim ve Test Seti Ayrımı (Stratified: Churn oranını iki tarafta da korur)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Sayısal ve Kategorik Sütunları Belirle
    categorical_cols = ['PreferredPaymentMode']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]
    
    # 4. Ön İşleme (Preprocessing) Pipeline'ları
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    # 5. Model ve Ön İşlemeyi Tek Bir Pipeline'da Birleştir
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            eval_metric='logloss'
        ))
    ])
    
    # 6. Modeli Eğit
    print("Model eğitiliyor...")
    model_pipeline.fit(X_train, y_train)
    
    # 7. Değerlendirme (Evaluation)
    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1]
    
    print("\n--- Model Performans Raporu ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Skoru: {roc_auc_score(y_test, y_prob):.4f}")
    
    # 8. Modeli Kaydet
    joblib.dump(model_pipeline, 'models/churn_pipeline.joblib')
    print("\nEğitilmiş pipeline başarıyla kaydedildi: models/churn_pipeline.joblib")

if __name__ == "__main__":
    train_model()
