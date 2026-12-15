import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.train import add_features

# 1. FastAPI Uygulamasını Başlat
app = FastAPI(
    title="E-Commerce Customer Churn Prediction API",
    description="Müşteri davranış metriklerini kullanarak terk etme (churn) olasılığını tahmin eden ML servisi.",
    version="1.0.0"
)

# 2. Eğitilmiş Pipeline'ı Yükle
try:
    model = joblib.load("models/churn_pipeline.joblib")
except Exception as e:
    raise RuntimeError(f"Model dosyası yüklenemedi: {e}")

# 3. Gelen İstek (Request) Şeması
class CustomerData(BaseModel):
    Tenure: float = Field(..., ge=0, description="Müşterinin kaç aydır üye olduğu")
    WarehouseToHome: float = Field(..., ge=0, description="Depo ile ev arası mesafe (km)")
    HourSpendOnApp: float = Field(..., ge=0, description="Uygulamada geçirilen günlük ortalama saat")
    NumberOfDeviceRegistered: int = Field(..., ge=1, description="Kayıtlı cihaz sayısı")
    SatisfactionScore: int = Field(..., ge=1, le=5, description="Memnuniyet puanı (1-5)")
    Complain: int = Field(..., ge=0, le=1, description="Son ayda şikayet kaydı (0: Hayır, 1: Evet)")
    OrderCount: int = Field(..., ge=0, description="Toplam sipariş sayısı")
    DaySinceLastOrder: float = Field(..., ge=0, description="Son siparişten bu yana geçen gün")
    CashbackAmount: float = Field(..., ge=0, description="Kazanılan toplam cashback tutarı")
    PreferredPaymentMode: str = Field(..., description="Tercih edilen ödeme yöntemi (Credit Card, Debit Card, E-Wallet, COD)")

    class Config:
        json_schema_extra = {
            "example": {
                "Tenure": 3.0,
                "WarehouseToHome": 15.0,
                "HourSpendOnApp": 2.5,
                "NumberOfDeviceRegistered": 3,
                "SatisfactionScore": 2,
                "Complain": 1,
                "OrderCount": 2,
                "DaySinceLastOrder": 18.0,
                "CashbackAmount": 120.5,
                "PreferredPaymentMode": "COD"
            }
        }

# 4. Sağlık Kontrolü (Health Check) Endpoint'i
@app.get("/")
def health_check():
    return {"status": "active", "model_loaded": True}

# 5. Tahmin (Prediction) Endpoint'i
@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        # Gelen JSON verisini DataFrame'e çevir
        input_df = pd.DataFrame([customer.model_dump()])
        
        # Eğitimdeki Feature Engineering adımını uygula
        input_df = add_features(input_df)
        
        # Tahmin ve olasılık üret
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
        
        # İş birimi için risk seviyesi ve aksiyon önerisi belirle
        if probability >= 0.70:
            risk_level = "Yüksek Risk"
            recommendation = "Acil müşteri temsilcisi araması ve %20 özel indirim kuponu tanımlanmalı."
        elif probability >= 0.40:
            risk_level = "Orta Risk"
            recommendation = "Kişiselleştirilmiş e-posta ile cashback hatırlatması gönderilmeli."
        else:
            risk_level = "Düşük Risk"
            recommendation = "Sadık müşteri; standart kampanya akışına devam edilebilir."
            
        return {
            "churn_prediction": prediction,
            "churn_probability": round(probability, 4),
            "risk_level": risk_level,
            "recommended_action": recommendation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tahmin sırasında hata oluştu: {str(e)}")