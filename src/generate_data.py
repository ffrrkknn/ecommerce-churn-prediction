import numpy as np
import pandas as pd

def create_ecommerce_data(n_samples=5000, random_state=42):
    np.random.seed(random_state)
    
    # Müşteri özellikleri
    tenure = np.random.randint(1, 61, size=n_samples) # Kaç aydır üye
    warehouse_to_home = np.random.randint(5, 36, size=n_samples) # Depo-ev mesafesi (km)
    hour_spend_on_app = np.round(np.random.normal(3.0, 0.8, size=n_samples).clip(0.5, 5.0), 1)
    number_of_device_registered = np.random.choice([1, 2, 3, 4, 5, 6], size=n_samples, p=[0.05, 0.15, 0.35, 0.25, 0.15, 0.05])
    satisfaction_score = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.15, 0.15, 0.30, 0.20, 0.20])
    complain = np.random.choice([0, 1], size=n_samples, p=[0.72, 0.28]) # Son ayda şikayet kaydı
    order_count = np.random.randint(1, 17, size=n_samples)
    day_since_last_order = np.random.randint(0, 31, size=n_samples)
    cashback_amount = np.round(np.random.normal(175, 45, size=n_samples).clip(50, 350), 2)
    preferred_payment_mode = np.random.choice(['Debit Card', 'Credit Card', 'E-Wallet', 'COD'], size=n_samples)
    
    # Gerçekçi iş mantığına dayalı Churn (Terk Etme) olasılığı hesaplama
    churn_prob = (
        0.10
        + (complain * 0.35)                          # Şikayet varsa terk etme ihtimali çok yüksek
        + (np.where(tenure < 6, 0.25, 0.0))          # Yeni müşteriler daha kolay kopuyor
        + (np.where(satisfaction_score <= 2, 0.20, 0.0)) # Düşük memnuniyet
        + (np.where(day_since_last_order > 15, 0.15, 0.0)) # Uzun süredir sipariş vermeyenler
        - (np.where(cashback_amount > 200, 0.10, 0.0))     # Yüksek cashback alanlar sadık kalıyor
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.95)
    churn = np.random.binomial(1, churn_prob)
    
    df = pd.DataFrame({
        'Tenure': tenure,
        'WarehouseToHome': warehouse_to_home,
        'HourSpendOnApp': hour_spend_on_app,
        'NumberOfDeviceRegistered': number_of_device_registered,
        'SatisfactionScore': satisfaction_score,
        'Complain': complain,
        'OrderCount': order_count,
        'DaySinceLastOrder': day_since_last_order,
        'CashbackAmount': cashback_amount,
        'PreferredPaymentMode': preferred_payment_mode,
        'Churn': churn
    })
    
    # Gerçek hayat verisi simülasyonu: Bazı eksik değerler (NaN) ekleyelim
    for col in ['Tenure', 'HourSpendOnApp', 'DaySinceLastOrder']:
        df.loc[df.sample(frac=0.04, random_state=random_state).index, col] = np.nan
        
    df.to_csv('data/ecommerce_churn.csv', index=False)
    print("Veri seti başarıyla oluşturuldu: data/ecommerce_churn.csv")
    print(f"Toplam satır: {len(df)}, Churn Oranı: %{df['Churn'].mean()*100:.2f}")

if __name__ == "__main__":
    create_ecommerce_data()