import streamlit as st
import requests

# Sayfa yapılandırması
st.set_page_config(
    page_title="Müşteri Kaybı (Churn) Tahmin Sistemi",
    page_icon="📊",
    layout="wide"
)

st.title("📊 E-Ticaret Müşteri Kaybı (Churn) Karar Destek Sistemi")
st.markdown("Müşteri davranış metriklerini girerek platformu terk etme riskini anlık olarak hesaplayın.")
st.divider()

# İki kolonlu modern arayüz
col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Müşteri Profili ve Kullanım")
    tenure = st.slider("Üyelik Süresi (Ay)", min_value=0, max_value=60, value=6)
    warehouse_to_home = st.number_input("Depo - Ev Mesafesi (km)", min_value=1, max_value=50, value=15)
    hour_spend = st.slider("Uygulamada Geçirilen Günlük Süre (Saat)", min_value=0.0, max_value=6.0, value=2.5, step=0.1)
    devices = st.selectbox("Kayıtlı Cihaz Sayısı", options=[1, 2, 3, 4, 5, 6], index=2)
    payment_mode = st.selectbox("Tercih Edilen Ödeme Yöntemi", options=["Credit Card", "Debit Card", "E-Wallet", "COD"])

with col2:
    st.subheader("🛒 Sipariş ve Memnuniyet Metrikleri")
    satisfaction = st.slider("Memnuniyet Puanı (1: Çok Kötü - 5: Mükemmel)", min_value=1, max_value=5, value=3)
    complain = st.radio("Son Ayda Şikayet Kaydı Var mı?", options=[0, 1], format_func=lambda x: "Evet (1)" if x == 1 else "Hayır (0)", horizontal=True)
    order_count = st.number_input("Toplam Sipariş Sayısı", min_value=1, max_value=50, value=4)
    days_since_last = st.slider("Son Siparişten Bu Yana Geçen Gün", min_value=0, max_value=35, value=10)
    cashback = st.number_input("Kazanılan Toplam Cashback ($)", min_value=0.0, max_value=500.0, value=150.0, step=5.0)

st.divider()

# Tahmin Butonu
if st.button("🔍 Churn Riskini Hesapla", type="primary", use_container_width=True):
    payload = {
        "Tenure": float(tenure),
        "WarehouseToHome": float(warehouse_to_home),
        "HourSpendOnApp": float(hour_spend),
        "NumberOfDeviceRegistered": int(devices),
        "SatisfactionScore": int(satisfaction),
        "Complain": int(complain),
        "OrderCount": int(order_count),
        "DaySinceLastOrder": float(days_since_last),
        "CashbackAmount": float(cashback),
        "PreferredPaymentMode": payment_mode
    }
    
    try:
        # FastAPI servisine POST isteği gönder
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            prob = result["churn_probability"] * 100
            risk = result["risk_level"]
            action = result["recommended_action"]
            
            st.subheader("📈 Analiz Sonucu")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.metric(label="Terk Etme (Churn) Olasılığı", value=f"%{prob:.2f}")
            with res_col2:
                st.metric(label="Risk Seviyesi", value=risk)
                
            if result["churn_prediction"] == 1:
                st.error(f"**Önerilen Aksiyon:** {action}")
            else:
                st.success(f"**Önerilen Aksiyon:** {action}")
        else:
            st.warning(f"API Hatası: {response.text}")
            
    except requests.exceptions.ConnectionError:
        st.error("FastAPI sunucusuna bağlanılamadı! Lütfen arka planda 'uvicorn src.api:app --reload' komutunun çalıştığından emin olun.")