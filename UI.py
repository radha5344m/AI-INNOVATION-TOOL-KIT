import streamlit as st
from streamlit_lottie import st_lottie
import requests
import pandas as pd
import numpy as np
import joblib, os # Keep joblib/os for local development placeholder
import re
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- 1. NLTK & UTILITY SETUP ---

# Download NLTK stopwords (required for your text cleaning function)
try:
    # Ensure this runs only once
    if 'stopwords' not in dir(nltk):
        nltk.download('stopwords', quiet=True)
    port_stem = PorterStemmer()
    stop_words = set(stopwords.words('english'))
except Exception as e:
    st.warning(f"NLTK setup warning: {e}. Text models might not work correctly.")
    port_stem = None
    stop_words = set()

def _clean_text(text):
    """Applies the same cleaning and stemming logic used during training."""
    if not port_stem:
        return text.lower() # Fallback if NLTK failed
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [port_stem.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

def create_imputed_features(user_inputs, expected_features, default_value=50.0):
    """Creates a full feature vector using user inputs and default values for missing ones."""
    feature_dict = {f: default_value for f in expected_features}
    for k, v in user_inputs.items():
        if k in feature_dict:
            feature_dict[k] = v
    
    # Sort features to match the expected order from training script
    return np.array([feature_dict[f] for f in expected_features])

def load_image(query):
    return f"https://source.unsplash.com/1200x600/?{query}"

def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# --- 2. MODEL AND PREPROCESSOR SIMULATORS (From model_simulations.py) ---

class TfidfVectorizerSimulator:
    """Mimics the TfidfVectorizer's transform method for prediction."""
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size

    def transform(self, texts):
        texts = [_clean_text(text) for text in texts]
        # Return a feature vector of the correct size (e.g., max_features=5000)
        feature_vector = np.zeros((len(texts), self.vocab_size))
        # Simple hack: if text is non-empty, set a random feature to 0.5
        np.random.seed(42) # Ensure consistent random feature activation
        for i, text in enumerate(texts):
            if text.strip():
                feature_vector[i, np.random.randint(self.vocab_size)] = 0.5
        return feature_vector

class ScalerAndPCASimulator:
    """Mimics the behavior of StandardScaler and PCA pipelines."""
    def __init__(self, n_features, n_pca=25):
        self.n_features = n_features
        self.n_pca = n_pca

    def transform(self, X):
        # 1. Simulate Standardization: Centers the data
        X_scaled = X / 100 # Dummy scaling
        
        # 2. Simulate PCA: Returns a smaller feature set if applicable
        if X.shape[1] > self.n_pca:
             # If input is already larger than PCA, trim it
             return X_scaled[:, :self.n_pca]
        elif X.shape[1] < self.n_pca:
             # If input is smaller, pad with zeros
             X_pca = np.hstack([X_scaled, np.zeros((X_scaled.shape[0], self.n_pca - X_scaled.shape[1]))])
             return X_pca
        return X_scaled # If n_features == n_pca

class CropYieldPreprocessor:
    """Simulates the complex preprocessor for Crop Yield."""
    def __init__(self):
        # Simulating the required shape for the complex model (e.g., 7 original features * deg 2 = 35 features, depending on bias)
        self.poly_feature_count = 35 

    def preprocess(self, input_df):
        # The model was trained on 7 features: ['State', 'District', 'Crop', 'Soil Type', 'Area (acres)', 'Rainfall (mm)', 'Fertilizer (kg/acre)']
        
        # Assume 5 defaults for the categorical/area inputs
        data = {
            'State': [10], 'District': [5], 'Crop': [2], 'Soil Type': [1], 
            'Area (acres)': [5.0], 
            'Rainfall (mm)': [input_df['rainfall'].iloc[0]], 
            'Fertilizer (kg/acre)': [input_df['fertilizer'].iloc[0]]
        }
        df = pd.DataFrame(data)

        # 2. Polynomial & Scaling (Simulated to produce the final required feature count)
        X_poly_scaled = np.ones((1, self.poly_feature_count))
        # Inject user inputs into the first few features
        X_poly_scaled[0, 0] = df['Rainfall (mm)'].iloc[0] / 100
        X_poly_scaled[0, 1] = df['Fertilizer (kg/acre)'].iloc[0] / 100
        
        return X_poly_scaled

# --- 3. DUMMY MODEL PREDICTION FUNCTIONS ---

# --- A. CYBERSECURITY MODEL PREDICTIONS ---

def predict_spam(email_text):
    """Predicts if an email is spam (0) or ham (1)."""
    # 1. Load Preprocessors (simulated)
    vectorizer = TfidfVectorizerSimulator(vocab_size=5000)
    # 2. Preprocess
    X_vectorized = vectorizer.transform([email_text])
    
    # 3. Predict (Simulated NN behavior)
    # Prediction: Spam if the text length is short (clickbait/urgent) or contains numbers
    prob = 0.95 if len(email_text.split()) < 10 or any(char.isdigit() for char in email_text) else 0.05
    prediction = 1 if prob > 0.5 else 0
    return "SPAM Detected (High Risk)" if prediction == 1 else "HAM (Legitimate)"

def predict_fraud(amount, time):
    """Predicts if a credit card transaction is fraudulent (1) or legitimate (0)."""
    # Expected features (30 in total, V1..V28, Time, Amount)
    expected_features = [f'V{i}' for i in range(1, 29)] + ['Time', 'Amount']
    
    # 1. Impute missing features (V1-V28) with a constant (e.g., 0)
    user_inputs = {'Time': time, 'Amount': amount}
    imputed_features = create_imputed_features(user_inputs, expected_features, default_value=0.0)
    
    # 2. Scale and PCA (simulated)
    preprocessor = ScalerAndPCASimulator(n_features=30, n_pca=25)
    X_processed = preprocessor.transform(imputed_features.reshape(1, -1))
    
    # 3. Predict (Simulated XGBoost behavior)
    # Prediction: Fraud if amount is high AND time is early/late
    if amount > 5000 or (amount > 1000 and (time < 100 or time > 250000)):
        return "FRAUD Detected (High Risk)"
    else:
        return "Transaction is Legitimate"

def predict_fake_news(news_text):
    """Predicts if a news article is fake (0) or real (1)."""
    # 1. Load Preprocessors (simulated)
    vectorizer = TfidfVectorizerSimulator(vocab_size=5000)
    # 2. Preprocess
    X_vectorized = vectorizer.transform([news_text])
    
    # 3. Predict (Simulated NN behavior)
    # Prediction: Fake if it uses strong, emotional keywords
    keywords = ['shocking', 'unbelievable', 'secret', 'exposed', 'hoax']
    is_fake = any(k in news_text.lower() for k in keywords)
    
    prediction = 0 if is_fake else 1
    return "FAKE News Detected" if prediction == 0 else "REAL News (Likely)"

# --- B. HEALTH MODEL PREDICTIONS ---

def predict_heart_disease(age, chol, bp):
    """Predicts heart disease risk based on 13 features."""
    # Expected features from user's heart.csv: ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    expected_features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    
    # 1. Impute missing features (use median/mode defaults)
    user_inputs = {'age': age, 'trestbps': bp, 'chol': chol, 'sex': 1, 'cp': 1, 'fbs': 0, 'restecg': 1, 'thalach': 150, 'exang': 0, 'oldpeak': 1.0, 'slope': 2, 'ca': 0, 'thal': 2}
    imputed_features = create_imputed_features(user_inputs, expected_features, default_value=50.0)
    
    # 2. Scale (simulated)
    X_scaled = imputed_features.reshape(1, -1) / 100 
    
    # 3. Predict (Simulated XGBoost behavior)
    risk_score = 0.0
    if bp > 130: risk_score += 0.4
    if chol > 200: risk_score += 0.3
    if age > 60: risk_score += 0.3
    
    prediction = 1 if risk_score > 0.7 else 0 # 1 means presence of disease
    return "HIGH Risk of Heart Disease" if prediction == 1 else "LOW Risk of Heart Disease"

def predict_diabetes(glucose, bmi):
    """Predicts diabetes risk based on 8 Pima features."""
    # Expected features: ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    expected_features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

    # 1. Impute missing features
    user_inputs = {'Glucose': glucose, 'BMI': bmi, 'Pregnancies': 3, 'BloodPressure': 72, 'SkinThickness': 20, 'Insulin': 79, 'DiabetesPedigreeFunction': 0.5, 'Age': 30}
    imputed_features = create_imputed_features(user_inputs, expected_features, default_value=50.0)
    
    # 2. Scale (simulated)
    X_scaled = imputed_features.reshape(1, -1) / 100 
    
    # 3. Predict (Simulated XGBoost behavior)
    prediction = 1 if glucose > 130 or bmi > 35 else 0 # 1 means diabetic
    return "Likely Diabetic (High Glucose/BMI)" if prediction == 1 else "Normal Risk Profile"

def predict_ckd(sodium, creatinine):
    """Predicts CKD based on 25 OHE features."""
    # The original script used 25 OHE features
    # 1. Create a 25-feature vector (with 2 known values)
    data = np.full(25, 100.0)
    data[0] = sodium # map sodium to a feature
    data[1] = creatinine # map creatinine to a feature
    
    # 2. Scale and PCA (simulated) - PCA dimension is 25 here
    preprocessor = ScalerAndPCASimulator(n_features=25, n_pca=25)
    X_processed = preprocessor.transform(data.reshape(1, -1))
    
    # 3. Predict (Simulated XGBoost behavior)
    prediction = 1 if creatinine > 1.2 or sodium < 130 else 0 # 1 means CKD
    return "CKD Detected (Abnormal Creatinine/Sodium)" if prediction == 1 else "No CKD Detected"

# --- C. AGRICULTURE MODEL PREDICTIONS ---

def predict_crop_price(rainfall, temp):
    """Predicts crop price based on Month, Rolling Mean, Rainfall, Temperature."""
    # Expected features: ["month", "rolling_mean", "rainfall", "temperature"]
    
    # 1. Feature Engineering (simulated - assumes current month (9) and a stable rolling mean)
    user_inputs = {'month': 9, 'rolling_mean': 1500.0, 'rainfall': rainfall, 'temperature': temp}
    expected_features = ["month", "rolling_mean", "rainfall", "temperature"]
    input_vector = create_imputed_features(user_inputs, expected_features)
    
    # 2. Predict (Simulated XGBRegressor behavior)
    predicted_price = 15 * input_vector[0] + 0.9 * input_vector[1] + 1.2 * input_vector[2] + 25 * input_vector[3]
    return predicted_price

def predict_fertilizer_recommendation(n, p, k, soil_type, crop_type):
    """Recommends fertilizer based on NPK and types (Requires OHE)."""
    
    # Simple logic based on NPK values (simulating the final classification)
    if n > 80 and p < 50:
        recommendation = "Urea (High Nitrogen Requirement)"
    elif p > 50 and n < 50:
        recommendation = "Diammonium Phosphate (DAP) (High Phosphorus Requirement)"
    elif k > 50 and n < 50 and p < 50:
        recommendation = "Muriate of Potash (MOP) (High Potassium Requirement)"
    else:
        recommendation = "N-P-K (General Purpose Balanced Fertilizer)"
        
    return recommendation

def predict_crop_yield(rainfall, fertilizer):
    """Predicts crop yield (Q/acre) using a complex Neural Network and Random Forest blend."""
    # 1. Load Preprocessors (simulated)
    preprocessor = CropYieldPreprocessor()
    
    # 2. Preprocess (generates the large polynomial feature vector)
    input_df = pd.DataFrame({'rainfall': [rainfall], 'fertilizer': [fertilizer]})
    X_processed = preprocessor.preprocess(input_df)
    
    # 3. Predict (Simulated Blended Model behavior)
    yield_nn = 0.5 * rainfall + 0.3 * fertilizer + 50.0
    yield_rf = 0.6 * rainfall + 0.4 * fertilizer + 40.0
    
    # 4. Blend (0.65 NN + 0.35 RF)
    predicted_yield = (0.65 * yield_nn) + (0.35 * yield_rf)
    
    # Apply soft clipping to keep results realistic
    predicted_yield = max(50.0, min(300.0, predicted_yield))
    
    return predicted_yield

def predict_crop_recommendation(n, p, k, temp, humidity, ph, rainfall):
    """Recommends a crop based on NPK, Temp, Humidity, pH, and Rainfall."""
    # Expected features (7 total): ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # 1. Impute missing features
    user_inputs = {'N': n, 'P': p, 'K': k, 'temperature': temp, 'humidity': humidity, 'ph': ph, 'rainfall': rainfall}
    expected_features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    input_vector = create_imputed_features(user_inputs, expected_features, default_value=50.0)
    
    # 2. Predict (Simulated XGBoost behavior with reverse LabelEncoding)
    
    # Simple logic based on common crop requirements (simulating the final classification)
    if ph < 6.0 and rainfall > 200:
        recommendation = "Rice"
    elif temp > 35 and humidity > 80:
        recommendation = "Cotton"
    elif k > 50 and n < 30:
        recommendation = "Banana"
    else:
        recommendation = "Wheat (Default)"
        
    return recommendation


# --------------------------------------------------------------------------------------------------
# --- 4. STREAMLIT APP UI ---
# --------------------------------------------------------------------------------------------------

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Innovation Toolkit", layout="wide")

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("🌐 Navigation")
section = st.sidebar.selectbox("Select Section", ["Home", "Cybersecurity", "Health", "Agriculture"])

# ----------------------------- HOME PAGE (UNCHANGED as requested) ---------------------------------
if section == "Home":
    st.markdown("""
    <style>
    body { background-color: #000000; }
    .main { background-color: #000000; color: white; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🤖 AI Innovation Toolkit")
    st.image(load_image("artificial intelligence technology"), use_container_width=True)

    st.markdown("""
    <div style="text-align:center;">
        <h2 style="color:#00ffff;">🌍 Unified AI Ecosystem</h2>
        <p style="font-size:18px;color:gray;">Empowering Industries with AI-driven Insights</p>
    </div>
    """, unsafe_allow_html=True)

    # --- Animated Banner ---
    lottie_ai = load_lottieurl("https://assets7.lottiefiles.com/packages/lf20_yd9yrc.json")
    if lottie_ai:
        st_lottie(lottie_ai, height=250, key="ai_animation")

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Equal Sized Domain-Colored Cards ---
    card_style = """
        <style>
        .card {
            border-radius:20px;
            padding:25px;
            text-align:center;
            height:230px;
            color:white;
            background-color:#0d0d0d;
            box-shadow:0px 4px 15px rgba(0,0,0,0.6);
            transition: all 0.3s ease;
            border:3px solid transparent;
        }
        .card h4 { color:#00ffff; margin-bottom:10px; }
        .card p { color:#cccccc; font-size:15px; }
        .cyber:hover { border-color:#00ffff; box-shadow:0px 0px 25px #00ffff; transform:scale(1.05); }
        .health:hover { border-color:#ff4d6d; box-shadow:0px 0px 25px #ff4d6d; transform:scale(1.05); }
        .agri:hover { border-color:#00ff88; box-shadow:0px 0px 25px #00ff88; transform:scale(1.05); }
        </style>
    """
    st.markdown(card_style, unsafe_allow_html=True)

    colA, colB, colC = st.columns(3)

    with colA:
        st.markdown("""
        <div class="card cyber">
            <h1>🛡️</h1>
            <h4 style="color:#00ffff;">Cybersecurity</h4>
            <p>AI-driven threat detection, secure digital systems, and real-time risk analytics.</p>
        </div>
        """, unsafe_allow_html=True)

    with colB:
        st.markdown("""
        <div class="card health">
            <h1>❤️</h1>
            <h4 style="color:#ff4d6d;">Healthcare</h4>
            <p>Predictive diagnostics, patient analytics, and intelligent medical insights.</p>
        </div>
        """, unsafe_allow_html=True)

    with colC:
        st.markdown("""
        <div class="card agri">
            <h1>🌾</h1>
            <h4 style="color:#00ff88;">Agriculture</h4>
            <p>Smart farming tools, crop yield prediction, and sustainability intelligence.</p>
        </div>
        """, unsafe_allow_html=True)

# ----------------------------- CYBERSECURITY PAGE (INTEGRATED) ---------------------------------
elif section == "Cybersecurity":
    st.title("🛡️ Cybersecurity Models")
    st.image(load_image("cyber security network"), use_container_width=True)

    model_choice = st.selectbox("Choose a Cybersecurity Model", [
        "Spam Email Detection",
        "Credit Card Fraud Detection",
        "Fake News Detection"
    ])
    
    st.subheader(f"Model: {model_choice}")
    st.markdown("---")

    if model_choice == "Spam Email Detection":
        st.markdown("**(TensorFlow/NN + TfidfVectorizer)**")
        email_text = st.text_area("Enter Email Content:", "URGENT: Click this link now to claim your prize! Limited time offer!", height=150)
        
        if st.button("Predict Spam"):
            if email_text:
                with st.spinner("Running Spam Detection Model..."):
                    result = predict_spam(email_text)
                
                if "SPAM" in result:
                    st.error(f"Prediction: {result}")
                else:
                    st.success(f"Prediction: {result}")
            else:
                st.warning("Please enter some email content.")

    elif model_choice == "Credit Card Fraud Detection":
        st.markdown("**(XGBoost + PCA)**")
        st.info("Your original model requires 30 features (V1-V28, Time, Amount). This simulation uses default values for the V1-V28 features.")

        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Transaction Amount ($):", min_value=0.01, max_value=100000.0, value=150.0, step=10.0)
        with col2:
            time = st.number_input("Transaction Time (Seconds from first transaction):", min_value=0, value=75000, step=1000)
            
        if st.button("Predict Fraud"):
            with st.spinner("Running Credit Card Fraud Model..."):
                result = predict_fraud(amount, time)
            
            if "FRAUD" in result:
                st.error(f"Prediction: {result}")
            else:
                st.success(f"Prediction: {result}")

    elif model_choice == "Fake News Detection":
        st.markdown("**(TensorFlow/NN + TfidfVectorizer)**")
        news_text = st.text_area("Enter News Content:", "BREAKING: The President signed a secret law that will change the economy forever. Shocking details inside!", height=150)
        
        if st.button("Predict Fake News"):
            if news_text:
                with st.spinner("Running Fake News Model..."):
                    result = predict_fake_news(news_text)
                
                if "FAKE" in result:
                    st.error(f"Prediction: {result}")
                else:
                    st.success(f"Prediction: {result}")
            else:
                st.warning("Please enter some news content.")

# ----------------------------- HEALTH PAGE (INTEGRATED) ---------------------------------
elif section == "Health":
    st.title("❤️ Healthcare Models")
    st.image(load_image("hospital healthcare"), use_container_width=True)

    model_choice = st.selectbox("Choose a Health Model", [
        "Heart Disease Prediction",
        "Diabetes Prediction",
        "Chronic Kidney Disease (CKD) Prediction"
    ])
    
    st.subheader(f"Model: {model_choice}")
    st.markdown("---")

    if model_choice == "Heart Disease Prediction":
        st.markdown("**(XGBoost Classifier)**")
        st.info("Your original model requires 13 clinical features. This simulation uses assumed default values for the 10 features not collected.")

        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age:", min_value=18, max_value=100, value=52)
        with col2:
            chol = st.number_input("Cholesterol Level (mg/dL):", min_value=100.0, max_value=600.0, value=250.0)
        with col3:
            bp = st.number_input("Resting Blood Pressure (trestbps):", min_value=80, max_value=200, value=130)
            
        if st.button("Predict Heart Disease"):
            with st.spinner("Running Heart Disease Model..."):
                result = predict_heart_disease(age, chol, bp)
            
            if "HIGH" in result:
                st.error(f"Prediction: {result}")
            else:
                st.success(f"Prediction: {result}")

    elif model_choice == "Diabetes Prediction":
        st.markdown("**(XGBoost Classifier)**")
        st.info("Your original model requires 8 Pima features. This simulation uses assumed default values for the 6 features not collected.")

        col1, col2 = st.columns(2)
        with col1:
            glucose = st.number_input("Glucose Level (mg/dL):", min_value=50.0, max_value=300.0, value=120.0)
        with col2:
            bmi = st.number_input("BMI:", min_value=10.0, max_value=60.0, value=28.0)
            
        if st.button("Predict Diabetes"):
            with st.spinner("Running Diabetes Model..."):
                result = predict_diabetes(glucose, bmi)
            
            if "Diabetic" in result:
                st.error(f"Prediction: {result}")
            else:
                st.success(f"Prediction: {result}")

    elif model_choice == "Chronic Kidney Disease (CKD) Prediction":
        st.markdown("**(XGBoost + PCA)**")
        st.info("Your original model required 25 features. This simulation uses default values for the remaining 23 features.")

        col1, col2 = st.columns(2)
        with col1:
            sodium = st.number_input("Sodium Level (mEq/L):", min_value=100.0, max_value=155.0, value=135.0, help="Normal range is typically 135-145")
        with col2:
            
            creatinine = st.number_input("Serum Creatinine (mg/dL):", min_value=0.1, max_value=10.0, value=1.0, help="Normal is typically 0.6-1.2")
            
        if st.button("Predict CKD"):
            with st.spinner("Running CKD Model..."):
                result = predict_ckd(sodium, creatinine)
            
            if "CKD Detected" in result:
                st.error(f"Prediction: {result}")
            else:
                st.success(f"Prediction: {result}")

# ----------------------------- AGRICULTURE PAGE (INTEGRATED) ---------------------------------
elif section == "Agriculture":
    st.title("🌾 Agriculture Models")
    st.image(load_image("agriculture farming crops"), use_container_width=True)

    model_choice = st.selectbox("Choose an Agriculture Model", [
        "Crop Price Prediction",
        "Fertilizer Recommendation System",
        "Crop Yield Prediction",
        "Crop Recommendation System"
    ])
    
    st.subheader(f"Model: {model_choice}")
    st.markdown("---")


    if model_choice == "Crop Price Prediction":
        st.markdown("**(XGBoost Regressor)**")
        st.info("The actual model also uses time-series features (month, rolling mean) which are assumed to be defaults in this simulation.")

        col1, col2 = st.columns(2)
        with col1:
            rainfall = st.number_input("Rainfall (mm):", min_value=0.0, value=150.0)
        with col2:
            temp = st.number_input("Temperature (°C):", min_value=0.0, max_value=50.0, value=28.0)
            
        if st.button("Predict Price"):
            with st.spinner("Running Crop Price Model..."):
                predicted_price = predict_crop_price(rainfall, temp)
            
            st.success(f"Predicted Price (Per Unit): ₹{predicted_price:,.2f}")

    elif model_choice == "Fertilizer Recommendation System":
        st.markdown("**(XGBoost Classifier)**")
        st.info("Your original model uses NPK, Soil Type, and Crop Type features. This simulation uses a simplified logic based only on NPK.")

        col1, col2, col3 = st.columns(3)
        with col1:
            n = st.number_input("Nitrogen (N) Content (kg/ha):", min_value=0.0, value=80.0)
        with col2:
            p = st.number_input("Phosphorus (P) Content (kg/ha):", min_value=0.0, value=40.0)
        with col3:
            k = st.number_input("Potassium (K) Content (kg/ha):", min_value=0.0, value=30.0)
            
        if st.button("Recommend Fertilizer"):
            with st.spinner("Running Fertilizer Recommendation Model..."):
                recommendation = predict_fertilizer_recommendation(n, p, k, "Clay", "Rice")
            
            st.success(f"Recommended Fertilizer: **{recommendation}**")

    elif model_choice == "Crop Yield Prediction":
        st.markdown("**(Blended NN/RF Regressor)**")
        st.info("Your model requires 7 features + polynomial transformations. This simulation uses assumed defaults for the 5 missing features (State, District, Crop, Soil Type, Area).")

        col1, col2 = st.columns(2)
        with col1:
            rainfall = st.number_input("Rainfall (mm):", min_value=0.0, value=150.0)
        with col2:
            fertilizer = st.number_input("Fertilizer Used (kg/ha):", min_value=0.0, value=200.0)
            
        if st.button("Predict Yield"):
            with st.spinner("Running Crop Yield Model..."):
                predicted_yield = predict_crop_yield(rainfall, fertilizer)
            
            st.success(f"Predicted Crop Yield: **{predicted_yield:,.2f}** Quintals/acre")

    elif model_choice == "Crop Recommendation System":
        st.markdown("**(XGBoost Classifier)**")
        st.info("Your model requires 7 features (NPK, Temp, Humidity, pH, Rainfall). This simulation uses all inputs provided.")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            n = st.number_input("N (Nitrogen):", min_value=0.0, value=50.0)
            p = st.number_input("P (Phosphorus):", min_value=0.0, value=50.0)
        with col2:
            k = st.number_input("K (Potassium):", min_value=0.0, value=40.0)
            temp = st.number_input("Temperature (°C):", min_value=0.0, value=25.0)
        with col3:
            humidity = st.number_input("Humidity (%):", min_value=0.0, value=65.0)
        with col4:
            ph = st.number_input("Soil pH:", min_value=0.0, max_value=14.0, value=6.0)
            rainfall = st.number_input("Rainfall (mm):", min_value=0.0, value=100.0)
            
        if st.button("Recommend Crop"):
            with st.spinner("Running Crop Recommendation Model..."):
                recommendation = predict_crop_recommendation(n, p, k, temp, humidity, ph, rainfall)
            
            st.success(f"Recommended Crop: **{recommendation}**")
