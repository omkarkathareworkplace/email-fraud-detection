import streamlit as st
import pandas as pd
import json
import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# App Title and Styling configuration
st.set_page_config(page_title="Email Fraud Detection System", page_icon="🛡️", layout="wide")

# Custom Colorful CSS for modern dark theme with vibrant accents
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    }
    .stButton>button {
        background: linear-gradient(45deg, #6366f1, #a855f7, #ec4899);
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.5rem;
        box-shadow: 0 4px 15px rgba(168, 85, 247, 0.4);
        transition: 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(236, 72, 153, 0.6);
        color: white;
    }
    .card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 20px;
        border-radius: 16px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(4px);
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background: rgba(15, 23, 42, 0.95);
        color: #94a3b8;
        text-align: center;
        padding: 12px;
        font-size: 14px;
        border-top: 1px solid rgba(148, 163, 184, 0.1);
        z-index: 100;
        backdrop-filter: blur(10px);
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Session State for History Tracking
if 'history' not in st.session_state:
    st.session_state['history'] = []

# Cache the model loading and training with absolute path resolution
@st.cache_resource
def load_and_train_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Automatically check common file names for the dataset
    possible_names = ['email.csv', 'emails.csv', 'emails.csv.csv']
    csv_path = None
    for name in possible_names:
        full_path = os.path.join(base_dir, name)
        if os.path.exists(full_path):
            csv_path = full_path
            break
            
    if not csv_path:
        raise FileNotFoundError(f"Could not find any dataset file ({possible_names}) in directory: {base_dir}")
        
    df = pd.read_csv(csv_path)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    
    df = df.dropna(subset=['Email Text', 'Email Type'])
    df['label'] = df['Email Type'].apply(lambda x: 1 if 'Phishing' in str(x) else 0)
    
    X = df['Email Text'].astype(str)
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    vectorizer = TfidfVectorizer(stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    return model, vectorizer

# Lazy-loaded and cached OCR reader
@st.cache_resource
def get_ocr_reader():
    import easyocr
    return easyocr.Reader(['en'], gpu=False)

# Load core ML model quickly on startup with spinner
with st.spinner("🚀 Initializing security model & glowing UI... Please wait."):
    model, vectorizer = load_and_train_model()

# Main Application Header and Navigation Tabs
st.title("🛡️ Email Fraud & Phishing Detection System")
st.markdown("⚡ *Protecting your inbox with advanced machine learning and instant visual verification.*")

app_mode = st.radio("Navigation", ["🔍 Single Email Scanner", "📁 Batch CSV Upload", "📊 Session History"], horizontal=True)

# Additional Setting: Confidence Sensitivity Threshold Slider wrapped nicely
threshold = st.slider("🎯 Model Sensitivity Threshold (%)", min_value=50, max_value=95, value=50, help="Adjust required confidence level to flag as phishing.")
st.markdown("---")

# --- TAB 1: SINGLE EMAIL SCANNER ---
if app_mode == "🔍 Single Email Scanner":
    sender_email = st.text_input("✉️ Sender Email Address (Optional):", placeholder="e.g., support@unverified-bank.com")
    
    # Input Method Selection
    input_method = st.radio("📥 Choose Input Method", ["Type / Paste Text", "Upload Email Screenshot"], horizontal=True)
    
    user_input = ""
    if input_method == "Upload Email Screenshot":
        uploaded_image = st.file_uploader("🖼️ Upload email screenshot (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        
        if uploaded_image is not None:
            image = Image.open(uploaded_image)
            st.image(image, caption="📷 Uploaded Email Screenshot Preview", width=400)
            
            # Extract text using EasyOCR
            with st.spinner("🔍 Loading OCR engine and extracting text from screenshot..."):
                ocr_reader = get_ocr_reader()
                image_np = np.array(image)
                ocr_results = ocr_reader.readtext(image_np)
                user_input = " ".join([res[1] for res in ocr_results])
                
                if user_input.strip():
                    st.success("✨ Text successfully extracted from screenshot!")
                    st.text_area("📝 Extracted Text Preview:", value=user_input, height=150)
                else:
                    st.warning("⚠️ Could not clearly read text from this image. Please try a clearer screenshot or use text input.")
    else:
        user_input = st.text_area("✍️ Paste Email Content Here:", placeholder="Type or paste the email text you want to test...")

    # Action button placed at downside of email input area
    detect_clicked = st.button("🚀 Analyze Email Security")

    if detect_clicked:
        if not user_input or user_input.strip() == "":
            st.warning("⚠️ Please provide or extract some text to analyze.")
        else:
            input_vec = vectorizer.transform([user_input])
            probabilities = model.predict_proba(input_vec)
            
            phishing_prob = probabilities[0][1] * 100
            safe_prob = probabilities[0][0] * 100
            
            is_phishing = phishing_prob >= threshold
            confidence = phishing_prob if is_phishing else safe_prob
            result_label = "Phishing Email" if is_phishing else "Safe Email"
            
            st.session_state['history'].append({
                "Sender": sender_email if sender_email else "N/A",
                "Email Preview": user_input[:50] + "...",
                "Prediction": result_label,
                "Confidence": f"{confidence:.2f}%"
            })
            
            if sender_email:
                suspicious_domains = ["free", "update", "secure", "verify", "support-", "account-"]
                if any(d in sender_email.lower() for d in suspicious_domains):
                    st.warning(f"⚠️ **Domain Warning:** The sender address `{sender_email}` contains words often linked with lookalike domain spoofing.")

            # Display Results with colorful cards
            if is_phishing:
                st.error(f"🚨 **Phishing Email Detected!** (Confidence: **{confidence:.2f}%**)")
                st.markdown("> 🛑 **Security Alert:** This message contains patterns typical of fraudulent or scam messages. Avoid clicking any links.")
            else:
                st.success(f"✅ **Safe Email Confirmed.** (Confidence: **{confidence:.2f}%**)")
                st.markdown("> 🛡️ **Status:** This message appears trustworthy based on historical pattern analysis.")
            
            st.markdown("### 🔍 Suspicious Keyword Analysis")
            suspicious_words = ["free", "win", "urgent", "click", "password", "bank", "account", "verify", "prize", "immediate"]
            found_keywords = [word for word in suspicious_words if word in user_input.lower()]
            
            if found_keywords:
                st.write(f"🚩 **Risk Triggers Identified:** `{', '.join(found_keywords)}`")
            else:
                st.write("✨ **Clean:** No common high-risk scam trigger words detected.")
                
            scan_report = json.dumps({
                "sender": sender_email,
                "content": user_input,
                "prediction": result_label,
                "confidence": f"{confidence:.2f}%",
                "flags": found_keywords
            }, indent=4)
            
            st.download_button(
                label="📥 Download Detailed JSON Report",
                data=scan_report,
                file_name="scan_report.json",
                mime="application/json"
            )

# --- TAB 2: BATCH CSV UPLOAD ---
elif app_mode == "📁 Batch CSV Upload":
    st.markdown("📂 **Upload a CSV file** containing an `Email Text` column to perform bulk scanning.")
    
    uploaded_file = st.file_uploader("Upload Batch CSV file", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if 'Email Text' not in batch_df.columns:
            st.error("❌ Uploaded CSV must contain a column named `Email Text`.")
        else:
            process_clicked = st.button("⚡ Run Batch Scan")
                
            if process_clicked:
                with st.spinner("🔄 Scanning batch dataset..."):
                    texts = batch_df['Email Text'].astype(str)
                    vectors = vectorizer.transform(texts)
                    probs = model.predict_proba(vectors)
                    
                    preds = [1 if probs[i][1] >= (threshold / 100.0) else 0 for i in range(len(texts))]
                    
                    batch_df['Prediction'] = ["Phishing Email" if p == 1 else "Safe Email" for p in preds]
                    batch_df['Confidence'] = [f"{probs[i][preds[i]] * 100:.2f}%" for i in range(len(preds))]
                    
                    st.success("🎉 Batch processing successfully completed!")
                    st.dataframe(batch_df)
                    
                    csv_data = batch_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Results CSV Report",
                        data=csv_data,
                        file_name='phishing_detection_report.csv',
                        mime='text/csv'
                    )

# --- TAB 3: SESSION HISTORY LOG ---
elif app_mode == "📊 Session History":
    st.markdown("📈 **Review all individual email assessments** performed during your active browser session.")
    
    if len(st.session_state['history']) == 0:
        st.info("ℹ️ No scans recorded yet in this session. Head to the Single Email Scanner tab to test some emails!")
    else:
        history_df = pd.DataFrame(st.session_state['history'])
        st.table(history_df)
        
        if st.button("🗑️ Clear History Logs"):
            st.session_state['history'] = []
            st.rerun()

# Permanent Footer for Creator Credits at the Bottom
st.markdown("""
    <div class="footer">
        ✨ Created with passion by <b>Omkar Kathare</b> | 📧 Contact: <a href="mailto:omkarkathareworkplace@gmail.com" style="color: #ec4899; text-decoration: none;">omkarkathareworkplace@gmail.com</a>
    </div>
""", unsafe_allow_html=True)