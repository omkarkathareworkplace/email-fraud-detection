import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load and clean dataset
df = pd.read_csv(r'email.csv')
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

df = df.dropna(subset=['Email Text', 'Email Type'])
df['label'] = df['Email Type'].apply(lambda x: 1 if 'Phishing' in str(x) else 0)

# 2. Define features (X) and target (y)
X = df['Email Text'].astype(str)
y = df['label']

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Vectorize
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 6. Test with Custom Emails
print("\n--- Testing Custom Emails ---")
custom_emails = [
    "Congratulations! You've won a free iPhone. Click this link immediately to claim your prize.",
    "Hi team, please find the meeting notes attached for our project review tomorrow morning."
]

# Transform custom emails using the same vectorizer
custom_vec = vectorizer.transform(custom_emails)
custom_preds = model.predict(custom_vec)

for email, pred in zip(custom_emails, custom_preds):
    result = "Phishing Email" if pred == 1 else "Safe Email"
    print(f"\nEmail: {email}")
    print(f"Prediction: {result}")