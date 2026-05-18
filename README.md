# Findl-project-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import shap
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# إعدادات
warnings.filterwarnings("ignore")
sns.set_theme(style="ticks")

# 1. قراءة البيانات (تأكد من رفع ملف OnlineNewsPopularity.csv أولاً)
try:
    df = pd.read_csv('OnlineNewsPopularity.csv')
    print("✅ تم تحميل الملف بنجاح!")
except FileNotFoundError:
    print("❌ خطأ: لم يتم العثور على الملف. يرجى رفعه من القائمة الجانبية.")

# تنظيف أسماء الأعمدة
df.columns = [c.strip() for c in df.columns]
df.drop(columns=['url', 'timedelta'], inplace=True, errors='ignore')

# 2. هندسة الميزات
df['is_weekend'] = df[['weekday_is_saturday', 'weekday_is_sunday']].sum(axis=1)
df['total_media'] = df['num_imgs'] + df['num_videos']
df['text_complexity'] = df['n_tokens_content'] * df['n_unique_tokens'] 

# 3. إعداد الهدف (Target)
threshold = df['shares'].median()
df['popular_label'] = (df['shares'] > threshold).astype(int)

X = df.drop(['shares', 'popular_label'], axis=1)
y = df['popular_label']

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# التحجيم (Scaling)
scaler = RobustScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# 4. تدريب النماذج
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

# 5. النتائج والرسوم
print("\n[التقرير النهائي لنموذج Random Forest]")
print(classification_report(y_test, rf_model.predict(X_test)))

plt.figure(figsize=(5,3))
sns.heatmap(confusion_matrix(y_test, rf_model.predict(X_test)), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# 6. تفسير النموذج (عينة صغيرة للسرعة)
explainer = shap.TreeExplainer(rf_model)
X_sample = X_test.iloc[:50, :]
shap_values = explainer(X_sample)
shap.summary_plot(shap_values.values[:,:,1] if len(shap_values.values.shape)==3 else shap_values.values, X_sample)

# 7. اختبار المتانة
X_test_noisy = X_test + np.random.normal(0, 0.1, X_test.shape)
print(f"\nAccuracy under Noise: {accuracy_score(y_test, rf_model.predict(X_test_noisy)):.4f}")
