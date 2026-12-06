
import joblib
import sklearn

model = joblib.load("models/model_marine_sentiment.joblib")
tfidf = joblib.load("models/tfidf_marine_sentiment.joblib")

print("Scikit-learn:", sklearn.__version__)
print("Model berhasil dimuat!")
print("Jumlah fitur TF-IDF:", len(tfidf.get_feature_names_out()))
