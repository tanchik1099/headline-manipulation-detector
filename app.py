from pathlib import Path
import streamlit as st
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

@st.cache_resource
def load_model():
    df = pd.read_csv(Path(__file__).parent / "data/headlines.csv")
    train = df[df.split == "train"]
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42)).fit(train.headline,train.label)

names = {"neutral":"Нейтральный", "clickbait":"Кликбейт", "fear":"Запугивание", "emotional":"Эмоциональное давление", "exaggeration":"Преувеличение", "bandwagon":"Давление большинства"}
st.title("Детектор манипулятивных заголовков")
st.caption("Учебная модель TF-IDF, обученная на синтетических примерах. Не проверяет истинность новости.")
text = st.text_area("Введите заголовок")
if st.button("Проверить") and text.strip():
    model = load_model()
    label = model.predict([text])[0]
    st.write("Предполагаемый класс:",names[label])
    probs = model.predict_proba([text])[0]
    st.bar_chart(pd.Series(probs,index=[names[x] for x in model.classes_]))
    st.caption("Оценки модели не являются проверенными вероятностями манипуляции.")
