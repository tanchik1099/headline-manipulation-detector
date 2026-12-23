from pathlib import Path
import streamlit as st
import pandas as pd
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).parent
st.set_page_config(page_title="Детектор заголовков", page_icon="📰", layout="wide")

@st.cache_resource
def load_model():
    df = pd.read_csv(ROOT / "data/headlines.csv")
    train = df[df.split == "train"]
    return make_pipeline(FeatureUnion([('word', TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)), ('char', TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))]),LogisticRegression(max_iter=1000,random_state=42)).fit(train.headline,train.label)

names = {"neutral":"Нейтральный", "clickbait":"Кликбейт", "fear":"Запугивание", "emotional":"Эмоциональное давление", "exaggeration":"Преувеличение", "bandwagon":"Давление большинства"}
descriptions = {
    "neutral": "Сообщение о событии без явных манипулятивных признаков.",
    "clickbait": "Интрига и сокрытие существенных подробностей для привлечения внимания.",
    "fear": "Акцент на угрозе, опасности или страхе.",
    "emotional": "Эмоционально окрашенные оценки, вызывающие сильную реакцию.",
    "exaggeration": "Гипербола или чрезмерное усиление значимости события.",
    "bandwagon": "Апелляция к популярности мнения или поведению большинства."
}
examples = {
    "neutral": "В Москве открылась новая станция метро",
    "clickbait": "Вы не поверите, что произошло сегодня в Москве!",
    "fear": "Страшная угроза нависла над жителями города!",
    "emotional": "Возмутительное решение чиновников вызвало гнев жителей!",
    "exaggeration": "Самое грандиозное событие за всю историю человечества!",
    "bandwagon": "Все уже сделали свой выбор, а вы всё ещё сомневаетесь?"
}

st.title("Детектор манипулятивных заголовков")
st.caption("Учебный NLP-проект • Word + Char TF-IDF + Logistic Regression")
analysis, results, about = st.tabs(["Анализ заголовка", "Эксперименты", "Технология"])
with analysis:
    st.info("Модель выявляет языковые признаки, но не проверяет истинность новости и намерения автора.")
    choice = st.selectbox("Пример для проверки", ["Свой заголовок"] + list(examples), format_func=lambda x: names.get(x,x))
    text = st.text_area("Введите заголовок", value=examples.get(choice,""), key="headline_"+choice)
    if st.button("Проверить", type="primary"):
        if not text.strip():
            st.warning("Введите непустой заголовок.")
        else:
            model = load_model()
            label = model.predict([text])[0]
            probs = model.predict_proba([text])[0]
            ranked = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
            left, right = st.columns(2)
            left.metric("Предполагаемый класс", names[label])
            right.metric("Максимальная оценка модели", f"{ranked[0][1]:.1%}")
            st.write(descriptions[label])
            if ranked[0][1] < 0.5:
                st.warning("Низкая оценка ведущего класса: результат неоднозначен. Порог 50% — демонстрационная эвристика, не откалиброванная на данных.")
            st.subheader("Распределение оценок по классам")
            for cls, score in ranked:
                st.progress(float(score), text=f"{names[cls]} — {score:.1%}")
            st.caption("Оценки модели не являются проверенными вероятностями манипуляции.")
    with st.expander("Какие классы различает модель?"):
        for cls, name in names.items():
            st.markdown(f"**{name}.** {descriptions[cls]}")
with results:
    st.subheader("Сравнение четырёх методов")
    metrics = pd.read_csv(ROOT / "results/metrics.csv")
    metrics["method"] = metrics["method"].map({"tfidf":"TF-IDF + Logistic Regression","rubert":"RuBERT-tiny2","llm_few":"Qwen Few-shot","llm_zero":"Qwen Zero-shot"})
    st.dataframe(metrics.rename(columns={"method":"Метод","accuracy":"Accuracy","macro_f1":"Macro-F1"}), hide_index=True)
    for row in metrics.sort_values("macro_f1", ascending=False).itertuples():
        st.progress(float(row.macro_f1), text=f"{row.method} — Macro-F1: {row.macro_f1:.3f}")
    st.caption("Синтетический тест: 30 заголовков. Метрики взяты из results/metrics.csv, а не вычислены заново.")
    st.warning("На validation базовая модель получила нулевой F1. Высокий тестовый результат не доказывает переносимость на реальные новости.")
    st.subheader("Сравнение признаков TF-IDF")
    ablation = pd.read_csv(ROOT / "results/ablation/metrics.csv")
    st.dataframe(ablation, hide_index=True)
    st.bar_chart(ablation.pivot(index="method", columns="split", values="macro_f1"))
    st.caption("Word+Char выбран по validation; внешняя проверка пока не выполнена.")
with about:
    st.subheader("Как работает детектор")
    st.markdown("""
1. Из CSV выбираются только строки с split=train.
2. TF-IDF объединяет признаки слов (1–2) и символьных n-грамм (3–5).
3. Логистическая регрессия обучается различать шесть классов.
4. Для нового заголовка модель вычисляет оценки классов и выбирает наиболее вероятный.
    
В экспериментах также сравниваются RuBERT-tiny2 и Qwen2.5-0.5B-Instruct в режимах zero-shot и few-shot. В приложении используется комбинированный TF-IDF, выбранный по validation.
    
**Ограничения:** синтетические данные, маленький тест, один класс на заголовок, отсутствие контекста статьи.
""")
    st.markdown("[Код и ноутбук на GitHub](https://github.com/tanchik1099/headline-manipulation-detector)")
