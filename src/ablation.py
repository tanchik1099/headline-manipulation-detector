from pathlib import Path
import time
import pandas as pd
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/headlines.csv")
labels = sorted(df.label.unique())
train = df[df.split == "train"]
out = ROOT / "results" / "ablation"
out.mkdir(parents=True, exist_ok=True)
assert not df.headline.isna().any()
for a,b in [("train","validation"),("train","test"),("validation","test")]:
    x,y = df[df.split==a],df[df.split==b]
    assert len(x) and len(y), (a,b)
    assert set(x.headline).isdisjoint(y.headline)
    assert set(x.topic_id).isdisjoint(y.topic_id)
    assert set(x.template_id).isdisjoint(y.template_id)

def lr():
    return LogisticRegression(max_iter=1000, random_state=42)

def word():
    return TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)

def char():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True)

models = {
    "dummy": DummyClassifier(strategy="most_frequent"),
    "word": make_pipeline(word(),lr()),
    "char": make_pipeline(char(),lr()),
    "word_char": make_pipeline(FeatureUnion([("word",word()),("char",char())]),lr()),
}
rows = []
for name,model in models.items():
    start = time.perf_counter()
    model.fit(train.headline,train.label)
    fit_seconds = time.perf_counter()-start
    for split in ["validation","test"]:
        part = df[df.split==split].copy()
        start = time.perf_counter()
        pred = model.predict(part.headline)
        seconds = time.perf_counter()-start
        rows.append(dict(method=name,split=split,n=len(part),accuracy=accuracy_score(part.label,pred),macro_f1=f1_score(part.label,pred,labels=labels,average="macro",zero_division=0),fit_seconds=fit_seconds,predict_seconds=seconds))
        part["prediction"] = pred
        part.to_csv(out / f"{name}_{split}_predictions.csv",index=False)
        pd.DataFrame(confusion_matrix(part.label,pred,labels=labels),index=labels,columns=labels).to_csv(out / f"{name}_{split}_confusion.csv")
        pd.DataFrame(classification_report(part.label,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(out / f"{name}_{split}_report.csv")
        if name == "word":
            vec = model.steps[0][1]
            part["known_features"] = [sum(t in vec.vocabulary_ for t in vec.build_analyzer()(s)) for s in part.headline]
            part.to_csv(out / f"{split}_coverage.csv",index=False)
scores = pd.DataFrame(rows)
scores.to_csv(out / "metrics.csv",index=False)
print(scores.to_string(index=False))
