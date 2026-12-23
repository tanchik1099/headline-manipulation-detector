"""Evaluate a frozen, independently labelled CSV; never train on external data."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    df = pd.read_csv(ROOT / "data/headlines.csv")
    train = df[df.split=="train"]
    labels = sorted(train.label.unique())
    ext = pd.read_csv(args.csv)
    required = ["headline","source","url","date","label"]
    if not set(required).issubset(ext.columns) or ext.empty:
        raise ValueError("Nonempty CSV with headline, source, url, date, label required")
    if ext[required].isna().any().any() or any(ext[c].astype(str).str.strip().eq("").any() for c in required):
        raise ValueError("Missing values")
    if set(ext.label) != set(labels):
        raise ValueError("All six classes must be represented")
    if ext.headline.duplicated().any() or ext.url.duplicated().any() or set(ext.headline)&set(df.headline):
        raise ValueError("Duplicate or overlapping headlines")
    if not ext.url.str.match(r"https?://").all():
        raise ValueError("Source URLs required")
    def word():
        return TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    def char():
        return TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
    out = ROOT / "results/external"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,features in [("word",word()),("char",char()),("word_char",FeatureUnion([("word",word()),("char",char())]))]:
        model=make_pipeline(features,LogisticRegression(max_iter=1000,random_state=42))
        model.fit(train.headline,train.label)
        pred=model.predict(ext.headline)
        rows.append({"method":name,"n":len(ext),"accuracy":accuracy_score(ext.label,pred),"macro_f1":f1_score(ext.label,pred,labels=labels,average="macro",zero_division=0)})
        ext.assign(prediction=pred,score=model.predict_proba(ext.headline).max(axis=1)).to_csv(out/f"{name}_predictions.csv",index=False)
        pd.DataFrame(confusion_matrix(ext.label,pred,labels=labels),index=labels,columns=labels).to_csv(out/f"{name}_confusion.csv")
    scores=pd.DataFrame(rows)
    scores.to_csv(out/"metrics.csv",index=False)
    print(scores.to_string(index=False))

if __name__=="__main__":
    main()
