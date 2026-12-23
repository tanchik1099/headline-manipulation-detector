import unittest
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

class ProjectTests(unittest.TestCase):
    def test_dataset(self):
        df = pd.read_csv(ROOT / "data/headlines.csv")
        self.assertEqual(df.groupby("split").size().to_dict(), {"train":480,"validation":30,"test":30})
        self.assertEqual(df.label.nunique(),6)
        self.assertFalse(df.headline.duplicated().any())
        for col in ("topic_id","template_id"):
            self.assertTrue((df.groupby(col).split.nunique()==1).all())

    def test_metrics(self):
        df = pd.read_csv(ROOT / "results/ablation/metrics.csv")
        self.assertEqual(len(df),8)
        self.assertTrue(df.macro_f1.between(0,1).all())
        self.assertEqual(df[df.split=="validation"].sort_values("macro_f1").iloc[-1].method,"word_char")

    def test_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.text_area[0].set_value("Вы не поверите, что произошло сегодня!")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),2)

if __name__ == "__main__":
    unittest.main()
