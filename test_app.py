"""Run: python test_app.py"""
import os

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = os.path.dirname(os.path.abspath(__file__))


def path(*parts):
    return os.path.join(HERE, *parts)


model = joblib.load(path("model", "model.pkl"))
scaler = joblib.load(path("model", "scaler.pkl"))
names = joblib.load(path("model", "feature_names.pkl"))
examples = pd.read_csv(path("model", "example_companies.csv"))
data = pd.read_csv(path("dataset", "BankruptData.csv"))
data.columns = data.columns.str.strip()


def check_examples():
    original = data.iloc[examples["csv_row"] - 1]
    assert (original["Bankrupt?"].to_numpy() == examples["bankrupt"].to_numpy()).all()
    pd.testing.assert_frame_equal(
        original[names].reset_index(drop=True), examples[names], check_dtype=False
    )
    X = scaler.transform(examples[names])
    proba = model.predict_proba(X)[:, 1]
    flagged = model.predict(X) == 1
    cases = {(1, True): "caught", (1, False): "missed",
             (0, True): "false alarm", (0, False): "correct negative"}
    got = [cases[b, f] for b, f in zip(examples["bankrupt"], flagged)]
    assert got == examples["case"].tolist()
    assert set(got) == set(cases.values())
    return proba, flagged


def check_app(proba, flagged):
    app = AppTest.from_file(path("app.py"), default_timeout=60).run()
    assert not app.exception
    for (_, example), p, f in zip(examples.iterrows(), proba, flagged):
        app.selectbox[0].select(int(example["csv_row"])).run()
        assert not app.exception
        shown = app.error if f else app.success
        assert len(app.error) + len(app.success) == 1
        assert f"{p:.1%}" in shown[0].value
        outcome = "**went bankrupt**" if example["bankrupt"] else "**did not go bankrupt**"
        assert any(outcome in m.value for m in app.markdown)
    assert len(app.slider) == 10
    app.button[0].click().run()
    assert not app.exception
    assert len(app.error) + len(app.success) == 2


if __name__ == "__main__":
    check_app(*check_examples())
    print(f"OK: {len(examples)} examples agree with the saved model and the app")
