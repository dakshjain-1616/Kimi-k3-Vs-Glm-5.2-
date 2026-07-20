"""Programmatic inference example: load a saved bundle and predict on raw rows.

Usage:
    source venv/bin/activate
    automl train --config configs/titanic.yaml   # if models/best_model.joblib missing
    python examples/example_inference.py
"""

import pandas as pd

from automl.inference.predictor import Predictor


def main() -> None:
    predictor = Predictor.load("models/best_model.joblib")

    # Raw rows — the bundle's fitted preprocessor handles everything.
    passengers = pd.DataFrame([
        {"pclass": 1, "sex": "female", "age": 29.0, "sibsp": 0, "parch": 0,
         "fare": 211.3, "embarked": "C"},
        {"pclass": 3, "sex": "male", "age": 22.0, "sibsp": 1, "parch": 0,
         "fare": 7.25, "embarked": "S"},
    ])

    result = predictor.predict_frame(passengers)
    out = pd.concat([passengers.reset_index(drop=True),
                     result.reset_index(drop=True)], axis=1)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
