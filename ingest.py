import os
import pandas as pd
from minsearch import Index

DATA_PATH = os.getenv("DATA_PATH", "./data/recipes-with-nutrition-ids.csv")


def load_index(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    df = df.fillna("")
    documents = df.to_dict(orient="records")

    index = Index(
        text_fields=[
            "recipe_name",
            "source",
            "url",
            "image_url",
            "diet_labels",
            "health_labels",
            "cautions",
            "cuisine_type",
            "meal_type",
            "dish_type",
            "ingredient_lines",
            "ingredients",
            "total_nutrients",
            "daily_values",
        ],
        keyword_fields=["id"],
    )

    index.fit(documents)
    return index
