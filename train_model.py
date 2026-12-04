import numpy as np
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from pathlib import Path


base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "house_data.csv")
print(df.head())

x = df.drop(columns='price')
y = df['price']

x_train,x_test,y_train,y_test = train_test_split(
    x,y,random_state=42,
    test_size=0.2
    )

numerical_column = [
    "Area",
    "bedrooms",
    "bathrooms",
    "age"
]

categorical_columns =[
    "location"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num",StandardScaler(),numerical_column),
        ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_columns)
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocessing",preprocessor),
        ("model",RandomForestRegressor
        (
            n_estimators=100,
            random_state=42)
        )
    ]
)

pipeline.fit(x_train,y_train)
print("model Train sucessfully.....................!")


y_pred = pipeline.predict(x_test)

mae = mean_absolute_error(y_test,y_pred)
print("MAE",mae)
print(r2_score(y_test,y_pred))
with open(base_dir / "house_pipline.pkl","wb") as f:
    pickle.dump(pipeline,f)
print("pipline exported sucessfully.")
