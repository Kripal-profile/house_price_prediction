import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
n = 500 






data = {
    "Area": np.random.uniform(500, 4000, n),
    "bedrooms": np.random.randint(1, 6, n),
    "bathrooms": np.random.randint(1, 5, n),
    "age": np.random.randint(0, 30, n),
    "location":np.random.choice(
        ["Ahmedabad", "Surat", "Vadodara"], n
    )

}

df = pd.DataFrame(data)
print(df)


location_price = {
    "Ahmedabad": 15,
    "Surat":12,
    "Vadodara":10
}

df['price'] = (
    df['Area'] * 0.012
    +df['bedrooms'] *3
    +df['bathrooms']*2
    -df['age']*0.4
    +df['location'].map(location_price)
    +np.random.normal(0,5,n)
)

base_dir = Path(__file__).resolve().parent
df.to_csv(base_dir / "house_data.csv", index=False)