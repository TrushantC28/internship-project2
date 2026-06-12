# generate_data.py
# Run this ONCE to generate your car evaluation dataset

import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 1728  # standard car evaluation dataset size

# ── Features ──────────────────────────────────────────────
buying_price  = np.random.choice(['low', 'med', 'high', 'vhigh'], n)
maintenance   = np.random.choice(['low', 'med', 'high', 'vhigh'], n)
doors         = np.random.choice(['2', '3', '4', '5more'], n)
persons       = np.random.choice(['2', '4', 'more'], n)
lug_boot      = np.random.choice(['small', 'med', 'big'], n)
safety        = np.random.choice(['low', 'med', 'high'], n)

# ── Generate realistic labels based on features ───────────
labels = []
for i in range(n):
    score = 0

    if buying_price[i] == 'low':    score += 3
    elif buying_price[i] == 'med':  score += 2
    elif buying_price[i] == 'high': score += 1

    if maintenance[i] == 'low':    score += 3
    elif maintenance[i] == 'med':  score += 2
    elif maintenance[i] == 'high': score += 1

    if persons[i] == 'more': score += 3
    elif persons[i] == '4':  score += 2
    else:                     score += 0

    if safety[i] == 'high': score += 3
    elif safety[i] == 'med': score += 2
    else:                    score += 0

    if lug_boot[i] == 'big':  score += 2
    elif lug_boot[i] == 'med': score += 1

    if score >= 11:   labels.append('vgood')
    elif score >= 8:  labels.append('good')
    elif score >= 5:  labels.append('acc')
    else:             labels.append('unacc')

data = pd.DataFrame({
    'buying'     : buying_price,
    'maintenance': maintenance,
    'doors'      : doors,
    'persons'    : persons,
    'lug_boot'   : lug_boot,
    'safety'     : safety,
    'evaluation' : labels        # ← this is what we predict
})

os.makedirs('data', exist_ok=True)
data.to_csv('data/car_data.csv', index=False)
print(f"Dataset created with {len(data)} rows!")
print(data['evaluation'].value_counts())
print(data.head())