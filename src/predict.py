# src/predict.py
# Load saved model and predict car evaluation

import joblib
import pandas as pd

BUYING_MAP     = {'low': 0, 'med': 1, 'high': 2, 'vhigh': 3}
MAINTENANCE_MAP= {'low': 0, 'med': 1, 'high': 2, 'vhigh': 3}
DOORS_MAP      = {'2': 0, '3': 1, '4': 2, '5more': 3}
PERSONS_MAP    = {'2': 0, '4': 1, 'more': 2}
LUG_BOOT_MAP   = {'small': 0, 'med': 1, 'big': 2}
SAFETY_MAP     = {'low': 0, 'med': 1, 'high': 2}
LABEL_MAP      = {0: 'acc', 1: 'good', 2: 'unacc', 3: 'vgood'}

def predict_car(buying, maintenance, doors,
                persons, lug_boot, safety,
                model_path='models/best_model.pkl'):
    model = joblib.load(model_path)

    input_data = pd.DataFrame([{
        'buying'     : BUYING_MAP[buying],
        'maintenance': MAINTENANCE_MAP[maintenance],
        'doors'      : DOORS_MAP[doors],
        'persons'    : PERSONS_MAP[persons],
        'lug_boot'   : LUG_BOOT_MAP[lug_boot],
        'safety'     : SAFETY_MAP[safety]
    }])

    prediction = model.predict(input_data)[0]
    label      = LABEL_MAP[prediction]

    print(f"\n🚗 Car Evaluation Result: {label.upper()}")
    print(f"   Buying: {buying} | Maintenance: {maintenance} | "
          f"Doors: {doors} | Persons: {persons}")
    print(f"   Luggage Boot: {lug_boot} | Safety: {safety}")
    return label

if __name__ == '__main__':
    # Test with a sample car
    predict_car(
        buying='low',
        maintenance='low',
        doors='4',
        persons='more',
        lug_boot='big',
        safety='high'
    )