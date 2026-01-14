import os

import joblib
import pandas as pd

# Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "Models", 'best_model.pkl')

# Load model
model = joblib.load(MODEL_PATH)


print("----------------Welcome our FAKE news detector-----------------")
while True:
    print("1.predict news")
    print("2.To exit")
    try:
        choice = int(input("Enter your choice: "))
    except ValueError:
        print("Invalid choice. Enter 1 or 2.")
        continue
    if choice == 1:
        text = input("Enter your news article text: ")
        prediction = model.predict([text])[0]
        print("\nReal" if prediction == 0 else "Fake")
    elif choice == 2:
        print("Thank you for using our FAKE news detector")
        break
    else:
        print("Please enter a valid choice")

