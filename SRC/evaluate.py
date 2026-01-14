import joblib

from train import Train
import os
from config_loader import load_config
config = load_config()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "Data", 'news.csv')
REPORT_DIR = os.path.join(BASE_DIR, "Reports")
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(REPORT_DIR, "metrics.txt")
MODEL_DIR = os.path.join(BASE_DIR, "Models")
os.makedirs(MODEL_DIR, exist_ok=True)
AUTO_BEST_MODEL_PATH = os.path.join(MODEL_DIR, "auto_best_model.pkl")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
trainer = Train()
with open(REPORT_PATH, 'w') as f:
    pass
# model selcts auto based on best f1_score
best_model = trainer.train_model(None, DATA_PATH, AUTO_BEST_MODEL_PATH)
with open(REPORT_PATH, 'a') as f:
    f.writelines(f"Auto selected best model :\n{best_model}\n\n {"==" * 10}")

manual_result = {}
# Model selcts manually based on observe marix as per our requirement
for model in config["model"]['candidates']:
    result,pipeline = trainer.train_model(model, DATA_PATH,)
    manual_result[model] = pipeline
    with open(REPORT_PATH, 'a') as f:
        f.writelines(f"\n{result}\n {"--" * 10}")

# After observing metrics manual selcted model
Manual_model_name = ('svm')
joblib.dump(manual_result[Manual_model_name], BEST_MODEL_PATH)