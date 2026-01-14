import os
import joblib
from data_loader import DataLoader
from pipeline import PipelineBuilder
from config_loader import load_config
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,confusion_matrix,accuracy_score,precision_score,recall_score

config = load_config()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE_DIR, 'Data', 'news.csv')


class Train:

    def train_model(self, model_name=None, path=DATA, auto_path = None):

        # Load data
        df = DataLoader(path).load()

        # Label normalization
        df['label'] = df['label'].map({"REAL": 0, "FAKE": 1})

        # Row cleaning (OUTSIDE pipeline)
        df.dropna(subset=['text', 'label'], inplace=True)

        X = df['text']
        y = df['label']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=config['data']['test_size'],
            random_state=config['data']['random_state'],
            stratify=y
        )

        best_score = -1
        best_pipeline = None
        best_model = None

        # AUTO model selection
        if model_name is None:
            for m in config['model']['candidates']:
                pipeline = PipelineBuilder.build_pipeline(m, config)
                pipeline.fit(X_train, y_train)

                preds = pipeline.predict(X_test)
                score = f1_score(y_test, preds)


                if score > best_score:
                    best_score = score
                    best_pipeline = pipeline
                    best_model = m
            joblib.dump(best_pipeline, auto_path)
            return f"MODEL : {best_model}\nF1_Score: {best_score:.4f}"

            # SINGLE model training
        else:
            pipeline = PipelineBuilder.build_pipeline(model_name, config)
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

            summary = (
                f"MODEL : {model_name}\n"
                f"F1_Score : {f1_score(y_test, preds):.4f}\n"
                f"Confusion Matrix : {confusion_matrix(y_test, preds)}\n"
                f"Accuracy : {accuracy_score(y_test, preds):.4f}\n"
                f"Precision : {precision_score(y_test, preds):.4f}\n"
                f"Recall : {recall_score(y_test, preds):.4f}"
            )

            return summary, pipeline