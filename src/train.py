from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier, IsolationForest
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
from src import config, data_loader, features, utils
import joblib


def run_training():
    """ Fine-tunes models and saves the data, preprocessor pipeline and best models artifacts """
    config.ARTIFACT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.ARTIFACT_PREPROCESSOR_DIR.mkdir(parents=True, exist_ok=True)
    config.ARTIFACT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = data_loader.get_train_test_data()

    utils.save_csv_artifact(config.ARTIFACT_DATA_DIR,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )
    
    base_estimators = [
        ('rf', RandomForestClassifier(
            max_depth=8,
            n_estimators=150,
            random_state=config.RANDOM_STATE
        )),
        ('xgb', XGBClassifier(
            learning_rate=0.01, 
            max_depth=3, 
            n_estimators=1000,
            scale_pos_weight=18, 
            random_state=config.RANDOM_STATE
        ))
    ]

    models = {
        'rf': RandomForestClassifier(
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        ),
        'xgb': XGBClassifier(
            random_state=config.RANDOM_STATE,
            early_stopping_rounds=10,
            eval_metric='logloss'
        ),
        'lr': LogisticRegression(
            random_state=config.RANDOM_STATE,
            max_iter=2000,
            class_weight='balanced'
        ),
        'etrees': ExtraTreesClassifier(random_state=config.RANDOM_STATE),
        'stack': StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(
                class_weight='balanced',
                random_state=config.RANDOM_STATE
            ),
            cv=config.CV,
            n_jobs=-1,
        ),
        'pca_iso_forest': Pipeline([
            ('pca', PCA(n_components=0.95, random_state=config.RANDOM_STATE)),
            ('iforest', IsolationForest(
                random_state=config.RANDOM_STATE,
                n_jobs=-1
            ))
        ])
    }
    
    preprocessor = features.pipeline_assembler()
    X_train_prepared = preprocessor.fit_transform(X_train)

    joblib.dump(preprocessor, config.ARTIFACT_PREPROCESSOR_DIR / "preprocessor.joblib")
    
    X_train_xgb, X_eval, y_train_xgb, y_eval = train_test_split(
        X_train_prepared, y_train,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y_train
    )

    for model_name, grid in config.PARAMS_GRID.items():
        print(f'Fine-tuning {model_name} right now..')
        model = models[model_name]

        if model_name == 'pca_iso_forest':
            scorer = utils.iso_forest_AP_scorer()
        else:
            scorer = 'average_precision'

        search = GridSearchCV(
            model,
            grid,
            scoring=scorer,
            cv=config.CV,
            n_jobs=-1
        )

        if model_name == 'xgb':
            search.fit(
                X_train_xgb, y_train_xgb,
                eval_set=[(X_eval, y_eval)],
                verbose=False
            )

        else:
            search.fit(X_train_prepared, y_train)

        print(f'Best params: {search.best_params_}')
        print(f'Best AP: {(search.best_score_*100).round(2)}%')

        if model_name == 'xgb':
            print('N of trees: ', search.best_estimator_.best_iteration)

        joblib.dump(search.best_estimator_, config.ARTIFACT_MODELS_DIR / f"{model_name}.joblib")

if __name__ == '__main__':
    run_training()