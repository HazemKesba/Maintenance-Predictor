from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from src import config

class MachineFeatures(BaseEstimator, TransformerMixin):
    """ Calculates new features for the dataset """

    def __init__(self, drop_low_importance=False):
        """ Defines whether columns with low importance to model training are dropped or not """
        self.drop_low_importance = drop_low_importance

    def fit(self, X, y=None):
        self.fitted = True
        return self
    
    def transform(self, X):
        """ Copies main dataset and adds new features while dropping low important columns if allowed """
        X = X.copy()

        X['Power Output'] = X['Rotational speed [rpm]'] * X['Torque [Nm]']
        X['Heat Delta'] = X['Process temperature [K]'] - X['Air temperature [K]']
        X['Overstrain'] = X['Tool wear [min]'] * X['Torque [Nm]']
        X['Chatter Metric'] = X['Rotational speed [rpm]'] / X['Torque [Nm]']

        if self.drop_low_importance:
            X = X.drop(columns=['Tool wear [min]', 'Air temperature [K]', 'Process temperature [K]'])

        return X


def pipeline_assembler():
    """ Assembes the data transformation pipeline """
    features_pipeline = Pipeline([
        ('new_features', MachineFeatures(drop_low_importance=config.DROP_LOW_IMPORTANCE)),
        ('scaler', StandardScaler())
    ])

    data_transformer = ColumnTransformer([
        ('features_pipeline', features_pipeline, ['Rotational speed [rpm]',
                                                'Torque [Nm]', 'Tool wear [min]',
                                                'Air temperature [K]',
                                                'Process temperature [K]']),
        ('cat_encoder', OrdinalEncoder(), ['Type'])
    ])

    return data_transformer