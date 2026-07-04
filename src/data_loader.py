import pandas as pd
from sklearn.model_selection import train_test_split
from src import config


def load_raw_data():
    """ Loads main dataset """
    return pd.read_csv(config.DATA_PATH)

def get_train_test_data():
    """ Prepares train/test data and labels """
    raw_data = load_raw_data()

    X = raw_data.drop(columns=['UDI', 'Product ID', 'Target', 'Failure Type'])
    y = raw_data['Target']

    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )
     