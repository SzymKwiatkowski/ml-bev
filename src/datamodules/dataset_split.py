"""Class for splitting the dataset into train/val and test sets."""
from sklearn.model_selection import train_test_split


def basic_split(to_split, train_size: float):
    """
    :param df: dataframe containing data to be split.
    :param train_size: train size for split.
    :return: dataframe containing train, val, and test data.
    """
    return train_test_split(to_split, train_size=train_size, random_state=42)
