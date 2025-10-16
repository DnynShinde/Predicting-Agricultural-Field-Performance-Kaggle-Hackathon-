#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# In[ ]:


# Making predictions after training
def make_predictions(test_fname, predictions_fname, model, features):
    # Load test data
    test_df = pd.read_csv(test_fname)

    # Keep the same columns in test data as in train data
    test_df= test_df.loc[:, features]

    # Fill NaN values
    float_cols = test_df.select_dtypes(include='float').columns
    for col in float_cols:
        unique_count = test_df[col].nunique()
        if unique_count < 20:
            # Fill NaN values with mode of the categorical fature
            test_df[col] = test_df[col].fillna(test_df[col].mode()[0])
        else:
            # Fill NaN values with median of the numeric fatures
            test_df[col] = test_df[col].fillna(test_df[col].median())

    # Select all features except UID for testing
    test_X = test_df[features].drop(columns=["UID"]).to_numpy()

    # Predict using the trained Random Forest model
    preds = model.predict(test_X)

    # Take the predictions and save it in a csv file
    test_uid = test_df[["UID"]].copy()
    test_uid["Target"] = preds.reshape(-1)
    test_uid.to_csv(predictions_fname, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", type=str, help="file path of test.csv")
    parser.add_argument("--predictions-file", type=str, help="save path of predictions")
    args = parser.parse_args()

    # Load the train data
    train_df = pd.read_csv('./train.csv')

    # Drop features which have more than 70% missing data
    train_df = train_df.dropna(axis=1, thresh=int((0.7) * len(train_df)))

    # Removing unnecessary columns
    if 'Latitude' in train_df.columns and 'Longitude' in train_df.columns:
        train_df = train_df.drop(columns=['Latitude', 'Longitude'])

    # Extracting fetaure names
    target_column = 'Target'
    uid = 'UID'
    features = train_df.columns.drop(target_column)

    # Fill NaN values
    float_cols = train_df.select_dtypes(include='float').columns
    for col in float_cols:
        unique_count = train_df[col].nunique()
        if unique_count < 20:
            # Fill NaN values with mode of the categorical fature
            train_df[col] = train_df[col].fillna(train_df[col].mode()[0])
        else:
            # Fill NaN values with median of the numeric fatures
            train_df[col] = train_df[col].fillna(train_df[col].median())

    # Split data into training features and target feature
    X = train_df.drop(columns=[target_column,uid])
    y = train_df[target_column]

    # Initialize the RandomForestClassifier
    rf_inbuilt = RandomForestClassifier(n_estimators=100,max_depth=35,min_samples_split=5, bootstrap=True, random_state=16)

    # Train the Random Forest model
    rf_inbuilt.fit(X.values, y)

    # Functions to make predictions and save them in a csv file
    make_predictions(args.test_file, args.predictions_file, rf_inbuilt, features)

