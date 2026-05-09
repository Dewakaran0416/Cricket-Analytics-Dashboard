# =========================================================
# 🏏 ELITE CRICKET ANALYTICS ENGINE
# FINAL COMPLETE NOTEBOOK CODE
# COPY-PASTE DIRECTLY INTO JUPYTER NOTEBOOK
# =========================================================

# =========================================================
# CELL 1 — IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

print("Libraries Loaded Successfully")


# =========================================================
# CELL 2 — LOAD DATASET
# =========================================================

# Dataset paths
matches_path = r"C:\Users\vaish\Documents\cricket-analytics\data\matches.csv"
deliveries_path = r"C:\Users\vaish\Documents\cricket-analytics\data\deliveries.csv"

# Load CSV files
matches = pd.read_csv(matches_path)
deliveries = pd.read_csv(deliveries_path)

print("Datasets Loaded Successfully")

print("\nMatches Shape:", matches.shape)
print("Deliveries Shape:", deliveries.shape)

print("\nMatches Columns:")
print(matches.columns.tolist())

print("\nDeliveries Columns:")
print(deliveries.columns.tolist())

print("\nMatches Preview")
print(matches.head())

print("\nDeliveries Preview")
print(deliveries.head())


# =========================================================
# CELL 3 — DATA CLEANING
# =========================================================

# Remove duplicates
matches.drop_duplicates(inplace=True)
deliveries.drop_duplicates(inplace=True)

# Fill missing values
matches.fillna("Unknown", inplace=True)
deliveries.fillna(0, inplace=True)

print("Missing Values Fixed")


# =========================================================
# CELL 4 — TOSS IMPACT ANALYSIS
# =========================================================

matches['toss_win_match_win'] = (
    matches['toss_winner'] == matches['winner']
).astype(int)

plt.figure(figsize=(8,5))

sns.countplot(
    x='toss_win_match_win',
    data=matches
)

plt.title("Toss Impact on Match Results")
plt.xlabel("Toss Winner Also Won Match")
plt.ylabel("Count")

plt.show()


# =========================================================
# CELL 5 — VENUE ANALYSIS
# =========================================================

# Merge venue into deliveries
venue_data = deliveries.merge(
    matches[['id', 'venue']],
    left_on='match_id',
    right_on='id',
    how='inner'
)

# Average runs per venue
venue_runs = (
    venue_data.groupby('venue')['total_runs']
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

plt.figure(figsize=(12,6))

plt.bar(
    venue_runs['venue'],
    venue_runs['total_runs']
)

plt.xticks(rotation=45)

plt.title("Top High Scoring Venues")
plt.xlabel("Venue")
plt.ylabel("Average Runs")

plt.tight_layout()
plt.show()


# =========================================================
# CELL 6 — TOP BATSMAN ANALYSIS
# =========================================================

# Check if dataset has batsman or batter
if 'batsman' in deliveries.columns:
    batsman_col = 'batsman'
else:
    batsman_col = 'batter'

top_batsmen = (
    deliveries.groupby(batsman_col)['batsman_runs']
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop Batsmen")
print(top_batsmen)

plt.figure(figsize=(12,6))

top_batsmen.plot(kind='bar')

plt.title("Top 10 Run Scorers")
plt.xlabel("Player")
plt.ylabel("Runs")

plt.show()


# =========================================================
# CELL 7 — FEATURE ENGINEERING
# =========================================================

# Current score
deliveries['current_score'] = (
    deliveries.groupby('match_id')['total_runs']
    .cumsum()
)

# Balls bowled
deliveries['balls_bowled'] = (
    deliveries.groupby('match_id')
    .cumcount() + 1
)

# Overs
deliveries['overs'] = (
    deliveries['balls_bowled'] / 6
)

# Wicket indicator
if 'player_dismissed' in deliveries.columns:

    deliveries['is_wicket'] = (
        deliveries['player_dismissed']
        .replace(0, np.nan)
        .notna()
        .astype(int)
    )

else:

    deliveries['is_wicket'] = 0

# Total wickets
deliveries['wickets'] = (
    deliveries.groupby('match_id')['is_wicket']
    .cumsum()
)

# Run rate
deliveries['run_rate'] = (
    deliveries['current_score'] /
    deliveries['overs'].replace(0, 1)
)

# Wickets left
deliveries['wickets_left'] = (
    10 - deliveries['wickets']
)

print("Feature Engineering Completed")


# =========================================================
# CELL 8 — CREATE WIN LABEL
# =========================================================

# Merge winner info
deliveries = deliveries.merge(
    matches[['id', 'winner']],
    left_on='match_id',
    right_on='id',
    how='left'
)

# Win label
deliveries['win'] = (
    deliveries['batting_team'] ==
    deliveries['winner']
).astype(int)

print("Win Labels Created")


# =========================================================
# CELL 9 — SELECT FEATURES
# =========================================================

features = [
    'current_score',
    'overs',
    'wickets_left',
    'run_rate'
]

X = deliveries[features]
y = deliveries['win']

print("Features Selected")


# =========================================================
# CELL 10 — TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Test Split Completed")


# =========================================================
# CELL 11 — TRAIN XGBOOST MODEL
# =========================================================

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed")


# =========================================================
# CELL 12 — MODEL EVALUATION
# =========================================================

preds = model.predict(X_test)

accuracy = accuracy_score(y_test, preds)

print("\nAccuracy Score")
print(accuracy)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, preds))

print("\nClassification Report")
print(classification_report(y_test, preds))


# =========================================================
# CELL 13 — SAVE MODEL
# =========================================================

model_path = r"C:\Users\vaish\Documents\cricket-analytics\models\live_win_model.pkl"

joblib.dump(model, model_path)

print("Model Saved Successfully")


# =========================================================
# CELL 14 — PLAYER IMPACT SCORE
# =========================================================

player_stats = (
    deliveries.groupby(batsman_col)
    .agg({
        'batsman_runs':'sum',
        'ball':'count'
    })
)

player_stats['strike_rate'] = (
    player_stats['batsman_runs'] /
    player_stats['ball']
) * 100

player_stats['impact_score'] = (
    player_stats['batsman_runs'] *
    player_stats['strike_rate']
) / 100

top_players = (
    player_stats.sort_values(
        'impact_score',
        ascending=False
    )
    .head(10)
)

print("\nTop Impact Players")
print(top_players)

plt.figure(figsize=(12,6))

plt.bar(
    top_players.index,
    top_players['impact_score']
)

plt.xticks(rotation=45)

plt.title("Top Player Impact Scores")
plt.xlabel("Player")
plt.ylabel("Impact Score")

plt.tight_layout()
plt.show()


# =========================================================
# CELL 15 — SAMPLE PREDICTION
# =========================================================

sample_input = pd.DataFrame({

    'current_score':[120],
    'overs':[12.5],
    'wickets_left':[6],
    'run_rate':[9.6]

})

prediction = model.predict(sample_input)[0]

probability = model.predict_proba(sample_input)[0]

print("\nPrediction")
print(prediction)

print("\nBatting Team Win Probability")
print(probability[1])

print("\nBowling Team Win Probability")
print(probability[0])


# =========================================================
# CELL 16 — INTERACTIVE PLOTLY CHART
# =========================================================

fig = px.bar(

    x=top_players.index,
    y=top_players['impact_score'],
    title="Top Player Impact Analysis"

)

fig.show()


# =========================================================
# CELL 17 — FINAL SUCCESS MESSAGE
# =========================================================

print("""
=========================================================

🏏 ELITE CRICKET ANALYTICS ENGINE COMPLETED SUCCESSFULLY

=========================================================
""")