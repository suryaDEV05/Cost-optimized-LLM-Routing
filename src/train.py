from sklearn.linear_model import LogisticRegression

from features import build_feature_table

df=build_feature_table("data/prompts_dataset.csv")

feature_cols=["word_count", "char_count", "has_code_or_math", "has_multipart"]
X=df[feature_cols]
y=df["label"]

model = LogisticRegression()
model.fit(X, y)

preds=model.predict(X)
probs=model.predict_proba(X)

df["predicted_tier"]=preds
df["confidence_complex"]=probs[:,1].round(2)

print(df[[ "label", "predicted_tier", "confidence_complex"]])