

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

#fake loan data
np.random.seed(7)
loan = pd.DataFrame({
    'income': np.random.randint(2500, 9000, 200),
    'credit': np.random.randint(300, 850, 200),
    'gender': np.random.randint(0, 2, 200),
    'approved': np.random.randint(0, 2, 200)
})

# bias so men with high income get approved more often
loan.loc[loan['gender'] == 1, 'approved'] = np.where(loan['income'] > 5000, 1, loan['approved'])
loan.loc[loan['gender'] == 0, 'approved'] = np.where(loan['income'] < 4000, 0, loan['approved'])

X = loan[['income', 'credit', 'gender']]
y = loan['approved']

# split data 60 train, 20 validation, 20 test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print("loan splits:", len(X_train), len(X_val), len(X_test))

# train model
tree1 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree1.fit(X_train, y_train)
pred1 = tree1.predict(X_test)

log1 = LogisticRegression(max_iter=1000, random_state=42)
log1.fit(X_train, y_train)
pred2 = log1.predict(X_test)

# eval function
def eval_model(name, yt, yp):
    print("\n", name)
    print("accuracy:", round(accuracy_score(yt, yp), 2))
    print("precision:", round(precision_score(yt, yp), 2))
    print("recall:", round(recall_score(yt, yp), 2))
    print("f1 score:", round(f1_score(yt, yp), 2))
    print("confusion matrix:\n", confusion_matrix(yt, yp))

# run evals
eval_model("decision tree loan", y_test, pred1)
eval_model("logistic regression loan", y_test, pred2)

# chart  showing bias
plt.hist(loan[loan['gender'] == 0]['income'], alpha=0.5, label='female')
plt.hist(loan[loan['gender'] == 1]['income'], alpha=0.5, label='male')
plt.title("loan income bias")
plt.legend()
plt.show()

# fake recidivism data
recid = pd.DataFrame({
    'race': np.random.randint(0, 2, 180),
    'priors': np.random.randint(0, 10, 180),
    'age': np.random.randint(18, 70, 180),
    'reoffend': np.random.randint(0, 2, 180)
})

# add bias so one group gets higher risk if priors > 3
recid.loc[recid['race'] == 1, 'reoffend'] = np.where(recid['priors'] > 3, 1, recid['reoffend'])
recid.loc[recid['race'] == 0, 'reoffend'] = np.where(recid['priors'] < 2, 0, recid['reoffend'])

X2 = recid[['race', 'priors', 'age']]
y2 = recid['reoffend']

# split same way
X2_train, X2_temp, y2_train, y2_temp = train_test_split(X2, y2, test_size=0.4, random_state=2)
X2_val, X2_test, y2_val, y2_test = train_test_split(X2_temp, y2_temp, test_size=0.5, random_state=2)

print("\nrecid splits:", len(X2_train), len(X2_val), len(X2_test))

# train models
tree2 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree2.fit(X2_train, y2_train)
pred3 = tree2.predict(X2_test)

log2 = LogisticRegression(max_iter=1000, random_state=42)
log2.fit(X2_train, y2_train)
pred4 = log2.predict(X2_test)

# eval again
eval_model("decision tree recid", y2_test, pred3)
eval_model("logistic regression recid", y2_test, pred4)

# chart for bias
plt.figure(figsize=(5, 3))
plt.hist(recid[recid['race'] == 0]['priors'], alpha=0.5, label='group A')
plt.hist(recid[recid['race'] == 1]['priors'], alpha=0.5, label='group B')
plt.title("recidivism priors bias")
plt.legend()
plt.show()

# print quick summary
metrics = {
    'loan_tree': accuracy_score(y_test, pred1),
    'loan_log': accuracy_score(y_test, pred2),
    'recid_tree': accuracy_score(y2_test, pred3),
    'recid_log': accuracy_score(y2_test, pred4)
}

print("\nfinal summary:")
for k, v in metrics.items():
    print(k, "=", round(v, 3))

print("\ndone")
