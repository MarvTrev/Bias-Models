import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

np.random.seed(7)

loan = pd.DataFrame({
    'income': np.random.randint(2500,9000,200),
    'credit': np.random.randint(300,850,200),
    'gender': np.random.randint(0,2,200),
    'approved': np.random.randint(0,2,200)
})

loan.loc[loan['gender']==1, 'approved'] = np.where(loan['income']>5000,1,loan['approved'])
loan.loc[loan['gender']==0, 'approved'] = np.where(loan['income']<4000,0,loan['approved'])

X = loan[['income','credit','gender']]
y = loan['approved']

X_train,X_temp,y_train,y_temp = train_test_split(X,y,test_size=0.4,random_state=42)
X_val,X_test,y_val,y_test = train_test_split(X_temp,y_temp,test_size=0.5,random_state=42)

print("loan splits:", len(X_train), len(X_val), len(X_test))

tree1 = DecisionTreeClassifier(max_depth=3)
tree1.fit(X_train,y_train)
pred1 = tree1.predict(X_test)

log1 = LogisticRegression()
log1.fit(X_train,y_train)
pred2 = log1.predict(X_test)

def eval_model(name, yt, yp):
    print("\n", name)
    print("acc:", round(accuracy_score(yt,yp),2))
    print("prec:", round(precision_score(yt,yp),2))
    print("rec:", round(recall_score(yt,yp),2))
    print("f1:", round(f1_score(yt,yp),2))
    print(confusion_matrix(yt,yp))

eval_model("DecisionTree (loan)", y_test, pred1)
eval_model("LogisticRegresion (loan)", y_test, pred2)

plt.hist(loan[loan['gender']==0]['income'], alpha=0.5, label='F')
plt.hist(loan[loan['gender']==1]['income'], alpha=0.5, label='M')
plt.title("Loan Income Bias")
plt.legend()
plt.show()

recid = pd.DataFrame({
    'race': np.random.randint(0,2,180),
    'priors': np.random.randint(0,10,180),
    'age': np.random.randint(18,70,180),
    'reoffend': np.random.randint(0,2,180)
})

recid.loc[recid['race']==1, 'reoffend'] = np.where(recid['priors']>3,1,recid['reoffend'])
recid.loc[recid['race']==0, 'reoffend'] = np.where(recid['priors']<2,0,recid['reoffend'])

X2 = recid[['race','priors','age']]
y2 = recid['reoffend']

X2_train,X2_temp,y2_train,y2_temp = train_test_split(X2,y2,test_size=0.4,random_state=2)
X2_val,X2_test,y2_val,y2_test = train_test_split(X2_temp,y2_temp,test_size=0.5,random_state=2)

print("\nrecid splits:", len(X2_train), len(X2_val), len(X2_test))

tree2 = DecisionTreeClassifier(max_depth=3)
tree2.fit(X2_train,y2_train)
pred3 = tree2.predict(X2_test)

log2 = LogisticRegression()
log2.fit(X2_train,y2_train)
pred4 = log2.predict(X2_test)

eval_model("DecisionTree (recid)", y2_test, pred3)
eval_model("LogisticRegresion (recid)", y2_test, pred4)

plt.figure(figsize=(5,3))
plt.hist(recid[recid['race']==0]['priors'], alpha=0.5, label='GroupA')
plt.hist(recid[recid['race']==1]['priors'], alpha=0.5, label='GroupB')
plt.title("Recidivism Priors Bias")
plt.legend()
plt.show()

metrics = {
    'loan_tree_acc': accuracy_score(y_test,pred1),
    'loan_log_acc': accuracy_score(y_test,pred2),
    'recid_tree_acc': accuracy_score(y2_test,pred3),
    'recid_log_acc': accuracy_score(y2_test,pred4)
}

print("metricz:", metrics)
pritn("done")
