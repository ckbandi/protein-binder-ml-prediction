import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn import model_selection
from sklearn import preprocessing
from sklearn import linear_model
from sklearn import metrics
from sklearn import pipeline
from sklearn import tree
from sklearn import ensemble

rng = np.random.default_rng(42)

n = 2000

length = rng.integers(60, 201, n)

hydrophobicity = rng.uniform(0.25, 0.65, n)

net_charge = rng.normal(0, 5, n)

plddt = rng.uniform(50, 98, n)

interface_pae = rng.uniform(2, 25, n)

interface_area = rng.uniform(400, 1800, n)

h_bonds = rng.poisson(8, n)

z = (
    -1.5
    + 0.05 * (plddt - 75)
    - 0.12 * (interface_pae - 10)
    + 0.002 * (interface_area - 1000)
    + 0.15 * (h_bonds - 8)
    - 8 * (hydrophobicity - 0.45)**2
    - 0.02 * net_charge**2
    + rng.normal(0, 0.8, n)
)

binding_probability = expit(z)

binding = rng.binomial(1, binding_probability)

df = pd.DataFrame({
    "Protein_ID": [f"P{i+1:04d}" for i in range(n)],
    "Length": length,
    "Hydrophobicity": hydrophobicity,
    "Net_charge": net_charge,
    "pLDDT": plddt,
    "Interface_PAE": interface_pae,
    "Interface_area": interface_area,
    "H_bonds": h_bonds,
    "Binding": binding
})

#Inspect the dataset and check data quality.
print(df.head(1))
print("Any null?",df.isna().sum().sum())
print("Duplicates?", df.duplicated().sum())

#Separate features and target.
X = df.drop(columns=["Protein_ID", "Binding"])
y_exp = df["Binding"]
print(X.head(1))

#Split the dataset appropriately

X_train, X_test, y_train, y_test = model_selection.train_test_split(
                                    X, y_exp,
                                    test_size=0.2,
                                    train_size=0.8,
                                    random_state=42,
                                    shuffle=True,
                                    stratify=y_exp
                                )

#Perform EDA and explain your observations.
#Feature distributions - How are the individual features distributed? Are their scales different?
X_train.describe()
# X_train.hist(bins=30, figsize=(14, 10))
# plt.tight_layout()
# plt.show()

#Class distribution - Is the dataset balanced between binders and non-binders
y_train.value_counts()

#Correlation analysis - Which features have linear associations with binding? Are features correlated with each other?
train_df = X_train.copy()
train_df["Binding"] = y_train
corr = train_df.corr()
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(ticks=range(len(train_df.columns)), labels=train_df.columns, rotation=45, ha="right")
plt.yticks(ticks=range(len(train_df.columns)), labels=train_df.columns)
plt.show()
corr_no_diag = corr.drop(index="Binding", columns="Binding").to_numpy().copy()
np.fill_diagonal(corr_no_diag, -np.inf)
idx1 = np.argsort(corr_no_diag,axis=None)[::-1]
top_idx = idx1[::2][:3]
row,col = np.unravel_index(top_idx, corr_no_diag.shape)
print(corr.columns[row],corr.columns[col],corr_no_diag[row,col])

binding_corr = corr["Binding"].drop("Binding")
binding_corr = binding_corr.sort_values(key=np.abs, ascending=False)
print(binding_corr)

#Nonlinear relationships - how binding probability changes with each input feature?
fig, axes = plt.subplots(2, 4, figsize=(12, 5))
axes = axes.flatten()
for j,i in enumerate(X_train.columns):
  groups = pd.qcut(
      train_df[i],
      q=10,
      duplicates="drop"
  )
  hit_rate = train_df.groupby(groups, observed=True)["Binding"].mean()
  feature_mean = train_df.groupby(groups, observed=True)[i].mean()
  axes[j].plot(feature_mean,hit_rate)
  axes[j].set_xlabel(i)
  axes[j].set_ylabel("Binding hit rate")
  axes[j].set_ylim(0, 1)

for ax in axes[len(X_train.columns):]:
    ax.set_visible(False)
fig.tight_layout()
fig.show()

#Standardization

scaler = preprocessing.StandardScaler(
    copy=True,
    with_mean=True,
    with_std=True
)

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(np.mean(X_train_scaled,axis=0), np.std(X_train_scaled, axis=0))
print(np.mean(X_test_scaled,axis=0), np.std(X_test_scaled,axis=0))

#initialize the logistic regression model

model = linear_model.LogisticRegression(
    penalty= None,
    C=1.0,
    solver = "lbfgs",
    max_iter = 1000
)

#training the model
model.fit(X_train_scaled, y_train)
print("Model parameters",model.coef_, model.intercept_)

#Model evaluation

p_train = model.predict_proba(X_train_scaled)[:,1]
loss_train = metrics.log_loss(y_train, p_train)
print("Train BCE is", loss_train)

y_train_mean = np.mean(y_train)
null_train = np.full((len(y_train),),y_train_mean)
null_train_loss = metrics.log_loss(y_train, null_train)
print("Null train model BCE is ",null_train_loss)

#Model test
p_test = model.predict_proba(X_test_scaled)[:,1]
loss_test = metrics.log_loss(y_test, p_test)
print("Test BCE is", loss_test)
null_test = np.full((len(y_test),),y_train_mean)
null_test_loss = metrics.log_loss(y_test, null_test)
print("Null test model BCE is ",null_test_loss)

#Model accuracy testing
y_pred = model.predict(X_test_scaled)
cm = metrics.confusion_matrix(
        y_test,
        y_pred,
        labels=None,
        sample_weight=None,
        normalize=None
    )
tn, fp, fn, tp = cm.ravel()

print("Confusion matrix:\n", cm)

print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

accuracy = metrics.accuracy_score(y_test, y_pred) #Fraction of correct predictions
precision = metrics.precision_score(y_test, y_pred) #Fraction of predicted binders that actually bind
recall = metrics.recall_score(y_test, y_pred) #Fraction of actual binders successfully identified
f1score = metrics.f1_score(y_test, y_pred)
roc_auc = metrics.roc_auc_score(y_test, p_test)

print(f"Accuracy:, {accuracy:.2%}")
print(f"Precision:, {precision:.2%}")
print(f"Recall:, {recall:.2%}")
print("ROC-AUC:",roc_auc)

#Cross-validation

model_pipeline = pipeline.make_pipeline(
    preprocessing.StandardScaler(),
    linear_model.LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=1000
    )
)
cv = model_selection.StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
cv_results = model_selection.cross_validate(
    estimator=model_pipeline,
    X=X_train,
    y=y_train,
    cv=cv,
    return_train_score=True,
    scoring=["accuracy", "precision", "recall",
             "f1", "roc_auc", "neg_log_loss"]
)

print(cv_results.keys())

for k in cv_results.keys():
  if k in ["fit_time", "score_time"]:
    continue
  if k == "test_neg_log_loss":
    print(f"{k} mean:{-np.mean(cv_results[k]):.4f}")
  else:
    print(f"{k} mean:{np.mean(cv_results[k]):.4f}")
  print(f"{k} std:{np.std(cv_results[k]):.4f}")


#Feature Engineering
X_train_fe = X_train.copy()
X_train_fe["Net_charge_sq"] = X_train_fe["Net_charge"]**2
cv_results_fe = model_selection.cross_validate(
    estimator=model_pipeline,
    X=X_train_fe,
    y=y_train,
    cv=cv,
    return_train_score=True,
    scoring=["accuracy", "precision", "recall",
             "f1", "roc_auc", "neg_log_loss"]
)
for k in cv_results_fe.keys():
  if k in ["fit_time", "score_time"]:
    continue
  if k == "test_neg_log_loss":
    print(f"{k}_fe mean:{-np.mean(cv_results_fe[k]):.4f}")
  else:
    print(f"{k}_fe mean:{np.mean(cv_results_fe[k]):.4f}")
  print(f"{k}_fe std:{np.std(cv_results_fe[k]):.4f}")

#Hyperparameter optimization using L2 tuning
model_pipeline_l2 = pipeline.make_pipeline(
    preprocessing.StandardScaler(),
    linear_model.LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        max_iter=1000
    )
)
C_values = np.logspace(-4, 4, 9)
train_scores_l2, val_scores_l2 = model_selection.validation_curve(
    estimator=model_pipeline_l2,
    X=X_train_fe,
    y=y_train,
    param_name="logisticregression__C",
    param_range=C_values,
    cv=cv,
    scoring="roc_auc"
)
train_scores_l2_mean = np.mean(train_scores_l2,axis=1)
train_scores_l2_std = np.std(train_scores_l2,axis=1)
val_scores_l2_mean = np.mean(val_scores_l2,axis=1)
val_scores_l2_std = np.std(val_scores_l2,axis=1)

#Decision tree model

model_dt = tree.DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

cv_results_dt = model_selection.cross_validate(
    estimator=model_dt,
    X=X_train,
    y=y_train,
    cv=cv,
    return_train_score=True,
    scoring=["accuracy", "precision", "recall",
             "f1", "roc_auc", "neg_log_loss"]
)

#Hyperparameter tuning: Tree Depth
depths = [1, 2, 3, 4, 5, 7, 10, 15, 20, None]

train_scores, val_scores = model_selection.validation_curve(
    estimator=model_dt,
    X=X_train,
    y=y_train,
    param_name="max_depth",
    param_range=depths,
    cv=cv,
    scoring="roc_auc"
)

train_scores_mean = np.mean(train_scores,axis=1)
train_scores_std = np.std(train_scores,axis=1)
val_scores_mean = np.mean(val_scores,axis=1)
val_scores_std = np.std(val_scores,axis=1)
depth_labels = [str(d) for d in depths]

#Random Forest

model_rf = ensemble.RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    random_state=42
)

cv_results_rf = model_selection.cross_validate(
    estimator=model_rf,
    X=X_train,
    y=y_train,
    cv=cv,
    return_train_score=True,
    scoring=["accuracy", "precision", "recall",
             "f1", "roc_auc", "neg_log_loss"]
)

depths = [1, 2, 3, 4, 5, 7, 10, 15, 20, None]
train_scores_rf, val_scores_rf = model_selection.validation_curve(
    estimator=model_rf,
    X=X_train,
    y=y_train,
    param_name="max_depth",
    param_range=depths,
    cv=cv,
    scoring="roc_auc"
)

train_scores_rf_mean = np.mean(train_scores_rf,axis=1)
train_scores_rf_std = np.std(train_scores_rf,axis=1)
val_scores_rf_mean = np.mean(val_scores_rf,axis=1)
val_scores_rf_std = np.std(val_scores_rf,axis=1)

#Hyperparameter tuning using GridSearchCV
param_grid = {
    "max_depth": [2, 3, 4, 5, 7],
    "min_samples_leaf": [1, 5, 10, 20],
    "n_estimators": [50, 100, 200]
}
grid_rf = model_selection.GridSearchCV(
    estimator=model_rf,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    return_train_score=True,
    n_jobs=-1,
    refit=True
)
grid_rf.fit(X_train, y_train)

print("Best parameters:", grid_rf.best_params_)

print("Best validation ROC-AUC:", grid_rf.best_score_)

idx = grid_rf.best_index_

print("Mean training ROC-AUC:",
      grid_rf.cv_results_["mean_train_score"][idx])

print("Validation standard deviation:",
      grid_rf.cv_results_["std_test_score"][idx])

#Final Model Fit and Test 
X_test_fe = X_test.copy()
X_test_fe["Net_charge_sq"] = X_test_fe["Net_charge"]**2
model_pipeline = pipeline.make_pipeline(
    preprocessing.StandardScaler(),
    linear_model.LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=1000
    )
)

model_fe = model_pipeline.fit(X_train_fe, y_train)
p_test_final = model_fe.predict_proba(X_test_fe)[:, 1]
loss_test_final = metrics.log_loss(y_test, p_test_final)
print("Test BCE based on Final Model is", loss_test_final)
#Final Model accuracy testing
y_pred_final = model_fe.predict(X_test_fe)
cm_final = metrics.confusion_matrix(
        y_test,
        y_pred_final,
        labels=None,
        sample_weight=None,
        normalize=None
    )
tn_final, fp_final, fn_final, tp_final = cm_final.ravel()
auc_final = metrics.roc_auc_score(y_test, p_test_final)
print(auc_final)
print("Confusion matrix:\n", cm_final)
print("True negatives:", tn_final)
print("False positives:", fp_final)
print("False negatives:", fn_final)
print("True positives:", tp_final)


#Data presentation
baseline_mean=[]
baseline_std=[]
fe_mean=[]
fe_std=[]
dt_mean=[]
dt_std=[]
rf_mean=[]
rf_std=[]
metric_names = []
for k in cv_results.keys():
  if k in ["fit_time", "score_time"]:
    continue
  metric_names.append(k)
  if k in ["test_neg_log_loss", "train_neg_log_loss"]:
    baseline_mean.append(-np.mean(cv_results[k]))
    fe_mean.append(-np.mean(cv_results_fe[k]))
    dt_mean.append(-np.mean(cv_results_dt[k]))
    rf_mean.append(-np.mean(cv_results_rf[k]))
  else:
    baseline_mean.append(np.mean(cv_results[k]))
    fe_mean.append(np.mean(cv_results_fe[k]))
    dt_mean.append(np.mean(cv_results_dt[k]))
    rf_mean.append(np.mean(cv_results_rf[k]))
  baseline_std.append(np.std(cv_results[k]))
  fe_std.append(np.std(cv_results_fe[k]))
  dt_std.append(np.std(cv_results_dt[k]))
  rf_std.append(np.std(cv_results_rf[k]))

x = np.arange(len(metric_names))
w = 0.4
gap = 0.02
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x-w/2, baseline_mean, width=w-gap, yerr=baseline_std, capsize=4, label="Baseline", color="teal")
ax.bar(x+w/2, fe_mean, width=w-gap, yerr=fe_std, capsize=4, label="Feature Engineered", color="#B40426")
ax.set_xlabel("Performance metrics")
ax.set_xticks(x)
ax.set_xticklabels(metric_names, fontweight="bold", rotation=45,ha='right')
ax.set_ylabel("Score")
ax.set_ylim(0,1)
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()

fig1,ax1 = plt.subplots(figsize=(9,4))
ax1.errorbar(C_values, train_scores_l2_mean, yerr=train_scores_l2_std, marker="o", capsize=4, label="Train Score", color="blue")
ax1.errorbar(C_values, val_scores_l2_mean, yerr=val_scores_l2_std, marker="*",capsize=4, label="Validation Score", color="#B40426")
ax1.set_xlabel("C-value")
ax1.set_ylabel("Score")
ax1.set_xscale("log")
# ax1.set_ylim(0,1.2)
ax1.set_title("Hyper parameter C-value optimization Logistic regression")
ax1.legend()
fig1.tight_layout()
plt.show()

rows = zip(baseline_mean, fe_mean, dt_mean, rf_mean)

df_table = pd.DataFrame(
    rows, columns=["Baseline Mean", "FE Mean", "DT Mean", "RF Mean"], index=metric_names
)

print(df_table.round(4))


fig2,ax2 = plt.subplots(figsize=(9,4))
ax2.errorbar(depth_labels, train_scores_mean, yerr=train_scores_std, marker="o", capsize=4, label="Train Score", color="blue")
ax2.errorbar(depth_labels, val_scores_mean, yerr=val_scores_std, marker="*",capsize=4, label="Validation Score", color="#B40426")
ax2.set_xlabel("Train depth")
ax2.set_ylabel("Score")
# ax2.set_ylim(0,1.2)
ax2.legend()
ax2.set_title("Decision Tree Depth Optimization")
fig2.tight_layout()
plt.show()

fig3,ax3 = plt.subplots(figsize=(9,4))
ax3.errorbar(depth_labels, train_scores_rf_mean, yerr=train_scores_rf_std, marker="o", capsize=4, label="Train Score", color="blue")
ax3.errorbar(depth_labels, val_scores_rf_mean, yerr=val_scores_rf_std, marker="*",capsize=4, label="Validation Score", color="#B40426")
ax3.set_xlabel("Train depth")
ax3.set_ylabel("Score")
# ax3.set_ylim(0,1.2)
ax3.legend()
ax3.set_title("Random Forest Depth Optimization")
fig3.tight_layout()
plt.show()
