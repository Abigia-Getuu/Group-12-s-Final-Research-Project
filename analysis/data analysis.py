
import pandas as pd
import numpy as np
from scipy import stats

# 1. Load cleaned dataset
df = pd.read_csv('cleaned dataset in csv.csv')
users = df[df['Uses_CBE_Birr'] == 'Yes'].copy()
non_users = df[df['Uses_CBE_Birr'] == 'No'].copy()

users['Aware_Loans_Bin'] = (users['Aware_Digital_Loans'] == 'Yes').astype(int)
users['Used_Loans_Bin'] = (users['Used_Digital_Loans'] == 'Yes').astype(int)

print(f"Total Valid Sample: N = {len(df)} (Users = {len(users)}, Non-Users = {len(non_users)})")

# 2. Descriptive Statistics (RQ1)
for col in ['Age_Group', 'Employment_Status', 'Uses_CBE_Birr']:
    print(f"\n--- {col} ---")
    print(pd.DataFrame({'Count': df[col].value_counts(), 'Percent': (df[col].value_counts(normalize=True)*100).round(1)}))

for col in ['Usage_Duration', 'Usage_Frequency', 'Main_Reason']:
    print(f"\n--- {col} (Users n=64) ---")
    print(pd.DataFrame({'Count': users[col].value_counts(), 'Percent': (users[col].value_counts(normalize=True)*100).round(1)}))

# 3. Likert Scale Reliability (Cronbach's Alpha) & Means
likert_cols = [
    'Likert_Easier_Transactions', 'Likert_Broader_Services',
    'Likert_Reduces_Branch_Visits', 'Likert_Easier_Loans_Credit'
]
k = len(likert_cols)
alpha = (k / (k - 1)) * (1 - users[likert_cols].var(ddof=1).sum() / users[likert_cols].sum(axis=1).var(ddof=1))
print(f"\nCronbach's Alpha (4 Likert Items): {alpha:.3f}")
for col in likert_cols + ['Composite_Inclusion_Score']:
    print(f"  {col:30s}: Mean = {users[col].mean():.2f}, SD = {users[col].std():.2f}, Median = {users[col].median():.1f}")

# 4. Spearman Correlation Analysis (RQ2)
predictors = [
    'Usage_Duration_Code', 'Usage_Frequency_Code', 'Total_Services_Used',
    'Used_DayToDay', 'Used_UtilityBills', 'Used_MerchantPay',
    'Used_CashDepositWithdraw', 'Used_MicroSavingsLoan'
]
outcomes = ['Composite_Inclusion_Score', 'Likert_Easier_Loans_Credit', 'Aware_Loans_Bin', 'Used_Loans_Bin']

print("\n--- Significant Spearman Correlations (p < 0.05) ---")
for p in predictors:
    for o in outcomes:
        rho, pval = stats.spearmanr(users[p], users[o])
        if pval < 0.05:
            print(f"  {p:25s} vs {o:26s}: rho = {rho:.3f}, p = {pval:.4f}")

# 5. Users vs. Non-Users Loan/Micro-Savings Access (Fisher's Exact Test)
table = [
    [(users['Used_Digital_Loans'] == 'Yes').sum(), (users['Used_Digital_Loans'] == 'No').sum()],
    [(non_users['NonUser_Access_MicroSavings_Loans'] == 'Yes').sum(), (non_users['NonUser_Access_MicroSavings_Loans'] == 'No').sum()]
]
odds_ratio, p_fisher = stats.fisher_exact(table)
print(f"\nFisher's Exact Test (Users vs. Non-Users Loan Access): OR = {odds_ratio:.2f}, p = {p_fisher:.4f}")
