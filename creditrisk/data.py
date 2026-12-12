from pathlib import Path
import pandas as pd

NUM = ["AMT_INCOME_TOTAL", "YEARS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS"]
CAT = ["FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
       "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE"]
FEATURES = NUM + CAT
SEED = 42

def load_data(root: Path):
    apps = pd.read_csv(root / "application_record.csv")
    records = pd.read_csv(root / "credit_record.csv", dtype={"STATUS": str})
    assert set(records.STATUS.unique()) <= set("XC012345")
    matched = apps.ID.nunique() - len(set(apps.ID) - set(records.ID))
    old_dedup = apps.drop_duplicates(subset=apps.columns.drop("ID"))
    original_matched = len(set(old_dedup.ID) & set(records.ID))
    # Ambiguous applicant identities are excluded rather than resolved arbitrarily.
    duplicates = apps.loc[apps.ID.duplicated(keep=False), "ID"].unique()
    apps = apps.loc[~apps.ID.isin(duplicates)].copy()
    # X means no loan; require at least one observed credit/payment status.
    obs = records.loc[records.STATUS.ne("X")].copy()
    obs["target"] = obs.STATUS.isin(list("12345")).astype(int)
    y = obs.groupby("ID", sort=False).target.max()
    data = apps.merge(y, on="ID", validate="one_to_one")
    data["YEARS_EMPLOYED"] = (-data.DAYS_EMPLOYED.clip(upper=0) / 365.25).round(3)
    data["AGE_BAND"] = pd.cut(-data.DAYS_BIRTH / 365.25, [0,30,45,60,120],
                              labels=["Under 30","30–44","45–59","60+"], right=False).astype(str)
    # Missing occupation is explicitly represented. Neither ID, credit history nor audit-only
    # attributes are features. Identical *model inputs* must stay in the same split.
    data["OCCUPATION_TYPE"] = data.OCCUPATION_TYPE.fillna("Unknown")
    data["group"] = pd.util.hash_pandas_object(data[FEATURES], index=False).astype(str)
    audit = {"application_rows": len(pd.read_csv(root / "application_record.csv", usecols=["ID"])),
             "credit_rows":len(records), "initial_matched_ids": matched,
             "original_notebook_matched_after_dedup":original_matched,
             "ambiguous_application_ids":len(duplicates), "cohort":len(data),
             "unique_profiles":data.group.nunique(), "positive":int(data.target.sum()),
             "prevalence":float(data.target.mean()), "missing_occupation":int(data.OCCUPATION_TYPE.eq("Unknown").sum())}
    return data.reset_index(drop=True), audit
