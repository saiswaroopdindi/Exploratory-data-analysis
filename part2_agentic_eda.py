import json, pandas as pd
from pathlib import Path
def profile(df): return {'rows':len(df),'columns':list(df.columns),'dtypes':df.dtypes.astype(str).to_dict(),'missing':df.isna().sum().to_dict(),'numeric_summary':df.select_dtypes('number').describe().round(3).to_dict()}
def plan(profile): return [{'question':'Which columns have missing values?','operation':'missing_counts'},{'question':'Which numeric columns are most variable?','operation':'numeric_std'},{'question':'Are duplicate rows present?','operation':'duplicates'}]
def execute(df,steps):
    out=[]
    for s in steps:
        if s['operation']=='missing_counts': result=df.isna().sum().to_dict()
        elif s['operation']=='numeric_std': result=df.select_dtypes('number').std().sort_values(ascending=False).round(3).to_dict()
        else: result={'duplicate_rows':int(df.duplicated().sum())}
        out.append({**s,'result':result})
    return out
def run(df):
    p=profile(df); steps=plan(p); report={'profile':p,'plan':steps,'evidence':execute(df,steps),'review':'Human review required before causal claims or production decisions.'}; Path('agentic_eda_report.json').write_text(json.dumps(report,indent=2,default=str)); return report
