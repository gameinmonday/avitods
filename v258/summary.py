"""Evaluate the frozen criteria and estimate the tradeoff of openings for contacts."""
from v258.stack import OUT,NAMES,freeze,np,pd


def main():
    freeze()
    direct=pd.read_csv(OUT/"contacts.csv",dtype={"period":str},float_precision="round_trip")
    mask=pd.read_csv(OUT.parent/"masked.csv",float_precision="round_trip")
    rows=[]
    for ref in ["v248","v225"]:
        diff=pd.read_csv(OUT/f"vs_{ref}.csv",dtype={"period":str},float_precision="round_trip")
        for model in NAMES:
            paired=diff[diff.model==model].set_index("period")
            d=paired.delta
            a=direct[(direct.reference==ref)&(direct.model==model)].set_index("period")
            stress=mask[(mask.reference==ref)&(mask.model==model)].set_index("period")
            folds=int((d[[f"d3_{i}" for i in range(5)]]>0.).sum())
            tests={k:d[k] for k in ("early","3","4","all","late")}
            tests.update(weighted_all=paired.loc["all","weighted_delta"],
                         weighted_late=paired.loc["late","weighted_delta"],gap=a.loc["gap","delta"],
                         mask_late=stress.loc["late","delta"],mask_gap=stress.loc["gap","delta"])
            for p in ("late","gap"):
                file=OUT.parent/f"checks/{p}.csv" if ref=="v248" else OUT.parent/f"checks/{p}_vs_v225.csv"
                data=pd.read_csv(file,float_precision="round_trip")
                h=data[data.model==model].set_index("scenario")
                assert abs(h.loc["full","delta"]-a.loc[p,"delta"])<2.e-15
                assert abs(h.loc["test_mix","delta"]-stress.loc[p,"delta"])<2.e-15
            good=min(tests.values())>0 and folds>=3 and min(a.loc[["all","late"],"contact_delta"])>=-1.e-14
            rows.append(dict(reference=ref,model=model,passes=good,folds=folds,**tests,
                contact_all=a.loc["all","contact_delta"],contact_late=a.loc["late","contact_delta"],
                contact_gap=a.loc["gap","contact_delta"]))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT.parent/"gate.csv",index=False)
    print(frame.round(8).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
