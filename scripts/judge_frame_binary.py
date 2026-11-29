"""규칙 기반 판정기를 프레임 단위 정상/나쁨 이진 문제로 평가해 lateral_study --mode binary의 분류기와 같은 척도로 놓는다.

데이터: lateral_study.build(data/side_p01_v2, 환경 2 포함)와 같은 프레임. 참가자(환경)별 normal 처음 150프레임은
분류기와 같이 평가에서 제외하고, 보정 조건에서는 그 프레임의 neck_forward_offset 중앙값으로 eval_alert_level과 같은
보정(REF_NF로 이동)을 한다. 판정이 '경고'이면 나쁨(경고 기준), '주의' 이상이면 나쁨(주의 기준)으로 따로 센다.
균형정확도는 참가자별 (검출률+정상 정답률)/2를 평균(분류기 표와 같은 방식).
사용: python -m scripts.judge_frame_binary
"""
from __future__ import annotations
import numpy as np, pandas as pd
import sys
import scripts.lateral_study as ls
from scripts.lateral_study import build, baseline_frames, units, ref_unit
from scripts.eval_alert_level import judge_row, REF_NF
from src.logic.decision import WARNING, CAUTION


def main():
    # --sitting: 앉은 회차마다 보정(11/29). 기본은 사람(환경)마다 한 번.
    ls.CALIB_UNIT = "sitting" if "--sitting" in sys.argv else "person"
    d = build("data/side_p01_v2", True); bl = baseline_frames(d)
    u = units(d); bu = set(u.loc[bl])
    ref = {k: ref_unit(d, u, k, bu) for k in u.unique()}
    shift = {k: REF_NF - d.loc[[i for i in bl if u.loc[i] == ref[k]], "neck_forward_offset_m"].median() for k in u.unique()}
    d["unit"] = u
    e = d.drop(index=bl).reset_index(drop=True)
    rows = []
    for cal in (False, True):
        for k, g in e.groupby("pid"):
            lv = np.array([judge_row(r, shift[r["unit"]] if cal else 0.0).posture_level for r in g.to_dict("records")])
            y = (g.pose != "normal").to_numpy()
            for crit, pos in (("경고", lv == WARNING), ("주의 이상", (lv == WARNING) | (lv == CAUTION))):
                tpr, tnr = pos[y].mean(), (~pos[~y]).mean()
                rows.append(dict(보정=cal, 기준=crit, pid=k, env=int(g.env.iloc[0]), 검출률=tpr, 정상정답률=tnr, 균형정확도=(tpr + tnr) / 2))
    R = pd.DataFrame(rows)
    L = ["# 규칙 판정기의 프레임 단위 정상/나쁨 이진 평가", "",
         "lateral_study_binary.md의 분류기와 같은 프레임·같은 평균 방식. 판정기는 학습이 없으므로 환경 2 값은 '환경1→환경2' 행과 비교한다.", "",
         "| 환경 | 보정 | 나쁨 기준 | 검출률 | 정상 정답률 | 균형정확도 | 참가자별 정상 정답률/균형정확도 |", "|---|---|---|---|---|---|---|"]
    for (env, cal, crit), g in R.groupby(["env", "보정", "기준"], sort=False):
        L.append(f"| {env} | {'있음' if cal else '없음'} | {crit} | {g.검출률.mean():.3f} | {g.정상정답률.mean():.3f} | {g.균형정확도.mean():.3f} | "
                 + ", ".join(f"{p} {v:.2f}/{b:.2f}" for p, v, b in zip(g.pid, g.정상정답률, g.균형정확도)) + " |")
    out = "experiments/lateral_study_1129/judge_frame_binary" + ("_sitting" if ls.CALIB_UNIT == "sitting" else "") + ".md"
    L.insert(1, f"\n보정 단위: {ls.CALIB_UNIT}. 임계값은 decision.py 현재값(11/29 재선정), features_2d 화면비 848/480.")
    open(out, "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
