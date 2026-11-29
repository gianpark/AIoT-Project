"""규칙 판정기를 프레임 단위 정상/나쁨 이진 문제로 7명(p01~p07, 환경 1, 앞뒤 자세)에 평가한다(11/29).

알림 수준 평가(4.3)는 20초 녹화에서 5초 샘플 3번 연속 경고가 필요해 녹화 길이에 묶이므로, 같은 녹화를 프레임마다 판정한
값을 함께 본다. 판정이 '경고'면 나쁨. 좌우 자세는 제외(키포인트 좌표가 없는 녹화가 있어서 알림 평가와 같게).
보정은 lopo_thresholds.session_shifts와 같은 앉은 회차별 이동, 기준 프레임은 두 조건 모두에서 제외.
임계값은 decision.py 현재값(0.16 / 0.115 / 0.65). 지표: 참가자별 (나쁜 자세 검출률 + 정상 정답률)/2 를 평균.
사용: python -m scripts.judge_frame_binary_7p  → experiments/judge_frame_binary_7p.md
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scripts.eval_1126 import load_all
from scripts.eval_alert_level import judge_row
from scripts.lopo_thresholds import session_shifts
from src.logic.decision import WARNING

LATERAL = ("left_lean_neck", "right_lean_neck")


def main():
    D = load_all()
    D = D[~D.pose.isin(LATERAL)]
    rows = []
    for p, gp in D.groupby("p"):
        shifts, idx = session_shifts(gp)
        g = gp.drop(index=list(idx))
        y = (g.pose != "normal").to_numpy()
        for cal in (False, True):
            lv = np.array([judge_row(r, shifts[r["rep"]] if cal else 0.0).posture_level == WARNING
                           for r in g.to_dict("records")])
            tpr, tnr = lv[y].mean(), (~lv[~y]).mean()
            rows.append(dict(p=p, 보정=cal, 검출률=tpr, 정상정답률=tnr, 균형정확도=(tpr + tnr) / 2, 정상프레임=int((~y).sum())))
    R = pd.DataFrame(rows)
    R.to_csv("experiments/judge_frame_binary_7p.csv", index=False)
    L = ["# 규칙 판정기 프레임 단위 정상/나쁨 (7명, 환경 1, 앞뒤 자세)", "",
         "경고=나쁨. 앉은 회차별 보정, 기준 프레임 제외. 임계값 0.16/0.115/0.65.", "",
         "| 보정 | 검출률 | 정상 정답률 | 균형정확도 | 참가자별 균형정확도 |", "|---|---|---|---|---|"]
    for cal, g in R.groupby("보정"):
        L.append(f"| {'있음' if cal else '없음'} | {g.검출률.mean():.3f} | {g.정상정답률.mean():.3f} | {g.균형정확도.mean():.3f} | "
                 + ", ".join(f"{a} {b:.2f}" for a, b in zip(g.p, g.균형정확도)) + " |")
    open("experiments/judge_frame_binary_7p.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(R.round(3).to_string())


if __name__ == "__main__":
    main()
