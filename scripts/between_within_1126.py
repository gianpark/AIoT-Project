"""사람 간 차이 대 회차 간 차이, 7명(p01~p07) 확장 + 세션 보정 전후 사람 간 차이.

- 각 (참가자, 자세, 회차) 로그의 특징 중앙값을 한 점으로 본다. _bad·framing 제외, 좌우 lean_neck 제외(새 참가자에게 없음).
- 회차 간 SD: 회차가 2개 이상인 (참가자, 자세)의 회차 중앙값 SD를 참가자 평균(p01~p03 전 자세, p04~p07은 normal만 해당).
- 참가자 간 SD: 참가자별 회차 평균들의 SD(7명).
- 세션 보정: 세션별 시간상 첫 normal의 처음 150프레임 중앙값을 그 세션의 모든 프레임에서 뺀 뒤 같은 계산.
  p01~p03은 회차=세션, p04~p07은 한 세션, p03 r1은 normal이 없어 시간상 가장 가까운 r2 기준. 기준 프레임은 제외.

사용: python -m scripts.between_within_1126
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.eval_1126 import load_all
from scripts.eval_alert_level import LEAN

FEATURES = ["neck_forward_offset_m", "head_forward_deg", "wrist_face_sw", "head_up_m", "chest_depth_m", "head_depth_m"]
OLD = ["p01", "p02", "p03"]


def session_calibrate(D):
    D = D.copy()
    D["sess"] = np.where(D.p.isin(OLD), D.p + "_" + D.rep, D.p + "_s1")
    base, idx = {}, []
    for s, g in D.groupby("sess"):
        nn = g[g.pose == "normal"]
        if len(nn):
            r0 = nn.groupby("rep").timestamp.min().idxmin()
            first = nn[nn.rep == r0].sort_values("timestamp").head(150)
            base[s] = (first.timestamp.min(), first[FEATURES].median())
            idx += list(first.index)
    C = D.copy()
    for s, g in D.groupby("sess"):
        if s in base:
            b = base[s][1]
        else:
            t = g.timestamp.min()
            b = base[min((k for k in base if k[:3] == s[:3]), key=lambda k: abs(base[k][0] - t))][1]
        C.loc[g.index, FEATURES] = g[FEATURES] - b
    return D.drop(index=idx), C.drop(index=idx)


def points(D):
    D = D[~D.pose.isin(LEAN)]
    return D.groupby(["p", "pose", "rep"])[FEATURES].median().reset_index()


def stats(P, k):
    recs = []
    for pose, g in P.groupby("pose"):
        piv = g.pivot_table(index="p", columns="rep", values=k)
        multi = piv[piv.notna().sum(axis=1) >= 2]
        within = multi.std(axis=1, ddof=1).mean() if len(multi) else np.nan
        between = piv.mean(axis=1).std(ddof=1)
        recs.append((pose, between, within, len(piv)))
    return pd.DataFrame(recs, columns=["pose", "between", "within", "n"])


def main():
    raw, cal = session_calibrate(load_all())
    Pr, Pc = points(raw), points(cal)
    L = ["# 사람 간 차이 대 회차 간 차이: 7명 (p01~p07) + 세션 보정 전후", "",
         "- 각 녹화의 특징 중앙값이 한 점. 좌우 lean_neck·_bad·framing 제외. 자세 9종.",
         "- 회차 간 SD는 회차가 2개 이상인 경우만(p01~p03 전 자세, p04~p07은 normal만). 참가자 간 SD는 7명의 참가자 평균으로.",
         "- 세션 보정: 세션별 첫 normal 처음 150프레임 중앙값을 뺌(p01~p03 회차=세션). 보정 후 normal 자세는 정의상 0 근처라 normal 행은 참고용.", "",
         "| 특징 | 참가자 간 SD 보정 전 | 보정 후 | 감소율 | 회차 간 SD 보정 전 | 보정 후 | 감소율 | 비율 참가자/회차 (보정 전, 자세 중앙값) |",
         "|---|---|---|---|---|---|---|---|"]
    detail = []
    for k in FEATURES:
        r, c = stats(Pr, k), stats(Pc, k)
        nn = r.pose != "normal"
        b0, b1 = r.between[nn].mean(), c.between[nn].mean()
        w0, w1 = r.within[nn].mean(), c.within[nn].mean()
        ratio = (r.between / r.within)[nn].median()
        L.append(f"| {k} | {b0:.4f} | {b1:.4f} | {(1 - b1 / b0) * 100:.0f}% | {w0:.4f} | {w1:.4f} | {(1 - w1 / w0) * 100:.0f}% | {ratio:.2f} |")
        detail.append((k, r, c))
    L += ["", "참가자 간 SD·회차 간 SD는 normal을 뺀 8자세 평균(회차 간은 p01~p03만 해당). 감소율 = 1 - 보정 후/보정 전, 음수는 늘어남.", "", "## 자세별", ""]
    for k, r, c in detail:
        L += [f"**{k}**", "", "| 자세 | 참가자 간 SD 보정 전 | 보정 후 | 회차 간 SD 보정 전 | 보정 후 | 참가자 수 |", "|---|---|---|---|---|---|"]
        for a, b in zip(r.itertuples(), c.itertuples()):
            L.append(f"| {a.pose} | {a.between:.4f} | {b.between:.4f} | {a.within:.4f} | {b.within:.4f} | {a.n} |")
        L.append("")
    open("experiments/between_within_1126.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
