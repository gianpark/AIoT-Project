"""2D keypoint 특징 대 깊이 유래 특징, 7명(p01~p07) LOPO, 5클래스(좌우 제외), 보정 없음 / 세션별 보정.

- 데이터(좌표가 있는 로그만): p01 = data/side_p01_v4(11/19, 한 세션), p02 = side_logs 3회차(한 세션), p03 = side_logs 전체(회차=세션),
  p04~p07 = data/side_1126(한 세션, _bad·framing 제외).
- 특징: 2D 23개(features_2d, 가로세로비 848/480), 깊이 유래 7개(no_hip 9개 중 이미지 값 torso_len_sw·wrist_face_sw 제외), 둘 다.
- 보정: 세션별로 시간상 첫 normal의 처음 150프레임 중앙값을 모든 특징에서 뺀다. 세션에 normal이 없으면(p03 r1) 같은 사람의
  시간상 가장 가까운 세션 기준. 기준 프레임은 두 조건 모두에서 학습·평가 제외.
- RF 300그루, class_weight=balanced, 결측은 학습 fold 중앙값+결측 플래그, seed 0~2.
- 지표: 사람별 Macro-F1(그 사람에게 있는 클래스)의 평균, 합친 예측의 클래스별 F1.
사용: python rf_2d_baseline_7p.py <data 폴더> <출력 md>
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from src.features.features_2d import features_2d

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "experiments/rf_2d_baseline_7p.md"
MAP = {"normal": "normal", "neck_hard": "turtle_neck", "neck_light": "turtle_neck", "forward": "forward",
       "back_hard": "lean_back", "back_light": "lean_back", "back_neck": "bad_posture", "chin": "bad_posture",
       "slouch": "bad_posture"}
C5 = ["bad_posture", "forward", "lean_back", "normal", "turtle_neck"]
DEP7 = ["head_depth_m", "chest_depth_m", "neck_forward_offset_m", "head_forward_deg", "elbow_left_deg",
        "elbow_right_deg", "head_up_m"]


def read(path, pid_ok):
    rows = []
    for f in sorted(glob.glob(path)):
        m = re.match(r"side_(p\d+)_(.+?)(_r\d)?\.csv", os.path.basename(f))
        if not m or m[1] not in pid_ok or m[2] not in MAP:
            continue
        x = pd.read_csv(f)
        if len(x) == 0 or "nose_x" not in x or x.nose_x.isna().all():
            continue
        x["p"], x["pose"], x["rep"] = m[1], m[2], (m[3] or "_r1")[1:]
        rows.append(x)
    return rows


def load():
    rows = read(f"{ROOT}/side_p01_v4/side_*.csv", {"p01"})
    rows += [r for r in read(f"{ROOT}/side_logs/side_*.csv", {"p02", "p03"}) if not (r.p.iloc[0] == "p02" and r.rep.iloc[0] != "r3")]
    rows += read(f"{ROOT}/side_1126/side_*.csv", {"p04", "p05", "p06", "p07"})
    D = pd.concat(rows, ignore_index=True)
    D["sess"] = np.where(D.p == "p03", D.p + "_" + D.rep, D.p + "_s1")
    D["y"] = D.pose.map(MAP)
    return D


def calibrate(D, cols):
    base, idx = {}, []
    for s, g in D.groupby("sess"):
        nn = g[g.pose == "normal"]
        if len(nn):
            r0 = nn.groupby("rep").timestamp.min().idxmin()
            first = nn[nn.rep == r0].sort_values("timestamp").head(150)
            base[s] = (first.timestamp.min(), first[cols].median())
            idx += list(first.index)
    C = D.copy()
    for s, g in D.groupby("sess"):
        if s in base:
            b = base[s][1]
        else:
            t = g.timestamp.min()
            b = base[min((k for k in base if k[:3] == s[:3]), key=lambda k: abs(base[k][0] - t))][1]
            print("세션", s, "normal 없음 -> 가장 가까운 세션 기준")
        C.loc[g.index, cols] = g[cols].astype(float) - b
    return idx, C


def prep(tr, te, cols):
    m = tr[cols].median()
    f = lambda d: pd.concat([d[cols].fillna(m), d[cols].isna().astype(int).add_suffix("_na")], axis=1).values
    return f(tr), f(te)


def lopo(D, cols, people, seeds):
    per, pooled_f = [], []
    for s in seeds:
        ys, ps, pf = [], [], []
        for tp in people:
            tr, te = D[D.p.isin(people) & (D.p != tp)], D[D.p == tp]
            Xtr, Xte = prep(tr, te, cols)
            pr = RandomForestClassifier(300, class_weight="balanced", random_state=s, n_jobs=-1).fit(Xtr, tr.y).predict(Xte)
            ys.append(te.y.values); ps.append(pr)
            pf.append(f1_score(te.y, pr, labels=sorted(te.y.unique()), average="macro", zero_division=0))
        per.append(pf)
        pooled_f.append(f1_score(np.concatenate(ys), np.concatenate(ps), labels=C5, average=None, zero_division=0))
    return np.mean(per, 0), np.mean(pooled_f, 0), np.std([np.mean(x) for x in per])


def main(seeds=(0, 1, 2)):
    D = load()
    F2 = features_2d(D)
    D = pd.concat([D, F2], axis=1)
    c2 = list(F2.columns)
    sets = {"2D (23)": c2, "depth-derived (7)": DEP7, "both (30)": c2 + DEP7}
    idx, C = calibrate(D, c2 + DEP7)
    D, C = D.drop(index=idx), C.drop(index=idx)
    people7 = sorted(D.p.unique())
    L = ["# 2D 특징 대 깊이 유래 특징: 7명 LOPO, 5클래스", "",
         "- " + ", ".join(f"{q} {int((D.p == q).sum())}프레임" for q in people7) + " (기준 프레임 제외 후)",
         "- 2D 특징은 가로세로비 848/480(11/29 수정). RF 300그루 balanced, seed 0~2, 결측 A.", ""]
    for title, people in (("7명 (p01~p07)", people7), ("p01~p03만 (표 9와 같은 사람)", ["p01", "p02", "p03"])):
        L += [f"## {title}", "", "| 특징 세트 | 보정 | 사람 평균 Macro-F1 | seed SD | " + " | ".join(people) + " | "
              + " | ".join(C5) + " |", "|---|---|---|---|" + "---|" * (len(people) + len(C5))]
        for nm, cols in sets.items():
            for cal, data in (("없음", D), ("세션별", C)):
                per, pc, sd = lopo(data, cols, people, seeds)
                L.append(f"| {nm} | {cal} | {per.mean():.3f} | {sd:.3f} | " + " | ".join(f"{x:.2f}" for x in per)
                         + " | " + " | ".join(f"{x:.2f}" for x in pc) + " |")
                print(title, nm, cal, round(per.mean(), 3), flush=True)
        L.append("")
    L.append("클래스별 F1은 사람별 예측을 합쳐 계산한 값(seed 평균).")
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
