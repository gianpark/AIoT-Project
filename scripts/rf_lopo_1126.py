"""7명(p01~p07) 사람 단위 교차검증 RF, 5클래스(좌우 lean 제외). 보정 유무 비교 + 학습 인원 효과(p01~p03).
- 특징: rf_lopo_7class SETS['no_hip'] 9개. RF 300그루, class_weight=balanced, 결측은 학습 fold 중앙값 대치+결측 플래그(Mode A).
- 보정: 사람별 가장 이른 normal 녹화 처음 150프레임 중앙값을 모든 특징에서 뺀다. 그 150프레임은 모든 조건에서 학습·평가 제외.
- _bad·framing 녹화, 좌우 lean_neck 녹화 제외. Macro-F1은 평가 대상 사람에게 있는 클래스 기준.
"""
import glob, os, re, sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"  # 사용: python scripts/rf_lopo_1126.py [data]
FEAT = ["head_depth_m", "chest_depth_m", "neck_forward_offset_m", "head_forward_deg", "elbow_left_deg",
        "elbow_right_deg", "torso_len_sw", "head_up_m", "wrist_face_sw"]
MAP = {"normal": "normal", "neck_hard": "turtle_neck", "neck_light": "turtle_neck", "forward": "forward",
       "back_hard": "lean_back", "back_light": "lean_back", "back_neck": "bad_posture", "chin": "bad_posture",
       "slouch": "bad_posture"}
OLD, NEW = ["p01", "p02", "p03"], ["p04", "p05", "p06", "p07"]

def load():
    rows = []
    for d, ps in (("side_logs", OLD), ("side_1126", NEW)):
        for f in sorted(glob.glob(f"{ROOT}/{d}/side_*.csv")):
            m = re.match(r"side_(p\d+)_(.+?)(_r\d)?\.csv", os.path.basename(f))
            if m[1] not in ps or m[2] not in MAP:
                continue
            x = pd.read_csv(f)
            if len(x) == 0:
                continue
            x["p"], x["pose"], x["rep"] = m[1], m[2], (m[3] or "_r1")[1:]
            rows.append(x)
    D = pd.concat(rows, ignore_index=True)
    D["y"] = D.pose.map(MAP)
    return D

def session(D):
    """앉은 세션: p01~p03은 회차(rep)마다 15분 이상 간격으로 다시 앉아 찍었으므로 회차=세션, p04~p07은 한 세션."""
    return np.where(D.p.isin(OLD), D.p + "_" + D.rep, D.p + "_s1")

def baseline_idx(D, per_session):
    """per_session=False: 사람별 가장 이른 rep 이름의 normal 처음 150프레임(이전 방식).
    True: 세션별로 시간상 가장 먼저 찍은 normal 처음 150프레임. 세션에 normal이 없으면(p03 r1) 시간상 가장 가까운 세션의 기준을 쓴다."""
    idx, med = [], {}
    D = D.assign(sess=session(D))
    if not per_session:
        for p, g in D.groupby("p"):
            nn = g[g.pose == "normal"]
            rep = sorted(nn.rep.unique())[0]
            first = nn[nn.rep == rep].sort_values("timestamp").head(150)
            idx += list(first.index)
            for s in g.sess.unique():
                med[s] = first[FEAT].median()
        return idx, med
    base = {}
    for s, g in D.groupby("sess"):
        nn = g[g.pose == "normal"]
        if len(nn):
            first = nn[nn.rep == nn.groupby("rep").timestamp.min().idxmin()].sort_values("timestamp").head(150)
            idx += list(first.index)
            base[s] = (first.timestamp.min(), first[FEAT].median())
    for s, g in D.groupby("sess"):
        if s in base:
            med[s] = base[s][1]
        else:
            t = g.timestamp.min()
            cand = [(abs(v[0] - t), k) for k, v in base.items() if k.startswith(s[:3])]
            med[s] = base[min(cand)[1]][1]
            print("세션", s, "normal 없음 -> 기준", min(cand)[1])
    return idx, med

def prep(tr, te):
    m = tr[FEAT].median()
    f = lambda d: pd.concat([d[FEAT].fillna(m), d[FEAT].isna().astype(int).add_suffix("_na")], axis=1).values
    return f(tr), f(te)

def run(D, test_people, train_pool, seed):
    out = {}
    for tp in test_people:
        tr = D[D.p.isin([q for q in train_pool if q != tp])]
        te = D[D.p == tp]
        Xtr, Xte = prep(tr, te)
        rf = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1).fit(Xtr, tr.y.values)
        pr = rf.predict(Xte)
        labs = sorted(te.y.unique())
        out[tp] = dict(f1=f1_score(te.y, pr, labels=labs, average="macro"), acc=float((pr == te.y.values).mean()),
                       percls={c: f1_score(te.y, pr, labels=[c], average="macro") for c in labs})
    return out

if __name__ == "__main__":
    D = load()
    D["sess"] = session(D)
    idx0, med0 = baseline_idx(D, False)
    idx1, med1 = baseline_idx(D, True)
    idx = sorted(set(idx0) | set(idx1))  # 두 방식의 기준 프레임을 모든 조건에서 제외
    def apply(med):
        X = D.copy()
        for s, mm in med.items():
            X.loc[X.sess == s, FEAT] = X.loc[X.sess == s, FEAT] - mm
        return X.drop(index=idx)
    datas = (("none", D.drop(index=idx)), ("calib", apply(med0)), ("sesscal", apply(med1)))
    res = {}
    for seed in (0, 1, 2):
        for cal, data in datas:
            res[f"{cal}_all7_s{seed}"] = run(data, OLD + NEW, OLD + NEW, seed)
            res[f"{cal}_old3_s{seed}"] = run(data, OLD, OLD, seed)
            print("done", cal, seed, flush=True)
    json.dump(res, open("experiments/rf_lopo_1126_raw.json", "w"))
    print("frames", D.groupby("p").size().to_dict())
