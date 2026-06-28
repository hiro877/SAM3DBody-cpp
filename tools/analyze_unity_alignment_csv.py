import csv
import math
import sys


COLS = (
    "frame,bone,endBone,targetSource,dirErrDeg,frontErrDeg,bendErrDeg,twistErrDeg,"
    "bendFlipped,mhrTwist,mhrFront,usePartAxisContinuity,useRotationContinuity,smoothRotations,"
    "localEulerX,localEulerY,localEulerZ,worldEulerX,worldEulerY,worldEulerZ,"
    "mhrTargetX,mhrTargetY,mhrTargetZ,unityFinalX,unityFinalY,unityFinalZ,"
    "mhrFrontX,mhrFrontY,mhrFrontZ,unityFrontX,unityFrontY,unityFrontZ,"
    "mhrBendX,mhrBendY,mhrBendZ,unityBendX,unityBendY,unityBendZ,"
    "twistAxisX,twistAxisY,twistAxisZ,axisSignX,axisSignY,axisSignZ"
).split(",")


BOOL_COLS = {
    "bendFlipped",
    "mhrTwist",
    "mhrFront",
    "usePartAxisContinuity",
    "useRotationContinuity",
    "smoothRotations",
}


def angle_delta(a, b):
    d = b - a
    while d > 180.0:
        d -= 360.0
    while d < -180.0:
        d += 360.0
    return d


def read_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for parts in csv.reader(f):
            if not parts or parts[0] == "frame":
                continue
            if len(parts) != len(COLS):
                print(f"skip bad row len={len(parts)} first={parts[:4]}")
                continue
            row = dict(zip(COLS, parts))
            row["frame"] = int(row["frame"])
            for col in COLS[4:]:
                if col not in BOOL_COLS:
                    row[col] = float(row[col])
            rows.append(row)
    return rows


def summarize_bone(rows, bone):
    by_frame = {}
    for row in rows:
        if row["bone"] == bone:
            by_frame[row["frame"]] = row
    br = [by_frame[k] for k in sorted(by_frame)]
    print(f"\n{bone} n={len(br)}")
    if not br:
        return
    for field in ["frontErrDeg", "localEulerX", "localEulerY", "localEulerZ"]:
        vals = [r[field] for r in br]
        print(f"{field}: min={min(vals):.2f} max={max(vals):.2f}")

    print("frames 25-35")
    for r in br:
        if 25 <= r["frame"] <= 35:
            local = tuple(round(r[f"localEuler{a}"], 1) for a in "XYZ")
            mhr_f = tuple(round(r[f"mhrFront{a}"], 2) for a in "XYZ")
            uni_f = tuple(round(r[f"unityFront{a}"], 2) for a in "XYZ")
            print(f"{r['frame']:02d} front={r['frontErrDeg']:.1f} local={local} mhrF={mhr_f} unityF={uni_f}")

    jumps = []
    for prev, cur in zip(br, br[1:]):
        dx = angle_delta(prev["localEulerX"], cur["localEulerX"])
        dy = angle_delta(prev["localEulerY"], cur["localEulerY"])
        dz = angle_delta(prev["localEulerZ"], cur["localEulerZ"])
        mag = math.sqrt(dx * dx + dy * dy + dz * dz)
        jumps.append((mag, prev, cur, dx, dy, dz))
    print("top localEuler jumps")
    for mag, prev, cur, dx, dy, dz in sorted(jumps, key=lambda x: x[0], reverse=True)[:10]:
        print(
            f"{prev['frame']:02d}->{cur['frame']:02d} mag={mag:.1f} "
            f"d=({dx:.1f},{dy:.1f},{dz:.1f}) front={prev['frontErrDeg']:.1f}->{cur['frontErrDeg']:.1f}"
        )


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/03_Unity/UnityProjects/03_Pleiades_based_Assets/mhr_bone_alignment_log.csv"
    rows = read_rows(path)
    print(f"rows={len(rows)} frames={min(r['frame'] for r in rows)}..{max(r['frame'] for r in rows)}")
    print("bones=" + ",".join(sorted({r["bone"] for r in rows})))
    for bone in ["CH_Spine", "CH_Neck", "CH_Thigh_L", "CH_Thigh_R"]:
        summarize_bone(rows, bone)


if __name__ == "__main__":
    main()
