#!/usr/bin/env python3
"""
beatsync — מסנכרן חיתוכי ריל רב-סצנתי לביט של הפסקול.

העיקרון: החומר הגלמי כבר אושר, לא נוגעים בו. מתאימים את *נקודות
החיתוך* לרשת הביטים של הטראק, ועל כל חיתוך שנוחת על ביט שמים אפקט
מעבר. זה מה שהופך את הסנכרון למורגש.

שני מצבים:

  build  — בונה את הרצף המסונכרן מהשוטים הגולמיים
    python3 beatsync.py build --track music.mp3 --shots a.mp4 b.mp4 c.mp4 d.mp4 \
        --out out/ [--target 3.0] [--fps 30] [--punch] [--flash] [--start 0.5]

  check  — מודד סרטון קיים: איפה החיתוכים מול הביט
    python3 beatsync.py check video.mp4

הכלי לא שומע כלום. הוא מודד. דיוק מדוד: הטיה 0.09ms, סטיית תקן 0.9ms
(כויל מול טראק שהאמת שלו ידועה). פער קטן מ-3ms אינו ממצא.
דורש numpy בלבד. ffmpeg נמצא אוטומטית (PATH או ffmpeg-static של Remotion).
"""
import argparse, os, re, shutil, subprocess, sys

# numpy מיובא בעצלתיים כדי ש---help יעבוד גם בלי התקנה
np = None


def NP():
    global np
    if np is None:
        try:
            import numpy
        except ImportError:
            sys.exit("חסר numpy. להתקין:  pip3 install numpy")
        np = numpy
    return np

SR = 22050
HOP = 512
NFFT = 2048
TOOL_PRECISION = 0.003   # דיוק מדוד אחרי כיול: הטיה 0.09ms, סט"ק 0.9ms


# ---------------------------------------------------------------- ffmpeg

def find_ffmpeg():
    """ffmpeg ממשתנה סביבה, מה-PATH, או מ-ffmpeg-static של פרויקט Remotion.

    משתנה הסביבה קודם: בלעדיו הסקריפט עובד רק כשמריצים אותו ליד פרויקט
    Remotion, ומת בשקט בכל הרצה אוטומטית ממקום אחר."""
    env = os.environ.get("BEATSYNC_FFMPEG")
    if env and os.path.isfile(env):
        return env
    p = shutil.which("ffmpeg")
    if p:
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    for up in (here, os.path.dirname(here), os.getcwd()):
        for rel in ("node_modules/ffmpeg-static/ffmpeg",
                    "reel/node_modules/ffmpeg-static/ffmpeg",
                    "assets/template/node_modules/ffmpeg-static/ffmpeg"):
            c = os.path.join(up, rel)
            if os.path.isfile(c):
                return c
    sys.exit(
        "לא נמצא ffmpeg. שלוש דרכים לתקן:\n"
        "  brew install ffmpeg                              (מק)\n"
        "  sudo apt install ffmpeg                          (לינוקס)\n"
        "  export BEATSYNC_FFMPEG=/נתיב/מלא/אל/ffmpeg        (בינארי קיים)")


# ⚠️ עצל בכוונה. עם קריאה ברמת המודול אפילו --help נופל כשאין ffmpeg,
# והמשתמש לא יכול אפילו לקרוא מה הכלי עושה לפני שהוא מתקין משהו.
_FFMPEG = None


def ffmpeg():
    global _FFMPEG
    if _FFMPEG is None:
        _FFMPEG = find_ffmpeg()
    return _FFMPEG


def run(args):
    return subprocess.run([ffmpeg()] + args, capture_output=True, text=True)


# ---------------------------------------------------------------- ניתוח אודיו

def pcm(path):
    out = subprocess.run(
        [ffmpeg(), "-v", "error", "-i", path, "-map", "a:0", "-ac", "1",
         "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if out.returncode != 0 or not out.stdout:
        return None
    return NP().frombuffer(out.stdout, dtype=NP().float32)


def onset_envelope(x):
    """spectral flux. מחזיר (env, dt, t0).

    t0 קריטי: המסגרת k מכסה [k*HOP, k*HOP+NFFT) ומרכזה ב-k*HOP+NFFT/2,
    וה-diff מייחס את הערך למסגרת k+1. בלי ההיסט רשת הביטים יוצאת
    מוסטת ב-~110ms וכל המדידה משקרת."""
    n = 1 + (len(x) - NFFT) // HOP
    if n < 4:
        return NP().zeros(1), HOP / SR, 0.0
    win = NP().hanning(NFFT).astype(NP().float32)
    frames = NP().lib.stride_tricks.as_strided(
        x, shape=(n, NFFT), strides=(x.strides[0] * HOP, x.strides[0])).copy()
    frames *= win
    logmag = NP().log1p(NP().abs(NP().fft.rfft(frames, axis=1)) * 100.0)
    flux = NP().diff(logmag, axis=0)
    flux[flux < 0] = 0.0
    env = flux.sum(axis=1)
    env -= env.mean()
    env[env < 0] = 0.0
    return env, HOP / SR, (HOP + NFFT / 2.0) / SR


def estimate_bpm(env, dt, lo=60.0, hi=190.0):
    e = env - env.mean()
    ac = NP().correlate(e, e, mode="full")[len(e) - 1:]
    a, b = max(1, int(round((60.0 / hi) / dt))), min(len(ac) - 1,
                                                     int(round((60.0 / lo) / dt)))
    if b <= a:
        return None, 0.0
    seg = ac[a:b + 1]
    lag = a + int(NP().argmax(seg))
    return 60.0 / (lag * dt), float(seg.max() / (ac[0] + 1e-9))


def beat_phase(env, dt, t0, period, dur):
    """הפאזה שממקסמת אנרגיית onset על רשת קבועה, ברזולוציית רבע-hop."""
    best_phase, best = 0.0, -1.0
    for phase in NP().arange(0.0, period, dt / 4.0):
        times = NP().arange(phase, dur, period)
        pos = (times - t0) / dt
        pos = pos[(pos >= 0) & (pos < len(env) - 1)]
        if len(pos) == 0:
            continue
        lo = pos.astype(int)
        frac = pos - lo
        s = float(NP().sum(env[lo] * (1 - frac) + env[lo + 1] * frac))
        if s > best:
            best, best_phase = s, phase
    return best_phase


def fine_envelope(x, hop=64, win=256):
    """מעטפת onset ברזולוציה גבוהה (~2.9ms) מתוך RMS קצר.

    ה-flux הספקטרלי טוב לזיהוי קצב אבל מורח את הזמן על פני חלון של 93ms,
    ומכאן פאזה לא מדויקת. לפאזה ולכיוונון עדין צריך רזולוציה טובה יותר."""
    n = 1 + (len(x) - win) // hop
    if n < 8:
        return NP().zeros(1), hop / SR, 0.0
    fr = NP().lib.stride_tricks.as_strided(
        x, shape=(n, win), strides=(x.strides[0] * hop, x.strides[0]))
    rms = NP().sqrt((fr.astype(NP().float64) ** 2).mean(axis=1))
    e = NP().diff(rms)
    e[e < 0] = 0.0
    # נקודת הייחוס היא *סוף* חלון ה-RMS ולא מרכזו: ה-diff מגיע לשיא רק
    # כשהחלון כבר מכיל את ההתקפה במלואה. עם win/2 המדידה מקדימה ב-5.9ms
    # באופן שיטתי (נמדד על 19 קליקים בטראק שהאמת שלו ידועה, סט"ק 0.9ms).
    return e, hop / SR, win / SR


def score_grid(env, dt, t0, bpm, phase, dur):
    times = NP().arange(phase, dur, 60.0 / bpm)
    pos = (times - t0) / dt
    pos = pos[(pos >= 0) & (pos < len(env) - 1)]
    if len(pos) == 0:
        return -1.0
    lo = pos.astype(int)
    f = pos - lo
    return float(NP().sum(env[lo] * (1 - f) + env[lo + 1] * f) / len(pos))


def refine(env, dt, t0, bpm0, dur, span=0.04, steps=161):
    """חיפוש משותף של קצב ופאזה סביב האומדן הגס.

    האוטוקורלציה מחזירה lag שלם ברשת של 23ms, ולכן לא יכולה לייצג
    0.600s במדויק — היא נותנת 99.4 במקום 100.0. 4ms טעות לביט זה כלום,
    אבל אחרי 20 ביטים הרשת כבר סטתה 80ms והחיתוכים האחרונים מפספסים.
    לכן מכווננים על הרשת עצמה, לא על האוטוקורלציה."""
    best = (bpm0, 0.0, -1.0)
    for bpm in NP().linspace(bpm0 * (1 - span), bpm0 * (1 + span), steps):
        P = 60.0 / bpm
        for phase in NP().arange(0.0, P, dt * 2):
            sc = score_grid(env, dt, t0, bpm, phase, dur)
            if sc > best[2]:
                best = (bpm, phase, sc)
    # ליטוש פאזה ברזולוציה מלאה
    bpm, phase, _ = best
    P = 60.0 / bpm
    cand = NP().arange(max(0.0, phase - dt * 2), min(P, phase + dt * 2), dt / 2)
    phase = max(cand, key=lambda ph: score_grid(env, dt, t0, bpm, ph, dur))
    return bpm, phase


def analyze(track):
    x = pcm(track)
    if x is None:
        sys.exit(f"אין פסקול ב-{track}")
    dur = len(x) / SR
    env, dt, t0 = onset_envelope(x)
    bpm, conf = estimate_bpm(env, dt)
    if not bpm:
        sys.exit("לא הצלחתי לזהות BPM")
    # כיוונון עדין על מעטפת ברזולוציה גבוהה — קריטי לדיוק לאורך הריל
    fe, fdt, ft0 = fine_envelope(x)
    bpm, phase = refine(fe, fdt, ft0, bpm, dur)
    period = 60.0 / bpm
    return dict(bpm=bpm, conf=conf, period=period, phase=phase, dur=dur)


# ---------------------------------------------------------------- ניתוח וידאו

def detect_cuts(path, thresh=8.0):
    out = run(["-v", "info", "-i", path, "-vf", f"scdet=threshold={thresh}",
               "-f", "null", "-"])
    t = []
    for line in out.stderr.splitlines():
        if "lavfi.scd.time" in line:
            try:
                t.append(float(line.split("lavfi.scd.time:")[1].split()[0]))
            except (IndexError, ValueError):
                pass
    t = sorted(set(t))
    # הבזק על חיתוך מייצר שני זיהויים (הדלקה + כיבוי). מאחדים אשכולות
    # צמודים ושומרים את המוקדם — אחרת הבדיקה סופרת חיתוכי רפאים.
    merged = []
    for v in t:
        if merged and v - merged[-1] < 0.20:
            continue
        merged.append(v)
    return merged


def probe_duration(path):
    out = run(["-v", "error", "-i", path, "-map", "v:0", "-f", "null", "-"])
    for line in out.stderr.splitlines():
        if "time=" in line:
            pass
    # דרך אמינה יותר: לספור דרך ffmpeg -stats אינה יציבה, נשתמש ב-PCM/מטא
    out = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-map", "v:0",
                          "-c", "copy", "-f", "null", "-"], capture_output=True,
                         text=True)
    return None


# ---------------------------------------------------------------- בניית הרצף

def plan(info, n_scenes, target, fps, force_beats=None, max_scene=None):
    """בוחר אורך סצנה = מספר שלם של ביטים, וממקם כל חיתוך על ביט.

    כל חיתוך מעוגל לפריים *בנפרד* ולא מצטבר — כך שגיאת העיגול נשארת
    מתחת לחצי פריים במקום להצטבר על פני הסצנות."""
    P = info["period"]
    rejected = None
    capped = None
    if force_beats:
        beats = force_beats
    else:
        raw = max(1, int(round(target / P)))
        # תיבה = 4 ביטים. אם אורך הסצנה אינו כפולה של 4, כל חיתוך נוחת על
        # ביט אחר בתוך התיבה והוא "על הביט" אבל לא "נוחת". מעדיפים כפולת
        # תיבה כשהיא לא רחוקה מדי מהמבוקש.
        bars = max(1, int(round(target / (P * 4))))
        bar_beats = bars * 4
        alt = None
        if bar_beats != raw:
            alt = raw
        if abs(bar_beats * P - target) <= 0.35 * target:
            beats, rejected = bar_beats, alt
        else:
            beats, rejected = raw, bar_beats
    # ⚠️ תקרה אמיתית: אי אפשר לחתוך סצנה ארוכה מהשוט הקצר ביותר.
    # בלי הבדיקה הזאת ffmpeg מחזיר קוד יציאה 0 עם קטע קצר יותר, החיתוכים
    # זזים, והאפקטים יורים באמצע סצנה — והכלי מדפיס ✅.
    if max_scene is not None:
        fit = int(max_scene // P)
        if fit < 1:
            raise ValueError(
                f"השוטים קצרים מדי: אחרי --start נשארו {max_scene:.2f}s לשוט, "
                f"וביט אחד הוא {P:.3f}s. הקטן את --start או ייצר שוטים ארוכים יותר.")
        if beats > fit:
            capped = beats
            beats = fit
    scene = beats * P
    # זמני חיתוך אידיאליים על רשת הביטים, ואז עיגול עצמאי לפריים
    ideal = [(i + 1) * scene for i in range(n_scenes - 1)]
    frames = [int(round(t * fps)) for t in ideal]
    # מונע שתי סצנות שנופלות על אותו פריים
    for i in range(1, len(frames)):
        if frames[i] <= frames[i - 1]:
            frames[i] = frames[i - 1] + 1
    cuts = [f / fps for f in frames]
    bounds = [0.0] + cuts + [n_scenes * scene]
    bounds[-1] = round(bounds[-1] * fps) / fps
    lengths = [bounds[i + 1] - bounds[i] for i in range(n_scenes)]
    drift = [abs(c - i) for c, i in zip(cuts, ideal)]
    return dict(beats=beats, scene=scene, cuts=cuts, lengths=lengths,
                total=bounds[-1], drift=drift, on_bar=(beats % 4 == 0),
                rejected=(None if force_beats else rejected), period=P,
                capped=capped)


def cut_shot(src, dst, start, length, fps, crf):
    r = run(["-v", "error", "-y", "-ss", f"{start:.3f}", "-i", src,
             "-t", f"{length:.4f}", "-an", "-c:v", "libx264", "-crf", str(crf),
             "-preset", "slow", "-pix_fmt", "yuv420p", "-r", str(fps), dst])
    if r.returncode != 0:
        sys.exit(f"חיתוך נכשל ל-{src}:\n{r.stderr[-600:]}")
    # ffmpeg מחזיר 0 גם כשנתן פחות מהמבוקש. לאמת בפועל.
    got = duration_of(dst)
    if got is not None and abs(got - length) > 1.5 / fps:
        sys.exit(f"❌ {os.path.basename(src)}: ביקשתי {length:.3f}s מ-{start:.2f}s "
                 f"וקיבלתי {got:.3f}s. השוט קצר מדי — הקטן --start או --beats.")


def concat(parts, dst):
    lst = dst + ".txt"
    with open(lst, "w") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p)}'\n")
    r = run(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
             "-c", "copy", dst])
    os.remove(lst)
    if r.returncode != 0:
        sys.exit(f"שרשור נכשל:\n{r.stderr[-600:]}")


def punch_filter(cuts, fps, w, h, amount=0.09, dur_frames=8):
    """פאנץ' זום קצר על כל חיתוך: הפריים נכנס מוגדל וחוזר לגודלו.

    הבזק לבד קורא כהבהוב. הפאנץ' הוא מה שנותן למעבר תחושת הכאה.

    ⚠️ למה zoompan ולא crop: ב-ffmpeg 6 ל-crop אין eval, ורוחב/גובה
    מוערכים פעם אחת באתחול (חייבים להיות קבועים) — רק x/y לפי זמן.
    ניסיון להכניס t ל-w/h מפיל את הפילטר בזמן ריצה, לא בהרכבת הפקודה.
    zoompan מעריך את z לכל פריים; המשתנה הוא 'on' (מספר הפריים), אז
    את הזמן מחשבים כ-on/fps."""
    if not cuts:
        return None
    D = dur_frames / fps
    terms = []
    for c in cuts:
        cf = round(c * fps)          # פריים החיתוך, בלי שגיאות עיגול זמן
        terms.append(f"between(on,{cf},{cf + dur_frames})"
                     f"*(1-(on-{cf})/{dur_frames})")
    z = f"1+{amount}*({'+'.join(terms)})"
    return (f"zoompan=z='{z}':d=1:fps={fps}:s={w}x{h}"
            f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'")


def flash_filter(cuts, fps, strength=0.22, frames=2):
    """הבזק לבן קצר בדיוק על כל חיתוך.

    בלי אפקט הסנכרון קיים אבל לא מורגש — העין צריכה סימן ויזואלי
    כדי לקשור את החיתוך לביט ששמעה."""
    if not cuts:
        return None
    dur = frames / fps
    # מזיזים את החלון חצי פריים אחורה: זמן הפריים (145/24=6.041666) קטן
    # מהחיתוך המעוגל למחרוזת (6.0417), ובלי הפיצוי ההבזק נופל פריים מאוחר
    half = 0.5 / fps
    terms = [f"between(t,{c - half:.4f},{c + dur - half:.4f})" for c in cuts]
    expr = "+".join(terms)
    # ⚠️ eval=frame חובה. בלעדיו eq מעריך את הביטוי פעם אחת באתחול (t=0),
    # הביטוי יוצא 0, והפילטר "מצליח" בלי לעשות כלום — הבזק שקוף שנראה תקין
    # בפקודה ולא קיים בסרטון.
    return f"eq=eval=frame:brightness='{strength}*min(1,{expr})'"


def mux(video, track, dst, audio_start, vid_dur, comp=0.0):
    """ממזג פסקול בלי לגעת באורך הווידאו.

    ⚠️ בלי apad + -t, טראק קצר מהווידאו גורם ל--shortest לקצץ את *הווידאו*.
    ככה איבדתי שני שליש מהסצנה האחרונה ודיווחתי שהכל תקין, כי בדקתי רק
    מיקום חיתוכים ולא אורך. אורך הפלט נבדק במפורש בסוף.

    comp — פיצוי בשניות על השהיית מקודד. חיובי = להזיז את הפסקול קדימה."""
    start = max(0.0, audio_start + comp)
    fade = max(0.0, vid_dur - 0.8)
    af = f"apad,atrim=0:{vid_dur:.4f},afade=t=out:st={fade:.3f}:d=0.8"
    r = run(["-v", "error", "-y", "-i", video,
             "-ss", f"{start:.4f}", "-i", track,
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-af", af, "-c:a", "aac", "-b:a", "192k",
             "-t", f"{vid_dur:.4f}", dst])
    if r.returncode != 0:
        sys.exit(f"מיזוג אודיו נכשל:\n{r.stderr[-600:]}")


def duration_of(path):
    r = run(["-hide_banner", "-i", path])
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    if not m:
        return None
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def phase_error(path, period):
    """כמה הביט הראשון בקובץ המוגמר רחוק מ-t=0.

    ⚠️ עיוורון שנפלתי בו: להשוות חיתוכים לביטים שנגזרים *מאותו אודיו*
    לא יכול לגלות השהיית מקודד — היא מזיזה גם את החיתוכים וגם את הרשת
    והפער מתבטל. מקודד AAC מוסיף דגימות priming (~2048 = 43ms ב-48kHz),
    כמעט פריים שלם. לכן מודדים מול אפס מוחלט: יישרנו את הטראק כך
    שדאונביט ייפול על t=0, אז כל פאזה שנמדדת בפלט היא ההשהיה."""
    ph = analyze(path)["phase"] % period
    return ph if ph <= period / 2 else ph - period


def cut_offsets(path):
    info = analyze(path)
    cuts = detect_cuts(path)
    if not cuts:
        return [], info
    grid = NP().arange(info["phase"], info["dur"], info["period"])
    return [t - grid[NP().argmin(NP().abs(grid - t))] for t in cuts], info


# ---------------------------------------------------------------- פקודות

def cmd_build(a):
    info = analyze(a.track)
    n = len(a.shots)
    print(f"פסקול: {os.path.basename(a.track)}")
    print(f"  BPM {info['bpm']:.2f} (ביטחון {info['conf']:.2f})   "
          f"ביט {info['period']:.4f}s   תיבה {info['period']*4:.3f}s")
    if info["conf"] < 0.35:
        print("\n⚠️  ביטחון נמוך — לטראק הזה כנראה אין ביט ברור.")
        print("    סנכרון עליו חסר משמעות. בחר טראק עם ביט, או המשך בידיעה שזה לא יורגש.\n")

    durs = [duration_of(x) for x in a.shots]
    if any(d is None for d in durs):
        sys.exit("לא הצלחתי לקרוא את אורך אחד השוטים.")
    usable = min(durs) - a.start
    try:
        p = plan(info, n, a.target, a.fps, a.beats, max_scene=usable)
    except ValueError as e:
        sys.exit(f"❌ {e}")
    if p["capped"]:
        print(f"⚠️  {p['capped']} ביטים ({p['capped']*p['period']:.2f}s) לא נכנסים "
              f"בשוטים שלך — אחרי --start {a.start} נשארו {usable:.2f}s. "
              f"קוצץ ל-{p['beats']} ביטים.")
    print(f"סצנה = {p['beats']} ביטים = {p['scene']:.3f}s   "
          f"(ביקשת ~{a.target}s)   אורך כולל {p['total']:.3f}s")
    if p["rejected"]:
        alt_len = p["rejected"] * p["period"]
        alt_total = alt_len * n
        if p["on_bar"]:
            print(f"   בחרתי יישור לתיבה. החלופה: {p['rejected']} ביטים = "
                  f"{alt_len:.3f}s לסצנה ({alt_total:.2f}s סה\"כ) — קרוב יותר "
                  f"למה שביקשת, אבל כל חיתוך ינחת על ביט אחר בתוך התיבה.")
        else:
            print(f"   {p['beats']} ביטים אינם כפולה של תיבה — כל חיתוך ינחת על "
                  f"ביט אחר בתוכה. החלופה: --beats {p['rejected']} "
                  f"({p['rejected']*p['period']:.3f}s לסצנה, יישור מלא לתיבה).")
        print(f"   לכפות: --beats <מספר>")
    print(f"חיתוכים: {[round(c,3) for c in p['cuts']]}")

    os.makedirs(a.out, exist_ok=True)
    parts = []
    for i, (src, ln) in enumerate(zip(a.shots, p["lengths"]), 1):
        dst = os.path.join(a.out, f"part{i}.mp4")
        cut_shot(src, dst, a.start, ln, a.fps, a.crf)
        parts.append(dst)
    silent = os.path.join(a.out, "_silent.mp4")
    concat(parts, silent)

    if a.flash or a.punch:
        chain = []
        if a.punch:
            chain.append(punch_filter(p["cuts"], a.fps, a.width, a.height,
                                      a.punch_amount, a.punch_frames))
        if a.flash:
            chain.append(flash_filter(p["cuts"], a.fps, a.flash_strength,
                                      a.flash_frames))
        fx = os.path.join(a.out, "_fx.mp4")
        r = run(["-v", "error", "-y", "-i", silent, "-vf", ",".join(chain),
                 "-an", "-c:v", "libx264", "-crf", str(a.crf), "-preset", "slow",
                 "-pix_fmt", "yuv420p", "-r", str(a.fps), fx])
        if r.returncode != 0:
            sys.exit(f"אפקט המעבר נכשל:\n{r.stderr[-600:]}")
        silent = fx
        bits = []
        if a.punch:
            bits.append(f"פאנץ' זום {a.punch_amount*100:.0f}% על פני {a.punch_frames} פריימים")
        if a.flash:
            bits.append(f"הבזק {a.flash_frames} פריימים")
        print("אפקט על כל חיתוך: " + " + ".join(bits))

    vid_dur = duration_of(silent) or p["total"]
    out = os.path.join(a.out, a.name)
    mux(silent, a.track, out, info["phase"], vid_dur)

    # ---- אימות על הקובץ המוגמר, לא על התכנון ----
    got = duration_of(out)
    print(f"\nאורך פלט: {got:.3f}s (וידאו לפני מיזוג: {vid_dur:.3f}s)")
    if got is None or abs(got - vid_dur) > 0.08:
        print("❌ אורך הפלט אינו תואם — הווידאו נקטע. בדוק את הטראק ואת המיזוג.")
        return 1

    offs, _ = cut_offsets(out)
    bad = [o for o in offs if abs(o) > 0.20]
    marks = " ".join(f"{o*1000:+.0f}ms{'❌' if abs(o)>0.20 else '≈' if abs(o)>0.10 else '✅'}"
                     for o in offs)
    print(f"סטיות חיתוך: {marks}")

    pe = phase_error(out, info["period"])
    print(f"השהיית פסקול מדודה בפלט: {pe*1000:+.1f}ms")
    if abs(pe) > 0.004 and not a.no_compensate:
        print("   מפצה וממזג מחדש (השהיית מקודד AAC)")
        mux(silent, a.track, out, info["phase"], vid_dur, comp=pe)
        pe2 = phase_error(out, info["period"])
        print(f"   אחרי פיצוי: {pe2*1000:+.1f}ms")
        if abs(pe2) > abs(pe):
            print("   ⚠️ הפיצוי החמיר, חוזר לגרסה בלי פיצוי")
            mux(silent, a.track, out, info["phase"], vid_dur)

    # ⚠️ אותם ספים שבהם check שופט. בלי זה הכלי מדפיס +219ms ומיד ✅ לידו.
    if bad:
        print(f"\n❌ {len(bad)} חיתוכים מפספסים את הביט ביותר מ-200ms. "
              f"הקובץ נוצר אבל הוא לא מסונכרן:\n   {out}")
        print("   בדוק --start, --beats ואורך השוטים, והרץ שוב.")
        return 1
    print(f"\n✅ {out}")
    print(f"   הטראק מיושר מ-{info['phase']:.3f}s כדי שדאונביט ייפול על תחילת הריל")
    return 0


def cmd_check(a):
    info = analyze(a.video)
    cuts = detect_cuts(a.video)
    print(f"קובץ: {os.path.basename(a.video)}")
    print(f"BPM {info['bpm']:.1f} (ביטחון {info['conf']:.2f})   "
          f"ביט {info['period']:.3f}s   תיבה {info['period']*4:.3f}s")
    if info["conf"] < 0.35:
        print("\n⚠️  ביטחון נמוך בזיהוי הביט — לפסקול כנראה אין ביט ברור.")
        print("    כל תוצאה של 'על הביט' למטה חסרת משמעות.\n")
    grid = NP().arange(info["phase"], info["dur"], info["period"])
    print(f"חיתוכים: {[round(c,3) for c in cuts]}")
    if not cuts:
        print("לא זוהו חיתוכים")
        return 0
    offs = []
    print("\nהתאמה לביט:")
    for t in cuts:
        near = grid[NP().argmin(NP().abs(grid - t))]
        d = t - near
        offs.append(d)
        flag = ("✅ על הביט" if abs(d) <= 0.10
                else "≈ גבולי" if abs(d) <= 0.20 else "❌ לא על הביט")
        print(f"  {t:6.3f}s → ביט {near:6.3f}s   {d*1000:+6.0f}ms  {flag}")
    A = NP().abs(NP().array(offs))
    print(f"\nממוצע {A.mean()*1000:.0f}ms   מקסימום {A.max()*1000:.0f}ms   "
          f"על הביט: {100.0*NP().sum(A<=0.10)/len(A):.0f}%")
    print(f"(דיוק הכלי ±{TOOL_PRECISION*1000:.0f}ms — פער קטן מזה אינו ממצא.")
    print(" בסרטון עם אפקטים scdet מזהה את פריים ההבזק ולא את פריים החיתוך,")
    print(" אז סטיות של עד ~30ms כאן הן ארטיפקט מדידה ולא בעיה בסרטון.)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="בונה רצף מסונכרן מהשוטים")
    b.add_argument("--track", required=True)
    b.add_argument("--shots", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--name", default="reel-synced.mp4")
    b.add_argument("--target", type=float, default=3.0,
                   help="אורך סצנה מבוקש בשניות; יעוגל למספר שלם של ביטים")
    b.add_argument("--fps", type=int, default=30)  # זהה ל-Root.tsx בתבנית
    b.add_argument("--start", type=float, default=0.5,
                   help="מאיזו שנייה בכל שוט להתחיל")
    b.add_argument("--crf", type=int, default=17)
    b.add_argument("--beats", type=int, default=None,
                   help="לכפות מספר ביטים לסצנה (4 או 8 = יישור לתיבה)")
    b.add_argument("--width", type=int, default=1080)
    b.add_argument("--height", type=int, default=1920)
    b.add_argument("--no-compensate", action="store_true",
                   help="לא לפצות אוטומטית על השהיית מקודד")
    b.add_argument("--punch", action="store_true", help="פאנץ' זום על כל חיתוך")
    b.add_argument("--punch-amount", type=float, default=0.09)
    b.add_argument("--punch-frames", type=int, default=8)
    b.add_argument("--flash", action="store_true", help="הבזק על כל חיתוך")
    b.add_argument("--flash-strength", type=float, default=0.22)
    b.add_argument("--flash-frames", type=int, default=2)
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("check", help="מודד סרטון קיים")
    c.add_argument("video")
    c.set_defaults(fn=cmd_check)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
