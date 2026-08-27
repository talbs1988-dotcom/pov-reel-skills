import {
  AbsoluteFill,
  Audio,
  OffthreadVideo,
  staticFile,
  useCurrentFrame,
  interpolate,
  spring,
  useVideoConfig,
  delayRender,
  continueRender,
} from "remotion";
import { useState, useEffect } from "react";

const FONT = 'Rubik, -apple-system, "Segoe UI", Arial, sans-serif';
const VIDEO = "shot.mp4";
const MUSIC = "bed.m4a";

// ⚠️ צבעי המותג שלך — להחליף. אלה ברירת מחדל של מישהו אחר.
const GOLD = "#b48e52"; // רקע כפתור ה-CTA
const NAVY = "#09111b"; // טקסט בתוך הכפתור
const RED = "#ff4b4b"; // הדגשת מילה בודדת בכתובית

// שורה = רצף קטעים. קטע עם red:true נצבע אדום
export type Seg = { t: string; red?: boolean };
export type Line = Seg[];

export type PovProps = {
  lines: Line[];
  cta: string | null;
  music: boolean;
};

const APPEAR_AT = 11; // הפריים שבו קוביית הטקסט נכנסת
// ⚠️ נגזר מ-fps ומהאורך, לא מספר קשיח. מספר קשיח כויל פעם ב-24fps
// ואז הופיע סצנה שלמה מוקדם מדי כשהתבנית עברה ל-30.
// ברירת המחדל: עם החיתוך לסצנה האחרונה מתוך 4.

const useRubik = () => {
  const [handle] = useState(() => delayRender("rubik"));
  useEffect(() => {
    const f = new FontFace(
      "Rubik",
      `url(${staticFile("Rubik-Bold.ttf")}) format("truetype")`,
      { weight: "700" },
    );
    f.load()
      .then((loaded) => {
        document.fonts.add(loaded);
        continueRender(handle);
      })
      .catch(() => continueRender(handle));
  }, [handle]);
};

// קובייה אחת עם כל הטקסט — מופיעה יחד, במרכז־מטה
const TextBlock: React.FC<{ lines: Line[] }> = ({ lines }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const enter = spring({
    frame: frame - APPEAR_AT,
    fps,
    config: { damping: 18, stiffness: 110, mass: 0.6 },
  });
  const opacity = interpolate(frame, [APPEAR_AT, APPEAR_AT + 10], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const y = interpolate(enter, [0, 1], [28, 0]);
  return (
    <div
      style={{
        opacity,
        transform: `translateY(${y}px)`,
        background: "rgba(0,0,0,0.34)",
        backdropFilter: "blur(6px)",
        WebkitBackdropFilter: "blur(6px)",
        borderRadius: 26,
        padding: "26px 32px",
        maxWidth: "88%",
      }}
    >
      {lines.map((segs, i) => (
        <span
          key={i}
          style={
            {
              fontFamily: FONT,
              fontSize: 54,
              fontWeight: 700,
              color: "#fff",
              lineHeight: 1.5,
              textAlign: "center",
              display: "block",
              textShadow: "0 2px 14px rgba(0,0,0,0.85)",
              WebkitTextStroke: "1.5px rgba(0,0,0,0.5)",
              paintOrder: "stroke fill",
            } as React.CSSProperties
          }
        >
          {segs.map((s, j) => (
            <span key={j} style={{ color: s.red ? RED : "#fff" }}>
              {s.t}
            </span>
          ))}
        </span>
      ))}
    </div>
  );
};

// כפתור CTA — נכנס בסוף. הצבעים למעלה.
const Cta: React.FC<{ text: string }> = ({ text }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const CTA_AT = Math.round((durationInFrames * 3) / 4);
  const enter = spring({
    frame: frame - CTA_AT,
    fps,
    config: { damping: 16, stiffness: 130, mass: 0.6 },
  });
  const opacity = interpolate(frame, [CTA_AT, CTA_AT + 8], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const y = interpolate(enter, [0, 1], [34, 0]);
  const pulse = 1 + 0.02 * Math.sin((frame - CTA_AT) / 5);
  return (
    <div
      style={{
        opacity,
        transform: `translateY(${y}px) scale(${frame > CTA_AT ? pulse : 1})`,
        background: GOLD,
        borderRadius: 999,
        padding: "22px 54px",
        boxShadow: "0 10px 34px rgba(0,0,0,0.45)",
      }}
    >
      <span
        style={{
          fontFamily: FONT,
          fontSize: 46,
          fontWeight: 700,
          color: NAVY,
          lineHeight: 1.2,
          display: "block",
          textAlign: "center",
          whiteSpace: "nowrap",
        }}
      >
        {text}
      </span>
    </div>
  );
};

export const PovReel: React.FC<PovProps> = ({ lines, cta, music }) => {
  useRubik();
  const hasText = lines.length > 0;
  return (
    <AbsoluteFill style={{ fontFamily: FONT, background: "#000" }}>
      <OffthreadVideo
        src={staticFile(VIDEO)}
        style={{ width: "100%", height: "100%", objectFit: "cover" }}
      />
      {music ? <Audio src={staticFile(MUSIC)} volume={0.85} /> : null}
      {/* גרדיאנט עדין לקריאות */}
      <AbsoluteFill
        style={{
          background:
            "linear-gradient(180deg, rgba(0,0,0,0.15), rgba(0,0,0,0) 30%, rgba(0,0,0,0) 60%, rgba(0,0,0,0.35))",
        }}
      />
      {hasText ? (
        <AbsoluteFill
          style={{
            direction: "rtl",
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            alignItems: "center",
            paddingTop: 380,
          }}
        >
          <TextBlock lines={lines} />
        </AbsoluteFill>
      ) : null}
      {cta ? (
        <AbsoluteFill
          style={{
            direction: "rtl",
            display: "flex",
            flexDirection: "column",
            justifyContent: "flex-end",
            alignItems: "center",
            paddingBottom: 150,
          }}
        >
          <Cta text={cta} />
        </AbsoluteFill>
      ) : null}
    </AbsoluteFill>
  );
};
