import { Composition } from "remotion";
import { PovReel, PovProps } from "./PovReel";

// ⚠️ fps חייב להיות זהה ל---fps שהעברת ל-beatsync build.
// אם הם לא זהים, החיתוכים ינדדו מהביט.
const FPS = 30;
const SECONDS = 12; // האורך ש-beatsync הדפיס
const DUR = SECONDS * FPS;

// כל ערך כאן = קומפוזיציה נפרדת לרינדור. אותו וידאו, טקסט אחר.
// שימושי למודעות: מריצים כמה הוקים על אותו חומר גלמי בלי לייצר מחדש.
const variants: { id: string; props: PovProps }[] = [
  // בלי טקסט בכלל — להוספת כתוביות בעורך חיצוני
  { id: "Blank", props: { lines: [], cta: null, music: false } },

  // הטקסט שלך. ⚠️ אל תשאיר את הדוגמה, ואל תמציא מספרים.
  {
    id: "Main",
    props: {
      lines: [
        [{ t: "POV: השורה הראשונה שלך" }],
        [{ t: "השורה השנייה" }],
        // קטע עם red:true נצבע אדום — טוב למילה שצריכה לבלוט
        [{ t: "והמילה הזאת ", red: false }, { t: "בולטת", red: true }],
      ],
      cta: "לפרטים לחצו על הלינק",
      music: false, // true רק אם שמת public/bed.m4a והפסקול עוד לא בתוך shot.mp4
    },
  },
];

export const RemotionRoot: React.FC = () => (
  <>
    {variants.map((v) => (
      <Composition
        key={v.id}
        id={v.id}
        component={PovReel}
        defaultProps={v.props}
        durationInFrames={DUR}
        fps={FPS}
        width={1080}
        height={1920}
      />
    ))}
  </>
);
