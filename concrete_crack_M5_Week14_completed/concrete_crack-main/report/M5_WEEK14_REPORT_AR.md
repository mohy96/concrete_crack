# Member 5 — Week 14 Delivery

**Role:** Morphology + Evaluation + Deployment  
**Project:** Concrete Crack Segmentation (CSE281)

## 1. مسؤولية العضو

يتولى Member 5 مرحلة ما بعد الـ segmentation: تحسين القناع باستخدام العمليات المورفولوجية، قياس مساحة التشقق، تقييم النتائج باستخدام IoU، تحليل حالات الفشل، وتجهيز تشغيل حي على صورة جديدة.

## 2. الملفات المسؤولة عنها

| File | Responsibility |
|---|---|
| `src/morphology.py` | NumPy erosion/dilation، opening/closing، connected components، إزالة الأجسام الصغيرة، hole filling، وقياس مساحة الشرخ |
| `src/evaluate.py` | تقييم Dev/Test، per-image IoU، ملخصات النتائج، وFailure Analysis |
| `src/run_pipeline.py` | تشغيل المراحل بالتتابع، إخراج القناع والقياس ووقت كل مرحلة |
| `app/demo.py` | واجهة Gradio لرفع صورة وعرض المراحل والنتيجة والقياسات |
| `data/download.py` | تنزيل Dataset من Mendeley وتجهيز مجلدي الصور والـ masks |

## 3. Morphology and measurement

- **Closing:** dilation ثم erosion؛ يساعد على توصيل الفجوات الصغيرة في الشرخ.
- **Opening:** erosion ثم dilation؛ يزيل النقط/الأجسام البيضاء الصغيرة.
- **Small-object removal:** يحذف connected components الأقل من `min_area`.
- **Hole filling:** يملأ الخلفية المحاطة بالكامل بالشرخ.
- **Crack area ratio:**

  `Crack Area (%) = (Crack Pixels / Total Image Pixels) × 100`

- **IoU:**

  `IoU = TP / (TP + FP + FN)`

## 4. Deployment

تشغيل صورة واحدة من جذر المشروع:

```bash
python src/run_pipeline.py --image path/to/concrete.jpg --out outputs
```

تشغيل الواجهة:

```bash
python app/demo.py
```

الواجهة تعرض مراحل الـ pipeline، القناع النهائي، overlay، نسبة مساحة الشرخ، وعدد المكونات، وأزمنة المراحل.

## 5. Evaluation commands

بعد تنزيل البيانات والتأكد من وجود الصور والـ masks:

```bash
python src/evaluate.py --split dev --pipelines baseline_trivial baseline_simple A B C --final C --failures 20
```

بعد تثبيت الإعداد النهائي وموافقة الفريق فقط، يتم فتح Test مرة واحدة:

```bash
python src/evaluate.py --split test --pipelines baseline_trivial baseline_simple A B C --final C --failures 20
```

لا يتم استخدام Test في tuning. البرنامج يمنع إعادة فتح Test افتراضيًا عن طريق `experiments/.test_opened`؛ لا تستخدمي `--force` إلا بقرار واضح من الفريق.

## 6. Verification performed in this workspace

- `python -m pytest -q` → **82 passed**.
- `python src/run_pipeline.py` تم اختباره على صورة صناعية تجريبية للتأكد من أن المراحل والقياسات والتوقيت تعمل. زمن الاختبار التجريبي المسجل كان حوالي **0.32 ثانية** على بيئة التنفيذ الحالية؛ هذا ليس benchmark للـ Dataset ولا يُستخدم كرقم نهائي في التقرير.
- `app/demo.py` تم بناؤه بنجاح كـ Gradio Interface.

## 7. Dataset-dependent work — not yet claimed as complete

لم يتم إرفاق ملفات Dataset الفعلية في الملفات التي وصلت لهذا التنفيذ. لذلك لم يتم حساب Dev IoU الحقيقي، أو إنشاء Failure Analysis حقيقي لأسوأ 20 صورة، أو فتح Test. لا تضعي أرقامًا مكان هذه النتائج قبل تشغيل أوامر التقييم على البيانات الأصلية.

المصدر الرسمي: Çağlar Fırat Özgenel, *Concrete Crack Segmentation Dataset*, Mendeley Data, Version 1, DOI: `10.17632/jwsn7tfbrp.1`, CC BY 4.0.

## 8. Final checklist

- [x] NumPy morphology implementations and unit tests.
- [x] Closing/opening and small-object removal integrated in pipeline C.
- [x] Crack area measurement.
- [x] Per-image IoU and failure-analysis code.
- [x] Live single-image pipeline and Gradio demo.
- [x] Per-stage timing output.
- [x] Dataset downloader implemented (requires network access when run by the team).
- [ ] Download and verify all original images and paired masks.
- [ ] Run full Dev evaluation and save real summary CSV.
- [ ] Review and annotate at least 20 actual failure cases.
- [ ] Run Test once after configuration freeze.
- [ ] Add final results to IEEE report and presentation.
- [ ] Team creates and pushes final Git tag `v1.0` after review.
