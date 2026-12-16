# تشغيل وتسليم Member 5 — Week 14

## A) أول تشغيل على Windows

افتحي Terminal داخل فولدر المشروع:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## B) تنزيل البيانات

```powershell
python data/download.py
```

المفروض ينتج:

```text
data/raw/images/
data/raw/masks/
```

لو التحميل الآلي فشل، افتحي صفحة Mendeley الرسمية المذكورة في `data/README.md`، نزّلي الأرشيف، وافصلي الصور الأصلية عن الـ binary masks في المجلدين أعلاه. لازم اسم كل صورة يطابق اسم الـ mask المقابل لها.

## C) فحص وجود البيانات

```powershell
python src/evaluate.py --split dev --pipelines C --final C --limit 1 --failures 0
```

لو ظهرت رسالة `No images found` أو `missing` كبير، راجعي أسماء الملفات والمسارات قبل التقييم الكامل.

## D) Dev evaluation

```powershell
python src/evaluate.py --split dev --pipelines baseline_trivial baseline_simple A B C --final C --failures 20
```

المخرجات الأساسية داخل `experiments/`:

- `dev_per_image.csv`
- `dev_summary.csv`
- `failures_dev/` وفيه صور المقارنة و`failures.csv`

راجعي الصور يدويًا واكتبي سبب الفشل والإصلاح المقترح في أعمدة `category`, `cause`, `fix`؛ لا تتركيها فارغة في النسخة النهائية.

## E) Test — مرة واحدة بعد تثبيت الإعداد

لا تشغلي الأمر التالي إلا بعد موافقة الفريق على الإعداد النهائي:

```powershell
python src/evaluate.py --split test --pipelines baseline_trivial baseline_simple A B C --final C --failures 20
```

## F) صورة جديدة وقياس الزمن

```powershell
python src/run_pipeline.py --image path\to\new_concrete_image.jpg --out outputs
```

البرنامج يطبع crack pixels وarea ratio وعدد الشروخ ووقت كل مرحلة والوقت الكلي، ويحفظ mask وoverlay داخل `outputs/`.

## G) Gradio Demo

```powershell
python app/demo.py
```

افتحي رابط Local URL الذي يظهر في Terminal، ارفعي صورة خرسانة، واحتفظي بصورة للـ demo في العرض النهائي.

## H) تنبيه مهم

الـ 82 اختبارًا التي نجحت هي اختبارات الكود، وليست بديلًا عن تقييم الـ 458 صورة. لا تكتبي أن Dev/Test أو تحليل 20 حالة فشل اكتمل إلا بعد تشغيله على الـ Dataset الفعلية.
