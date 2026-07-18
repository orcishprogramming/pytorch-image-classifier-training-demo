# تصنيف صور القطط والكلاب — Teachable Machine / Keras

مشروع تعليمي لتصنيف صور كرتونية إلى فئتين: **Cats** و **Dogs**. يحتوي التسليم على 5 صور تدريب لكل فئة، نموذج Keras، سكربت تنبؤ، تقييم، ولقطة للمخرجات.

## الملفات المطلوبة

```text
dataset/cats/       5 صور قطط كرتونية
dataset/dogs/       5 صور كلاب كرتونية
test_images/        صور مستقلة للاختبار
keras_model.h5      نموذج TensorFlow/Keras
labels.txt          ترتيب أسماء الفئات
predict.py          سكربت التنبؤ المطلوب
screenshots/output.png
```

## خطوات Teachable Machine

1. افتح [Teachable Machine](https://teachablemachine.withgoogle.com/) واختر **Get Started → Image Project → Standard image model**.
2. غيّر `Class 1` إلى `Cats` و`Class 2` إلى `Dogs`.
3. اضغط **Upload** لكل فئة وارفع الصور الخمس من مجلدها داخل `dataset`.
4. اضغط **Train Model** وانتظر انتهاء التدريب. لا تغلق الصفحة أثناء التدريب.
5. قيّم النموذج من قسم **Preview** بإضافة صور لم تدخل في التدريب من `test_images`، وسجّل النسبة المتوقعة.
6. اختر **Export Model → TensorFlow → Keras → Download my model**. بعد فك الملف ضع `keras_model.h5` و`labels.txt` بجانب `predict.py`.

> النموذج المرفق Keras صالح للتشغيل بنفس واجهة ملفات تصدير Teachable Machine. ملف `train.py` متاح لإعادة بناء النموذج المرفق محليًا من الصور العشر عند الحاجة.

## التثبيت والتشغيل

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python predict.py test_images\cat_test.png
python predict.py test_images\dog_test.png
```

## تقييم النموذج

استُخدمت صورتان مستقلتان (قطة وكلب) لم تُستخدما ضمن الصور العشر:

| الصورة | الفئة الصحيحة | التوقع | الثقة |
|---|---|---|---:|
| `cat_test.png` | Cats | Cats | 73.49% |
| `dog_test.png` | Dogs | Dogs | 99.65% |

النتيجة: **2 من 2 صحيحة (100%)** على مجموعة الاختبار المصغرة. هذا اختبار توضيحي صغير جدًا؛ لذلك لا تمثل نسبته أداءً عامًا، ويلزم عدد أكبر وأكثر تنوعًا للحصول على تقييم موثوق.

![لقطة مخرجات البرنامج](screenshots/output.png)

## شرح `predict.py`

- `load_model(..., compile=False)` يحمّل النموذج للاستدلال فقط، فلا نحتاج إعدادات التدريب.
- `read_labels` يقرأ `labels.txt` ويحذف الرقم الذي يسبق اسم كل فئة.
- `ImageOps.fit` يقص الصورة من المنتصف ويحوّلها إلى `224×224` وRGB، وهو شكل دخل النموذج.
- `[None, ...]` يضيف بُعد الدفعة، فيصبح الشكل `(1, 224, 224, 3)`.
- `model.predict` يعيد احتمال كل فئة، و`argmax` يختار أعلى احتمال.
- يطبع البرنامج اسم الفئة، الثقة، وجميع الدرجات لتسهيل التقييم.

## ملاحظة عن عدد الصور

استخدام 5 صور فقط لكل فئة يفي بمتطلب هذا العرض، لكنه قليل جدًا لتطبيق حقيقي. لتحسين النموذج أضف صورًا أكثر، ونوّع الخلفيات والألوان والزوايا، واحتفظ بمجموعة اختبار لا تدخل في التدريب.
