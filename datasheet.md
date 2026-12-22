# Datasheet - shifted splits built on LUMOS

**Source.** LUMOS lumbar X-rays (Zenodo, CC BY-NC 4.0): 801 patients with images (442 and 600 have none),
1,616 images, converted to 512 px PNG. We use image 1 (AP) and image 2 (lateral); patient 8 has no lateral.
Labels: normal / osteopenia / osteoporosis from the DXA T-score in the clinical sheet.

**Split.** By patient, stratified by class, seed 42: reference 401 (train 240, id_val 80, id_test 81),
target 241 (ood_val 96, ood_test 145), held-out 161 (only for part E). Class mix is about 36 / 36 / 28 in
every pool; the held-out pool is a bit older (mean age 65.6 vs 62.7).

**Layout.** One manifest per family and severity (`manifests/splits/`, `manifests/spurious_*.csv`), columns
patient_id, image_path, view, label, split_role, family, severity, params. train / id_val / id_test are the
reference pool untouched (AP only); ood_val / ood_test are the target pool with the shift.

| family | what changes | mild | medium | strong | made by |
|---|---|---|---|---|---|
| acquisition (covariate) | gamma, blur, noise, JPEG on the image | 0.85 / 0.5 / 0.02 / q60 | 0.7 / 1.0 / 0.05 / q30 | 0.5 / 2.0 / 0.10 / q10 | Jawad |
| view (covariate) | share of lateral images in OOD | 25% | 50% | 100% | Jawad |
| label | class mix of OOD (resampled) | 25 / 30 / 45 | 15 / 25 / 60 | 5 / 15 / 80 | Khuzaima |
| concept | osteoporosis cut-off on the T-score (WHO -2.5) | -2.0 | -1.8 | -1.5 | Khuzaima |
| spurious | corner marker agrees with osteoporosis in train q of the time; random in OOD | q 0.6 | q 0.8 | q 0.95 | Ammar |

**What we actually got** (full table in `results/verification_all.csv`):

- covariate: P(Y) unchanged, embeddings move (MMD p = 0.002), accuracy 0.52 -> 0.44 / 0.28 (acquisition mild / strong),
  0.59 / 0.35 (view mild / strong; mild going up is within noise for 80 images)
- label: TV distance from id_test 0.17 / 0.32 / 0.52, MMD p 0.076 / 0.006 / 0.002, accuracy 0.46 / 0.38 / 0.40
- concept: 14.5 / 18.6 / 26.9% of OOD labels change, MMD p = 0.14 (images unchanged, as it should be), accuracy 0.44 / 0.43 / 0.42
- spurious: P(Y) unchanged; with q = 0.95 the model drops from 0.65 to 0.43 once the marker is random, q = 0.6 barely learned it

**Things to know.**
- Splitting by age, sex or BMI would also change P(Y), so we didn't; the target pool differs from the reference
  only by which patients are in it (TV 0.005).
- The T-score is read in one function only (`relabel_concept`), to make concept labels. No DXA value is a model input.
- Pools are small (80 to 145 AP images), so OOD batches of 100-200 reuse images.
- The base model is weak (52% on id_test), which makes the output-based tests (BBSD, BBSE) weaker than they would be.
