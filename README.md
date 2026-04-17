# CAPTCHA Recognition with CNNs
---
> A deep learning pipeline that reads **5-character alphanumeric CAPTCHAs** end-to-end:
> OpenCV preprocessing, a **Keras CNN** with a per-character softmax head, and
> **~95% character-level accuracy** on held-out images.
> Completed as project of the **Big Data & AI Bootcamp**.



## Overview

---
> Starting from ~1,070 noisy 50×200 px CAPTCHA images, this project builds the full
recognition stack: adaptive thresholding, morphological cleanup, and blurring to isolate
the text, then a convolutional network whose feature map is reshaped into five time-steps —
one per character — so a single model predicts all five characters (19 possible symbols
each) in one pass.



![CAPTCHA Sample](screenshots/captcha_sample.png)


---

> The work is organized as two connected stages:

| Stage | Question |
|-------|----------|
| Image Preprocessing | How do we clean noisy CAPTCHA images so characters become separable? |
| CNN Modeling | Can one network read all five characters reliably in a single forward pass? |



## Technologies Used
---

- Python 3
- TensorFlow / Keras
- OpenCV
- PIL
- NumPy & Pandas
- Scikit-learn
- Jupyter Notebook (Google Colab)


## Key Findings
---

- A preprocessing chain of grayscale → adaptive Gaussian thresholding → morphological closing/dilation → Gaussian blur dramatically improved character separability.
- The CNN (two conv blocks of 32 and 64 filters, reshaped to 5 time-steps, dense 256→64→19 softmax) was trained for 30 epochs with `ModelCheckpoint` and `ReduceLROnPlateau`.
- Achieved **~95% character-level accuracy** (509/535 characters correct on validation samples).
- Demonstrated correct end-to-end reads on unseen CAPTCHA samples.

## Screenshots
---


### Raw CAPTCHA Input

![CAPTCHA Sample 2](screenshots/captcha_sample_2.png)
---
### After Preprocessing

![Preprocessed CAPTCHAs](screenshots/preprocessed_captchas.png)

## Team Members
---
- Eman Alamari
- Maha Alhazzani
- Reema Alaswad
- Raghad Aleisa
- Aljohara Alkanhal
