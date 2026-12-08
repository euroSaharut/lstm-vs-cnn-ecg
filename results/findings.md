# Findings: LSTM vs. CNN on PTB-XL (draft notes)

Draft summary written alongside the code, to help explain the project. Rewrite it in your own words for the hand-in.

## 1. Overall: a tie

| Model | Params | Test macro AUROC (fold 10) | Test macro F1 | Train time |
|---|---|---|---|---|
| CNN | 190,757 | 0.9245 | 0.742 | 41 s |
| LSTM | 206,085 | 0.9247 | 0.745 | 231 s |
| BiLSTM | 543,237 | 0.9260 | 0.743 | 371 s |

- LSTM minus CNN = +0.0001 macro AUROC, 95% bootstrap interval −0.004 to +0.004: the test set cannot tell them apart.
- So reading the ECG in time order does **not** work better overall than scanning it for shapes. The LSTM costs about 5-7 times more training time for the same score (times vary a little with whatever else uses the GPU).
- The CNN passes the team sanity check (val 0.9298, expected 0.92–0.93).

## 2. Per class: the two models are good at different things

| Class | LSTM − CNN test AUROC | 95% interval | Verdict |
|---|---|---|---|
| MI | +0.015 | +0.007 .. +0.022 | LSTM better |
| HYP | −0.015 | −0.025 .. −0.004 | CNN better |
| NORM, STTC, CD | −0.003 .. +0.003 | intervals contain 0 | no difference |

The BiLSTM shows the same MI advantage (+0.017), which makes it more believable.

## 3. Occlusion: what did the models look at?

**Example maps** (`figures/occlusion/`, 0.5 s windows, task spec): for confidently correct ECGs the important windows are spread over many beats, not one spot. That makes sense, because the same beat repeats about 10–12 times in 10 s. For CD, both models mostly highlight windows that contain QRS spikes.

**Beat-aligned check** (`figures/occlusion_beat_profile.png`): the same 0.1 s part was hidden in every heartbeat at once, over all correctly predicted test ECGs (364 MI, 402 STTC).

- **STTC:** both models rely on the QRS spike *and* the ST segment (a second peak about 0.15 s after the spike). That matches the class: ST/T changes.
- **MI: the answer to the task's question is no.** Neither model mainly uses the ST segment. Both rely on the **QRS complex itself**. Hiding the ST segment in every beat even makes both models slightly *more* sure it is MI.
  - A plausible reason: most MIs in PTB-XL are old (healed) infarcts, which show up as abnormal **Q waves** inside the QRS complex, not as ST elevation (ST elevation is mainly seen in acute MI).
  - The LSTM relies on the QRS spike more strongly than the CNN does (a drop of 0.70 vs. 0.17 in log-odds). That may be linked to its better MI score, but this check does not prove it.

## 4. Honest limitations

- Each model was trained once, with seed 42. The bootstrap covers chance in which ECGs are in the test set, not chance in training; another seed could move the per-class numbers a little.
- Ten per-class comparisons were made, so one could look significant by luck. MI and HYP are the largest gaps, and MI also appears for the BiLSTM.
- Occlusion with zeros creates flat pieces that real ECGs never have, so a model can react to the artificial flat line itself. The negative values (hiding a part makes the model *more* sure) are probably partly this effect.
- The region boundaries in the beat-aligned plot (QRS ±0.05 s, ST +0.05 to +0.25 s) are approximate; the real ST segment depends on heart rate.
- The beat-aligned check uses log-odds instead of probability, because probabilities flatten out near 1 and many correct ECGs have P ≈ 1.00. The example maps use probability, as in the task.
