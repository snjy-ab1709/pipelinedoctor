# Your step-by-step guide (Sanjay)

**Deadline:** Dec 17, 11:59 PM. **Target:** submit on Dec 16.

Each step says what to do and **what you're learning**.

---

## Day 1 (Dec 11): Accounts and GitHub, about 1 hour

1. Create or log in to accounts on **Kaggle**, **Hugging Face** and **GitHub**.
2. Kaggle: verify your phone number (Settings). It's needed for GPU access.
3. Hugging Face: go to Settings → Access Tokens → **New token** with *Write* access. Copy it.
4. GitHub: create a public repo named `pipelinedoctor` and upload this whole folder (or `git push` it).
5. Run locally if you like:
   ```bash
   pip install scikit-learn pandas
   python data/generate_dataset.py --n 5200 --seed 42 --out data/output
   python baseline/baseline_tfidf.py --data data/output
   ```
   📘 **Learn:** open `generate_dataset.py`. Templates and slot-filling are how synthetic data is made. Note the held-out template split: it's what makes the evaluation honest.

## Day 2 (Dec 12): Publish the dataset on Kaggle, about 45 minutes

1. Kaggle → **Datasets → New Dataset**. Upload `train.jsonl`, `validation.jsonl`, `test.jsonl` and `taxonomy.json` from `data/output/`.
2. Title: `PipelineDoctor - Data Pipeline Failure Logs`. Slug: `pipelinedoctor-data-pipeline-failure-logs`.
3. Paste `cards/KAGGLE_DATASET_DESCRIPTION.md` into the description. License: **CC BY 4.0**. Add tags (nlp, data engineering, text classification) and a cover image.
4. Set it to **Public**.

   📘 **Learn:** Kaggle ranks well-documented datasets higher. The "usability score" goes up with a description, license, tags and column descriptions. Aim for 10/10.

## Day 3 (Dec 13): Train on Kaggle, about 1.5 hours, mostly waiting

1. Kaggle → **Code → New Notebook → File → Import Notebook** → upload `notebooks/pipelinedoctor_finetune.ipynb`.
2. In the right panel:
   - **Add Input** → your `pipelinedoctor-data-pipeline-failure-logs` dataset.
   - **Accelerator → GPU T4 x2**.
   - **Internet → On**.
   - **Add-ons → Secrets** → add `HF_TOKEN` and paste your Hugging Face write token. Enable it for this notebook.
3. In the config cell, set `HF_USERNAME = "snjy1728"`.
4. **Run All**. Order: base-model evaluation (~5–10 min) → training (~20–40 min) → evaluation → push to Hugging Face.
5. When it finishes: **Save Version → Save & Run All (Commit)**, then make the notebook **Public**. That's your **Kaggle link**.

   📘 **Learn:**
   - **LoRA** trains small adapter matrices (about 1% of the weights) instead of the whole model. That's why it fits on a free T4.
   - **Label masking** (`-100`) means the model is trained only on writing the answer, not on repeating the log.
   - **Base vs fine-tuned on unseen templates** is the key result. It proves generalization.

   ⚠️ **If something breaks:**
   - *Out of memory:* set `BATCH = 4` and `GRAD_ACC = 4`.
   - *Too slow:* set `MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"` and `EPOCHS = 1`.
   - *Any other error:* send me the error text and I'll fix it.

## Day 4 (Dec 14): Improve, optional but this is where prizes are won

- Look at `preds_finetuned.jsonl` (in the notebook output) and find the wrong answers. Which categories fail?
- Add 2–3 new templates to the weak categories in `generate_dataset.py`, regenerate, upload as **a new dataset version**, and retrain.
- Copy the numbers from `metrics.json` into the README results table and the model card.

## Day 5 (Dec 15): Model card and demo Space, about 1.5 hours

1. Open your model on Hugging Face → **Edit model card** → paste `cards/MODEL_CARD.md`. Fill in the numbers. Upload `training_curve.png` and `base_vs_finetuned.png` (from the Kaggle output) and embed them.
2. Hugging Face → **New Space** → name `pipelinedoctor`, SDK **Gradio**, hardware **CPU basic (free)**.
3. Upload everything in the `space/` folder: `app.py`, `pd_common.py`, `requirements.txt`, `README.md`.
4. Space **Settings → Variables**: add `MODEL_ID` = `snjy1728/pipelinedoctor-qwen2.5-1.5b`.
5. Wait for the build, then test with the examples. Try the **"Wrong? Teach PipelineDoctor"** panel: save a correction and diagnose a similar log. You'll see "Adapted using 1 similar past correction". **That's the adaptive demo. Record it!**

   📘 **Learn:** the case memory is retrieval-augmented few-shot prompting. The model adapts without retraining. `data/merge_feedback.py` turns corrections into new training data, which is the slow loop.

## Day 6 (Dec 16): Demo video, LinkedIn post and submission

1. Record a 60–90 second screen video or GIF: paste a log → diagnosis → correct a wrong one → similar log adapts. (Free tools: Loom, or ScreenToGif on Windows.)
2. Post on LinkedIn using `SUBMISSION.md` (attach the video), and on X if you want.
3. Fill in the HackCulture form from `SUBMISSION.md`.
4. Click **Save**, then reopen the page to confirm everything stuck.

## Final checklist

- [ ] Kaggle dataset is public and has a description
- [ ] Kaggle notebook is public and committed, with outputs visible
- [ ] Hugging Face model is public with the card and numbers filled in
- [ ] Hugging Face Space runs
- [ ] GitHub README has links and results
- [ ] LinkedIn post is live (required!)
- [ ] Form saved before **Dec 17, 11:59 PM**
