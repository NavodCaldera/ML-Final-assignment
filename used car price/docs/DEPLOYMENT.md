# Deployment and publishing steps

These steps need your own accounts, so you run them yourself. Everything they need is in the repository. The
project is the `used car price/` folder of the repository: run every command below from inside that folder, with
the virtual environment active (`..\.venv\Scripts\activate` on Windows).

Before you start:

- The work is on the branch `used-car-build`. Merge it into `main` and push (Streamlit Cloud deploys from `main`).
- The trained model files in `models/` must be committed, because the app loads them at start-up.
- Check locally first: `streamlit run app/streamlit_app.py` opens the app at http://localhost:8501.

## 1. Deploy the app on Streamlit Community Cloud (main deployment)

1. Go to https://share.streamlit.io and sign in with your GitHub account. Allow Streamlit to read your
   repositories when it asks.
2. Click **Create app**, then choose to deploy from a GitHub repository.
3. Fill in:
   - **Repository:** `NavodCaldera/ML-Final-assignment`
   - **Branch:** `main`
   - **Main file path:** `used car price/app/streamlit_app.py`
   - **App URL (optional):** for example `used-car-worth-lk`, which gives `https://used-car-worth-lk.streamlit.app`
4. Open **Advanced settings**, set **Python version** to **3.12**, and save.
5. Click **Deploy**. The first build installs the packages in `requirements.txt` and takes a few minutes. You can
   watch the log in the bottom-right panel.
6. Check that it works:
   - **Worth buying?** shows a fair range, the median and a verdict for the asking price you enter.
   - **Why this price** shows the SHAP explanation in plain words.
   - **Tax what-if** moves the fair value when you move the excise slider, or says the tax rate is not verified for
     this car.
   - **About** shows the sources, the terms note and the limitations.
7. Send me the app URL. It goes into the README, the app's About tab and the report.

**Why `app/requirements.txt` exists.** Community Cloud runs every app from the repository root and looks for the
Python requirements only next to the main file or at the repository root, so `app/requirements.txt` points to this
folder's `requirements.txt`. Cloud reads `packages.txt` and `.streamlit/config.toml` only at the repository root, so
it ignores the ones in this folder:

- If the build log shows `libgomp.so.1: cannot open shared object file`, copy `packages.txt` (it installs the OpenMP
  runtime LightGBM needs) to the repository root, then commit and push.
- The app uses Streamlit's default theme instead of the blue one in `.streamlit/config.toml`. Only the colours change.

**Before marking and before your talk:** a free app that nobody has visited for a while goes to sleep. Opening it
shows a button to wake it up, which takes about a minute. Open it yourself shortly before.

## 2. Backup: Hugging Face Space (Docker)

Use this only if Streamlit Cloud fails, or if you want a second link.

1. Create a free account at https://huggingface.co. Under **Settings → Access Tokens**, create a token with
   **write** access.
2. On the website, click **New Space**:
   - **Name:** `used-car-worth-lk`
   - **SDK:** **Docker**, with the blank template
   - **Hardware:** CPU basic (free)
   - **Visibility:** Public
   - Click **Create Space**.
3. Run `python scripts/build_space.py`. It makes the upload folder `dist/hf_space/` that holds `app/`, `src/`, `models/`, `data/reference/`,
   `requirements.txt` and `.streamlit/config.toml` (copied from this folder), plus this `Dockerfile`:
   ```dockerfile
   FROM python:3.12-slim
   # LightGBM needs the OpenMP runtime (libgomp1), which the slim image does not include.
   RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
   # Hugging Face runs Spaces as a non-root user with id 1000.
   RUN useradd -m -u 1000 user
   USER user
   ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
   WORKDIR /home/user/app
   COPY --chown=user requirements.txt .
   RUN pip install --no-cache-dir --user -r requirements.txt
   COPY --chown=user . .
   EXPOSE 7860
   CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
   ```
   and a `README.md` whose header tells Hugging Face it is a Docker Space on port 7860:
   ```yaml
   ---
   title: Used Car Worth LK
   sdk: docker
   app_port: 7860
   ---
   ```
4. Upload it:
   ```bash
   pip install -U huggingface_hub
   hf auth login                              # paste the token
   hf upload <your-hf-username>/used-car-worth-lk dist/hf_space . --repo-type space
   ```
5. The Space builds the Docker image; follow it in the **Logs** tab. The app then opens at
   `https://huggingface.co/spaces/<your-hf-username>/used-car-worth-lk`.

## 3. Publish the dataset

The published files hold **structured facts only** (DECISIONS D10): no titles, descriptions, photos, seller data or
URLs. The packaging step checks this again and refuses to build if a text column or a phone-number-like value slips
in. First rebuild the data card and the upload folders:

```bash
python -m src.data.data_card
python -m src.data.package_dataset
```

### Kaggle

1. On https://www.kaggle.com, go to **Settings → API → Create New Token**. This downloads `kaggle.json`; move it to
   `C:\Users\<you>\.kaggle\kaggle.json`. It is a secret: never commit it, and `.gitignore` already blocks it.
2. In `kaggle/dataset-metadata.json`, replace `USERNAME` with your Kaggle username.
3. Run:
   ```bash
   pip install kaggle
   python -m src.data.package_dataset
   kaggle datasets create -p dist/kaggle --public
   ```
4. The dataset appears at `https://www.kaggle.com/datasets/<your-kaggle-username>/sri-lanka-used-car-prices`.
   On the dataset page, check that the licence shows **CC BY-NC-SA 4.0**.

### Hugging Face

```bash
hf auth login                                  # if not done already
hf upload <your-hf-username>/sri-lanka-used-car-prices dist/huggingface . --repo-type dataset
```

The dataset page is `https://huggingface.co/datasets/<your-hf-username>/sri-lanka-used-car-prices`. Its `README.md`
is the data card, and its header sets the licence, task and tags.

## 4. After uploading

Send me the links (app, Kaggle and/or Hugging Face), or add them yourself:

- `README.md`: the links table near the top.
- The app's About tab (`app/streamlit_app.py`).
- The report's title page.

Then commit and push. Streamlit Cloud redeploys automatically after each push to `main`.

## 5. Submission ZIP

```bash
python scripts/make_zip.py        # writes dist/used-car-worth-source.zip from the files tracked by git
```

Commit everything first: only tracked files go into the ZIP, so scraped pages, parsed text and the course brief stay
out.
