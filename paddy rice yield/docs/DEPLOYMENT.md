# Deployment and publishing steps

These steps need your own accounts, so you run them yourself. Everything they need is already in the repository.

## 1. Deploy the app on Streamlit Community Cloud (main deployment)

1. Go to https://share.streamlit.io and sign in with your GitHub account. Allow Streamlit to read your
   repositories when it asks.
2. Click **Create app**, then choose to deploy from a GitHub repository.
3. Fill in:
   - **Repository:** `NavodCaldera/ML-Final-assignment`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **App URL (optional):** for example `paddycast-lk`, which gives `https://paddycast-lk.streamlit.app`
4. Open **Advanced settings**, set **Python version** to **3.12**, and save.
5. Click **Deploy**. The first build installs `requirements.txt` and `packages.txt` and takes a few minutes. You can
   watch the log in the bottom-right panel.
6. Check that it works:
   - The Predict tab shows a yield, the history chart and "What drove this prediction?".
   - Moving the what-if slider changes the result.
   - The Model info tab shows the comparison table.
7. Send me the app URL. It goes into the README, the app's links and the report.

**Before marking and before your talk:** a free app that nobody has visited for a while goes to sleep. Opening it
shows a button to wake it up, which takes about a minute. Open it yourself shortly before.

## 2. Backup: Hugging Face Space (Docker)

Use this only if Streamlit Cloud fails, or if you want a second link.

1. Create a free account at https://huggingface.co. Under **Settings → Access Tokens**, create a token with
   **write** access.
2. On the website, click **New Space**:
   - **Name:** `paddycast-lk`
   - **SDK:** **Docker**, with the blank template
   - **Hardware:** CPU basic (free)
   - **Visibility:** Public
   - Click **Create Space**.
3. On your computer, from the project folder with the virtual environment active:
   ```bash
   pip install -U huggingface_hub
   hf auth login                              # paste the token
   python scripts/prepare_hf_space.py         # builds dist/hf_space/
   hf upload <your-hf-username>/paddycast-lk dist/hf_space . --repo-type space
   ```
4. The Space builds the Docker image; you can follow it in the **Logs** tab, and it takes a few minutes. The app
   then opens at `https://huggingface.co/spaces/<your-hf-username>/paddycast-lk`.

## 3. Publish the dataset

First build the upload folders:

```bash
python -m src.data.package_dataset
```

### Kaggle

1. On https://www.kaggle.com, go to **Settings → API → Create New Token**. This downloads `kaggle.json`; move it to
   `C:\Users\<you>\.kaggle\kaggle.json`. It is a secret: never commit it, and `.gitignore` already blocks it.
2. In `kaggle/dataset-metadata.json`, replace `YOUR_KAGGLE_USERNAME` with your Kaggle username.
3. Run:
   ```bash
   pip install kaggle
   python -m src.data.package_dataset
   kaggle datasets create -p dist/kaggle --public
   ```
4. The dataset appears at `https://www.kaggle.com/datasets/<your-kaggle-username>/sri-lanka-district-paddy-yield-weather`.
   On the dataset page, check the licence field and set it to **CC BY 4.0** if Kaggle offers it.

### Hugging Face

```bash
hf auth login                                  # if not done already
hf upload <your-hf-username>/sri-lanka-paddy-yield dist/huggingface . --repo-type dataset
```

The dataset page is `https://huggingface.co/datasets/<your-hf-username>/sri-lanka-paddy-yield`. Its `README.md` is
the data card, and its header sets the licence, task and tags.

## 4. After uploading

Send me the three links (app, Kaggle, Hugging Face), or add them yourself:

- `README.md`: the table at the top.
- `app/streamlit_app.py`: the `LINKS` dictionary near the top.
- The report's title page.

Then commit and push. Streamlit Cloud redeploys automatically after each push to `main`.
