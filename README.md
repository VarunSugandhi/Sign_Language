# Sign Language to Speech

**AI-Based Real-Time Sign Language Recognition and Speech Generation System**

BCG586 Mini Project · Semester 5 · VTU 2022 Scheme

Department of Computer Science & Design · BGSCET

**[Download portable Windows application (v1.1 · 464 MB)](https://github.com/VarunSugandhi/Sign_Language/releases/download/v1.1/Sign-Language-Windows.zip)**

[Final mini project report (PDF)](Sign%20Language%20Mini%20Project%20Report%20-%20Final.pdf) · [GitHub Releases](https://github.com/VarunSugandhi/Sign_Language/releases/tag/v1.1)

## Team members

| Name | University Seat Number (USN) |
| --- | --- |
| Ankith Gowda M C | 1MP24CG003 |
| Sushanth B S | 1MP24CG049 |
| Varun S Sugandhi | 1MP24CG057 |
| Yathin S | 1MP24CG063 |

**Project guide** — Dr. Madhu Patil, Professor and Head, Department of Computer Science & Design, BGSCET

## About the project

Sign Language to Speech is an offline Windows desktop app. It uses a webcam to recognize **29 individual signs, gestures and digits**. Each accepted sign adds English text to an editable message that the app can read aloud. The project includes **one trained classifier**, so you can start signing without recording samples or training a model.

The vocabulary includes selected American Sign Language (ASL) signs and everyday gestures. Sign one item at a time with a brief pause between items. Full ASL sentence translation and alphabet fingerspelling are outside the project's scope.

[Get started](#get-started) · [First demo](#first-demo) · [Supported signs](#supported-signs) · [Settings](#settings-and-troubleshooting) · [Results](#recognition-results) · [Training](#optional-training) · [Developer guide](#developer-guide)

## Get started

Use **64-bit Windows**, a webcam and speakers or headphones. Choose the setup that matches the files you have.

### I have the portable Windows ZIP

1. [Download Sign-Language-Windows.zip](https://github.com/VarunSugandhi/Sign_Language/releases/download/v1.1/Sign-Language-Windows.zip).
2. Right-click the downloaded ZIP and choose **Extract All**.
3. Open the extracted **Sign Language** folder and double-click **Sign Language.exe**.
4. Follow the [first demo](#first-demo). Keep the executable, `runtime` folder and other extracted files together.

The portable ZIP includes Python, the required libraries, the classifier and the sign guide. It uses the voices installed on the laptop. No Git, separate Python installation or internet connection is needed after download.

**GitHub's Download ZIP contains the source code.** If you see `setup.ps1` and `run.cmd` instead of a `runtime` folder, use the instructions below.

### I have the source code

Install **64-bit Python 3.13 with Tcl/Tk**. The first setup needs an internet connection. If you already have the source, open PowerShell in the folder containing `setup.ps1` and skip the clone commands.

```powershell
git clone https://github.com/VarunSugandhi/Sign_Language.git
cd Sign_Language
```

Run setup once, then launch the app.

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\run.cmd
```

Setup creates a dedicated Python environment, installs [the dependencies](requirements.txt), verifies the bundled hand tracker and attempts to build **Sign Language.exe**. For later launches, double-click that executable or **run.cmd**. The app works offline after setup.

- If Python is installed elsewhere, append `-Python "C:\path\to\python.exe"` to the setup command.
- If you are updating an older checkout, rerun setup to install the camera discovery package, `cv2-enumerate-cameras`.

## First demo

1. Open **Sign & speak**, select **Continuous** and click **Start camera**. Allow webcam access if Windows asks.
2. Click **Capture sign** once. If the model is still loading, capture starts automatically when **Capturing** appears. **Cancel start** cancels the pending request.
3. Make a fist with your thumb pointing up. Keep your whole hand in view. If the app asks for confirmation, choose **Add**.
4. Lower your hands out of view briefly. Wave an open hand from side to side for **Hi**. You can keep signing without pressing **Capture sign** again.
5. Click **Stop capturing** to pause recognition while leaving the preview on. Click **Stop camera** to release the webcam.
6. Check the message, edit it if needed and click **Speak**. For example, **Thumbs Up / Like** is read as “Thumbs up.”

| To do this | Use |
| --- | --- |
| Repeat the same sign | Lower your hands briefly, then show the sign again. A held pose counts once. |
| Record one sign at a time | Select **Single sign**, click **Capture sign** and wait for **Sign now**. Each capture lasts two seconds. |
| Build a number | Sign **1**, **2** and **3** separately. Consecutive digits join as **123**. |
| Correct the message | Edit the text directly or use **Undo**, **Copy** and **Clear**. |
| Control playback | **Auto speak** reads each accepted sign. **Speak** reads the message. **Stop speech** interrupts playback and **Replay** repeats the last spoken text. |
| Use the keyboard | **Space** activates capture outside text fields, **Esc** stops continuous capture and **F11** toggles fullscreen. |

## Supported signs

| Category | Signs |
| --- | --- |
| Everyday | Hello, Thank you, Yes, No, Finished, I love you, Again |
| Essentials | Please, Help me, Sorry, Goodbye, Water, Food / Eat, Okay |
| Gestures | Hi, Thumbs Up / Like, Thumbs Down / Dislike, Come here, Stop |
| Numbers | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 |

Click a sign under **Signs you can try** or open **Sign guide** to search, replay or slow down a demonstration. Five signs use animated clips and 24 use illustrated hand movements.

- **Hi** uses a sideways wave. **Hello** uses a flat hand moving outward from the forehead. **Goodbye** uses two finger-closing motions.
- **Again** adds “Please repeat that.” **Food / Eat** speaks “Food.” Each thumbs gesture counts as one sign with two display meanings.
- **Help me** always requires confirmation, even with **Auto speak** enabled. The training clips identify the Help gesture, but the model cannot reliably determine who needs help. Choose **Add** to insert “I need help.” See [ASL University's explanation of directional Help](https://www.lifeprint.com/asl101/pages-signs/h/help.htm).

## Settings and troubleshooting

Stop capturing before opening **Settings**. To switch webcams, also stop the camera.

| Situation | What to do |
| --- | --- |
| Choose a camera | Select a device by name and click **Save settings**. Each launch prefers **Laptop Camera** when the built-in device is identified. Otherwise the first available camera is used. Your selection lasts for the current session. |
| A camera is missing or busy | Connect the webcam, click **Refresh** and select it. Check Windows camera permissions and close other apps using the device. |
| Tracking is lost | Turn on **Show hand points and lines**, improve the lighting and move back until your whole hand is visible. |
| The model is unsure | Check **Sign guide** and repeat the movement. Choose **Add**, **Try again** or **Dismiss** when prompted. |
| You want to check every word | Enable **Review every sign before adding**. By default, beginning the next sign after lowering your hands can skip an unconfirmed suggestion. |
| Speech is quiet or too fast | Adjust **Volume** and **Speed** and check the Windows audio output. The app prefers **Microsoft Heera — English (India)**, then another installed Indian English voice, then the Windows default. |
| The app closes during startup | For the source version, run `.\run.cmd` in PowerShell to see the error. For the portable version, extract the full ZIP into a new folder. |

## How recognition works

1. **OpenCV** captures webcam frames. **MediaPipe** tracks 21 landmarks per hand for up to two hands.
2. **NumPy** converts hand position, size and joint coordinates into 24 time steps of 134 features each.
3. A **TensorFlow/Keras** classifier predicts one of the 29 supported labels. Continuous mode compares overlapping windows and checks short signs again when the hands leave view.
4. The **CustomTkinter** interface displays the result for review or adds it to the message. **Windows SAPI** provides offline speech through `pywin32`.

The percentage beside a sign is the model's confidence for that prediction. The bundled classifier normally requires 90%, rising to 96% for Help, Stop, 1, Please and I love you. Predictions below 98% that pass the initial checks still need review. Movement and tracking checks can also trigger review or a retry.

## Recognition results

The bundled classifier produced the correct label for **411 of 502 public clips (81.9%)** in each mode. These are results from replaying saved landmark sequences. Continuous replay counts the first suggestion, including signs that require confirmation. Performance on a live webcam depends on the signer, camera angle, lighting and movement.

| Recorded examples | Single sign | Continuous replay |
| --- | ---: | ---: |
| All 29 signs, public clips | 411/502 | 411/502 |
| Digits | 104/112 | 105/112 |
| Thumbs Up / Like | 28/41 | 27/41 |
| Thumbs Down / Dislike | 43/47 | 42/47 |
| Seven Essentials | 88/115 | 88/115 |
| Unrelated movements correctly rejected | 18/44 | 11/44 |
| Saved team webcam clips | 9/11 | 9/11 |

The digits, thumbs and Essentials rows are subsets of the 502 public clips. The 11 team recordings cover only digits 1 and 2 and the two thumbs gestures.

**What happens without confirmation?** In continuous replay, 277 supported clips were added correctly and 5 incorrectly without review. The other 134 correct predictions required confirmation. Three of 44 unrelated movements were added automatically. Enable review for every sign when an incorrect spoken message would be disruptive.

<details>
<summary>Results for individual Essentials and additional checks</summary>

| Sign | Single sign | Continuous replay |
| --- | ---: | ---: |
| Please | 15/21 | 16/21 |
| Help gesture, before confirmation | 8/13 | 6/13 |
| Sorry | 10/12 | 10/12 |
| Goodbye | 14/19 | 14/19 |
| Water | 15/18 | 16/18 |
| Food / Eat | 17/22 | 17/22 |
| Okay | 9/10 | 9/10 |

A separate check reprocessed 39 videos where tracking had failed and kept the other 463 saved sequences. That partial rerun produced 417/502 correct single-sign predictions (83.1%). A separate set of 41 one-way swipes produced two automatic additions.

</details>

### Team webcam test

Use **Team webcam test** to measure performance on your own laptop. Follow the participant, round and sign prompts, click **Record attempt** and wait for **Sign now**. Four participants perform ten digits and both thumbs gestures twice, for **96 attempts**. The app saves each attempt locally and resumes unfinished tests for the same model version.

This test covers 12 signs in timed captures. Check everyday signs and continuous use separately. The 96-attempt test has no published result yet.

## Optional training

The app already recognizes the supported vocabulary. Use the **source version** to improve specific signs with your team's recordings. Training continues from the weights in `models/public_signs.keras`. The app checks the saved update before replacing the installed classifier. An existing portable ZIP keeps its original weights until you rebuild it.

### Record and train three gestures

1. Open **Teach signs** or run `.\run.cmd app.py --collect`. Click **Start camera**.
2. Enter **Participant ID** and **Session**. Keep each person's ID consistent across sessions.
3. Choose **Hi**, click **Record example** and wait for **Sign now**. Wave sideways for the two-second recording. Check that the saved count increases.
4. Repeat with fresh performances of **Hi**, **Thumbs Up / Like** and **Thumbs Down / Dislike**. Use **Other movement** for unrelated actions such as adjusting a sleeve.

These are suggested starting counts. Keep the final tester separate from training and validation.

| Participant | Role | Suggested recordings |
| --- | --- | --- |
| A and B | Training | 10 per sign per person, 30 each |
| C | Validation | 5 per sign plus 5 other movements, 20 total |
| D | Final test | 5 fresh examples per sign plus 5 other movements, 20 total |

### Update the classifier

1. Select **Review recordings & train** → **Three signs**. Set **Validation participant** to C and **Final test participant** to D. Replace the example IDs with your team's actual IDs.
2. If examples are missing, select **Back to recording**. The final tester can record after training. When ready, click **Train model**.
3. After the app returns to **Sign & speak**, try each sign in **Single sign** mode. To assess the saved model, record D's examples and run the evaluation command below.

You can also select one sign in the training window. **Full vocabulary** requires training and validation examples for every supported sign.

<details>
<summary>Train and evaluate from PowerShell</summary>

Run the training command as an alternative to clicking **Train model**. Omitting `--labels` selects all 29 signs.

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D --labels HI THUMBS_UP THUMBS_DOWN
```

Restart the app after command-line training. Once participant D has recorded the test examples, run the evaluation.

```powershell
.\run.cmd -m training.evaluate_model
```

The evaluation writes a summary, a confusion matrix and a CSV of individual attempts to the local workspace.

</details>

<details>
<summary>Continue training with a prepared dataset</summary>

The dataset updater requires the prepared replay cache in `results/public-training` on the training computer. The repository includes the classifier and excludes this cache. The updater mixes new examples with previously learned signs, validates the result and skips datasets already fully used by the classifier.

The bundled model has already used the [Kaggle ASL digit dataset](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset). These commands document the original import. The `--include-reserved` option uses all usable digit photos for training and relies on separate validation videos.

```powershell
.\run.cmd -m training.prepare_digit_photos "$env:USERPROFILE\Downloads\american-sign-language-digit-dataset.zip" results/digit-update/photos.npz
.\run.cmd -m training.update_model results/digit-update/photos.npz --source "Kaggle ASL Digits (rayeed045)" --include-reserved --epochs 8
```

For another source, prepare an NPZ with `features` shaped `N × 134` for held poses or `N × 24 × 134` for clips, `labels` containing one existing label per example and `schema` matching [features.py](features.py). By default the updater reserves a portion of the new examples for validation.

</details>

## Local data

Open `%LOCALAPPDATA%\BCG586-ASL\workspace` in File Explorer to find recordings and preferences. The app saves hand landmarks locally for training and webcam tests. Personal recordings stay out of Git and the portable ZIP.

| Workspace path | Contents |
| --- | --- |
| `data\samples\` | One labeled `.npz` landmark file per teaching example |
| `results\` | Webcam test databases and evaluation reports |
| `settings.json` | Capture mode, overlay, confirmation, auto speech, speed and volume |

To combine recordings from multiple laptops, copy the `.npz` files into one workspace's `data\samples\` folder. Set `ASL_WORK_DIR` to use a different workspace. The separate `results/` folder at the project root holds local training data and generated builds.

## Developer guide

### Run checks

From the source folder, run the automated tests and replay your saved examples.

```powershell
.\run.cmd -m unittest discover -s tests
.\run.cmd -m training.evaluate_stream
```

The latest clean source check passed **65 automated tests**. The tests exercise the software with temporary fixtures. Use the webcam test for measurements with real participants.

On a computer with the prepared public replay cache, run the benchmark with this command.

```powershell
.\run.cmd -m training.evaluate_stream --public results/public-training
```

### Build a portable copy

On a configured Windows development computer, run these commands from the project root.

```powershell
powershell -ExecutionPolicy Bypass -File .\build-launcher.ps1
.\run.cmd build_portable.py --zip
```

Share `results/Sign Language Windows.zip`. The latest compact build is approximately **464 MB**. Move any earlier ZIP out of the destination before rebuilding. To create an unpacked folder instead, run `.\run.cmd build_portable.py` with an empty `results/portable` destination. Both options check that the classifier and tracker load.

The portable build was tested on the development laptop with fresh settings. Testing on another computer, live camera performance and audible voice quality still need verification.

### Project structure


| Repository path | Purpose |
| --- | --- |
| `app.py`, `continuous.py`, `camera_preview.py`, `cameras.py` | Camera controls, live tracking and recognition timing |
| `workspace.py`, `interface.py`, `sign_guide.py`, `preferences.py` | Desktop screens, offline demonstrations and settings |
| `setup.ps1`, `build-launcher.ps1`, `launcher.cs`, `run.cmd` | Setup and Windows launch options |
| `features.py`, `recognition.py`, `speech.py` | Hand features, sign prediction, and offline speech |
| `project.py`, `webcam_test.py` | Shared vocabulary, local storage paths and guided webcam trials |
| `training/` | Recording storage, dataset preparation, classifier updates and evaluation |
| `assets/sign-guide/`, `speech.ico` | Offline demonstrations, credits and app icon |
| `build_portable.py`, `requirements.txt` | Windows packaging and required Python libraries |
| `models/public_signs.keras` | One sign classifier, bundled hand tracker, label order, and confidence threshold |
| `tests/` | Workflow checks using temporary fixtures |

## Datasets and credits

The classifier was trained in stages. The Essentials update used 219 examples alongside earlier recordings. Later fine-tuning used 321 [DSL-46](https://osf.io/t92sd/) clips for Again, Help, Finished, No and Hello. The two-handed Come gesture was excluded because the guide teaches one-finger beckoning. See the [DSL-46 dataset paper](https://www.mdpi.com/1424-8220/23/1/2) for recording details.

Training sources include [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/), [WLASL](https://dxli94.github.io/WLASL/), [Sign Language Digits](https://github.com/ardamavi/Sign-Language-Digits-Dataset), [Kaggle ASL digits](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset), [Jester](https://www.qualcomm.com/developer/software/jester-dataset), [Sparsh Gupta's gesture dataset](https://github.com/imsparsh/Gesture-Recognition-Dataset) and [PopSign](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/). See [guide credits](assets/sign-guide/CREDITS.txt) for demonstration sources.
