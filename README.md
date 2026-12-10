# Sign Language to Speech

**AI-Based Real-Time Sign Language Recognition and Speech Generation System**  
BCG586 Mini Project · Semester 5 ·  
Department of Computer Science & Design

## Team members

| Name | University Seat Number (USN) |
| --- | --- |
| Ankith Gowda M C | 1MP24CG003 |
| Sushanth B S | 1MP24CG049 |
| Varun S Sugandhi | 1MP24CG057 |
| Yathin S | 1MP24CG063 |

**Project guide:** Dr Madhu Patil

## About the project

Sign Language to Speech is a Windows desktop app that helps a signer communicate a short message to someone unfamiliar with American Sign Language (ASL). The signer performs one expression or digit in front of a webcam, reviews the English text, and presses **Speak** to play it through the laptop speakers. Capturing *Hello* and then *Thank you* produces “Hello. Thank you.”

The app opens with one trained classifier for **22 signs**, including 12 expressions and gestures and the ten digits **0–9**. **Teach signs** updates the same classifier. Training, recognition, and speech run offline after setup and any dataset downloads.

| Sign | English output | Sign | English output |
| --- | --- | --- | --- |
| Hello | Hello. | Come here | Come here. |
| Thank you | Thank you. | Yes | Yes. |
| I love you | I love you. | No | No. |
| Finished | Finished. | Again / Repeat | Please repeat that. |
| Hi | Hi. | Stop | Stop. |
| Thumbs up | Thumbs up. | Thumbs down | Thumbs down. |

Capturing **7** adds `7` to the message and **Speak** reads “seven.” **Help me** is available to record in **Teach signs** and needs labeled team recordings before the classifier can recognize it.

### Trained model and evaluation

The first training runs used videos from ASL Citizen and additional videos and photos for digit 5. The classifier then trained on 4,828 usable Kaggle digit photos. It learned Hi, Thumbs up, and Thumbs down from Jester webcam recordings. The latest update added 242 usable training clips, including 70 for Hi, 109 for Thumbs up, and 63 for Thumbs down. [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) · [WLASL](https://dxli94.github.io/WLASL/) · [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset) · [Kaggle digit dataset](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset) · [Jester dataset](https://www.qualcomm.com/developer/software/jester-dataset)

These results compare the classifier before and after the latest update on recordings held out from training and model selection.

| Test recordings | Before latest training | After latest training |
| --- | ---: | ---: |
| Digits and the original nine expressions | 178/223 (79.8%) | 180/223 (80.7%) |
| Hi | 13/16 | 14/16 |
| Thumbs up | 11/25 | 11/25 |
| Thumbs down | 18/26 | 21/26 |
| Unrelated movements correctly rejected | 33/48 | 32/48 |

The hand tracker missed the hand in 11 of the 25 Thumbs up test clips. In the team's 11 saved webcam clips, the updated classifier recognized five of seven digit clips and all four thumbs-up and thumbs-down clips.

### How recognition works

OpenCV captures a two-second webcam clip. The bundled MediaPipe hand tracker extracts landmarks and wrist motion for up to two hands. The TensorFlow/Keras classifier predicts the sign, and the app adds predictions that meet its confidence threshold to the message. **Speak** reads that message using an installed Windows voice. The classifier and hand tracker are packaged in `models/public_signs.keras`.

## Set up and run on Windows

You need **64-bit Python 3.13** with Tcl/Tk, a webcam, speakers, and an internet connection for the one-time setup. Git is optional if you already have a copy of the project folder.

1. **Get the project.** If you already have the files, open PowerShell in the folder containing `setup.ps1` and go to step 2. To get a copy from GitHub, run the following commands.

   ```powershell
   git clone https://github.com/VarunSugandhi/Sign_Language.git
   cd Sign_Language
   ```

2. **Install the dependencies once per laptop.** Setup creates a Python environment, installs the packages, and verifies the installed model bundle.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   If setup cannot find Python, append `-Python "C:\path\to\python.exe"` using the location of your Python 3.13 executable.

3. **Launch the app.** Double-click **run.cmd** in File Explorer or run:

   ```powershell
   .\run.cmd
   ```

### Try your first sign

The app opens in **Sign & speak**. Click **Start camera** and wait for the colored lines and joint markers to appear on your hand. Choose a gesture from **Signs you can try**, such as **Hi**. Click **Capture sign**. When you see **Sign now**, wave your open hand side to side. When **Hi.** appears in the message, click **Speak**.

## Build and speak a message

1. Select **Start camera** in recognition mode. Position yourself so the camera can see both hands throughout the movement.
2. Press **Capture sign** or the spacebar. Wait for the countdown, then perform one sign during the two-second capture.
3. Review the result. An accepted sign appears in the message. If the hand is missing or the prediction is uncertain, the app asks you to try again.
4. Capture the next sign, use **Undo** to remove the last entry, or **Clear** to start over. Press **Speak** to hear the reviewed message.

If Windows selects the wrong webcam, close the app and try the next camera index with `.\run.cmd app.py --camera 1`.

## Collect samples and train the model

### Your first recording

1. Double-click **run.cmd**. Click **Teach signs**, then **Start camera**.
2. Type `A` into **Participant ID** if you are the first person recording. Leave **Recording session** at today's date. Use the same ID every time you record. If you already use an ID such as `57`, keep using it.
3. Choose **Hi** under **Sign to record**. Press **Record example**. When the app says **Sign now**, wave your open hand side to side once. The camera captures two seconds.
4. Wait for **Saved Hi** and watch the counter increase. Press **Record example** again for each fresh performance.
5. Repeat for **Thumbs up** and **Thumbs down**. Make a fist, point your thumb up or down, and hold it in view for the capture.

For consistent recordings, everyone should use the sideways wave for `HI` and a flat hand moving outward from the forehead for `HELLO`. The app uses these two greeting forms to choose the English wording. [HI wave](https://www.lifeprint.com/asl101/pages-signs/h/hello.htm) · [HELLO demonstration](https://www.handspeak.com/word/1015/)

### Record examples with your team

Use one laptop and take turns in front of the camera. Change **Participant ID** when the person changes. These counts are suggested starting points. The training window shows your actual counts.

| Participant IDs | Role | Suggested recordings for three-sign training |
| --- | --- | --- |
| A and B | Teach the model | Each person records 10 clips for each of the three gestures (30 per person) |
| C | Check the model during training | 5 clips per gesture, plus 5 labeled `OTHER` (20 total) |
| D | Test the saved model later | 5 new clips per gesture, plus 5 labeled `OTHER` |

Choose **Other movement** to record `OTHER` examples, such as adjusting a sleeve or leaving the frame empty. These examples help the app decide when to ask you to try again. Keep each person's ID consistent across sessions and laptops.

### Train and try the model

1. In **Teach signs**, click **Review recordings & train**. Select **Three signs** for Hi, Thumbs up, and Thumbs down, or choose a single sign or **Full vocabulary**. Set **Validation participant** to C and **Final test participant** to D, or enter the IDs your teammates actually used. The app pools the remaining participants for training. Use a final tester whose recordings have never been used for training or validation.
2. The training window names the next missing example and who should record it. Click **Back to recording**, record the example, and reopen **Review recordings & train** to check progress. Only validation needs **Other movement** at this stage. You can leave the **Final test** column at zero until evaluation.
3. Click **Train model**. The app continues from the weights in `models/public_signs.keras`, saves the update there, and returns to **Sign & speak**.
4. Start the camera if needed. Click **Capture sign**, wait for **Sign now**, and wave. When **Hi.** appears, click **Speak**. Test thumbs up and thumbs down the same way. If signs get mixed up, collect more varied examples from the training participants and train again.

### Expand to all signs and digits

To add **Help me**, choose it in **Teach signs** and record examples with both training and validation participants. Use **Full vocabulary** when your team has training and validation recordings for all 23 labels. [STOP](https://www.lifeprint.com/asl101/pages-signs/s/stop.htm) · [FINISHED](https://www.lifeprint.com/asl101/pages-signs/f/finish.htm)

The team can use these demonstrations to agree on the remaining sign forms. [ASL University lessons](https://www.lifeprint.com/asl101/lessons/lessons.htm) · [Directional HELP](https://www.lifeprint.com/asl101/pages-signs/h/help.htm) · [AGAIN](https://www.lifeprint.com/asl101/pages-signs/a/again.htm) · [ASL digits](https://www.lifeprint.com/asl101/pages-signs/n/numbers1-10.htm)

### Continue training with a dataset

For more examples of signs the classifier already knows, run `training.update_model` on the training laptop with the prepared replay data in `results/public-training`. The updater starts from the saved weights, mixes the new examples with earlier training data, and validates the update before saving it to `models/public_signs.keras`. It skips a dataset the same model has already fully used.

The following commands prepare the Kaggle ZIP and include all usable photos in training. Separate validation videos guide model selection. The bundled classifier has already completed this pass. [American Sign Language Digit Dataset on Kaggle](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset)

```powershell
.\run.cmd -m training.prepare_digit_photos "$env:USERPROFILE\Downloads\american-sign-language-digit-dataset.zip" results/digit-update/photos.npz
.\run.cmd -m training.update_model results/digit-update/photos.npz --source "Kaggle ASL Digits (rayeed045)" --include-reserved --epochs 8
```

For another source, prepare an NPZ with the arrays `features` (`N × 134` for held poses or `N × 24 × 134` for clips), `labels` (one existing label per example), and `schema` (the project's feature schema number). Run `training.update_model` with that file and its source name. By default the updater reserves some examples for validation. The replay cache under `results/public-training` is local to the training laptop. The GitHub repository includes the trained classifier for immediate use after setup.

### Train and evaluate from PowerShell

The following example updates the shared classifier with your three recorded gestures. Replace C and D with the actual participant IDs. Change the labels after `--labels` to select other recorded signs, or omit the flag for all 23 labels.

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D --labels HI THUMBS_UP THUMBS_DOWN
```

After participant D records fresh examples of the selected signs plus `OTHER`, run the evaluation.

```powershell
.\run.cmd -m training.evaluate_model
```

Restart the app after training from PowerShell to load the updated classifier. Evaluation writes a per-label summary, a confusion matrix, and a CSV of individual attempts for the final test participant.

## Workspace locations

By default, the app stores team data under `%LOCALAPPDATA%\BCG586-ASL\workspace`. Paste this path into the File Explorer address bar to open it after recording.

| Path inside the workspace | Contents |
| --- | --- |
| `data\samples\` | One labeled `.npz` landmark file per recording |
| `results\` | A separate report folder for each evaluation run |

To combine recordings from several laptops, copy their `.npz` files into one workspace’s `data\samples\` folder. To store data elsewhere, set `ASL_WORK_DIR` to the same workspace for collection, training, and evaluation.

## Project files and checks

| Repository path | Purpose |
| --- | --- |
| `app.py` | Desktop interface, webcam preview, and capture controls |
| `features.py`, `recognition.py`, `speech.py` | Hand features, sign prediction, and offline speech |
| `training/` | Sample collection, model training, and evaluation |
| `models/public_signs.keras` | One sign classifier, bundled hand tracker, label order, and confidence threshold |
| `tests/` | Workflow checks using temporary fixtures |

Run the automated checks from the project folder:

```powershell
.\run.cmd -m unittest discover -s tests
```
