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

Sign Language to Speech is a Windows desktop app that helps a signer communicate a short message to someone unfamiliar with American Sign Language (ASL). The signer performs one expression or digit in front of a webcam, reviews the English text, and presses **Speak** to play it through the laptop speakers. For example, capturing *Hello* and then *Help me* produces “Hello. I need help.”

After setup, the **starter model** lets you try **Thumbs up**, **Thumbs down**, **I love you**, and a **Hi** wave immediately. For the full project, your team can teach a separate model **13 expressions and gestures plus the 10 digits (0–9)**. Training, recognition, and speech run offline.

| Sign | English output | Sign | English output |
| --- | --- | --- | --- |
| Hello | Hello. | Come here | Come here. |
| Thank you | Thank you. | Yes | Yes. |
| I love you | I love you. | No | No. |
| Help me | I need help. | Again / Repeat | Please repeat that. |
| Hi | Hi. | Stop | Stop. |
| Thumbs up | Thumbs up. | Thumbs down | Thumbs down. |
| Finished | Finished. | | |

The included **Dataset model** was trained on all ten digits and nine expressions. For example, capturing **7** adds `7` to the message and **Speak** reads “seven.”

### Trained model and evaluation

Choose **Dataset model** for Hello, Thank you, I love you, Come here, Yes, No, Again, Stop, Finished, or a digit. Choose **Starter model** for Hi, Thumbs up, Thumbs down, or I love you. **Help me** needs additional examples from the team.

The model learned from isolated sign videos in ASL Citizen (Desai et al., 2023). Digit 5 uses additional videos from WLASL (Li et al., 2020) and still images from the Sign Language Digits Dataset (Mavi, 2020). Training used the digit photos as held poses. The public video datasets supplied signer-separated training, validation, and test partitions. [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) · [WLASL](https://dxli94.github.io/WLASL/) · [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset)

On 223 held-out recordings of supported signs, the app recognized 177 correctly (79.4%), requested a retry on 40 and gave a different sign on 6. It rejected 29 of 48 unrelated clips. The single held-out clip for digit 5 triggered a retry. These scores describe this dataset evaluation. Check performance with each teammate on the demonstration webcam.

### How recognition works

OpenCV captures a two-second webcam clip. The starter uses Google's pretrained MediaPipe Gesture Recognizer for three held poses. For **Hi**, the app checks that an open hand moves sideways and comes back during the clip. [MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)

For team training, the bundled hand tracker measures finger positions and wrist movement for up to two hands. Each time you select a label and record, the app saves an example of what that sign looks like. **Train model** builds a TensorFlow/Keras classifier from those examples and saves it as `sign_classifier.keras`. The team creates this file through training. Both recognition modes show the accepted text and use an installed Windows voice to speak it.

## Set up and run on Windows

You need **64-bit Python 3.13** with Tcl/Tk, a webcam, speakers, and an internet connection for the one-time setup. Git is optional if you already have a copy of the project folder.

1. **Get the project.** If you already have the files, open PowerShell in the folder containing `setup.ps1` and go to step 2. To get a copy from GitHub once the project files are published, run:

   ```powershell
   git clone https://github.com/VarunSugandhi/Sign_Language.git
   cd Sign_Language
   ```

2. **Install the dependencies once per laptop.** Setup creates a Python environment, installs the packages, and verifies the hand tracker and starter gesture model. If you used an earlier version of the app, run setup again to get the starter model.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   If setup cannot find Python, append `-Python "C:\path\to\python.exe"` using the location of your Python 3.13 executable.

3. **Launch the app.** Double-click **run.cmd** in File Explorer or run:

   ```powershell
   .\run.cmd
   ```

### Try your first sign

The app opens in **Sign & speak**. On a fresh setup, **Dataset model** is selected. For a first try with a thumbs up, select **Starter model** under **Signs you can try** and click **Start camera**. When your hand enters the frame, colored lines and joint markers follow your fingers. Click **Capture sign**. When you see **Sign now**, hold a thumbs up through the two-second recording. When **Thumbs up.** appears, click **Speak**.

Open **Teach signs** to record examples or train your team model. You can return to **Sign & speak** to continue your message. If a teammate has already trained the team model, copy their `sign_classifier.keras` into your workspace’s `models` folder and reopen the app. When both models are installed, the app opens with **Team model**. Use the selector under **Signs you can try** to switch models. [Workspace locations](#workspace-locations) · [Team training walkthrough](#collect-samples-and-train-the-model)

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

### Train your own version of three gestures

Use one laptop and take turns in front of the camera. Change **Participant ID** when the person changes. These counts are suggested starting points. The training window shows your actual counts.

| Participant IDs | Role | Suggested recordings for three-sign training |
| --- | --- | --- |
| A and B | Teach the model | Each person records 10 clips for each of the three gestures (30 per person) |
| C | Check the model during training | 5 clips per gesture, plus 5 labeled `OTHER` (20 total) |
| D | Test the saved model later | 5 new clips per gesture, plus 5 labeled `OTHER` |

Choose **Other movement** to record `OTHER` examples, such as adjusting a sleeve or leaving the frame empty. These examples help the app decide when to ask you to try again. Keep each person's ID consistent across sessions and laptops.

### Train and try the model

1. In **Teach signs**, click **Review recordings & train** and leave **Three signs** selected. Set **Validation participant** to C and **Final test participant** to D, or enter the IDs your teammates actually used. The app pools the remaining participants for training.
2. The training window names the next missing example and who should record it. Click **Back to recording**, record the example, and reopen **Review recordings & train** to check progress. Only validation needs **Other movement** at this stage. You can leave the **Final test** column at zero until evaluation.
3. Click **Train model** inside the window. The app fits the classifier, saves it, and returns to recognition with **Team model** selected. If a team model already exists, the app asks before replacing it.
4. Start the camera if needed. Click **Capture sign**, wait for **Sign now**, and wave. When **Hi.** appears, click **Speak**. Test thumbs up and thumbs down the same way. If signs get mixed up, collect more varied examples from the training participants and train again.

### Expand to all signs and digits

Record each remaining sign and digit for the training and validation participants. Choose **Full vocabulary** in the training window to see the counts and train all 23 labels together. Reuse the three gestures you already recorded. Check the movement for the two new everyday signs before recording them. [STOP](https://www.lifeprint.com/asl101/pages-signs/s/stop.htm) · [FINISHED](https://www.lifeprint.com/asl101/pages-signs/f/finish.htm)

The team can use these demonstrations to agree on the remaining sign forms. [ASL University lessons](https://www.lifeprint.com/asl101/lessons/lessons.htm) · [Directional HELP](https://www.lifeprint.com/asl101/pages-signs/h/help.htm) · [AGAIN](https://www.lifeprint.com/asl101/pages-signs/a/again.htm) · [ASL digits](https://www.lifeprint.com/asl101/pages-signs/n/numbers1-10.htm)

### Optional PowerShell commands

On the training laptop, the prepared landmark files are in `results/public-training`. To reuse them and add a sign, record the new sign with training participants and with a separate validation participant. Reserve a different participant for testing. The following example saves a new **Team model** and preserves the included **Dataset model**. Replace C and D with the actual participant IDs.

```powershell
.\run.cmd -m training.train_public_model results/public-training --team-labels HELP_ME --validation-signer C --test-signer D
```

This optional retraining command uses the local data cache. A fresh clone can run the included model immediately after setup.

The equivalent command for a three-sign team model is below. Change the labels after `--labels` to train a different subset of two or more signs.

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D --labels HI THUMBS_UP THUMBS_DOWN
```

Omit `--labels` to train the full vocabulary. After participant D records fresh examples of every sign in the saved model plus `OTHER`, run the evaluation.

```powershell
.\run.cmd -m training.train_model --validation-signer C --test-signer D
.\run.cmd -m training.evaluate_model
```

Each successful command-line training run saves the new team classifier. Restart the app after training from PowerShell. Evaluation writes a per-label summary, a confusion matrix, and a CSV of individual attempts. Use these results to report recognition accuracy on the held-out signer.

## Workspace locations

By default, the app stores team data under `%LOCALAPPDATA%\BCG586-ASL\workspace`. Paste this path into the File Explorer address bar to open it after recording.

| Path inside the workspace | Contents |
| --- | --- |
| `data\samples\` | One labeled `.npz` landmark file per recording |
| `models\sign_classifier.keras` | Trained classifier, label order, and confidence threshold |
| `results\` | A separate report folder for each evaluation run |

To combine recordings from several laptops, copy their `.npz` files into one workspace’s `data\samples\` folder. To store data elsewhere, set `ASL_WORK_DIR` to the same workspace for collection, training, and evaluation.

## Project files and checks

| Repository path | Purpose |
| --- | --- |
| `app.py` | Desktop interface, webcam preview, and capture controls |
| `features.py`, `recognition.py`, `speech.py` | Hand features, sign prediction, and offline speech |
| `training/` | Sample collection, model training, and evaluation |
| `models/hand_landmarker.task` | Bundled MediaPipe hand tracker for team recordings |
| `starter.py`, `models/gesture_recognizer.task` | First-run recognition and pretrained asset installed by setup |
| `tests/` | Workflow checks using temporary fixtures |

Run the automated checks from the project folder:

```powershell
.\run.cmd -m unittest discover -s tests
```
