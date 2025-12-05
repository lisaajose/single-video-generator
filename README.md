
# 💫 Single Video Generator — Text → Video Pipeline
The goal is to generate a short video clip based on a user’s inputs:

* **Text prompt** (subject + action)
* **Style**
* **Camera angle**
* **Duration**

The final output is an MP4 video created from an AI-generated image, with a simple pan/zoom animation and some overlay info.

---

## 🔧 How the pipeline works (quick overview)

1. **User provides inputs**
   The script takes in a prompt (e.g., *“a dog drinking water”*), a style (cartoon/cinematic/anime), a camera angle, and duration.

2. **AI Image Generation**
   I used Hugging Face’s free text-to-image inference to generate a single frame that matches the description.

3. **Local Video Construction**
   Instead of relying on paid video-generation APIs, I generate a short clip by:

   * resizing the AI image
   * applying a slow pan/zoom effect
   * adding a small overlay bar with the prompt + frame info
   * exporting it as an MP4 using `imageio`

4. **Metadata Logging**
   For each run, a `.json` file is saved with the prompt, chosen model, timestamps, etc.

The idea was to keep the design **modular**, so if needed, the image backend could be swapped out for an actual text-to-video model later.

---

## 🖥️ Requirements & Setup

Clone the repo and install dependencies:

```bash
pip install -r requirements.txt
```

Set your Hugging Face token in the terminal:

```powershell
$env:HF_TOKEN="your_token_here"
```

(You can create one for free at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens))

---

## ▶️ How to run

Basic example:

```bash
python generate_video.py --prompt "a cat playing piano on a stage" --style "cartoon" --camera-angle "side view" --duration 5
```

Another example (cinematic):

```bash
python generate_video.py --prompt "A futuristic humanoid robot walking through a neon-lit alley, close-up portrait shot, face clearly visible, cinematic lighting" --style "cinematic" --camera-angle "wide-angle shot" --duration 5
```

Videos get saved inside the **outputs/** folder.

---

## 📁 Project Structure

```
video-gen-pipeline/
│
├── generate_video.py       # main script
├── requirements.txt        # dependencies
├── README.md               # project overview
├── report.pdf              # short writeup (if included)
└── outputs/
      ├── video_xxx.mp4
      └── video_xxx.json
```

---

## ✨ Features

* Text-to-image generation using Hugging Face Inference API
* Simple but customizable video creation (pan/zoom animation)
* Supports multiple styles + camera angles
* Runtime metadata logging
* Works fully on free-tier resources

---


## 📌 Notes / Limitations

* The project intentionally avoids paid APIs, so the “video” is based on a single generated image.
