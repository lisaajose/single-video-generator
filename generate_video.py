import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageDraw
import imageio.v2 as imageio
import numpy as np
from huggingface_hub import InferenceClient


# --------- Pre-processing helpers ----------

def build_full_prompt(subject_action: str, style: str, camera_angle: str) -> str:
    """
    Build final prompt text sent to the image model:
    - subject + action
    - style
    - camera angle
    """
    subject_action = subject_action.strip()
    style = style.strip()
    camera_angle = camera_angle.strip()

    base = subject_action

    if style:
        base += f", in a {style} style"

    if camera_angle:
        base += f", filmed from a {camera_angle} camera angle"

    # Some light guidance to help quality
    base += ", highly detailed, high quality, coherent scene"
    return base


def map_duration(duration_sec: int) -> int:
    """
    Clamp duration between 1 and 10 seconds.
    """
    duration_sec = max(1, min(10, duration_sec))
    return duration_sec


# --------- Image -> video helpers ----------

def generate_frames_from_image(
    base_image: Image.Image,
    full_prompt: str,
    style: str,
    camera_angle: str,
    duration_sec: int,
    fps: int = 4,
    size=(640, 368),
):
    """
    Turn a single AI-generated image into a short "video" by:
    - Resizing/cropping it to the target size
    - Adding a small pan/zoom effect over time
    - Overlaying text (prompt, style, camera, frame index)

    This way the content of every frame is clearly
    "a cat playing piano on a stage" etc.
    """
    num_frames = fps * duration_sec
    width, height = size

    # Ensure base image fits nicely
    base_image = base_image.convert("RGB")
    base_image = base_image.resize((width * 2, height * 2))  # oversize for pan/zoom

    frames = []

    for i in range(num_frames):
        t = i / max(1, num_frames - 1)  # 0 -> 1

        # Simple zoom-in effect: start more zoomed out, then crop tighter
        zoom_factor = 1.0 + 0.1 * t  # from 1.0 to 1.1
        crop_w = int(width / zoom_factor)
        crop_h = int(height / zoom_factor)

        # Simple left-to-right pan based on camera angle
        cam_lower = camera_angle.lower()
        if "side" in cam_lower:
            pan_t = t
        elif "top" in cam_lower:
            pan_t = 1 - t
        else:
            pan_t = 0.5 * (1 - np.cos(np.pi * t))  # ease in-out

        max_x_off = base_image.width - crop_w
        max_y_off = base_image.height - crop_h
        x_off = int(pan_t * max_x_off)
        y_off = int(0.5 * max_y_off)

        # Crop and resize to final video size
        crop = base_image.crop((x_off, y_off, x_off + crop_w, y_off + crop_h))
        frame = crop.resize((width, height))

        draw = ImageDraw.Draw(frame)

        # Top title bar
        draw.rectangle((0, 0, width, 40), fill=(0, 0, 0, 160))
        title = "Single-Video Generator Demo"
        draw.text((20, 10), title, fill=(255, 255, 255))


        # Bottom info bar
        info_box_h = 60
        draw.rectangle((0, height - info_box_h, width, height), fill=(0, 0, 0, 160))

        # Only show key info, keep it readable
        text_lines = [
            f"{full_prompt}",
            f"Frame {i + 1}/{num_frames}",
        ]

        text_x = 20
        text_y = height - info_box_h + 10
        line_spacing = 22

        for line in text_lines:
            draw.text((text_x, text_y), line, fill=(255, 255, 255))
            text_y += line_spacing


        frames.append(frame)

    return frames


# --------- Core pipeline ----------

def generate_video(
    prompt: str,
    style: str,
    camera_angle: str,
    duration_sec: int,
    output_dir: str = "outputs",
    fps: int = 4,
    model_name: str = "black-forest-labs/FLUX.1-Krea-dev",
):
    """
    Steps:
    1. Build text prompt from user inputs.
    2. Call Hugging Face text-to-image to generate a single AI image.
    3. Animate that image into a short video (pan/zoom + overlays).
    4. Save video as MP4.
    5. Save metadata as JSON.
    """
    load_dotenv()

    full_prompt = build_full_prompt(prompt, style, camera_angle)
    target_duration = map_duration(duration_sec)

    # Hugging Face token
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN (or HUGGINGFACEHUB_API_TOKEN) is not set.\n"
            "Create a free token at https://huggingface.co/settings/tokens and set:\n"
            "  $env:HF_TOKEN=\"your_token_here\""
        )

    # Use HF Inference API (free-tier) as provider
    client = InferenceClient(
    token=hf_token  # uses the free Inference API by default
)


    # Prepare output paths
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = int(time.time())
    base_name = f"video_{run_id}"
    video_path = out_dir / f"{base_name}.mp4"
    metadata_path = out_dir / f"{base_name}.json"

    print("=== INPUT SUMMARY ===")
    print(f"Subject + action : {prompt}")
    print(f"Style           : {style}")
    print(f"Camera angle    : {camera_angle}")
    print(f"Requested dur   : {duration_sec}s")
    print(f"Target duration : {target_duration}s")
    print(f"Frames per sec  : {fps}")
    print(f"Image model     : {model_name}")
    print(f"Final prompt    : {full_prompt}")
    print("=====================\n")

    # --------- 1) Generate AI image ---------
    print("Requesting AI image from Hugging Face (text-to-image)...")

    # output is a PIL.Image
    base_image = client.text_to_image(full_prompt)


    print("Got AI image. Building video frames with pan/zoom...")

    # --------- 2) Build frames from the image ---------
    frames = generate_frames_from_image(
        base_image=base_image,
        full_prompt=full_prompt,
        style=style,
        camera_angle=camera_angle,
        duration_sec=target_duration,
        fps=fps,
        size=(640, 368),
    )

    print(f"Generated {len(frames)} frames. Encoding to MP4...")

    # --------- 3) Write video ---------
    with imageio.get_writer(video_path, fps=fps) as writer:
        for frame in frames:
            writer.append_data(np.array(frame))

    print(f"Saved video to: {video_path}")

    # --------- 4) Save metadata ---------
    metadata = {
        "run_id": run_id,
        "backend": "hf_text_to_image_panzoom",
        "prompt_raw": prompt,
        "style": style,
        "camera_angle": camera_angle,
        "duration_requested_sec": duration_sec,
        "duration_target_sec": target_duration,
        "fps": fps,
        "full_prompt": full_prompt,
        "image_model": model_name,
        "video_path": str(video_path),
        "timestamp": run_id,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved metadata to: {metadata_path}\n")

    print("=======================================")

    return str(video_path), str(metadata_path)


# --------- CLI entrypoint ----------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-video generator with basic customisation controls "
                    "using Hugging Face text-to-image + local pan/zoom."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Main text prompt (subject + action).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="cinematic",
        help="Visual style, e.g. 'cartoon', 'cinematic', 'anime'.",
    )
    parser.add_argument(
        "--camera-angle",
        type=str,
        default="side view",
        help="Camera angle, e.g. 'top-down', 'side view', 'first-person'.",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=5,
        help="Desired duration in seconds (1 to 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where video + metadata will be saved.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=4,
        help="Frames per second for the output video.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="black-forest-labs/FLUX.1-Krea-dev",
        help="Hugging Face text-to-image model ID.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    generate_video(
        prompt=args.prompt,
        style=args.style,
        camera_angle=args.camera_angle,
        duration_sec=args.duration,
        output_dir=args.output_dir,
        fps=args.fps,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
